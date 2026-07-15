"""Foreground Serving entrypoint with independent-replica DP routing."""

from __future__ import annotations

import asyncio
import signal
import time
from collections.abc import Sequence

from kvforge.runtime.config import RuntimeConfig
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http
from kvforge.serve.vllm_engine import build_engine_spec


HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
}


async def _run_proxy(config: RuntimeConfig, backends: Sequence[str]) -> None:
    from aiohttp import ClientSession, ClientTimeout, web

    app = web.Application(client_max_size=128 * 1024**2)
    app["backend_index"] = 0
    app["backends"] = list(backends)
    app["session"] = ClientSession(timeout=ClientTimeout(total=None))

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "backends": app["backends"]})

    async def proxy(request: web.Request) -> web.StreamResponse:
        index = int(app["backend_index"])
        app["backend_index"] = (index + 1) % len(app["backends"])
        backend = app["backends"][index]
        target = f"{backend}{request.rel_url}"
        body = await request.read()
        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in HOP_BY_HOP and key.lower() != "host"
        }
        session: ClientSession = app["session"]
        async with session.request(request.method, target, data=body, headers=headers) as upstream:
            response_headers = {
                key: value
                for key, value in upstream.headers.items()
                if key.lower() not in HOP_BY_HOP
            }
            downstream = web.StreamResponse(status=upstream.status, headers=response_headers)
            await downstream.prepare(request)
            async for chunk in upstream.content.iter_any():
                await downstream.write(chunk)
            await downstream.write_eof()
            return downstream

    async def cleanup(_: web.Application) -> None:
        await app["session"].close()

    app.router.add_get("/health", health)
    app.router.add_route("*", "/{tail:.*}", proxy)
    app.on_cleanup.append(cleanup)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, config.serve.host, config.serve.port)
    await site.start()

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)
    await stop.wait()
    await runner.cleanup()


def run_server(config: RuntimeConfig) -> int:
    serve = config.serve
    processes: list[ManagedProcess] = []
    try:
        if serve.parallel_mode in {"single", "tp"}:
            spec = build_engine_spec(config)
            process = spec.managed_process().start()
            processes.append(process)
            wait_for_http(
                f"http://{serve.host}:{serve.port}/health",
                processes,
                timeout_sec=150,
            )
            assert process.process is not None
            stop_requested = False

            def request_stop(_signum: int, _frame: object) -> None:
                nonlocal stop_requested
                stop_requested = True

            previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
            previous_sigint = signal.signal(signal.SIGINT, request_stop)
            try:
                while process.poll() is None and not stop_requested:
                    time.sleep(0.5)
                return process.poll() or 0
            finally:
                signal.signal(signal.SIGTERM, previous_sigterm)
                signal.signal(signal.SIGINT, previous_sigint)

        backends: list[str] = []
        for index, (device, port) in enumerate(zip(serve.cuda_devices, serve.replica_ports)):
            spec = build_engine_spec(
                config,
                port=port,
                cuda_devices=(device,),
                name=f"{config.name}-replica-{index}",
            )
            process = spec.managed_process().start()
            processes.append(process)
            backends.append(f"http://{serve.host}:{port}")
        for backend in backends:
            wait_for_http(f"{backend}/health", processes, timeout_sec=150)
        asyncio.run(_run_proxy(config, backends))
        return 0
    except KeyboardInterrupt:
        return 130
    finally:
        for process in reversed(processes):
            process.terminate()
