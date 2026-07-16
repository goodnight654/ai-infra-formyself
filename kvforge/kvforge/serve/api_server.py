"""Foreground Serving entrypoint with independent-replica DP routing."""

from __future__ import annotations

import asyncio
import json
import signal
import time
from collections.abc import Sequence

from kvforge.runtime.config import RuntimeConfig
from kvforge.runtime.placement import resolve_auto_placement
from kvforge.runtime.process_manager import ManagedProcess, wait_for_http
from kvforge.kv.policy_transaction import InFlightUpdateError
from kvforge.serve.router import HOP_BY_HOP, KVRouterService
from kvforge.serve.vllm_engine import build_engine_spec


async def _run_proxy(config: RuntimeConfig, backends: Sequence[str]) -> None:
    from aiohttp import ClientSession, ClientTimeout, web

    app = web.Application(client_max_size=128 * 1024**2)
    app["backends"] = list(backends)
    app["session"] = ClientSession(timeout=ClientTimeout(total=None))
    service = KVRouterService(config, list(backends), app["session"])
    app["router_service"] = service
    stop_monitor = asyncio.Event()
    monitor_task = asyncio.create_task(service.monitor_backends(stop_monitor))

    async def health(_: web.Request) -> web.Response:
        return web.json_response(service.status())

    async def status(_: web.Request) -> web.Response:
        await service.scrape_backends()
        return web.json_response(service.status())

    async def metrics(_: web.Request) -> web.Response:
        await service.scrape_backends()
        return web.Response(
            text=service.metrics.render(
                router=service.router,
                policy_version=service.policy_manager.state.policy_version,
                backend_metrics=service.backend_metrics,
            ),
            content_type="text/plain",
        )

    async def reset_prefix_cache(_: web.Request) -> web.Response:
        if service.inflight.active_count or any(
            replica.queue_depth for replica in service.router.replicas
        ):
            return web.json_response(
                {"error": "cannot reset prefix cache while requests are in flight"},
                status=409,
            )
        try:
            statuses = await service.reset_prefix_cache()
            return web.json_response({"status": "ok", "backends": statuses})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=502)

    async def update_policy(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
            result = await service.update_policy(
                weight_hash=str(payload["weight_hash"]),
                last_sync_step=int(payload["last_sync_step"]),
                reset_cache=bool(payload.get("reset_cache", True)),
                receiver_weight_hash=(
                    str(payload["receiver_weight_hash"])
                    if payload.get("receiver_weight_hash") is not None
                    else None
                ),
                inflight_mode=str(payload.get("inflight_mode", "reject")),
                inflight_timeout_s=float(payload.get("inflight_timeout_s", 30.0)),
            )
            return web.json_response(result)
        except KeyError as exc:
            return web.json_response({"error": f"missing field: {exc.args[0]}"}, status=400)
        except (RuntimeError, InFlightUpdateError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except (TypeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def proxy(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            payload = {}
        try:
            service.inflight.register_current()
        except InFlightUpdateError as exc:
            return web.json_response({"error": str(exc)}, status=503)
        decision = None
        try:
            decision = service.decide(payload)
            if isinstance(payload, dict) and body:
                payload["cache_salt"] = service.policy_manager.state.cache_salt
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            target = f"{decision.endpoint}{request.rel_url}"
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
                response_headers.update(
                    {
                        "X-KVForge-Replica": decision.replica_id,
                        "X-KVForge-Policy-Version": str(decision.policy_version),
                        "X-KVForge-Route-Key": decision.route_key,
                        "X-KVForge-Prefix-Owner-Hit": str(decision.prefix_owner_hit).lower(),
                    }
                )
                downstream = web.StreamResponse(status=upstream.status, headers=response_headers)
                await downstream.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await downstream.write(chunk)
                await downstream.write_eof()
                service.log_decision(decision, upstream.status)
                if upstream.status >= 400:
                    service.metrics.errors[(decision.policy, decision.replica_id)] += 1
                return downstream
        except asyncio.CancelledError:
            if decision is not None:
                service.metrics.errors[(decision.policy, decision.replica_id)] += 1
                service.log_decision(decision, 499, "aborted for policy/cache update")
            raise
        except Exception as exc:
            if decision is not None:
                service.metrics.errors[(decision.policy, decision.replica_id)] += 1
                service.log_decision(decision, 502, str(exc))
            raise
        finally:
            if decision is not None:
                service.router.complete(decision.replica_id)
            service.inflight.complete_current()

    async def cleanup(_: web.Application) -> None:
        stop_monitor.set()
        await monitor_task
        await app["session"].close()

    app.router.add_get("/health", health)
    app.router.add_get("/kvforge/status", status)
    app.router.add_post("/kvforge/policy/update", update_policy)
    app.router.add_post("/kvforge/cache/reset", reset_prefix_cache)
    app.router.add_get("/metrics", metrics)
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
    config, _ = resolve_auto_placement(config)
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
