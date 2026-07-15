from kvforge.rl.replay_buffer import ReplayBuffer


def test_replay_buffer_append_read_and_truncate(tmp_path) -> None:
    buffer = ReplayBuffer(tmp_path / "rollouts.jsonl")
    buffer.append([{"step": 1, "text": "a"}, {"step": 2, "text": "b"}])
    assert [item["text"] for item in buffer.read()] == ["a", "b"]
    buffer.truncate_after_step(1)
    assert buffer.read() == [{"step": 1, "text": "a"}]
