from lyapmon.store import InMemoryStore, JSONLStore


def test_jsonl_roundtrip(tmp_path):
    store = JSONLStore(tmp_path / "h.jsonl")
    store.append({"cycle_id": "0", "V": 1.0})
    store.append({"cycle_id": "1", "V": 2.0})
    store.save_checkpoint({"prev_v": 2.0, "cycle_count": 2})
    records, ckpt = JSONLStore(tmp_path / "h.jsonl").load()
    assert [r["cycle_id"] for r in records] == ["0", "1"]
    assert ckpt == {"prev_v": 2.0, "cycle_count": 2}


def test_jsonl_checkpoint_is_replaced_not_appended(tmp_path):
    store = JSONLStore(tmp_path / "h.jsonl")
    store.save_checkpoint({"v": 1})
    store.save_checkpoint({"v": 2})
    _, ckpt = store.load()
    assert ckpt == {"v": 2}


def test_jsonl_empty_load(tmp_path):
    records, ckpt = JSONLStore(tmp_path / "missing.jsonl").load()
    assert records == [] and ckpt is None


def test_jsonl_creates_parent_dirs(tmp_path):
    store = JSONLStore(tmp_path / "deep" / "nested" / "h.jsonl")
    store.append({"a": 1})
    records, _ = store.load()
    assert records == [{"a": 1}]


def test_in_memory_store():
    store = InMemoryStore()
    store.append({"a": 1})
    store.save_checkpoint({"b": 2})
    records, ckpt = store.load()
    assert records == [{"a": 1}] and ckpt == {"b": 2}
