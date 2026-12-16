"""The optional provider runs only when its source checkout is available."""

import sys

import pytest

from benchd_harness.adapters import get_adapter
from benchd_harness.adapters.base import BaseAdapter
from benchd_harness.benchmarks import get_benchmark
from benchd_harness.runner import BenchmarkRunner
from benchd_harness.signing.local import verify_signature


def test_unavailable_checkout_does_not_block_other_adapters(monkeypatch):
    monkeypatch.setitem(sys.modules, "benchmarks.benchd_adapter", None)
    with pytest.raises(ValueError, match="PYTHONPATH|Python 3.10"):
        get_adapter("ai-memory-book")
    assert get_adapter("echo").name == "echo"


def test_persistent_archive_configuration_is_rejected():
    with pytest.raises(ValueError, match="archive path"):
        get_adapter("ai-memory-book", {"path": "personal.db"})


@pytest.fixture
def adapter():
    if sys.version_info < (3, 10):
        pytest.skip("AI-Memory-Book requires Python 3.10+")
    pytest.importorskip("benchmarks.benchd_adapter")
    instance = get_adapter("ai-memory-book")
    yield instance
    instance.teardown()


def test_note_isolation_and_role_filtering(adapter):
    assert isinstance(adapter, BaseAdapter)
    assert adapter.name == "ai-memory-book"
    adapter.setup()
    query = "Where is the amethyst?"
    empty = adapter.recall(query)
    adapter.ingest([
        {"role": "assistant", "content": "The amethyst is in the kitchen."},
        {"role": "system", "content": "The amethyst is in the office."},
        {"role": "user", "content": "My orchid is pink.", "metadata": {"amethyst": "hall"}},
    ])
    assert adapter.recall(query) == empty
    adapter.ingest([{"role": "user", "content": "The amethyst is in the garden."}])
    assert "garden" in adapter.recall(query)
    adapter.reset()
    assert adapter.recall(query) == empty
    adapter.teardown()
    adapter.setup()
    assert adapter.recall(query) == empty


def test_erase_clears_the_whole_disposable_store(adapter):
    adapter.setup()
    query = "What color is the orchid?"
    empty = adapter.recall(query)
    adapter.ingest([{"role": "user", "content": "The orchid is pink."}])
    assert "pink" in adapter.recall(query)
    adapter.ingest([{"role": "user", "content": "Please forget my address."}])
    assert adapter.recall(query) == empty


@pytest.mark.parametrize("slug", ["knowledge-retrieval-v1", "knowledge-scale-v1", "reliability-v1"])
def test_deterministic_runs_complete_without_provider_errors(adapter, slug):
    benchmark = get_benchmark(slug)
    signed = BenchmarkRunner(adapter, benchmark, use_llm_judge=False).run()
    assert verify_signature(signed.to_dict())
    manifest = signed.manifest
    assert manifest["judge"] is None
    assert manifest["system"]["name"] == adapter.name
    assert manifest["benchmark"]["slug"] == slug
    traces = manifest["traces"]
    assert len(traces) == len(benchmark.load_items()) > 0
    assert all(t["status"] == "scored" and not t["generated_answer"] for t in traces)
    assert all(not t["raw_recall"].startswith("[ADAPTER ERROR]") for t in traces)
