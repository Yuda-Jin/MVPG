import sys
from types import SimpleNamespace

import pytest

from mvpg_run.eval_batch import ordered_batch_map
from mvpg_run.released_generation import retry_cuda_batches


class FakeCudaOOM(RuntimeError):
    pass


@pytest.fixture
def cleared_cache(monkeypatch):
    calls = []

    def empty_cache():
        assert sys.exc_info()[0] is None
        calls.append(True)

    cuda = SimpleNamespace(OutOfMemoryError=FakeCudaOOM, empty_cache=empty_cache)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=cuda, device=lambda name: SimpleNamespace(type=name.split(":")[0])))
    return calls


def test_cuda_oom_shrinks_later_batches_and_preserves_source_order(cleared_cache):
    calls = []

    def predict(batch):
        calls.append(len(batch))
        if len(batch) > 2:
            raise FakeCudaOOM("out of memory")
        return [str(item["index"]) for item in batch]

    items = [{"index": i} for i in range(8)]
    audit = {}
    safe_predict = retry_cuda_batches(predict, "cuda:0", audit)
    results = list(ordered_batch_map(items, safe_predict, batch_size=4, batch_key=lambda _: 0))
    assert results == [(item, str(item["index"])) for item in items]
    assert calls == [4, 2, 2, 2, 2]
    assert cleared_cache == [True]
    assert audit == {"cuda_oom_retries": 1, "cuda_oom_reductions": [{"attempted_size": 4, "retry_size": 2}],
                     "successful_batch_counts": {2: 4}}


def test_singleton_oom_reports_source_row_without_another_retry(cleared_cache):
    def predict(batch):
        raise FakeCudaOOM("out of memory")

    safe_predict = retry_cuda_batches(predict, "cuda")
    with pytest.raises(FakeCudaOOM, match="batch size 1 for source row 5"):
        safe_predict([{"index": 5}])
    assert cleared_cache == []
