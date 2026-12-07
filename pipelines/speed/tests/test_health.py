from datetime import UTC, datetime, timedelta

from vnstock_speed import health

NOW = datetime(2026, 12, 7, 3, 0, tzinfo=UTC)


def test_freshness():
    assert health.freshness("tick", NOW - timedelta(seconds=30), NOW, 300).ok
    assert not health.freshness("tick", NOW - timedelta(minutes=10), NOW, 300).ok
    assert not health.freshness("tick", None, NOW, 300).ok
    assert health.freshness("tick", (NOW - timedelta(seconds=5)).replace(tzinfo=None), NOW, 300).ok  # naive UTC


def test_lag_check():
    assert health.lag_check("g", {}, {}, 10).ok  # no committed offsets → n/a
    assert health.lag_check("g", {"t0": 90, "t1": 50}, {"t0": 100, "t1": 50}, 10).ok
    bad = health.lag_check("g", {"t0": 0}, {"t0": 11}, 10)
    assert not bad.ok and bad.value.startswith("11 ")


class _Admin3:  # kafka-python 3.x
    def list_group_offsets(self, groups):
        return {g: {"t0": 1} if g == "a" else None for g in groups}


class _Admin2:  # kafka-python 2.x
    def list_consumer_group_offsets(self, group):
        return {"t0": 1} if group == "a" else {}


def test_group_offsets_both_kafka_python_apis():
    for admin in (_Admin3(), _Admin2()):
        assert health.group_offsets(admin, ["a", "b"]) == {"a": {"t0": 1}, "b": {}}


class _RetriableError(Exception):
    retriable = True


class _Flaky:  # first call: coordinator still loading
    def __init__(self):
        self.calls = 0

    def list_group_offsets(self, groups):
        self.calls += 1
        if self.calls == 1:
            raise _RetriableError("loading")
        return {groups[0]: {"t0": 5}}


def test_group_offsets_retries_retriable_and_keeps_errors():
    assert health.group_offsets(_Flaky(), ["a"], wait_s=0) == {"a": {"t0": 5}}

    class _Down:
        def list_group_offsets(self, groups):
            raise ValueError("down")

    assert isinstance(health.group_offsets(_Down(), ["a"], wait_s=0)["a"], ValueError)
