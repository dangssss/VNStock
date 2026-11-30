"""Data quality runner: contracts/rules/quality/*.yaml checks on a Spark DataFrame.

    results = run_checks(df, ruleset)          # one CheckResult per check
    enforce(df, ruleset)                       # raises QualityError when an `error` check fails (run_on: write)

Check types (contracts/_meta/quality_rule_set.schema.json):

- ``not_null`` / ``unique`` / ``regex`` / ``range`` (min, max) / ``accepted_values`` (values) on ``columns``;
- ``expression``: a Spark SQL boolean per row (``params.expr``), or with ``params.scope: daily`` an aggregate
  evaluated per day of the dataset's date partition (e.g. share of tagged articles ≥ 0.6);
- ``row_count``: ``min_per_partition`` rows for each value of ``params.partition`` (or ``min`` for the whole frame);
- ``freshness``: newest ``columns[0]`` at most ``max_delay`` (ISO-8601 duration) old, optionally only during
  ``only_during`` ("09:00-11:30,13:00-14:45 Mon-Fri", VN time) — outside that window it passes.

A row-level check counts a null result as a failure (``coalesce(expr, false)``).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F  # noqa: N812 (PySpark convention)

from vnstock_common.contracts import Contract, ContractRegistry

VN = ZoneInfo("Asia/Ho_Chi_Minh")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DURATION = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")


class QualityError(RuntimeError):
    pass


@dataclass
class CheckResult:
    name: str
    type: str
    severity: str
    passed: bool
    failed: int = 0  # rows (or groups) failing
    total: int = 0
    detail: str = ""
    samples: list[Any] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def rulesets_for(registry: ContractRegistry, dataset: str, run_on: str | None = None) -> list[Contract]:
    out = []
    for c in registry.of_kind("QualityRuleSet"):
        when = c.spec.get("run_on", "schedule")
        if c.spec["dataset"] == dataset and (run_on is None or when in (run_on, "both")):
            out.append(c)
    return out


def parse_duration(text: str) -> timedelta:
    m = DURATION.match(text or "")
    if not m:
        raise ValueError(f"unsupported duration {text!r}")
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return timedelta(days=d, hours=h, minutes=mi, seconds=s)


def in_window(spec: str | None, now: datetime) -> bool:
    """'09:00-11:30,13:00-14:45 Mon-Fri' → is ``now`` (VN) inside? No spec → always."""
    if not spec:
        return True
    now = now.astimezone(VN)
    ranges, _, days = spec.partition(" ")
    if days:
        a, _, b = days.partition("-")
        allowed = DAYS[DAYS.index(a) : DAYS.index(b or a) + 1]
        if DAYS[now.weekday()] not in allowed:
            return False
    t = now.time()
    for r in ranges.split(","):
        start, end = (time.fromisoformat(x) for x in r.split("-"))
        if start <= t <= end:
            return True
    return False


def _row_condition(check: dict) -> Column:
    """Boolean column that must be true for every row (null → false)."""
    cols, p, kind = check.get("columns", []), check.get("params") or {}, check["type"]
    if kind == "not_null":
        cond = F.lit(True)
        for c in cols:
            cond = cond & F.col(c).isNotNull()
    elif kind == "regex":
        cond = F.lit(True)
        for c in cols:
            cond = cond & (F.col(c).isNull() | F.col(c).rlike(p["pattern"]))
    elif kind == "range":
        cond = F.lit(True)
        for c in cols:
            ok = F.lit(True)
            if "min" in p:
                ok = ok & (F.col(c) >= p["min"])
            if "max" in p:
                ok = ok & (F.col(c) <= p["max"])
            cond = cond & (F.col(c).isNull() | ok)
    elif kind == "accepted_values":
        cond = F.lit(True)
        for c in cols:
            cond = cond & (F.col(c).isNull() | F.col(c).isin(list(p["values"])))
    elif kind == "expression":
        cond = F.expr(p["expr"])
    else:
        raise ValueError(kind)
    return F.coalesce(cond, F.lit(False))


def _date_column(dataset: Contract | None, df: DataFrame) -> str:
    for c in (dataset.spec.get("storage") or {}).get("partition_by", []) if dataset else []:
        if c in df.columns:
            return c
    for c in ("trade_date", "crawl_date", "snapshot_date"):
        if c in df.columns:
            return c
    raise ValueError("daily scope needs a date partition column")


def run_check(df: DataFrame, check: dict, dataset: Contract | None = None, now: datetime | None = None) -> CheckResult:
    kind, p = check["type"], check.get("params") or {}
    res = CheckResult(check["name"], kind, check["severity"], passed=True)
    cols = check.get("columns", [])
    if kind == "unique":
        dup = df.groupBy(*cols).count().where("count > 1")
        res.failed, res.total = dup.count(), df.count()
        res.samples = [list(r[:-1]) for r in dup.limit(5).collect()]
    elif kind == "row_count":
        if part := p.get("partition"):
            counts = df.groupBy(part).count()
            low = counts.where(F.col("count") < p["min_per_partition"])
            res.failed, res.total = low.count(), counts.count()
            res.samples = [[str(r[0]), r[1]] for r in low.orderBy(F.col(part).desc()).limit(5).collect()]
        else:
            n = df.count()
            res.failed, res.total = int(n < p.get("min", 0)), 1
            res.detail = f"{n} rows"
    elif kind == "freshness":
        now = now or datetime.now(VN)
        if not in_window(p.get("only_during"), now):
            res.detail = "outside only_during window"
            return res
        newest = df.agg(F.max(cols[0])).first()[0]
        if newest is not None and newest.tzinfo is None:
            newest = newest.replace(tzinfo=VN)  # Spark returns session-time (VN) naive datetimes
        age = (now - newest) if newest else None
        res.total = 1
        res.failed = int(age is None or age > parse_duration(p["max_delay"]))
        res.detail = f"newest {newest} age {age}"
    elif kind == "expression" and p.get("scope") == "daily":
        day = _date_column(dataset, df)
        groups = df.groupBy(day).agg(F.expr(p["expr"]).alias("ok"))
        bad = groups.where(~F.coalesce(F.col("ok"), F.lit(False)))
        res.failed, res.total = bad.count(), groups.count()
        res.samples = [str(r[0]) for r in bad.orderBy(F.col(day).desc()).limit(5).collect()]
    else:
        cond = _row_condition(check)
        bad = df.where(~cond)
        res.failed, res.total = bad.count(), df.count()
        res.samples = [
            r.asDict() for r in bad.select(*[c for c in cols if c in df.columns] or df.columns[:3]).limit(3).collect()
        ]
    res.passed = res.failed == 0
    return res


def run_checks(
    df: DataFrame, ruleset: Contract, dataset: Contract | None = None, now: datetime | None = None
) -> list[CheckResult]:
    return [run_check(df, c, dataset, now) for c in ruleset.spec["checks"]]


def quarantine_condition(ruleset: Contract) -> Column:
    """Row-level ``error`` checks of a ruleset as one condition: rows where it is false go to quarantine."""
    cond = F.lit(True)
    for c in ruleset.spec["checks"]:
        if c["severity"] == "error" and c["type"] in ("not_null", "regex", "range", "accepted_values", "expression"):
            if c["type"] == "expression" and (c.get("params") or {}).get("scope"):
                continue
            cond = cond & _row_condition(c)
    return cond


def failed_errors(results: list[CheckResult]) -> list[CheckResult]:
    return [r for r in results if not r.passed and r.severity == "error"]


def enforce(df: DataFrame, registry: ContractRegistry, dataset: str) -> list[CheckResult]:
    """Run ``run_on: write|both`` rulesets before a write. An ``error`` failure in an ``on_failure: block`` ruleset
    raises (the job stops, old data stays); ``quarantine``/``alert`` rulesets only report (the caller quarantines)."""
    results: list[CheckResult] = []
    blocking: list[CheckResult] = []
    for rs in rulesets_for(registry, dataset, "write"):
        res = run_checks(df, rs, registry.dataset(dataset))
        results += res
        if rs.spec.get("on_failure", "block") == "block":
            blocking += res
    if errors := failed_errors(blocking):
        detail = "; ".join(f"{r.name}: {r.failed}/{r.total} {r.samples[:2]}" for r in errors)
        raise QualityError(f"{dataset} blocked by data quality: {detail}")
    return results
