"""Alert rules: contract defaults + per-watchlist thresholds + users' own rules → {symbol | "*": [Rule]}.

Sources (reloaded every ``reload_seconds``, so a change in the app applies within a minute, no restart):

1. ``contracts/rules/alerts/default.yaml`` — the default rules. ``scope: watchlist`` rules apply to every symbol in any
   watchlist, ``scope: symbols`` to the listed symbols (VNINDEX…), ``scope: all`` to every symbol received.
2. Mongo ``app.watchlists``: ``{symbols, alert_defaults, overrides: {SYM: {...}}}``. A key equal to a rule's name or
   type overrides its threshold (number) or turns it off (``false``); ``price_above`` / ``price_below`` add price
   levels; ``enabled: false`` silences the list; ``cooldown_min`` changes the cooldown. A symbol in several lists gets
   the most sensitive value (lowest threshold, highest ``price_below``) — one alert, not one per list (v1 PF-04).
3. Mongo ``app.alert_rules`` (user rules): ``{_id, name, type, symbols | null, threshold, cooldown_min, enabled}``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

CODE = {
    "price_above": "AL-01", "price_below": "AL-01", "pct_change": "AL-02", "ceiling_floor": "AL-03",
    "volume_spike": "AL-04", "fast_move": "AL-05", "foreign_net": "AL-06", "index_move": "AL-07",
    "breadth_down": "AL-07", "news_mention": "AL-08", "important_news": "AL-09", "business_result": "AL-09",
    "corp_event": "AL-10", "ml_signal": "AL-11",
}  # fmt: skip
TYPES = tuple(CODE)
SEVERITY = {  # user rules have no severity: v1 defaults per type
    "price_above": "info", "price_below": "info", "volume_spike": "info", "foreign_net": "info", "corp_event": "info",
    "business_result": "info", "news_mention": "info", "ml_signal": "info",
}  # fmt: skip
USER_CHANNEL = ("slack_alerts", "dashboard")
DURATION = re.compile(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")
FAST_WINDOW_S = 900  # v1: 15 minutes when a rule gives no window


@dataclass(frozen=True)
class Rule:
    id: str
    type: str
    threshold: float | None = None
    cooldown_s: int = 1800
    name: str = ""
    severity: str = "warning"
    channel: tuple[str, ...] = ("dashboard",)
    window_s: int = FAST_WINDOW_S


def window_seconds(text: str | None) -> int:
    m = DURATION.match(text or "")
    if not m:
        return FAST_WINDOW_S
    h, mi, s = (int(x or 0) for x in m.groups())
    return h * 3600 + mi * 60 + s


def _number(v) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def merge_configs(cfgs: list[dict], keys: Iterable[str]) -> dict:
    """One symbol's settings from several watchlists: most sensitive value wins; ``False`` only if all lists agree."""
    on = [c for c in cfgs if c.get("enabled", True)]
    if not on:
        return {"enabled": False}
    out: dict = {"enabled": True}
    for k in {*keys, "price_above", "price_below", "cooldown_min"}:
        vals = [c[k] for c in on if k in c]
        nums = [n for v in vals if (n := _number(v)) is not None]
        if nums:
            out[k] = max(nums) if k == "price_below" else min(nums)
        elif vals and all(v is False for v in vals):
            out[k] = False
    return out


def compile_rules(ruleset: dict, watchlists: list[dict], custom: list[dict]) -> dict[str, list[Rule]]:
    """``ruleset`` = the AlertRuleSet contract spec. Returns {symbol | "*": [Rule]} ("*" = every symbol)."""
    defaults = ruleset.get("defaults") or {}
    base_cd = int(defaults.get("cooldown_min", 30))
    contract = [r for r in ruleset["rules"] if r.get("enabled", True)]
    keys = {k for r in contract for k in (r["name"], r["type"])}
    out: dict[str, list[Rule]] = {}

    def rule(r: dict, threshold: float | None, cooldown_min: float | None) -> Rule:
        cd = cooldown_min or r.get("cooldown_min") or base_cd
        return Rule(f"contract:{r['name']}", r["type"], threshold, int(cd * 60), r["name"], r["severity"],
                    tuple(r["channel"]), window_seconds(r.get("window")))  # fmt: skip

    per_sym: dict[str, list[dict]] = {}
    for w in watchlists:
        base = w.get("alert_defaults") or {}
        for s in w.get("symbols") or []:
            sym = s.upper()
            per_sym.setdefault(sym, []).append({**base, **((w.get("overrides") or {}).get(sym) or {})})
    for sym, cfgs in per_sym.items():
        cfg = merge_configs(cfgs, keys)
        if not cfg["enabled"]:
            continue
        rules = []
        for r in (r for r in contract if r.get("scope") == "watchlist"):
            v = cfg.get(r["name"], cfg.get(r["type"]))
            if v is False:
                continue
            rules.append(rule(r, _number(v) if _number(v) is not None else r.get("threshold"), cfg.get("cooldown_min")))
        for kind in ("price_above", "price_below"):
            if (level := _number(cfg.get(kind))) is not None:
                cd = int((cfg.get("cooldown_min") or base_cd) * 60)
                rules.append(Rule(f"watchlist:{kind}", kind, level, cd, kind, "info", USER_CHANNEL))
        out[sym] = rules
    for r in contract:
        if r.get("scope") == "symbols":
            for sym in r.get("symbols") or []:
                out.setdefault(sym.upper(), []).append(rule(r, r.get("threshold"), None))
        elif r.get("scope") == "all":
            out.setdefault("*", []).append(rule(r, r.get("threshold"), None))
    for r in custom:
        if not r.get("enabled", True) or r.get("type") not in TYPES:
            continue
        cd = int((r.get("cooldown_min") or base_cd) * 60)
        user = Rule(f"rule:{r['_id']}", r["type"], _number(r.get("threshold")), cd, r.get("name") or r["type"],
                    SEVERITY.get(r["type"], "warning"), USER_CHANNEL, window_seconds(r.get("window")))  # fmt: skip
        for sym in [s.upper() for s in r.get("symbols") or []] or ["*"]:
            out.setdefault(sym, []).append(user)
    return out


def rules_for(rules: dict[str, list[Rule]], sym: str) -> list[Rule]:
    return rules.get(sym, []) + rules.get("*", [])
