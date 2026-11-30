# ruff: noqa: E501 — Lens column definitions kept on one line each
"""Kibana admin portal: data views + Lens panels + dashboards for the v2 Elasticsearch indices (es_sink).

    python infra/kibana/kibana_setup.py --kibana http://localhost:5601      # create / overwrite (fixed ids)
    python infra/kibana/kibana_setup.py --ndjson infra/kibana/vnstock.ndjson  # regenerate the committed export

Port of archive/v1-poc:pipeline/tools/kibana_setup.py. Indices come from the contracts' elasticsearch serving targets:
``vnstock-tick-YYYY.MM.DD`` (bronze.dnse_tick, time field ``time``, DNSE units: price thousand VND, volume lots of 10)
and ``vnstock-news`` (silver.news_tagged, time field ``published_at``). Dead letters are on Kafka in v2 (notifier →
#stock-ops), not in ES. docs/04: dashboards live here as code + ndjson, never only in the UI.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

DATA_VIEWS = {
    "vnstock-tick": ("vnstock-tick-*", "VNStock tick (bronze.dnse_tick)", "time"),
    "vnstock-news": ("vnstock-news", "VNStock tin (silver.news_tagged)", "published_at"),
}


def col_date(field: str, label: str = "Thời gian") -> dict:
    return {"label": label, "dataType": "date", "operationType": "date_histogram", "sourceField": field, "isBucketed": True, "scale": "interval",
            "params": {"interval": "auto", "includeEmptyRows": False}}  # fmt: skip


def col_terms(field: str, order_by: str, size: int = 10, label: str | None = None, direction: str = "desc") -> dict:
    return {"label": label or field, "customLabel": bool(label), "dataType": "string", "operationType": "terms", "sourceField": field, "isBucketed": True,
            "scale": "ordinal", "params": {"size": size, "orderBy": {"type": "column", "columnId": order_by}, "orderDirection": direction,
                                           "otherBucket": False, "missingBucket": False}}  # fmt: skip


def col_last(field: str, label: str, sort: str = "time") -> dict:
    return {"label": label, "customLabel": True, "dataType": "number", "operationType": "last_value", "sourceField": field, "isBucketed": False,
            "scale": "ratio", "params": {"sortField": sort}}  # fmt: skip


def col_count(label: str = "Số bản ghi") -> dict:
    return {
        "label": label,
        "customLabel": True,
        "dataType": "number",
        "operationType": "count",
        "sourceField": "___records___",
        "isBucketed": False,
        "scale": "ratio",
        "params": {},
    }


def col_unique(field: str, label: str) -> dict:
    return {
        "label": label,
        "customLabel": True,
        "dataType": "number",
        "operationType": "unique_count",
        "sourceField": field,
        "isBucketed": False,
        "scale": "ratio",
        "params": {},
    }


def lens(
    obj_id: str, title: str, view: str, columns: dict, vis_type: str, visualization: dict, query: str = ""
) -> dict:
    layer = "L1"
    order = [k for k, c in columns.items() if c["isBucketed"]] + [
        k for k, c in columns.items() if not c["isBucketed"]
    ]  # Lens: buckets first
    return {
        "type": "lens", "id": obj_id,
        "attributes": {
            "title": title, "visualizationType": vis_type,
            "state": {
                "datasourceStates": {"formBased": {"layers": {layer: {"columns": columns, "incompleteColumns": {}, "columnOrder": order}}}},
                "visualization": visualization if vis_type == "lnsXY" else {**visualization, "layerId": layer},
                "query": {"language": "kuery", "query": query}, "filters": [],
            },
        },
        "references": [{"type": "index-pattern", "id": view, "name": f"indexpattern-datasource-layer-{layer}"}],
    }  # fmt: skip


def xy(series: str, x: str, accessors: list[str], split: str | None = None) -> dict:
    layer = {"layerId": "L1", "layerType": "data", "seriesType": series, "xAccessor": x, "accessors": accessors}
    if split:
        layer["splitAccessor"] = split
    return {"preferredSeriesType": series, "legend": {"isVisible": True, "position": "right"},
            "yLeftExtent": {"mode": "dataBounds"} if series == "line" else {"mode": "full"},
            "valueLabels": "show" if series.startswith("bar") else "hide", "layers": [layer]}  # fmt: skip


def table(cols: list[str]) -> dict:
    return {"layerType": "data", "columns": [{"columnId": c} for c in cols]}


def metric(acc: str) -> dict:
    return {"layerType": "data", "metricAccessor": acc}


def objects() -> list[dict]:
    o = [
        # ── Thị trường (tick realtime, đơn vị DNSE) ──
        lens("mkt-volume", "Top KL khớp (lô 10 CP, mã có realtime)", "vnstock-tick",
             {"sym": col_terms("symbol", "vol", 10, "Mã"), "vol": col_last("totalVolumeTraded", "KL luỹ kế (lô 10 CP)")}, "lnsXY", xy("bar_horizontal", "sym", ["vol"])),
        lens("mkt-value", "Top GT khớp (tỷ đ)", "vnstock-tick",
             {"sym": col_terms("symbol", "val", 10, "Mã"), "val": col_last("grossTradeAmount", "GT luỹ kế (tỷ đ)")}, "lnsXY", xy("bar_horizontal", "sym", ["val"])),
        lens("mkt-price", "Giá khớp theo thời gian (5 mã KL lớn nhất)", "vnstock-tick",
             {"x": col_date("time"), "y": col_last("matchPrice", "Giá (nghìn đ)"), "s": col_terms("symbol", "n", 5, "Mã")} | {"n": col_count("Số tick")},
             "lnsXY", xy("line", "x", ["y"], "s")),
        lens("mkt-board", "Bảng giá cuối (nghìn đ)", "vnstock-tick",
             {"sym": col_terms("symbol", "n", 50, "Mã"), "px": col_last("matchPrice", "Giá"), "ref": col_last("ref_price", "TC"),
              "ceil": col_last("ceiling_price", "Trần"), "floor": col_last("floor_price", "Sàn"), "n": col_count("Số tick")},
             "lnsDatatable", table(["sym", "px", "ref", "ceil", "floor", "n"])),
        # ── Tin tức ──
        lens("news-daily", "Số bài theo ngày", "vnstock-news", {"x": col_date("published_at", "Ngày đăng"), "y": col_count("Số bài")}, "lnsXY", xy("bar_stacked", "x", ["y"])),
        lens("news-symbols", "Mã được nhắc nhiều nhất", "vnstock-news", {"sym": col_terms("symbols", "y", 15, "Mã"), "y": col_count("Số bài")}, "lnsXY", xy("bar_horizontal", "sym", ["y"])),
        lens("news-topics", "Chủ đề", "vnstock-news", {"t": col_terms("topics", "y", 10, "Chủ đề"), "y": col_count("Số bài")}, "lnsXY", xy("bar_horizontal", "t", ["y"])),
        # ── Vận hành ──
        lens("ops-rate", "Tick theo thời gian (theo mã)", "vnstock-tick", {"x": col_date("time"), "y": col_count("Số tick"), "s": col_terms("symbol", "y", 10, "Mã")},
             "lnsXY", xy("bar_stacked", "x", ["y"], "s")),
        lens("ops-symbols", "Số mã có tick", "vnstock-tick", {"m": col_unique("symbol", "Mã có tick")}, "lnsMetric", metric("m")),
        lens("ops-news", "Số bài tin", "vnstock-news", {"m": col_count("Bài")}, "lnsMetric", metric("m")),
    ]  # fmt: skip
    return [
        *o,
        dashboard(
            "vnstock-market",
            "Thị trường (tick realtime)",
            [
                ("mkt-price", 0, 0, 32, 15),
                ("mkt-volume", 32, 0, 16, 15),
                ("mkt-value", 32, 15, 16, 15),
                ("mkt-board", 0, 15, 32, 15),
            ],
            "now-1d",
        ),
        dashboard(
            "vnstock-news",
            "Tin tức (Senses)",
            [("news-daily", 0, 0, 48, 12), ("news-symbols", 0, 12, 24, 16), ("news-topics", 24, 12, 24, 16)],
            "now-30d",
        ),
        dashboard(
            "vnstock-ops",
            "Vận hành pipeline",
            [("ops-rate", 0, 0, 36, 15), ("ops-symbols", 36, 0, 12, 7), ("ops-news", 36, 7, 12, 8)],
            "now-1d",
        ),
    ]


def dashboard(dash_id: str, title: str, panels: list[tuple], time_from: str) -> dict:
    pj, refs = [], []
    for i, (lens_id, x, y, w, h) in enumerate(panels):
        pj.append(
            {
                "type": "lens",
                "panelIndex": str(i),
                "gridData": {"x": x, "y": y, "w": w, "h": h, "i": str(i)},
                "embeddableConfig": {"enhancements": {}},
                "panelRefName": f"panel_{i}",
            }
        )
        refs.append({"name": f"panel_{i}", "type": "lens", "id": lens_id})
    return {"type": "dashboard", "id": dash_id, "references": refs, "attributes": {
        "title": title, "panelsJSON": json.dumps(pj), "timeRestore": True, "timeFrom": time_from, "timeTo": "now", "refreshInterval": {"pause": False, "value": 30000},
        "optionsJSON": json.dumps({"useMargins": True, "syncColors": True, "hidePanelTitles": False}),
        "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps({"query": {"query": "", "language": "kuery"}, "filter": []})}}}  # fmt: skip


def data_views() -> list[dict]:
    return [
        {"type": "index-pattern", "id": vid, "attributes": {"title": pattern, "name": name, "timeFieldName": tf}}
        for vid, (pattern, name, tf) in DATA_VIEWS.items()
    ]


def call(base: str, method: str, path: str, body: object = None) -> dict:
    if not base.startswith(("http://", "https://")):
        raise SystemExit(f"--kibana must be an http(s) URL, got {base!r}")
    req = urllib.request.Request(  # noqa: S310 (scheme checked above)
        base + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"kbn-xsrf": "true", "Content-Type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (operator-given Kibana URL)
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kibana", default="http://localhost:5601")
    ap.add_argument("--ndjson", help="write the saved objects to this file instead of calling Kibana")
    a = ap.parse_args()
    objs = data_views() + objects()
    if a.ndjson:
        with open(a.ndjson, "w", encoding="utf-8") as f:
            for obj in objs:
                f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"{len(objs)} saved objects → {a.ndjson}")
        return 0
    res = call(a.kibana.rstrip("/"), "POST", "/api/saved_objects/_bulk_create?overwrite=true", objs)
    errs = [s for s in res["saved_objects"] if s.get("error")]
    for s in res["saved_objects"]:
        print(
            f"  {'ERR' if s.get('error') else 'ok '} {s['type']:<14} {s['id']}"
            + (f"  {s['error']}" if s.get("error") else "")
        )
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
