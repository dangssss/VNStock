"""Load, validate and use the YAML data contracts under ``contracts/``.

A contract file is a YAML document ``{apiVersion, kind, metadata, spec}``. ``kind`` picks the
meta-schema in ``contracts/_meta/<kind>.schema.json``. On top of the per-file schema check,
:meth:`ContractRegistry.validate` checks cross references (dataset -> source/topic/upstream,
metric -> dataset columns, quality rule -> dataset columns, topic -> dataset) so a broken
reference fails CI instead of failing a pipeline at runtime.

CLI::

    vnstock-contracts validate            # every contract, exit 1 on error
    vnstock-contracts list                # name, kind, owner, version
    vnstock-contracts schema silver.tick  # JSON Schema of a dataset's records
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

from vnstock_common.settings import repo_root

API_VERSION = "vnstock/v1"
KIND_FILES = {
    "Source": "source",
    "Dataset": "dataset",
    "MetricSet": "metric_set",
    "QualityRuleSet": "quality_rule_set",
    "AlertRuleSet": "alert_rule_set",
    "TopicRegistry": "topic_registry",
}
SKIP_DIRS = {"_meta", "api"}  # api/ holds OpenAPI documents, validated separately

# contract type -> JSON Schema fragment for one record value
FIELD_TYPES: dict[str, dict[str, Any]] = {
    "string": {"type": "string"},
    "int": {"type": "integer"},
    "long": {"type": "integer"},
    "double": {"type": "number"},
    "decimal": {"type": "number"},
    "boolean": {"type": "boolean"},
    "timestamp": {"type": "string", "format": "date-time"},
    "date": {"type": "string", "format": "date"},
    "array<string>": {"type": "array", "items": {"type": "string"}},
    "array<double>": {"type": "array", "items": {"type": "number"}},
    "json": {"type": "object"},
    "array<json>": {"type": "array", "items": {"type": "object"}},
}


@dataclass(frozen=True)
class Contract:
    kind: str
    name: str
    path: Path
    doc: dict[str, Any]

    @property
    def spec(self) -> dict[str, Any]:
        return self.doc.get("spec", {})

    @property
    def metadata(self) -> dict[str, Any]:
        return self.doc.get("metadata", {})


@dataclass
class ContractRegistry:
    root: Path
    contracts: list[Contract] = field(default_factory=list)
    load_errors: list[str] = field(default_factory=list)

    # ── lookup ────────────────────────────────────────────────────────
    def of_kind(self, kind: str) -> list[Contract]:
        return [c for c in self.contracts if c.kind == kind]

    def get(self, kind: str, name: str) -> Contract:
        for c in self.of_kind(kind):
            if c.name == name:
                return c
        raise KeyError(f"{kind} '{name}' not found under {self.root}")

    def dataset(self, name: str) -> Contract:
        return self.get("Dataset", name)

    def topics(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for reg in self.of_kind("TopicRegistry"):
            for t in reg.spec.get("topics", []):
                out[t["name"]] = t
        return out

    # ── validation ────────────────────────────────────────────────────
    def validate(self) -> list[str]:
        errors = list(self.load_errors)
        errors += self._schema_errors()
        if errors:  # cross-ref checks assume structurally valid documents
            return errors
        errors += self._unique_names()
        errors += self._file_naming()
        errors += self._dataset_refs()
        errors += self._metric_refs()
        errors += self._quality_refs()
        errors += self._topic_refs()
        return errors

    def _rel(self, c: Contract) -> str:
        return str(c.path.relative_to(self.root.parent) if self.root.parent in c.path.parents else c.path)

    def _schema_errors(self) -> list[str]:
        errors = []
        for c in self.contracts:
            validator = _meta_validator(self.root, KIND_FILES[c.kind])
            for err in sorted(validator.iter_errors(c.doc), key=lambda e: list(e.path)):
                loc = "/".join(str(p) for p in err.path) or "<root>"
                errors.append(f"{self._rel(c)}: {loc}: {err.message}")
        return errors

    def _unique_names(self) -> list[str]:
        seen: dict[tuple[str, str], Contract] = {}
        errors = []
        for c in self.contracts:
            key = (c.kind, c.name)
            if key in seen:
                errors.append(f"{self._rel(c)}: duplicate {c.kind} name '{c.name}' (also {self._rel(seen[key])})")
            seen[key] = c
        return errors

    def _file_naming(self) -> list[str]:
        errors = []
        for c in self.contracts:
            if c.kind == "TopicRegistry":
                continue
            expected = f"{c.metadata.get('layer')}.{c.path.stem}" if c.kind == "Dataset" else c.path.stem
            if c.name != expected:
                errors.append(f"{self._rel(c)}: metadata.name '{c.name}' should be '{expected}' (file name convention)")
            if c.kind == "Dataset" and c.path.parent.name != c.metadata.get("layer"):
                errors.append(
                    f"{self._rel(c)}: dataset of layer '{c.metadata.get('layer')}' must live in datasets/<layer>/"
                )
        return errors

    def _dataset_refs(self) -> list[str]:
        sources = {c.name for c in self.of_kind("Source")}
        datasets = {c.name for c in self.of_kind("Dataset")}
        topics = self.topics()
        errors = []
        for c in self.of_kind("Source"):
            for ds in c.spec.get("emits", []):
                if ds not in datasets:
                    errors.append(f"{self._rel(c)}: emits unknown dataset '{ds}'")
        for c in self.of_kind("Dataset"):
            spec = c.spec
            cols = _columns(c)
            if (src := spec.get("source")) and src not in sources:
                errors.append(f"{self._rel(c)}: unknown source '{src}'")
            for up in spec.get("upstream", []):
                if up not in datasets:
                    errors.append(f"{self._rel(c)}: unknown upstream dataset '{up}'")
            if (topic := spec.get("topic")) and topic not in topics:
                errors.append(f"{self._rel(c)}: topic '{topic}' is not declared in contracts/topics.yaml")
            names = [f["name"] for f in spec.get("schema", [])]
            if dupes := sorted({n for n in names if names.count(n) > 1}):
                errors.append(f"{self._rel(c)}: duplicate columns {dupes}")
            for key in ("primary_key",):
                for col in spec.get(key, []):
                    if col not in cols:
                        errors.append(f"{self._rel(c)}: {key} column '{col}' not in schema")
            for col in spec.get("storage", {}).get("partition_by", []):
                if col not in cols:
                    errors.append(f"{self._rel(c)}: partition_by column '{col}' not in schema")
            types = {f["name"]: f["type"] for f in spec.get("schema", [])}
            for srv in spec.get("serving", []):
                for col in re.findall(r"\{(\w+)\}", srv.get("target", "")):
                    if types.get(col) not in ("date", "timestamp"):
                        errors.append(f"{self._rel(c)}: serving target '{srv['target']}': '{col}' is not a date column")
        return errors

    def _metric_refs(self) -> list[str]:
        errors = []
        for c in self.of_kind("MetricSet"):
            for m in c.spec.get("metrics", []):
                ds_name = m.get("dataset") or c.spec.get("dataset")
                try:
                    ds = self.dataset(ds_name)
                except KeyError:
                    errors.append(f"{self._rel(c)}: metric '{m['name']}' uses unknown dataset '{ds_name}'")
                    continue
                cols = _columns(ds)
                for col in [*m.get("dimensions", []), *m.get("grain", [])]:
                    if col not in cols:
                        errors.append(f"{self._rel(c)}: metric '{m['name']}' column '{col}' not in {ds_name}")
        return errors

    def _quality_refs(self) -> list[str]:
        errors = []
        for c in self.of_kind("QualityRuleSet"):
            try:
                ds = self.dataset(c.spec["dataset"])
            except KeyError:
                errors.append(f"{self._rel(c)}: unknown dataset '{c.spec['dataset']}'")
                continue
            cols = _columns(ds)
            for check in c.spec.get("checks", []):
                for col in check.get("columns", []):
                    if col not in cols:
                        errors.append(f"{self._rel(c)}: check '{check['name']}' column '{col}' not in {ds.name}")
        return errors

    def _topic_refs(self) -> list[str]:
        datasets = {c.name for c in self.of_kind("Dataset")}
        errors = []
        for reg in self.of_kind("TopicRegistry"):
            for t in reg.spec.get("topics", []):
                if (ds := t.get("dataset")) and ds not in datasets:
                    errors.append(f"{self._rel(reg)}: topic '{t['name']}' references unknown dataset '{ds}'")
        return errors


def _columns(dataset: Contract) -> set[str]:
    return {f["name"] for f in dataset.spec.get("schema", [])}


@cache
def _meta_validator(root: Path, kind_file: str) -> Draft202012Validator:
    schema = json.loads((root / "_meta" / f"{kind_file}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def contracts_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "contracts"


def load_registry(path: Path | None = None) -> ContractRegistry:
    """Load every contract under ``path`` (default: ``<repo>/contracts``)."""
    root = Path(path) if path else contracts_dir()
    reg = ContractRegistry(root=root)
    for file in sorted(root.rglob("*.y*ml")):
        if SKIP_DIRS & set(file.relative_to(root).parts[:-1]):
            continue
        try:
            doc = yaml.safe_load(file.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            reg.load_errors.append(f"{file}: invalid YAML: {exc}")
            continue
        if not isinstance(doc, dict) or doc.get("kind") not in KIND_FILES:
            reg.load_errors.append(f"{file}: 'kind' must be one of {sorted(KIND_FILES)}")
            continue
        if doc.get("apiVersion") != API_VERSION:
            reg.load_errors.append(f"{file}: apiVersion must be '{API_VERSION}'")
        name = (doc.get("metadata") or {}).get("name", file.stem)
        reg.contracts.append(Contract(kind=doc["kind"], name=name, path=file, doc=doc))
    return reg


# ── record-level helpers for producers / consumers ───────────────────
def dataset_json_schema(dataset: Contract) -> dict[str, Any]:
    """JSON Schema for one record of ``dataset`` (used to validate Kafka messages / rows)."""
    props: dict[str, Any] = {}
    required: list[str] = []
    for f in dataset.spec.get("schema", []):
        prop = dict(FIELD_TYPES[f["type"]])
        if values := f.get("allowed_values"):
            prop["enum"] = list(values)
        if f.get("required"):
            required.append(f["name"])
        else:
            prop = {"anyOf": [prop, {"type": "null"}]}
        if desc := f.get("description"):
            prop["description"] = desc
        props[f["name"]] = prop
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"vnstock://datasets/{dataset.name}/{dataset.metadata.get('version', '0')}",
        "title": dataset.name,
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": dataset.spec.get("allow_extra_fields", False),
    }


def record_errors(dataset: Contract, record: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(dataset_json_schema(dataset))
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in validator.iter_errors(record)]


# ── CLI ───────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vnstock-contracts", description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=None, help="contracts directory (default: <repo>/contracts)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="validate every contract + cross references")
    sub.add_parser("list", help="list contracts")
    schema_cmd = sub.add_parser("schema", help="print the JSON Schema of a dataset")
    schema_cmd.add_argument("dataset")
    sub.add_parser("catalog", help="print a Markdown data catalog (docs/02-data-layer/data-catalog.md)")
    args = parser.parse_args(argv)

    reg = load_registry(args.root)
    if args.cmd == "validate":
        errors = reg.validate()
        for e in errors:
            print(f"✗ {e}", file=sys.stderr)
        print(f"{len(reg.contracts)} contracts, {len(errors)} errors")
        return 1 if errors else 0
    if args.cmd == "list":
        for c in sorted(reg.contracts, key=lambda c: (c.kind, c.name)):
            md = c.metadata
            print(f"{c.kind:<15} {c.name:<32} owner={md.get('owner', '-'):<17} v{md.get('version', '-')}")
        return 0
    if args.cmd == "catalog":
        print(render_catalog(reg))
        return 0
    print(json.dumps(dataset_json_schema(reg.dataset(args.dataset)), indent=2, ensure_ascii=False))
    return 0


def render_catalog(reg: ContractRegistry) -> str:
    """Markdown catalog of datasets and metrics, generated from the contracts (never edit by hand)."""
    lines = [
        "# Data catalog",
        "",
        "> Sinh tự động từ `contracts/` bằng `make catalog` — **không sửa tay**.",
        "",
        "## Datasets",
        "",
        "| Dataset | Owner | Consumers | Status | Lưu trữ | Khoá | Độ tươi | Mô tả |",
        "|---|---|---|---|---|---|---|---|",
    ]
    layer_order = {"bronze": 0, "silver": 1, "gold": 2}
    for c in sorted(reg.of_kind("Dataset"), key=lambda c: (layer_order.get(c.metadata.get("layer"), 9), c.name)):
        md, spec = c.metadata, c.spec
        lines.append(
            f"| `{c.name}` v{md['version']} | {md['owner']} | {', '.join(md.get('consumers', [])) or '-'} "
            f"| {md['status']} | `{spec['storage']['location']}` | {', '.join(spec.get('primary_key', [])) or '-'} "
            f"| {spec.get('sla', {}).get('freshness', '-')} | {md['description']} |"
        )
    lines += [
        "",
        "## Metrics",
        "",
        "| Metric | Set | Owner | Dataset | Định nghĩa | Đơn vị |",
        "|---|---|---|---|---|---|",
    ]
    for c in sorted(reg.of_kind("MetricSet"), key=lambda c: c.name):
        for m in c.spec["metrics"]:
            ds = m.get("dataset") or c.spec.get("dataset")
            expr = m["expression"].replace("|", "\\|")
            cells = [
                f"**{m['label']}** (`{m['name']}`)",
                c.name,
                c.metadata["owner"],
                f"`{ds}`",
                f"`{expr}`",
                m["unit"],
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Kafka topics", "", "| Topic | Dataset | Key | Producer | Consumers |", "|---|---|---|---|---|"]
    for name, t in sorted(reg.topics().items()):
        cells = [f"`{name}`", t.get("dataset", "-"), t["key"], f"`{t['producer']}`", ", ".join(t.get("consumers", []))]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
