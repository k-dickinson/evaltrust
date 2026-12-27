"""Arize Phoenix span annotations from get_span_annotations_dataframe().

Reset the span_id index before exporting JSON records. The client renames
the evaluator to annotation_name and flattens the result into result.* fields.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from math import isfinite

from ..core.schema import EvalData
from .common import Record, coerce_score, has_model_score, records_to_suite
from .generic import dicts_to_records


def _is_annotation(row) -> bool:
    return (
        isinstance(row, dict)
        and "span_id" in row
        and "annotation_name" in row
        and ("result.score" in row or "result.label" in row)
    )


def _other_scores(row) -> bool:
    """Distinguish usable scores in another format from a broken annotation."""
    if not isinstance(row, dict) or not row:
        return False
    if has_model_score(row):
        return True
    if any(k in row for k in ("annotation_name", "result.score", "result.label")):
        return False
    if "span_id" in row:
        # Wide score rows may identify a span. Its ID can itself look numeric.
        row = {key: value for key, value in row.items() if key != "span_id"}
    try:
        dicts_to_records([row])
    except (ValueError, OverflowError):
        return False
    return True


def _record(row) -> Record | None:
    if not _is_annotation(row):
        return None
    span_id, name = row["span_id"], row["annotation_name"]
    if not all(isinstance(value, str) and value.strip() for value in (span_id, name)):
        return None

    # Zero is a score. A label is only a fallback when the score is absent.
    raw = row.get("result.score")
    if raw is None:
        raw = row.get("result.label")
    try:
        score = coerce_score(raw)
    except (ValueError, OverflowError):
        return None
    if not isfinite(score):
        return None
    return Record(span_id, "model", score, metric=name)


class PhoenixAdapter:
    source_format = "phoenix"

    def detect(self, raw) -> bool:
        if not isinstance(raw, list) or not any(_is_annotation(row) for row in raw):
            return False
        # A generic export can carry Phoenix metadata alongside its own scores.
        if all(has_model_score(row) for row in raw):
            return False
        if any(_other_scores(row) for row in raw):
            raise ValueError(
                "Mixed Phoenix annotations and other scores. "
                "Export each format to a separate file before auditing."
            )
        return True

    def parse(self, raw) -> EvalData:
        return next(iter(self.parse_suite(raw).values()))

    def parse_suite(self, raw) -> OrderedDict[str, EvalData]:
        records: list[Record] = []
        seen: set[tuple[str, str]] = set()
        skipped = 0
        for row in raw:
            record = _record(row)
            if record is None:
                skipped += 1
                continue
            key = (record.example_id, record.metric)
            if key in seen:
                raise ValueError(
                    "Duplicate Phoenix annotations for the same span and evaluator. "
                    "Select one rating per (span_id, annotation_name) before auditing."
                )
            seen.add(key)
            records.append(record)

        if not records:
            raise ValueError("No usable Phoenix span annotation scores found")
        # Keep the evaluator name when a single audit takes the first dataset.
        suite = records_to_suite(records, self.source_format, {"skipped_rows": skipped})
        return OrderedDict(
            (name, replace(data, metadata={**data.metadata, "annotation_name": name}))
            for name, data in suite.items()
        )
