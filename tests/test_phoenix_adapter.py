"""Phoenix span annotations from arize-phoenix-client 5.1.1 and synthetic data.

A mock HTTP response supplied the four annotations. The unmodified
Spans.get_span_annotations_dataframe() produced the frame, exported with
frame.reset_index().to_json(orient="records", indent=2).
"""

import json
from pathlib import Path

import pytest

from evaltrust.adapters.phoenix import PhoenixAdapter
from evaltrust.adapters.registry import detect_adapter
from evaltrust.core.ingest import load, load_comparison, load_suite

FIXTURES = Path(__file__).parent / "fixtures"
EXPORT = FIXTURES / "phoenix_span_annotations.json"


def test_phoenix_keeps_span_ids_and_separates_evaluators():
    raw = json.loads(EXPORT.read_text())
    adapter = detect_adapter(raw)
    assert adapter.source_format == "phoenix"
    data = adapter.parse(raw)
    assert data.models == ["model"]
    assert [ex.id for ex in data.examples] == ["0000000000000001", "0000000000000002"]
    assert [ex.scores["model"] for ex in data.examples] == [0.75, 0.0]

    suite = load_suite(str(EXPORT))
    assert list(suite) == ["grounding", "format"]
    assert [ex.scores["model"] for ex in suite["format"].examples] == [1.0, 0.0]


def test_phoenix_auto_detects_renamed_files_and_pairs_on_span_id(tmp_path):
    paths = [tmp_path / "left.json", tmp_path / "right.json"]
    raw = json.loads(EXPORT.read_text())
    paths[0].write_text(json.dumps(raw))
    raw[0].update({"id": "other-annotation", "result.score": 0.25})
    paths[1].write_text(json.dumps(raw))
    assert load(str(paths[0])).source_format == "phoenix"
    pair = load_comparison([str(path) for path in paths])
    assert pair.models == ["left", "right"]
    assert pair.n_examples == 2
    assert pair.examples[0].scores == {"left": 0.75, "right": 0.25}


def test_phoenix_counts_unusable_rows_and_only_falls_back_for_absent_scores():
    row = json.loads(EXPORT.read_text())[0]
    bad = [
        None, {}, dict(row, span_id=" "), dict(row, annotation_name=None),
        {**row, "result.score": "unparseable"}, {**row, "result.score": "NaN"},
        {**row, "result.score": None, "result.label": "unknown"},
    ]
    label_only = {"span_id": "other", "annotation_name": "format", "result.label": "pass"}
    raw = bad + [row, label_only]
    suite = detect_adapter(raw).parse_suite(raw)
    assert list(suite) == ["grounding", "format"]
    for data in suite.values():
        assert data.metadata["skipped_rows"] == len(bad)
        assert data.n_examples == 1
    assert suite["format"].examples[0].scores["model"] == 1.0
    zero = PhoenixAdapter().parse([{**row, "result.score": 0}])
    assert zero.examples[0].scores["model"] == 0.0
    with pytest.raises(ValueError, match="No usable Phoenix"):
        PhoenixAdapter().parse(bad)


def test_phoenix_rejects_duplicate_ratings_without_an_aggregation_policy():
    row = json.loads(EXPORT.read_text())[0]
    with pytest.raises(ValueError, match="Duplicate Phoenix"):
        PhoenixAdapter().parse([row, {**row, "id": "another", "result.score": 0.25}])


def test_phoenix_does_not_claim_generic_scores_or_other_exports():
    adapter = PhoenixAdapter()
    assert not adapter.detect([{"span_id": "s", "annotation_name": "qa", "score": 1}])
    assert not adapter.detect([{"id": "a", "annotation_name": "qa", "result.score": 1}])
    assert not adapter.detect([{"span_id": "s", "result.label": "pass"}])
    for directory in (FIXTURES, FIXTURES.parents[1] / "examples"):
        for path in directory.glob("*.json"):
            if path != EXPORT:
                assert not adapter.detect(json.loads(path.read_text())), path.name


def test_streamed_phoenix_suite_keeps_the_same_evaluators(monkeypatch):
    pytest.importorskip("ijson")
    expected = load_suite(str(EXPORT))
    monkeypatch.setattr("evaltrust.core.ingest._STREAM_THRESHOLD", 0)
    assert load_suite(str(EXPORT)) == expected
