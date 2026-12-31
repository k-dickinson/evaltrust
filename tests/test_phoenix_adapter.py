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


@pytest.mark.parametrize("model_key", ["model", "Provider", "model_name"])
def test_keyed_generic_scores_keep_model_identities(tmp_path, monkeypatch, model_key):
    path = tmp_path / "models.json"
    path.write_text(json.dumps([
        {"id": "q1", model_key: "A", "key": "correctness", "score": 1},
        {"id": "q1", model_key: "B", "key": "correctness", "score": 0},
    ]))
    for threshold in (path.stat().st_size, 0):
        monkeypatch.setattr("evaltrust.core.ingest._STREAM_THRESHOLD", threshold)
        for data in (load(str(path)), load_suite(str(path))["score"]):
            assert data.source_format == "generic"
            assert data.examples[0].scores == {"A": 1.0, "B": 0.0}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("other", [
    {"id": "q1", "model": "A", "score": 1},
    {"id": "q1", "A": 1, "B": 0},
    {"span_id": "s2", "qa": 1},
    {"key": "quality", "score": 1},
])
def test_mixed_annotations_and_scores_fail_loudly(tmp_path, monkeypatch, reverse, other):
    rows = [json.loads(EXPORT.read_text())[0], other]
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(rows[::-1] if reverse else rows))
    for threshold in (path.stat().st_size, 0):
        monkeypatch.setattr("evaltrust.core.ingest._STREAM_THRESHOLD", threshold)
        for reader in (load, load_suite):
            with pytest.raises(ValueError, match="Mixed Phoenix"):
                reader(str(path))


def test_streamed_phoenix_counts_the_same_unusable_rows(tmp_path, monkeypatch):
    pytest.importorskip("ijson")
    path = tmp_path / "annotations.json"
    rows = json.loads(EXPORT.read_text())
    # Numeric span IDs alone must not be interpreted as independent scores.
    bad = [None, {}, {"span_id": "missing"}, {"span_id": "0000000000000001"}, {"span_id": 7}]
    path.write_text(json.dumps([*bad, *rows, 7]))
    expected = load_suite(str(path))
    assert all(data.metadata["skipped_rows"] == len(bad) + 1 for data in expected.values())
    monkeypatch.setattr("evaltrust.core.ingest._STREAM_THRESHOLD", 0)
    assert load(str(path)) == expected["grounding"]
    assert load_suite(str(path)) == expected


def test_phoenix_metadata_does_not_override_explicit_model_scores():
    row = json.loads(EXPORT.read_text())[0]
    rows = [
        {**row, "id": "q1", "model": "A", "score": 1},
        {"id": "q1", "model": "B", "score": 0},
    ]
    adapter = detect_adapter(rows)
    assert adapter.source_format == "generic"
    assert adapter.parse(rows).examples[0].scores == {"A": 1.0, "B": 0.0}


def test_phoenix_pairing_does_not_compare_different_evaluators(tmp_path):
    rows = json.loads(EXPORT.read_text())
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    left.write_text(json.dumps(rows))
    right.write_text(json.dumps(rows[::-1]))
    with pytest.raises(ValueError, match="grounding.*format"):
        load_comparison([str(left), str(right)])
