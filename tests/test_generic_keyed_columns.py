"""Keyed score records can have sparse metadata."""

import json

import pytest

from evaltrust.core.ingest import load_suite


@pytest.mark.parametrize("stream", [False, True])
def test_keyed_scores_keep_metrics_missing_from_first_scored_row(tmp_path, monkeypatch, stream):
    if stream:
        pytest.importorskip("ijson")
        monkeypatch.setattr("evaltrust.core.ingest._STREAM_THRESHOLD", 0)
    rows = [
        {"id": "q1", "model": "A", "key": "quality", "metric": "safety", "score": None},
        {"id": "q1", "model": "A", "key": "quality", "score": 1},
        {"id": "q1", "model": "A", "key": "quality", "metric": "safety", "score": 0},
    ]
    path = tmp_path / "scores.json"
    path.write_text(json.dumps({"records": rows}))

    suite = load_suite(str(path))
    assert list(suite) == ["score", "safety"]
    assert suite["safety"].metadata["skipped_rows"] == 1
    assert suite["score"].examples[0].scores == {"A": 1.0}
    assert suite["safety"].examples[0].scores == {"A": 0.0}


def test_keyed_metadata_can_be_sparse_and_use_other_aliases(tmp_path):
    rows = [
        {"key": "qa", "model": "unused", "score": "n/a", "id": "bad", "judge": "unused",
         "metric": "unused", "preference": None},
        {"key": "qa", "Provider": "A", "grade": 1},
        {"key": "qa", "Provider": "B", "grade": 0, "example_id": "q2", "criterion": "qa",
         "evaluator": "human", "winner": "A"},
    ]
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(rows))

    suite = load_suite(str(path))
    assert list(suite) == ["score", "qa"]
    assert suite["qa"].metadata["skipped_rows"] == 1
    assert suite["qa"].models == ["A", "B"]
    example = suite["qa"].examples[0]
    assert example.id == "q2"
    assert example.judges == {"human": {"B": 0.0}}
    assert example.preferences == {"human": "A"}


@pytest.mark.parametrize("metadata", ["label", "name"])
def test_keyed_metadata_cannot_stand_in_for_a_missing_model(tmp_path, metadata):
    rows = [
        {metadata: "pass", "key": "qa", "score": 1},
        {metadata: "fail", "key": "qa", "model": "A", "score": 0},
    ]
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(rows))

    with pytest.raises(ValueError, match="Row 1 has a score but no model"):
        load_suite(str(path))


def test_keyed_scores_use_populated_model_aliases(tmp_path):
    rows = [
        {"id": "q1", "key": "qa", "model": " ", "Provider": "A", "label": "yes", "score": 1},
        {"id": "q1", "key": "qa", "model": "B", "name": "no", "score": 0, "winner": "B"},
    ]
    path = tmp_path / "models.json"
    path.write_text(json.dumps(rows))

    data = load_suite(str(path))["score"]
    assert data.examples[0].scores == {"A": 1.0, "B": 0.0}
    assert data.examples[0].preferences == {"default": "B"}


def test_keyed_generic_wrapper_still_allows_name_as_the_model(tmp_path):
    rows = [
        {"key": "qa", "score": None},
        {"id": "q1", "key": "qa", "name": "A", "score": 1},
        {"id": "q1", "key": "qa", "name": "B", "score": 0},
    ]
    path = tmp_path / "records.json"
    path.write_text(json.dumps({"records": rows}))

    data = load_suite(str(path))["score"]
    assert data.examples[0].scores == {"A": 1.0, "B": 0.0}
    assert data.metadata["skipped_rows"] == 1
