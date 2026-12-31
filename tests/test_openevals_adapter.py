"""OpenEvals and keyed record lists share key and score columns."""

import json

import pytest

from evaltrust.core.ingest import load, load_suite


@pytest.mark.parametrize("field", ["label", "name"])
def test_openevals_metadata_keeps_metrics_and_one_model(tmp_path, field):
    path = tmp_path / "results.json"
    path.write_text(json.dumps([
        {"id": "q1", "key": "qa", "score": 1, field: "pass"},
        {"id": "q2", "key": "qa", "score": 0, field: "fail"},
        {"id": "q1", "key": "style", "score": 0.25},
    ]))

    suite = load_suite(str(path))
    assert list(suite) == ["qa", "style"]
    assert load(str(path)) == suite["qa"]
    assert suite["qa"].source_format == "openevals"
    assert suite["qa"].models == ["model"]
    assert [ex.scores for ex in suite["qa"].examples] == [{"model": 1.0}, {"model": 0.0}]
    assert suite["style"].examples[0].scores == {"model": 0.25}


@pytest.mark.parametrize("empty", [None, "", " \t"])
def test_openevals_empty_model_preserves_repeated_runs(tmp_path, empty):
    path = tmp_path / "runs.json"
    path.write_text(json.dumps([
        {"id": "q1", "key": "qa", "score": 1, "model": empty},
        {"id": "q1", "key": "qa", "score": 0},
    ]))

    data = load(str(path))
    assert data.source_format == "openevals"
    assert data.examples[0].runs == {"model": [1.0, 0.0]}
    assert load_suite(str(path)) == {"qa": data}


def test_null_model_on_unscored_row_keeps_openevals(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps([
        {"key": "quality", "score": 1},
        {"key": "quality", "score": None, "model": None},
    ]))

    data = load(str(path))
    assert data.source_format == "openevals"
    assert data.metadata["skipped_rows"] == 1
    assert data.examples[0].scores == {"model": 1.0}
    assert load_suite(str(path)) == {"quality": data}


@pytest.mark.parametrize("column", ["model", "Provider", "model_name"])
def test_named_models_take_precedence_over_keyed_metadata(tmp_path, column):
    path = tmp_path / "models.json"
    path.write_text(json.dumps([
        {"key": "qa", "score": None, "model": None},
        {"id": "q1", "key": "qa", "name": "check", column: "A", "score": 1},
        {"id": "q1", "key": "qa", "label": "fail", column: "B", "score": 0},
    ]))

    data = load(str(path))
    assert data.source_format == "generic"
    assert data.examples[0].scores == {"A": 1.0, "B": 0.0}
    assert data.metadata["skipped_rows"] == 1
    assert load_suite(str(path)) == {"score": data}
