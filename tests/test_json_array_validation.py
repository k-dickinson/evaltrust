"""JSON record arrays must respect the selected adapter's row requirements."""

import json

import pytest

from evaltrust.core.ingest import load, load_suite


@pytest.mark.parametrize("record", [
    {"reference_example_id": "q1", "feedback_stats": {"quality": {"avg": 1}}},
    {"user_input": "q1", "faithfulness": 1},
], ids=["langsmith", "ragas"])
@pytest.mark.parametrize("bad_row", [None, 7, []], ids=["null", "number", "list"])
@pytest.mark.parametrize("streamed", [False, True])
def test_invalid_object_row_reports_its_position(tmp_path, monkeypatch, record, bad_row, streamed):
    path = tmp_path / "results.json"
    path.write_text(json.dumps([record, bad_row]))
    if streamed:
        pytest.importorskip("ijson")
        monkeypatch.setattr("evaltrust.core.ingest._STREAM_THRESHOLD", 0)
    for reader in (load, load_suite):
        with pytest.raises(ValueError, match="JSON array of objects.*row 2"):
            reader(str(path))
