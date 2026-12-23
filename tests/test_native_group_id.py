"""The nested JSON format documents an optional ``group_id`` per example."""

import json

import pytest

from evaltrust.audit.statistical import audit_statistical_validity
from evaltrust.core.ingest import load


def _load(tmp_path, group_ids):
    examples = []
    for i, group_id in enumerate(group_ids):
        example = {"id": f"q{i}", "scores": {"A": 0.1 * (i % 3), "B": 0.5 + 0.1 * (i % 2)}}
        if group_id != "missing":
            example["group_id"] = group_id
        examples.append(example)
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"examples": examples}), encoding="utf-8")
    return load(path)


def test_group_id_is_read_from_nested_json(tmp_path):
    data = _load(tmp_path, ["t1", "t1", 2, 0, None, "missing"])
    assert [ex.group_id for ex in data.examples] == ["t1", "t1", "2", "0", None, None]


def test_group_id_from_file_reaches_the_cluster_aware_test(tmp_path):
    data = _load(tmp_path, [f"t{i // 4}" for i in range(24)])
    decision = audit_statistical_validity(data, "A", "B", n_resamples=200)[0]
    assert "24 paired examples across 6 clusters" in decision.how_detected


@pytest.mark.parametrize("bad", [["t1"], {"task": "t1"}])
def test_non_scalar_group_id_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="group_id"):
        _load(tmp_path, [bad])
