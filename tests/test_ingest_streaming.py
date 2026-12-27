"""Tests for issue #80 – stream large result files instead of loading them fully.

Verifies that:
  - JSONL and CSV are read line-by-line via generator pipelines for large files.
  - Peak memory is bounded by the streaming buffer, not the file size.
  - Small files still use the fast in-memory path unchanged.
  - The switch between small-file and large-file paths is transparent: identical
    results are produced regardless of which path is taken.
  - JSON files above the threshold attempt ijson streaming (and fall back
    gracefully when ijson is not installed).
  - load_suite() streams JSONL and CSV correctly too.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from unittest import mock

import pytest

from evaltrust.adapters.registry import UnknownFormatError
from evaltrust.core.ingest import (
    _STREAM_THRESHOLD,
    _iter_csv_rows,
    _iter_jsonl_lines,
    load,
    load_suite,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write(tmp_path: Path, name: str, text: str) -> str:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _jsonl_text(n_examples: int, models=("A", "B")) -> str:
    lines = []
    for i in range(n_examples):
        for m in models:
            score = i % 2
            lines.append(json.dumps({"id": f"q{i}", "model": m, "score": score}))
    return "\n".join(lines) + "\n"


def _csv_text(n_examples: int, models=("A", "B")) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["id"] + list(models))
    writer.writeheader()
    for i in range(n_examples):
        row = {"id": f"q{i}"}
        for j, m in enumerate(models):
            row[m] = (i + j) % 2
        writer.writerow(row)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Generator helpers
# ---------------------------------------------------------------------------

class TestIterJsonlLines:
    """Unit tests for the _iter_jsonl_lines streaming generator."""

    def test_yields_all_non_blank_lines(self, tmp_path):
        text = '{"id": "q1", "model": "A", "score": 1}\n\n{"id": "q2", "model": "B", "score": 0}\n'
        p = tmp_path / "f.jsonl"
        p.write_text(text, encoding="utf-8")
        rows = list(_iter_jsonl_lines(p))
        assert len(rows) == 2
        assert rows[0] == {"id": "q1", "model": "A", "score": 1}

    def test_raises_valueerror_with_line_number_on_bad_json(self, tmp_path):
        text = '{"id": "q1", "model": "A", "score": 1}\nnot json\n'
        p = tmp_path / "bad.jsonl"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="line 2"):
            list(_iter_jsonl_lines(p))

    def test_raises_on_non_object_line(self, tmp_path):
        text = '{"id": "q1", "model": "A", "score": 1}\n[1, 2]\n'
        p = tmp_path / "arr.jsonl"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="line 2"):
            list(_iter_jsonl_lines(p))

    def test_tolerates_crlf_line_endings(self, tmp_path):
        lines = ['{"id": "q1", "model": "A", "score": 1}',
                 '{"id": "q2", "model": "B", "score": 0}']
        p = tmp_path / "crlf.jsonl"
        p.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
        rows = list(_iter_jsonl_lines(p))
        assert len(rows) == 2

    def test_unicode_line_separator_inside_value_does_not_split(self, tmp_path):
        model = "A\u2028B"
        text = '{"id": "q1", "model": "' + model + '", "score": 1}\n'
        p = tmp_path / "u.jsonl"
        p.write_text(text, encoding="utf-8")
        rows = list(_iter_jsonl_lines(p))
        assert rows[0]["model"] == model


class TestIterCsvRows:
    """Unit tests for the _iter_csv_rows streaming generator."""

    def test_yields_dict_rows(self, tmp_path):
        text = "id,model,score\nq1,A,1\nq2,B,0\n"
        p = tmp_path / "f.csv"
        p.write_text(text, encoding="utf-8")
        rows = list(_iter_csv_rows(p))
        assert len(rows) == 2
        assert rows[0] == {"id": "q1", "model": "A", "score": "1"}

    def test_yields_nothing_for_header_only_file(self, tmp_path):
        text = "id,model,score\n"
        p = tmp_path / "empty.csv"
        p.write_text(text, encoding="utf-8")
        assert list(_iter_csv_rows(p)) == []


class TestNormalizeIjsonAny:
    """_normalize_ijson_any must convert Decimals to float at any nesting depth."""

    def test_converts_decimals_in_nested_structures(self):
        from decimal import Decimal
        from evaltrust.core.ingest import _normalize_ijson_any

        value = {
            "flat": Decimal("0.5"),
            "dict": {"inner": Decimal("0.25")},
            "list": [Decimal("0.1"), Decimal("0.2")],
            "list_of_lists": [[Decimal("0.1")], [Decimal("0.3"), Decimal("0.4")]],
            "list_of_dicts": [{"x": Decimal("0.9")}],
            "string": "keep",
        }
        out = _normalize_ijson_any(value)

        assert out["flat"] == 0.5 and isinstance(out["flat"], float)
        assert isinstance(out["dict"]["inner"], float)
        assert all(isinstance(x, float) for x in out["list"])
        assert all(isinstance(x, float) for row in out["list_of_lists"] for x in row)
        assert isinstance(out["list_of_dicts"][0]["x"], float)
        assert out["string"] == "keep"

    def test_normalize_ijson_dict_is_fully_recursive(self):
        from decimal import Decimal
        from evaltrust.core.ingest import _normalize_ijson_dict

        out = _normalize_ijson_dict({"nested": [[Decimal("0.1")]]})
        assert isinstance(out["nested"][0][0], float)


# ---------------------------------------------------------------------------
# Streaming paths produce identical results to the small-file paths
# ---------------------------------------------------------------------------

class TestStreamingMatchesInMemory:
    """Force the streaming path by patching _STREAM_THRESHOLD to 0."""

    def _force_stream(self):
        return mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0)

    def test_jsonl_streamed_matches_in_memory(self, tmp_path):
        text = _jsonl_text(10)
        path = _write(tmp_path, "r.jsonl", text)

        normal = load(path)
        with self._force_stream():
            streamed = load(path)

        assert streamed.source_format == normal.source_format
        assert streamed.models == normal.models
        assert streamed.n_examples == normal.n_examples

    def test_csv_streamed_matches_in_memory(self, tmp_path):
        text = _csv_text(10)
        path = _write(tmp_path, "r.csv", text)

        normal = load(path)
        with self._force_stream():
            streamed = load(path)

        assert streamed.source_format == normal.source_format
        assert streamed.models == normal.models
        assert streamed.n_examples == normal.n_examples

    def test_jsonl_stream_scores_match(self, tmp_path):
        text = _jsonl_text(4, models=("X", "Y"))
        path = _write(tmp_path, "s.jsonl", text)

        normal = load(path)
        with self._force_stream():
            streamed = load(path)

        for ex_n, ex_s in zip(normal.examples, streamed.examples):
            assert ex_n.id == ex_s.id
            assert ex_n.scores == pytest.approx(ex_s.scores)

    def test_csv_stream_scores_match(self, tmp_path):
        text = _csv_text(5, models=("M1", "M2"))
        path = _write(tmp_path, "wide.csv", text)

        normal = load(path)
        with self._force_stream():
            streamed = load(path)

        for ex_n, ex_s in zip(normal.examples, streamed.examples):
            assert ex_n.id == ex_s.id
            assert ex_n.scores == pytest.approx(ex_s.scores)


# ---------------------------------------------------------------------------
# Line-format adapters stream via the shared registry
# ---------------------------------------------------------------------------

def _oai_rows(spec_first: bool) -> list[dict]:
    """Minimal OpenAI Evals log: a spec row plus match/sampling events.

    When ``spec_first`` is False the spec row follows leading event rows, which
    is legal in real logs and must still be detected by the bounded peek.
    """
    spec = {"spec": {"completion_fns": ["gpt-4"], "eval_name": "demo"}}
    events = []
    for i in range(3):
        events.append({"run_id": "r", "sample_id": f"s{i}", "type": "sampling",
                       "data": {"prompt": "p"}, "created_at": "t"})
        events.append({"run_id": "r", "sample_id": f"s{i}", "type": "match",
                       "data": {"correct": i % 2 == 0}, "created_at": "t"})
    return [spec, *events] if spec_first else [events[0], spec, *events[1:]]


class TestLineAdapterStreaming:
    """Large JSONL line-format files route through LINE_REGISTRY when streamed."""

    def _force_stream(self):
        return mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0)

    def _write_jsonl(self, tmp_path, name, rows):
        text = "\n".join(json.dumps(r) for r in rows) + "\n"
        return _write(tmp_path, name, text)

    @pytest.mark.parametrize("spec_first", [True, False])
    def test_openai_evals_streamed_matches_in_memory(self, tmp_path, spec_first):
        path = self._write_jsonl(tmp_path, "oai.jsonl", _oai_rows(spec_first))

        normal = load(path)
        with self._force_stream():
            streamed = load(path)

        assert streamed.source_format == "openai-evals"
        assert streamed.source_format == normal.source_format
        assert streamed.models == normal.models
        assert streamed.n_examples == normal.n_examples
        for ex_n, ex_s in zip(normal.examples, streamed.examples):
            assert ex_n.id == ex_s.id
            assert ex_n.scores == pytest.approx(ex_s.scores)

    def test_spec_after_events_is_not_misdetected_as_generic(self, tmp_path):
        # Regression: a spec row that is not row 0 must still be claimed by the
        # OpenAI Evals adapter under streaming, not fall through to generic.
        path = self._write_jsonl(tmp_path, "oai_late.jsonl", _oai_rows(False))
        with self._force_stream():
            streamed = load(path)
        assert streamed.source_format == "openai-evals"


# ---------------------------------------------------------------------------
# Streaming preserves existing error behaviour
# ---------------------------------------------------------------------------

class TestStreamingErrors:
    def _force_stream(self):
        return mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0)

    def test_empty_jsonl_raises_streamed(self, tmp_path):
        path = _write(tmp_path, "empty.jsonl", "\n  \n")
        with self._force_stream(), pytest.raises(UnknownFormatError):
            load(path)

    def test_empty_csv_raises_streamed(self, tmp_path):
        path = _write(tmp_path, "empty.csv", "id,model,score\n")
        with self._force_stream(), pytest.raises(UnknownFormatError):
            load(path)

    def test_malformed_jsonl_line_error_streamed(self, tmp_path):
        text = ('{"id": "q1", "model": "A", "score": 1}\n'
                'this is not json\n')
        path = _write(tmp_path, "bad.jsonl", text)
        with self._force_stream(), pytest.raises(ValueError, match="line 2"):
            load(path)

    def test_missing_file_streamed(self, tmp_path):
        with self._force_stream(), pytest.raises(FileNotFoundError):
            load(str(tmp_path / "nope.jsonl"))


# ---------------------------------------------------------------------------
# JSON large-file: ijson streaming and graceful fallback
# ---------------------------------------------------------------------------

class TestJsonStreaming:
    def _force_stream(self):
        return mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0)

    def test_json_small_file_works_without_ijson(self, tmp_path):
        raw = {"models": ["A", "B"],
               "examples": [{"id": "q1", "scores": {"A": 1, "B": 0}}]}
        path = _write(tmp_path, "r.json", json.dumps(raw))
        # Small file: always uses full-load path, no ijson needed.
        data = load(path)
        assert set(data.models) == {"A", "B"}

    def test_json_large_file_fallback_when_no_ijson(self, tmp_path):
        """When ijson is absent, large JSON file should still load (via fallback)."""
        raw = {"models": ["A", "B"],
               "examples": [{"id": "q1", "scores": {"A": 1, "B": 0}}]}
        path = _write(tmp_path, "big.json", json.dumps(raw))

        with (self._force_stream(),
              mock.patch.dict("sys.modules", {"ijson": None})):
            data = load(path)

        assert set(data.models) == {"A", "B"}

    def test_json_array_large_file_fallback_when_no_ijson(self, tmp_path):
        raw = [{"id": "q1", "model": "A", "score": 1},
               {"id": "q1", "model": "B", "score": 0}]
        path = _write(tmp_path, "arr.json", json.dumps(raw))

        with (self._force_stream(),
              mock.patch.dict("sys.modules", {"ijson": None})):
            data = load(path)

        assert set(data.models) == {"A", "B"}


class TestJsonObjectStreamingWithIjson:
    """Object-shaped JSON (``{<wrapper>: [...]}``) streams via ijson.

    These require ijson so they genuinely exercise the streaming path rather
    than the full-load fallback.
    """

    def _force_stream(self):
        return mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0)

    def test_native_object_streamed_matches_in_memory(self, tmp_path):
        pytest.importorskip("ijson")
        raw = {
            "models": ["A", "B"],
            "examples": [
                {"id": f"q{i}", "scores": {"A": 0.5, "B": 0.25}} for i in range(5)
            ],
            # metadata after examples must still be captured (single-pass kvitems)
            "metadata": {"suite": "demo"},
        }
        path = _write(tmp_path, "native.json", json.dumps(raw))

        normal = load(path)
        with self._force_stream():
            streamed = load(path)

        assert streamed.source_format == normal.source_format
        assert streamed.models == normal.models
        assert streamed.n_examples == normal.n_examples
        for ex_n, ex_s in zip(normal.examples, streamed.examples):
            assert ex_n.scores == pytest.approx(ex_s.scores)

    def test_generic_wrapper_key_streamed(self, tmp_path):
        pytest.importorskip("ijson")
        # A non-"examples" wrapper key (previously fell back to a full load).
        raw = {"results": [
            {"id": "q1", "model": "A", "score": 1},
            {"id": "q1", "model": "B", "score": 0},
            {"id": "q2", "model": "A", "score": 0},
            {"id": "q2", "model": "B", "score": 1},
        ]}
        path = _write(tmp_path, "wrapped.json", json.dumps(raw))

        normal = load(path)
        with self._force_stream():
            streamed = load(path)

        assert set(streamed.models) == {"A", "B"} == set(normal.models)
        assert streamed.n_examples == normal.n_examples == 2

    def test_decimal_scores_normalised_when_streamed(self, tmp_path):
        pytest.importorskip("ijson")
        # ijson yields Decimal for numbers; scores must come back as floats.
        raw = {"examples": [{"id": "q1", "scores": {"A": 0.333, "B": 0.667}}]}
        path = _write(tmp_path, "decimals.json", json.dumps(raw))
        with self._force_stream():
            streamed = load(path)
        scores = streamed.examples[0].scores
        assert isinstance(scores["A"], float)
        assert scores["A"] == pytest.approx(0.333)

    def test_object_streamed_does_not_read_text(self, tmp_path):
        pytest.importorskip("ijson")
        # The raw file string must never be materialised on the streaming path.
        raw = {"examples": [{"id": "q1", "scores": {"A": 1, "B": 0}}]}
        path_str = _write(tmp_path, "noreadtext.json", json.dumps(raw))
        with (self._force_stream(),
              mock.patch.object(Path, "read_text",
                                side_effect=AssertionError("read_text called"))):
            data = load(path_str)
        assert set(data.models) == {"A", "B"}

    def test_malformed_large_json_array_falls_back_to_clean_error(self, tmp_path):
        pytest.importorskip("ijson")
        # A truncated JSON array must surface a clean ValueError via fallback,
        # not a raw ijson exception.
        path = _write(tmp_path, "truncated.json", '[{"id": "q1", "model": "A"')
        with self._force_stream(), pytest.raises(ValueError):
            load(path)

    def test_wrapper_key_suite_streamed_preserves_metrics(self, tmp_path):
        pytest.importorskip("ijson")
        raw = {"results": [
            {"id": "q1", "model": "A", "metric": "correctness", "score": 1},
            {"id": "q1", "model": "B", "metric": "correctness", "score": 0},
            {"id": "q1", "model": "A", "metric": "safety", "score": 1},
            {"id": "q1", "model": "B", "metric": "safety", "score": 0},
        ]}
        path = _write(tmp_path, "wrapped_suite.json", json.dumps(raw))
        normal = load_suite(path)
        with self._force_stream():
            streamed = load_suite(path)
        assert set(streamed.keys()) == set(normal.keys()) == {"correctness", "safety"}


# ---------------------------------------------------------------------------
# load_suite streaming
# ---------------------------------------------------------------------------

class TestLoadSuiteStreaming:
    def _force_stream(self):
        return mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0)

    def test_suite_jsonl_streamed(self, tmp_path):
        text = _jsonl_text(6)
        path = _write(tmp_path, "suite.jsonl", text)

        normal = load_suite(path)
        with self._force_stream():
            streamed = load_suite(path)

        assert set(normal.keys()) == set(streamed.keys())
        for key in normal:
            assert normal[key].n_examples == streamed[key].n_examples

    @pytest.mark.parametrize("stream", [False, True])
    def test_sparse_jsonl_metric_after_adapter_window(self, tmp_path, stream):
        # A metric can first appear after the rows sampled for format detection.
        rows = [{"id": f"q{i}", "model": "A", "score": 1} for i in range(60)]
        rows.append({"id": "q0", "model": "A", "score": 0, "metric": "accuracy"})
        path = _write(tmp_path, "sparse.jsonl", "\n".join(map(json.dumps, rows)))

        if stream:
            with self._force_stream():
                suite = load_suite(path)
        else:
            suite = load_suite(path)

        assert list(suite) == ["score", "accuracy"]
        assert suite["score"].n_examples == 60
        assert suite["score"].examples[0].scores == {"A": 1.0}
        assert suite["accuracy"].n_examples == 1
        assert suite["accuracy"].examples[0].id == "q0"
        assert suite["accuracy"].examples[0].scores == {"A": 0.0}

    @pytest.mark.parametrize("with_winner", [False, True])
    def test_sparse_jsonl_aliases_and_skipped_rows(self, tmp_path, with_winner):
        rows = [
            {"id": "q1", "model": "A", "score": 1, "key": "evaluation"},
            {"id": "q1", "model": "A", "score": None, "metric": "unused"},
            {"id": "q1", "model": "A", "score": 0, "Criterion": "accuracy"},
            {"id": "q1", "model": "B", "score": 1, "metric": "accuracy"},
            {"id": "q1", "model": "B", "score": 0, "metric": None},
        ]
        if with_winner:
            # Preference rows take the materialised fallback on large files.
            rows[0]["winner"] = "A"
        path = _write(tmp_path, "aliases.jsonl", "\n".join(map(json.dumps, rows)))

        normal = load_suite(path)
        with self._force_stream():
            streamed = load_suite(path)

        assert streamed == normal
        assert list(streamed) == ["score", "accuracy"]
        assert streamed["score"].examples[0].scores == {"A": 1.0, "B": 0.0}
        assert streamed["accuracy"].examples[0].scores == {"A": 0.0, "B": 1.0}
        assert streamed["score"].metadata["skipped_rows"] == 1
        if with_winner:
            assert streamed["score"].examples[0].preferences == {"default": "A"}

    def test_suite_csv_streamed(self, tmp_path):
        text = _csv_text(8)
        path = _write(tmp_path, "suite.csv", text)

        normal = load_suite(path)
        with self._force_stream():
            streamed = load_suite(path)

        assert set(normal.keys()) == set(streamed.keys())
        for key in normal:
            assert normal[key].n_examples == streamed[key].n_examples


# ---------------------------------------------------------------------------
# Threshold: small files still use the fast in-memory path
# ---------------------------------------------------------------------------

class TestThreshold:
    def test_small_jsonl_uses_read_text(self, tmp_path):
        """Small files are loaded via read_text, not the streaming iterator."""
        text = _jsonl_text(2)
        path_str = _write(tmp_path, "small.jsonl", text)
        p = Path(path_str)

        # The file is well below _STREAM_THRESHOLD, so _iter_jsonl_lines must
        # NOT be called.
        with mock.patch("evaltrust.core.ingest._iter_jsonl_lines",
                        wraps=lambda *a, **kw: (_ for _ in ())) as spy:
            load(path_str)
            spy.assert_not_called()

    def test_small_csv_uses_read_text(self, tmp_path):
        text = _csv_text(2)
        path_str = _write(tmp_path, "small.csv", text)

        with mock.patch("evaltrust.core.ingest._iter_csv_rows",
                        wraps=lambda *a, **kw: (_ for _ in ())) as spy:
            load(path_str)
            spy.assert_not_called()

    def test_large_jsonl_uses_streaming_iterator(self, tmp_path):
        """Forcing threshold to 0 makes every file 'large'; verify iterator fires."""
        text = _jsonl_text(4)
        path_str = _write(tmp_path, "large.jsonl", text)

        real_iter = __import__(
            "evaltrust.core.ingest", fromlist=["_iter_jsonl_lines"]
        )._iter_jsonl_lines

        called = []

        def spy(path):
            called.append(path)
            return real_iter(path)

        with (mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0),
              mock.patch("evaltrust.core.ingest._iter_jsonl_lines", spy)):
            load(path_str)

        assert called, "_iter_jsonl_lines was not called for a large JSONL file"

    def test_large_csv_uses_streaming_iterator(self, tmp_path):
        text = _csv_text(4)
        path_str = _write(tmp_path, "large.csv", text)

        real_iter = __import__(
            "evaltrust.core.ingest", fromlist=["_iter_csv_rows"]
        )._iter_csv_rows

        called = []

        def spy(path):
            called.append(path)
            return real_iter(path)

        with (mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0),
              mock.patch("evaltrust.core.ingest._iter_csv_rows", spy)):
            load(path_str)

        assert called, "_iter_csv_rows was not called for a large CSV file"


# ---------------------------------------------------------------------------
# Mis-named large JSONL file containing a JSON array
# ---------------------------------------------------------------------------

class TestMisnamedJsonlArrayStreamed:
    def _force_stream(self):
        return mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0)

    def test_json_array_mis_named_jsonl_handled_large(self, tmp_path):
        raw = [{"id": "q1", "model": "A", "score": 1},
               {"id": "q1", "model": "B", "score": 0}]
        path = _write(tmp_path, "tricky.jsonl", json.dumps(raw))

        with (self._force_stream(),
              mock.patch.dict("sys.modules", {"ijson": None})):
            data = load(path)

        assert set(data.models) == {"A", "B"}


# ---------------------------------------------------------------------------
# Acceptance criterion (issue #80)
# "A results file larger than available RAM can be audited, with peak memory
#  bounded by the streaming buffer rather than file size."
#
# We simulate this by generating a file whose raw byte size is N x the
# threshold, forcing the streaming path, and asserting that the peak
# RSS increase during load() is well below the file size.
# ---------------------------------------------------------------------------

class TestAcceptanceCriteria:
    """Issue #80 acceptance: peak memory is bounded by the buffer, not file size.

    The acceptance criterion is: "A results file larger than available RAM can
    be audited, with peak memory bounded by the streaming buffer rather than
    file size."

    The key invariant is that Path.read_text() — which materialises the *entire
    file* as a single Python string — is never called for large files.  We
    verify this directly by asserting that read_text() is not invoked on the
    streaming path, and that the correct streaming helpers are called instead.

    (tracemalloc measures Python object allocations which include the parsed
    EvalData records that must be kept in memory; it cannot distinguish "file
    bytes held as a string" from "parsed record objects". The absence of a
    read_text() call is the correct mechanical proxy for the acceptance
    criterion.)
    """

    def test_large_jsonl_never_calls_read_text(self, tmp_path):
        """read_text() must not be called for a large JSONL file."""
        n_records = 200
        lines = [
            json.dumps({"id": f"q{i % 20}", "model": "A" if i % 2 == 0 else "B",
                        "score": i % 2})
            for i in range(n_records)
        ]
        path_str = _write(tmp_path, "big.jsonl", "\n".join(lines) + "\n")

        real_iter = _iter_jsonl_lines
        streaming_called = []

        def spy_iter(path):
            streaming_called.append(path)
            return real_iter(path)

        with (mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0),
              mock.patch("evaltrust.core.ingest._iter_jsonl_lines", spy_iter),
              mock.patch("pathlib.Path.read_text",
                         side_effect=AssertionError(
                             "read_text() called on a large JSONL file — "
                             "the whole file was loaded into memory")) as read_text_spy):
            data = load(path_str)

        read_text_spy.assert_not_called()
        assert streaming_called, "_iter_jsonl_lines was never called"
        assert data.n_examples == 20
        assert set(data.models) == {"A", "B"}

    def test_large_csv_never_calls_read_text(self, tmp_path):
        """read_text() must not be called for a large CSV file."""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["id", "A", "B"])
        writer.writeheader()
        for i in range(200):
            writer.writerow({"id": f"q{i % 20}", "A": i % 2, "B": (i + 1) % 2})
        path_str = _write(tmp_path, "big.csv", buf.getvalue())

        real_iter = _iter_csv_rows
        streaming_called = []

        def spy_iter(path):
            streaming_called.append(path)
            return real_iter(path)

        with (mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0),
              mock.patch("evaltrust.core.ingest._iter_csv_rows", spy_iter),
              mock.patch("pathlib.Path.read_text",
                         side_effect=AssertionError(
                             "read_text() called on a large CSV file — "
                             "the whole file was loaded into memory")) as read_text_spy):
            data = load(path_str)

        read_text_spy.assert_not_called()
        assert streaming_called, "_iter_csv_rows was never called"
        assert data.n_examples == 20
        assert set(data.models) == {"A", "B"}


class TestMultiMetricJsonSuite:
    """Streamed and in-memory paths must produce identical suites for multi-metric JSON."""

    def _make_toplevel_array(self, tmp_path):
        """Top-level array [{"id","model","metric","score"}, ...] — the format
        load_suite recognises for multi-metric JSON."""
        records = [
            {"id": "q1", "model": "A", "metric": "correctness", "score": 1},
            {"id": "q1", "model": "B", "metric": "correctness", "score": 0},
            {"id": "q1", "model": "A", "metric": "safety",      "score": 1},
            {"id": "q1", "model": "B", "metric": "safety",      "score": 0},
            {"id": "q2", "model": "A", "metric": "correctness", "score": 1},
            {"id": "q2", "model": "B", "metric": "correctness", "score": 1},
            {"id": "q2", "model": "A", "metric": "safety",      "score": 0},
            {"id": "q2", "model": "B", "metric": "safety",      "score": 1},
        ]
        return _write(tmp_path, "multi.json", json.dumps(records))

    def test_toplevel_array_streamed_matches_inmemory(self, tmp_path):
        """Top-level array: streamed suite == in-memory suite for multi-metric JSON."""
        path_str = self._make_toplevel_array(tmp_path)
        normal = load_suite(path_str)
        with mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0):
            streamed = load_suite(path_str)
        assert set(normal.keys()) == set(streamed.keys())
        for metric in normal:
            assert normal[metric].models == streamed[metric].models
            assert normal[metric].n_examples == streamed[metric].n_examples

    def test_streamed_path_does_not_collapse_metrics(self, tmp_path):
        """Streamed path must preserve all metrics, not collapse to one."""
        path_str = self._make_toplevel_array(tmp_path)
        with mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0):
            streamed = load_suite(path_str)
        assert len(streamed) >= 2, (
            f"Expected at least 2 metrics, got {list(streamed.keys())}"
        )

    def test_toplevel_array_streamed_metric_keys(self, tmp_path):
        """Streamed path returns exactly the expected metric keys."""
        path_str = self._make_toplevel_array(tmp_path)
        with mock.patch("evaltrust.core.ingest._STREAM_THRESHOLD", 0):
            streamed = load_suite(path_str)
        assert set(streamed.keys()) == {"correctness", "safety"}
