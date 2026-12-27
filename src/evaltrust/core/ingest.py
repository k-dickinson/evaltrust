"""Load an evaluation file from disk and normalise it to canonical EvalData.

Reads the file, routes JSON through structural auto-detection and CSV through the
shared record extractor, and returns EvalData. The user never thinks about
formats.

Large-file streaming
--------------------
**JSONL and CSV** are read line-by-line via generator pipelines so the raw file
is never fully materialised as a single Python string.  The threshold is
``_STREAM_THRESHOLD`` bytes (default 64 MiB); files smaller than that are fully
materialised first (preserving the original behaviour) so the fast path stays
fast.

The win over the original ``Path.read_text()`` approach is *string elimination*:
the raw file bytes are never held as a single Python object.  Peak memory is
proportional to the list of parsed row dicts, not the raw file string.
Full single-pass O(1)-in-row-count streaming requires refactoring
``detect_line_adapter`` / ``dicts_to_records`` to accept a one-row lookahead
iterator; that is tracked in a TODO comment inside ``_records_from_jsonl_iter``.

**JSON** streaming is a best-effort enhancement only.  A top-level array or any
top-level object (``{"examples": [...]}`` and generic wrapper keys alike) is
parsed with the optional ``ijson`` library when available, in a single pass that
never materialises the raw file string — so peak memory is the parsed object
(bounded by the record list), not the file string plus the object.  When
``ijson`` is absent the file falls back to a full ``read_text()`` load and a
warning is emitted.  The memory win therefore applies to JSONL and CSV
unconditionally, and to JSON only when ``ijson`` is installed
(``pip install 'evaltrust[streaming]'``).
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Generator, Iterable

from .pairing import merge_two, primary_model
from .schema import EvalData, RunLevelData
from ..adapters.common import (
    DEFAULT_METRIC,
    MODEL_KEYS,
    Record,
    SCORE_KEYS,
    records_to_evaldata,
    records_to_suite,
)
from ..adapters.generic import _find_record_list, dicts_to_records
from ..adapters.line_registry import detect_line_adapter
from ..adapters.registry import UnknownFormatError, detect_adapter

logger = logging.getLogger(__name__)

# Files larger than this are streamed rather than fully materialised.
_STREAM_THRESHOLD = 64 * 1024 * 1024  # 64 MiB

# Bounded lookahead for line-format adapter detection on large JSONL files.
# It must cover the largest window any registered line adapter needs to detect
# itself: OpenAI Evals logs may carry the ``spec`` row after leading event rows,
# while lm-eval only inspects row 0.
_LINE_ADAPTER_PEEK = 50

# ---------------------------------------------------------------------------
# Internal helpers – streaming generators
# ---------------------------------------------------------------------------

def _iter_jsonl_lines(path: Path) -> Generator[dict, None, None]:
    """Yield one parsed dict per non-blank line of a JSONL file.

    Reads the file incrementally so memory usage is proportional to the largest
    single record, not the file size.  Validates each line and raises
    ``ValueError`` on the first malformed one (with 1-based line number).
    """
    name = path.name
    with path.open(encoding="utf-8") as fh:
        for i, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Could not parse line {i} of '{name}' as JSON "
                    f"(column {e.colno}): {e.msg}. Each line of a .jsonl "
                    f"file must be one JSON record."
                ) from e
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Could not read line {i} of '{name}': expected one JSON "
                    f"object per line, got a JSON {type(obj).__name__}. A JSON "
                    f"array belongs in a .json file."
                )
            yield obj


def _iter_csv_rows(path: Path) -> Generator[dict, None, None]:
    """Yield one DictReader row at a time from a CSV file."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        yield from reader


# ---------------------------------------------------------------------------
# Internal helpers – batch (in-memory) helpers kept for small files / JSON
# ---------------------------------------------------------------------------

def _load_csv(text: str) -> EvalData:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise UnknownFormatError("The CSV file has no data rows.")
    skipped: list = []
    records = dicts_to_records(rows, skipped)
    return records_to_evaldata(records, "csv", {"skipped_rows": len(skipped)})


def _load_json(text: str) -> EvalData:
    raw = json.loads(text)
    return detect_adapter(raw).parse(raw)


def _is_json_array_document(text: str) -> bool:
    """True when the file is a single JSON array rather than line-delimited rows.

    A ``.jsonl`` record starts with ``{``. A file starting with ``[`` is a JSON
    array mis-named ``.jsonl``, so we route it back through JSON detection.
    """
    return text.lstrip().startswith("[")


def _parse_jsonl_dicts(text: str, name: str) -> list[dict]:
    """Parse line-delimited JSON into a list of record dicts.

    Splits only on ``\\r``/``\\n`` (not ``str.splitlines()``) so a Unicode line
    separator inside a value can't tear a record. A non-object line raises
    ``ValueError`` naming the 1-based line number.
    """
    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    rows: list[dict] = []
    for i, line in enumerate(normalised.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Could not parse line {i} of '{name}' as JSON (column {e.colno}): "
                f"{e.msg}. Each line of a .jsonl file must be one JSON record."
            ) from e
        if not isinstance(obj, dict):
            raise ValueError(
                f"Could not read line {i} of '{name}': expected one JSON object per "
                f"line, got a JSON {type(obj).__name__}. A JSON array belongs in a "
                f".json file."
            )
        rows.append(obj)
    if not rows:
        raise UnknownFormatError("The JSONL file has no data rows.")
    return rows


def _records_from_jsonl(
    text: str, name: str, path: Path | None
) -> tuple[list[Record], str, dict]:
    rows = _parse_jsonl_dicts(text, name)
    adapter = detect_line_adapter(rows)
    if adapter is not None:
        records, metadata = adapter.parse_lines(rows, path=path)
        return records, adapter.source_format, metadata

    skipped: list = []
    records = dicts_to_records(rows, skipped, sparse_metrics=True)
    return records, "jsonl", {"skipped_rows": len(skipped)}


def _load_jsonl(text: str, name: str, path: Path | None = None) -> EvalData:
    if _is_json_array_document(text):
        return _load_json(text)
    records, source_format, metadata = _records_from_jsonl(text, name, path)
    return records_to_evaldata(records, source_format, metadata)


# ---------------------------------------------------------------------------
# Streaming paths for large JSONL / CSV files
# ---------------------------------------------------------------------------

def _records_from_jsonl_iter(
    row_iter: Iterable[dict], path: Path
) -> tuple[list[Record], str, dict]:
    """Fallback record builder for wide-format and preference JSONL files.

    This function is only reached when ``_stream_records_from_jsonl`` cannot
    handle the file — specifically wide-format files (no ``model`` column,
    score columns are model names) and preference files.  Those formats require
    ``_known_models`` / ``_is_preference_column`` which must scan all rows to
    determine column layout, making true row-by-row streaming impossible without
    a deeper refactor of those interfaces.

    For the common long-format case (``model`` + ``score`` columns),
    ``_load_jsonl_streamed`` / ``_suite_from_jsonl_streamed`` route through
    ``_stream_records_from_jsonl`` instead, which processes rows one at a time.

    The iterator is materialised here into a ``list[dict]`` — one parsed object
    per row — which is meaningfully smaller than the raw file string eliminated
    by ``_iter_jsonl_lines``.
    """
    rows = list(row_iter)
    if not rows:
        raise UnknownFormatError("The JSONL file has no data rows.")

    adapter = detect_line_adapter(rows)
    if adapter is not None:
        records, metadata = adapter.parse_lines(rows, path=path)
        return records, adapter.source_format, metadata

    skipped: list = []
    records = dicts_to_records(rows, skipped, sparse_metrics=True)
    return records, "jsonl", {"skipped_rows": len(skipped)}


def _load_jsonl_streamed(path: Path) -> EvalData:
    """Stream a large JSONL file with minimal memory.

    For long-format files (``model`` + ``score`` columns) records are extracted
    row-by-row without ever building the full row list.  Wide-format and
    preference files fall back to ``_records_from_jsonl_iter`` which
    materialises a list of dicts (but never a raw file string).
    """
    result = _stream_records_from_jsonl(path)
    if result is not None:
        records, source_format, metadata = result
        return records_to_evaldata(records, source_format, metadata)
    # Fallback: wide-format or preference — materialise row dicts only.
    records, source_format, metadata = _records_from_jsonl_iter(
        _iter_jsonl_lines(path), path
    )
    return records_to_evaldata(records, source_format, metadata)


def _load_csv_streamed(path: Path) -> EvalData:
    """Stream a large CSV file row-by-row."""
    rows = list(_iter_csv_rows(path))
    if not rows:
        raise UnknownFormatError("The CSV file has no data rows.")
    skipped: list = []
    records = dicts_to_records(rows, skipped)
    return records_to_evaldata(records, "csv", {"skipped_rows": len(skipped)})


# ---------------------------------------------------------------------------
# ijson helpers
# ---------------------------------------------------------------------------

def _ijson_import():
    """Import ijson or raise ImportError with a clear message."""
    try:
        import ijson  # type: ignore[import]
        return ijson
    except ImportError:
        return None


def _ijson_parse_errors(ijson):
    """Return the tuple of ijson-specific parse exception types.

    Catching only these (rather than bare ``Exception``) lets real I/O errors
    (``OSError``, ``PermissionError``, etc.) propagate to the caller.
    """
    # ijson guarantees JSONError; IncompleteJSONError is a subclass on all backends.
    errors = [ijson.JSONError]
    if hasattr(ijson, "IncompleteJSONError"):
        errors.append(ijson.IncompleteJSONError)
    return tuple(errors)


def _normalize_ijson_value(v):
    """Convert ijson Decimal numbers to float so coerce_score accepts them.

    ijson yields ``decimal.Decimal`` for all JSON numbers to preserve precision.
    ``coerce_score`` accepts ``int`` and ``float`` but not ``Decimal``, so we
    convert here at the boundary.  Non-numeric values are returned unchanged.
    """
    try:
        from decimal import Decimal
        if isinstance(v, Decimal):
            return float(v)
    except ImportError:
        pass
    return v


def _normalize_ijson_any(v):
    """Deep-normalise any ijson-parsed value so every ``Decimal`` becomes a
    ``float``, at any nesting depth (dicts, lists, lists-of-lists, ...)."""
    if isinstance(v, dict):
        return {k: _normalize_ijson_any(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_normalize_ijson_any(i) for i in v]
    return _normalize_ijson_value(v)


def _normalize_ijson_dict(d: dict) -> dict:
    """Recursively convert Decimal values in an ijson-parsed dict to float."""
    return _normalize_ijson_any(d)


def _ijson_load_object(ijson, path: Path, parse_errors) -> dict | None:
    """Reconstruct a top-level JSON object from a file using a single ijson pass.

    ``ijson.kvitems`` yields each top-level ``(key, value)`` once, so the record
    array is built exactly once — no separate metadata pass that would re-parse
    it. Peak memory is the parsed object (bounded by the record list, per the
    module's streaming contract), never the raw file string. Any wrapper key is
    supported because detection is delegated to :func:`detect_adapter`, matching
    the non-streaming path exactly.

    Returns the normalised object, or ``None`` on a parse error (so the caller
    falls back to a full load and surfaces the clean ``json`` error message).
    """
    raw_obj: dict = {}
    try:
        with path.open("rb") as fh:
            for key, value in ijson.kvitems(fh, ""):
                raw_obj[key] = _normalize_ijson_any(value)
    except parse_errors:
        return None
    return raw_obj or None


def _peek_first_byte(path: Path) -> bytes:
    """Return the first non-whitespace byte of a file without reading it all."""
    with path.open("rb") as fh:
        while True:
            ch = fh.read(1)
            if not ch or not ch.strip():
                if not ch:
                    return b""
                continue
            return ch


# ---------------------------------------------------------------------------
# Optional ijson-based streaming for large JSON files
# ---------------------------------------------------------------------------

def _load_json_streamed(path: Path) -> EvalData | None:
    """Try to stream a large JSON file using ``ijson``.

    Returns ``None`` when ``ijson`` is not installed or the file shape is not
    one of the two supported patterns (top-level array or
    ``{"examples": [...]}``) so the caller can fall back to a full load.

    Supported shapes
    ----------------
    * Top-level array  ``[{...}, ...]``            → generic record-list adapter
    * Top-level object ``{<wrapper>: [{...}], ...}`` → any adapter detect_adapter
      recognises (native ``examples`` and generic wrapper keys alike)
    """
    ijson = _ijson_import()
    if ijson is None:
        logger.warning(
            "File '%s' exceeds the %d MiB streaming threshold but 'ijson' is "
            "not installed. The file will be loaded fully into memory. "
            "Install it with: pip install 'evaltrust[streaming]'",
            path.name,
            _STREAM_THRESHOLD // (1024 * 1024),
        )
        return None

    parse_errors = _ijson_parse_errors(ijson)
    first_byte = _peek_first_byte(path)

    if first_byte == b"[":
        rows: list[dict] = []
        try:
            with path.open("rb") as fh:
                for item in ijson.items(fh, "item"):
                    if not isinstance(item, dict):
                        raise ValueError(
                            f"Expected a JSON array of objects in '{path.name}', "
                            f"got a {type(item).__name__} element."
                        )
                    rows.append(_normalize_ijson_dict(item))
        except parse_errors:
            return None  # malformed/truncated: fall back for a clean json error
        if not rows:
            raise UnknownFormatError("The JSON file has no data rows.")
        return detect_adapter(rows).parse(rows)

    if first_byte == b"{":
        raw_obj = _ijson_load_object(ijson, path, parse_errors)
        if raw_obj is None:
            return None
        return detect_adapter(raw_obj).parse(raw_obj)

    return None


def _suite_from_json_streamed(path: Path) -> "OrderedDict[str, EvalData] | None":
    """Try to build a suite from a large JSON file using ijson.

    Mirrors ``_load_json_streamed`` but routes through ``records_to_suite`` /
    ``parse_suite`` so multi-metric JSON files are handled correctly instead of
    being collapsed into a single DEFAULT_METRIC entry.

    Returns ``None`` when ijson is unavailable or the shape is unsupported.
    """
    ijson = _ijson_import()
    if ijson is None:
        logger.warning(
            "File '%s' exceeds the %d MiB streaming threshold but 'ijson' is "
            "not installed. The suite will be loaded fully into memory. "
            "Install it with: pip install 'evaltrust[streaming]'",
            path.name,
            _STREAM_THRESHOLD // (1024 * 1024),
        )
        return None

    parse_errors = _ijson_parse_errors(ijson)
    first_byte = _peek_first_byte(path)

    if first_byte == b"[":
        rows: list[dict] = []
        try:
            with path.open("rb") as fh:
                for item in ijson.items(fh, "item"):
                    if not isinstance(item, dict):
                        raise ValueError(
                            f"Expected a JSON array of objects in '{path.name}', "
                            f"got a {type(item).__name__} element."
                        )
                    rows.append(_normalize_ijson_dict(item))
        except parse_errors:
            return None  # malformed/truncated: fall back for a clean json error
        if not rows:
            raise UnknownFormatError("The JSON file has no data rows.")
        skipped: list = []
        records = dicts_to_records(rows, skipped)
        return records_to_suite(records, "generic", {"skipped_rows": len(skipped)})

    if first_byte == b"{":
        raw_obj = _ijson_load_object(ijson, path, parse_errors)
        if raw_obj is None:
            return None
        adapter = detect_adapter(raw_obj)
        # Mirror the non-streaming _suite_from_json: the generic record list must
        # be split by metric via records_to_suite, not collapsed by parse().
        if adapter.source_format == "generic":
            skipped: list = []
            records = dicts_to_records(_find_record_list(raw_obj), skipped)
            return records_to_suite(
                records, "generic", {"skipped_rows": len(skipped)}
            )
        if hasattr(adapter, "parse_suite"):
            return adapter.parse_suite(raw_obj)
        return OrderedDict([(DEFAULT_METRIC, adapter.parse(raw_obj))])

    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load(path: str) -> EvalData:
    """Read ``path`` and return canonical EvalData.

    Routes by extension (``.json`` / ``.jsonl`` / ``.csv``); anything else is
    tried as JSON, then JSONL, then CSV.

    Files larger than ``_STREAM_THRESHOLD`` bytes are read incrementally so
    that the raw file is never held as a single string in memory.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No such evaluation file: {path}")

    large = p.stat().st_size > _STREAM_THRESHOLD
    suffix = p.suffix.lower()

    # ---- CSV ----
    if suffix == ".csv":
        if large:
            return _load_csv_streamed(p)
        text = p.read_text(encoding="utf-8")
        return _load_csv(text)

    # ---- JSON ----
    if suffix == ".json":
        if large:
            result = _load_json_streamed(p)
            if result is not None:
                return result
            # ijson unavailable or unrecognised shape: fall back to full load.
        text = p.read_text(encoding="utf-8")
        try:
            return _load_json(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Could not parse '{p.name}' as JSON (line {e.lineno}, "
                f"column {e.colno}). Check that the file is valid JSON."
            ) from e

    # ---- JSONL ----
    if suffix == ".jsonl":
        if large:
            # Peek to check for a mis-named JSON array.
            with p.open(encoding="utf-8") as fh:
                head = fh.read(256)
            if head.lstrip().startswith("["):
                result = _load_json_streamed(p)
                if result is not None:
                    return result
                text = p.read_text(encoding="utf-8")
                return _load_json(text)
            return _load_jsonl_streamed(p)
        text = p.read_text(encoding="utf-8")
        return _load_jsonl(text, p.name, p)

    # ---- Unknown extension: try JSON → JSONL → CSV ----
    if large:
        try:
            result = _load_json_streamed(p)
            if result is not None:
                return result
        except (UnknownFormatError, ValueError):
            pass
        # ijson unavailable or unrecognised JSON shape — try full-text JSON.
        try:
            text = p.read_text(encoding="utf-8")
            return _load_json(text)
        except (json.JSONDecodeError, UnknownFormatError):
            pass
        # Try JSONL streaming.
        try:
            with p.open(encoding="utf-8") as fh:
                head = fh.read(256)
            if not head.lstrip().startswith("["):
                return _load_jsonl_streamed(p)
        except (ValueError, UnknownFormatError):
            pass
        return _load_csv_streamed(p)

    text = p.read_text(encoding="utf-8")
    try:
        return _load_json(text)
    except (json.JSONDecodeError, UnknownFormatError):
        pass
    try:
        return _load_jsonl(text, p.name, p)
    except (ValueError, UnknownFormatError):
        return _load_csv(text)


def load_suite(path: str) -> "OrderedDict[str, EvalData]":
    """Load a file as a metric -> dataset map.

    A file with a ``metric`` column becomes a multi-entry suite; everything else
    becomes a single entry keyed ``"score"``. Routing follows ``load()``.

    Files larger than ``_STREAM_THRESHOLD`` bytes are streamed; see ``load()``
    for details.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No such evaluation file: {path}")

    large = p.stat().st_size > _STREAM_THRESHOLD
    suffix = p.suffix.lower()

    def _suite_from_rows(rows, fmt) -> "OrderedDict[str, EvalData]":
        skipped: list = []
        records = dicts_to_records(rows, skipped)
        return records_to_suite(records, fmt, {"skipped_rows": len(skipped)})

    def _suite_from_json(text: str) -> "OrderedDict[str, EvalData]":
        raw = json.loads(text)
        adapter = detect_adapter(raw)
        if adapter.source_format == "generic":
            return _suite_from_rows(_find_record_list(raw), "generic")
        if hasattr(adapter, "parse_suite"):
            return adapter.parse_suite(raw)
        return OrderedDict([(DEFAULT_METRIC, adapter.parse(raw))])

    def _suite_from_jsonl(text: str) -> "OrderedDict[str, EvalData]":
        records, source_format, metadata = _records_from_jsonl(text, p.name, p)
        return records_to_suite(records, source_format, metadata)

    def _suite_from_jsonl_streamed() -> "OrderedDict[str, EvalData]":
        result = _stream_records_from_jsonl(p)
        if result is not None:
            records, source_format, metadata = result
        else:
            records, source_format, metadata = _records_from_jsonl_iter(
                _iter_jsonl_lines(p), p
            )
        return records_to_suite(records, source_format, metadata)

    # ---- CSV ----
    if suffix == ".csv":
        if large:
            rows = list(_iter_csv_rows(p))
        else:
            text = p.read_text(encoding="utf-8")
            rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raise UnknownFormatError("The CSV file has no data rows.")
        return _suite_from_rows(rows, "csv")

    # ---- JSONL ----
    if suffix == ".jsonl":
        if large:
            with p.open(encoding="utf-8") as fh:
                head = fh.read(256)
            if head.lstrip().startswith("["):
                result = _suite_from_json_streamed(p)
                if result is not None:
                    return result
                text = p.read_text(encoding="utf-8")
                return _suite_from_json(text)
            return _suite_from_jsonl_streamed()
        text = p.read_text(encoding="utf-8")
        if _is_json_array_document(text):
            return _suite_from_json(text)
        return _suite_from_jsonl(text)

    # ---- JSON ----
    if suffix == ".json":
        if large:
            result = _suite_from_json_streamed(p)
            if result is not None:
                return result
            # ijson unavailable or unrecognised shape: fall back to full load.
        text = p.read_text(encoding="utf-8")
        try:
            return _suite_from_json(text)
        except (json.JSONDecodeError, UnknownFormatError):
            raise

    # ---- Unknown extension ----
    if large:
        try:
            result = _suite_from_json_streamed(p)
            if result is not None:
                return result
        except (UnknownFormatError, ValueError):
            pass
        try:
            text = p.read_text(encoding="utf-8")
            return _suite_from_json(text)
        except (json.JSONDecodeError, UnknownFormatError):
            pass
        try:
            with p.open(encoding="utf-8") as fh:
                head = fh.read(256)
            if not head.lstrip().startswith("["):
                return _suite_from_jsonl_streamed()
        except (ValueError, UnknownFormatError):
            pass
        rows = list(_iter_csv_rows(p))
        return _suite_from_rows(rows, "csv")

    text = p.read_text(encoding="utf-8")
    try:
        return _suite_from_json(text)
    except (json.JSONDecodeError, UnknownFormatError):
        pass
    try:
        return _suite_from_jsonl(text)
    except (ValueError, UnknownFormatError):
        rows = list(csv.DictReader(io.StringIO(text)))
        return _suite_from_rows(rows, "csv")


def load_comparison(
    paths: list[str],
    label_a: str | None = None,
    label_b: str | None = None,
) -> EvalData:
    """Load one multi-model file, or pair two single-model files into a comparison.

    With two files, each must contain exactly one model. Labels default to the
    models' own names, falling back to the file stems if those names collide, and
    are overridden by ``label_a`` / ``label_b`` when given.
    """
    if len(paths) == 1:
        return load(paths[0])
    if len(paths) != 2:
        raise ValueError("Provide one results file, or two to compare.")

    data_a, data_b = load(paths[0]), load(paths[1])
    model_a, model_b = primary_model(data_a), primary_model(data_b)

    if model_a != model_b:
        la, lb = model_a, model_b
    else:
        la, lb = Path(paths[0]).stem, Path(paths[1]).stem
    la, lb = label_a or la, label_b or lb
    if la == lb:
        lb = f"{lb}_2"

    return merge_two(data_a, data_b, la, lb)


# ---------------------------------------------------------------------------
# Streaming record extraction (avoids full list materialisation for long-format)
# ---------------------------------------------------------------------------

def _stream_records_from_jsonl(
    path: Path,
) -> tuple[list[Record], str, dict] | None:
    """Attempt to extract records from a large JSONL file with minimal memory.

    Peeks a bounded window of rows (``_LINE_ADAPTER_PEEK``) to detect the layout:

    * **Tool-specific line adapters** (lm-eval, openai-evals, ...): detection
      runs against the shared ``LINE_REGISTRY`` on the peeked window, so an
      adapter whose signature appears after leading rows (e.g. an OpenAI Evals
      ``spec`` row following event rows) is still recognised, and a newly
      registered adapter gains streaming support automatically. On a match the
      remaining rows are streamed into the adapter's ``parse_lines``.

    * **Long-format generic** (has ``model`` + ``score`` column in row 0):
      extract records row-by-row. A metric can first appear on any line,
      even after the detection window.

    * **Wide-format / preference**: fall back to ``None`` so the caller
      materialises the full row list via ``_records_from_jsonl_iter``.

    Returns ``(records, source_format, metadata)`` or ``None`` on fallback.
    """
    from ..adapters.common import (
        DEFAULT_METRIC,
        coerce_score,
        Record,
    )
    from ..adapters.generic import (
        _first_alias,
        ID_KEYS,
        MODEL_KEYS,
        SCORE_KEYS,
        JUDGE_KEYS,
        METRIC_KEYS,
        PREFERENCE_KEYS,
    )

    gen = _iter_jsonl_lines(path)

    # Peek a bounded window of rows so any registered line-format adapter can
    # detect itself without materialising the whole file (see _LINE_ADAPTER_PEEK).
    peek: list[dict] = []
    for _ in range(_LINE_ADAPTER_PEEK):
        try:
            peek.append(next(gen))
        except StopIteration:
            break
    if not peek:
        raise UnknownFormatError("The JSONL file has no data rows.")

    # --- Tool-specific line adapters, via the shared registry so a newly
    #     registered adapter gains streaming support automatically ---
    adapter = detect_line_adapter(peek)
    if adapter is not None:
        rows = peek + list(gen)
        records, metadata = adapter.parse_lines(rows, path=path)
        return records, adapter.source_format, metadata

    # --- Generic long-format: model + score keys detectable from row 0 ---
    keys = peek[0].keys()
    model_key = _first_alias(keys, MODEL_KEYS)
    score_key = _first_alias(keys, SCORE_KEYS)
    id_key = _first_alias(keys, ID_KEYS)
    judge_key = _first_alias(keys, JUDGE_KEYS)
    preference_candidate = _first_alias(keys, PREFERENCE_KEYS)

    # Wide-format or preference: need full scan — fall back.
    if not (model_key and score_key) or preference_candidate:
        return None

    # Long-format: stream row-by-row.
    records: list[Record] = []
    skipped: list[str] = []

    def _process_row(idx: int, row: dict) -> None:
        ex_id = (
            str(row[id_key])
            if id_key and row.get(id_key) is not None
            else str(idx)
        )
        judge = (
            str(row[judge_key])
            if judge_key and row.get(judge_key) is not None
            else None
        )
        metric_key = _first_alias(row, METRIC_KEYS)
        metric = (
            str(row[metric_key])
            if metric_key and row.get(metric_key) is not None
            else DEFAULT_METRIC
        )
        try:
            score = coerce_score(row[score_key])
        except (ValueError, KeyError):
            skipped.append(f"row {idx}: unreadable score {row.get(score_key)!r}")
            return
        records.append(Record(ex_id, str(row[model_key]), score, judge, metric))

    for i, row in enumerate(itertools.chain(peek, gen)):
        _process_row(i, row)

    if not records:
        raise ValueError("No (example, model, score) records could be extracted")

    return records, "jsonl", {"skipped_rows": len(skipped)}

# ---------------------------------------------------------------------------
# Run-level (aggregate) score ingestion
# ---------------------------------------------------------------------------

def load_run_level(
    path: str,
    model_a: str | None = None,
    model_b: str | None = None,
) -> RunLevelData:
    """Load a run-level scores file into a :class:`RunLevelData` object.

    A *run-level* file records one total score per model run — no per-example
    breakdown.  Two layouts are supported:

    **Wide CSV** (one column per model, one row per run)::

        model_a,model_b
        0.81,0.79
        0.83,0.82
        0.80,0.78

    The column names become the model labels (unless overridden by
    ``model_a`` / ``model_b``).  All columns except ``run`` / ``run_id`` /
    ``seed`` are treated as model score columns.

    **Long CSV** (one row per (model, score) observation)::

        model,score
        my_model_a,0.81
        my_model_a,0.83
        my_model_b,0.79
        my_model_b,0.82

    Header aliases recognised: ``model`` / ``name`` / ``provider`` /
    ``system`` for the model column; ``score`` / ``value`` / ``result`` /
    ``accuracy`` for the score column.

    **JSON / JSONL** — a dict mapping model label → list of scores::

        {"model_a": [0.81, 0.83, 0.80], "model_b": [0.79, 0.82, 0.78]}

    Parameters
    ----------
    path:
        Path to the run-level scores file (CSV, JSON, or JSONL).
    model_a, model_b:
        Optional labels to select / rename the two models.  For wide CSV they
        override the column names; for long CSV / JSON they select which two
        models to compare when the file contains more than two.

    Returns
    -------
    :class:`RunLevelData`
        A frozen dataclass ready for the two-sample audit.
    """
    import numpy as np

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No such run-level file: {path}")

    suffix = p.suffix.lower()

    # --- JSON / JSONL: dict mapping model -> [scores] ---
    if suffix in (".json", ".jsonl"):
        # True JSONL — try each line as a separate JSON object when the file
        # has the .jsonl extension; fall back to whole-file parsing for .json
        # (and for single-object JSONL files).
        raw: dict | None = None
        text_j = p.read_text(encoding="utf-8")
        if suffix == ".jsonl":
            # Try to parse as newline-delimited JSON objects merged into one dict.
            merged: dict = {}
            parse_error: json.JSONDecodeError | None = None
            for line in text_j.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    parse_error = e
                    break
                if isinstance(obj, dict):
                    merged.update(obj)
            if parse_error is None and merged:
                raw = merged
        if raw is None:
            # Whole-file JSON parse (covers .json and single-object .jsonl).
            try:
                raw = json.loads(text_j)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Could not parse '{p.name}' as JSON: {e.msg}"
                ) from e
        if not isinstance(raw, dict):
            raise ValueError(
                f"Run-level JSON must be an object mapping model names to score "
                f"lists; got {type(raw).__name__}."
            )
        models_in_file = list(raw.keys())
        if model_a is None and model_b is None:
            if len(models_in_file) < 2:
                raise ValueError(
                    "Run-level JSON must contain scores for at least two models; "
                    f"found: {models_in_file!r}."
                )
            model_a, model_b = models_in_file[0], models_in_file[1]
        elif model_a is None or model_b is None:
            raise ValueError(
                "Supply both --model-a and --model-b or neither."
            )
        for m in (model_a, model_b):
            if m not in raw:
                raise ValueError(
                    f"Model {m!r} not found in run-level JSON; "
                    f"available: {models_in_file!r}."
                )
        # Validate only the two selected models. A scalar yields a 0-d array
        # that breaks _p_a_gt_b's indexing; catch this here with a clear error.
        # Extra models in the file with invalid data are not our concern.
        for m in (model_a, model_b):
            val = raw[m]
            if not isinstance(val, list):
                raise ValueError(
                    f"Run-level JSON: scores for model {m!r} must be a list of "
                    f"numbers, got {type(val).__name__}."
                )
            for i, v in enumerate(val):
                if (
                    isinstance(v, bool)
                    or not isinstance(v, (int, float))
                    or not np.isfinite(v)
                ):
                    raise ValueError(
                        f"Run-level JSON: score at index {i} for model {m!r} "
                        f"is not a finite number ({v!r})."
                    )
        scores_a = np.array(raw[model_a], dtype=float)
        scores_b = np.array(raw[model_b], dtype=float)
        return RunLevelData(
            model_a=model_a, model_b=model_b,
            scores_a=scores_a, scores_b=scores_b,
            source_format="run_level_json",
        )

    # --- CSV: wide or long ---
    text = p.read_text(encoding="utf-8")
    # DictReader yields rows keyed by the *original* (unstripped) header text.
    # Stripping only the fieldnames list but then indexing rows by the stripped
    # name causes KeyError for headers with surrounding whitespace.
    # Solution: re-key each row using the stripped field names so all lookups
    # below work correctly regardless of whitespace in the CSV header.
    _raw_reader = csv.DictReader(io.StringIO(text))
    if _raw_reader.fieldnames is None:
        raise ValueError(f"'{p.name}' appears to be an empty CSV.")
    fieldnames = [f.strip() for f in _raw_reader.fieldnames]
    # Build normalised rows: {stripped_header: value} for every row.
    _key_map = {orig: stripped for orig, stripped in zip(_raw_reader.fieldnames, fieldnames)}
    reader = (
        {_key_map[k]: v for k, v in row.items() if k in _key_map}
        for row in _raw_reader
    )

    # Skip metadata columns that are never model names.
    _META_COLS = {"run", "run_id", "seed", "iteration", "trial", "index"}
    _model_aliases = frozenset(MODEL_KEYS)
    _score_aliases = frozenset(SCORE_KEYS)

    # Detect long format: has a model column AND a score column.
    model_col = next((f for f in fieldnames if f.lower() in _model_aliases), None)
    score_col = next((f for f in fieldnames if f.lower() in _score_aliases), None)

    if model_col and score_col:
        # Long format: collect scores per model.
        from ..adapters.common import coerce_score
        collected: dict[str, list[float]] = {}
        for row in reader:
            m = str(row[model_col]).strip()
            try:
                s = coerce_score(row[score_col])
            except ValueError:
                continue
            collected.setdefault(m, []).append(s)

        models_in_file = list(collected.keys())
        if model_a is None and model_b is None:
            if len(models_in_file) < 2:
                raise ValueError(
                    "Run-level long CSV must contain scores for at least two models; "
                    f"found: {models_in_file!r}."
                )
            model_a, model_b = models_in_file[0], models_in_file[1]
        elif model_a is None or model_b is None:
            raise ValueError("Supply both --model-a and --model-b or neither.")
        for m in (model_a, model_b):
            if m not in collected:
                raise ValueError(
                    f"Model {m!r} not found in long CSV; "
                    f"available: {models_in_file!r}."
                )
        scores_a = np.array(collected[model_a], dtype=float)
        scores_b = np.array(collected[model_b], dtype=float)
        return RunLevelData(
            model_a=model_a, model_b=model_b,
            scores_a=scores_a, scores_b=scores_b,
            source_format="run_level_csv_long",
        )

    # Wide format: each column is a model (excluding meta columns).
    model_cols = [f for f in fieldnames if f.lower() not in _META_COLS]
    if len(model_cols) < 2:
        raise ValueError(
            f"Wide run-level CSV must have at least two model columns; "
            f"found columns: {fieldnames!r}."
        )
    if model_a is None and model_b is None:
        model_a, model_b = model_cols[0], model_cols[1]
    elif model_a is None or model_b is None:
        raise ValueError("Supply both --model-a and --model-b or neither.")
    for m in (model_a, model_b):
        if m not in model_cols:
            raise ValueError(
                f"Model column {m!r} not found in wide CSV; "
                f"available model columns: {model_cols!r}."
            )

    from ..adapters.common import coerce_score
    a_vals, b_vals = [], []
    for row in reader:
        # Parse both scores before appending either one so a parse failure on
        # column B does not leave a half-ingested A value. Also validate that
        # b_vals is non-empty so a totally unreadable B column is caught here.
        try:
            a_val = coerce_score(row[model_a])
            b_val = coerce_score(row[model_b])
        except (ValueError, KeyError):
            continue
        a_vals.append(a_val)
        b_vals.append(b_val)

    if not a_vals or not b_vals:
        raise ValueError(f"No readable score rows found in '{p.name}'.")

    scores_a = np.array(a_vals, dtype=float)
    scores_b = np.array(b_vals, dtype=float)
    return RunLevelData(
        model_a=model_a, model_b=model_b,
        scores_a=scores_a, scores_b=scores_b,
        source_format="run_level_csv_wide",
    )
