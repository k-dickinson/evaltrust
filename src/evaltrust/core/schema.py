"""The canonical data model.

Every eval platform's output is mapped into these types by an adapter, and every
audit check reads only these types. This one-format-in-the-middle design is what
lets the statistics be written once and work for DeepEval, Promptfoo, LangSmith,
OpenEvals, or a plain CSV alike.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class Status(Enum):
    """Outcome of a single audit check."""

    PASS = "pass"    # evidence supports trusting the conclusion
    WARN = "warn"    # a caveat that weakens confidence
    FAIL = "fail"    # the conclusion is not supported by the evidence
    SKIP = "skip"    # the data needed for this check is absent

    def __str__(self) -> str:
        return self.value


class Preference(Enum):
    """A non-model outcome for a pairwise preference judgment."""

    TIE = "tie"


@dataclass(frozen=True)
class Example:
    """One evaluated item and its score(s).

    ``scores`` maps model -> final score. The optional fields carry the extra
    evidence that unlocks more checks:
      - ``runs``:     model -> list of scores from repeated evaluations.
      - ``judges``:   judge -> {model -> score} when several judges scored the item.
      - ``preferences``: judge -> winning model id, or ``Preference.TIE``.
      - ``group_id``: optional cluster / group label. When present, resampling
                      draws whole clusters instead of individual rows so that
                      within-cluster correlation is preserved. Examples without a
                      ``group_id`` are treated as independent (the standard
                      assumption).
      - ``attributes``: free-form tags for slicing (e.g. category, difficulty,
        language). Values are stored as strings.
    """

    id: str
    scores: dict[str, float]
    runs: dict[str, list[float]] | None = None
    judges: dict[str, dict[str, float]] | None = None
    preferences: dict[str, str | Preference] | None = None
    attributes: dict[str, str] | None = None
    group_id: str | None = None


@dataclass(frozen=True)
class EvalData:
    """A whole evaluation, normalised into canonical form."""

    models: list[str]
    examples: list[Example]
    source_format: str
    metadata: dict = field(default_factory=dict)

    @property
    def n_examples(self) -> int:
        return len(self.examples)

    @property
    def has_runs(self) -> bool:
        return any(ex.runs for ex in self.examples)

    @property
    def has_judges(self) -> bool:
        return any(ex.judges for ex in self.examples)

    @property
    def has_preferences(self) -> bool:
        return any(ex.preferences for ex in self.examples)

    def paired_scores(
        self, model_a: str, model_b: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-example scores for two models, aligned over examples that have both.

        Examples missing either model's score are dropped so the comparison stays
        genuinely paired.
        """
        a_vals, b_vals = [], []
        for ex in self.examples:
            if model_a in ex.scores and model_b in ex.scores:
                a_vals.append(ex.scores[model_a])
                b_vals.append(ex.scores[model_b])
        return np.array(a_vals, dtype=float), np.array(b_vals, dtype=float)

    def differences(self, model_a: str, model_b: str) -> np.ndarray:
        """Paired differences ``score_B - score_A`` over shared examples."""
        a, b = self.paired_scores(model_a, model_b)
        return b - a

    def paired_run_differences(
        self, model_a: str, model_b: str
    ) -> list[np.ndarray]:
        """Per-example arrays of per-run differences ``score_B - score_A``.

        For each example that carries repeated ``runs`` for *both* models, the
        runs are aligned by index and returned as one array of per-run
        differences. Examples without runs for both models are omitted.

        When the two models have unequal run counts for an example, the longer
        list is silently truncated to the length of the shorter one (extra runs
        are dropped), mirroring how the Repeatability pillar consumes runs. A
        single run per model degrades gracefully: ``{"A": [1], "B": [0]}`` yields
        one length-1 array ``[-1.0]``.

        This exposes the raw run-to-run variance to the comparison layer so a
        run-aware estimator can treat each example's runs as a cluster; the
        default score-based path (``paired_scores`` / ``differences``) is
        unchanged and nothing consumes this yet.
        """
        out: list[np.ndarray] = []
        for ex in self.examples:
            if not ex.runs:
                continue
            a_runs = ex.runs.get(model_a)
            b_runs = ex.runs.get(model_b)
            if not a_runs or not b_runs:
                continue
            r = min(len(a_runs), len(b_runs))
            if r == 0:
                continue
            if len(a_runs) != len(b_runs):
                logger.warning(
                    "Example %r: %s has %d runs but %s has %d; "
                    "truncating to %d paired differences.",
                    ex.id, model_a, len(a_runs), model_b, len(b_runs), r,
                )
            a = np.array(a_runs[:r], dtype=float)
            b = np.array(b_runs[:r], dtype=float)
            out.append(b - a)
        return out

    @property
    def has_clusters(self) -> bool:
        """True when at least one example carries a ``group_id``."""
        return any(ex.group_id is not None for ex in self.examples)

    def cluster_groups(
        self, model_a: str, model_b: str
    ) -> list[np.ndarray]:
        """Per-cluster arrays of paired differences (score_B - score_A).

        Only examples that have scores for *both* models are included.
        Clusters are returned in sorted order so the output is deterministic.
        Examples without a ``group_id`` each form their own singleton cluster,
        preserving the independent-rows behaviour as a special case.
        """
        from collections import defaultdict

        buckets: dict[tuple[str, str | int], list[float]] = defaultdict(list)
        for i, ex in enumerate(self.examples):
            if model_a in ex.scores and model_b in ex.scores:
                # Row index, not id: ids may repeat.
                key = ("g", ex.group_id) if ex.group_id is not None else ("i", i)
                buckets[key].append(ex.scores[model_b] - ex.scores[model_a])
        return [np.array(v, dtype=float) for _, v in sorted(buckets.items())]


@dataclass(frozen=True)
class RunLevelData:
    """Run-level (aggregate) scores for two models.

    Some harnesses emit only a single total score per run rather than
    per-example scores.  In that case per-example pairing is impossible
    and ``EvalData`` is not the right container.  ``RunLevelData`` holds
    a flat list of run scores for each model and is consumed by the
    unpaired two-sample comparison path.

    Attributes
    ----------
    model_a, model_b:
        Labels for the two models being compared.
    scores_a, scores_b:
        1-D arrays of run-level scores (need not be the same length).
    source_format:
        Adapter / format name for provenance (e.g. ``"run_level_csv"``).
    metadata:
        Arbitrary key/value annotations carried through to the report.
    """

    model_a: str
    model_b: str
    scores_a: "np.ndarray"
    scores_b: "np.ndarray"
    source_format: str
    metadata: dict = field(default_factory=dict)

    @property
    def n_a(self) -> int:
        return int(self.scores_a.size)

    @property
    def n_b(self) -> int:
        return int(self.scores_b.size)


@dataclass(frozen=True)
class Finding:
    """One audit result, structured around EvalTrust's Golden Rule.

    Every finding must answer: why is this a problem, how did we detect it, and
    how do I fix it.
    """

    pillar: str
    title: str
    status: Status
    why: str
    how_detected: str
    how_to_fix: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """A JSON-serializable representation for the API and ``--json`` output."""
        return {
            "pillar": self.pillar,
            "title": self.title,
            "status": self.status.name,
            "why": self.why,
            "how_detected": self.how_detected,
            "how_to_fix": self.how_to_fix,
            "details": _jsonable(self.details),
        }


def _jsonable(value):
    """Best-effort conversion of numpy/other scalars into plain JSON types.

    Non-finite floats (``inf``/``-inf``/``nan``) — which a zero-variance Cohen's d
    or an infinite signal-to-noise ratio can produce — become ``null``. Emitting
    them verbatim would make ``json.dumps`` write the non-standard ``Infinity`` /
    ``NaN`` tokens that strict JSON parsers reject.
    """
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    item = getattr(value, "item", None)  # numpy scalar -> python scalar
    if callable(item):
        try:
            scalar = value.item()
        except (ValueError, TypeError):
            pass
        else:
            return _jsonable(scalar)  # re-check finiteness for numpy floats
    return str(value)
