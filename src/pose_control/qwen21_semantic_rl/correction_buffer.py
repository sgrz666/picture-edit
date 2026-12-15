"""Versioned SSCD sampling. Only approved repairs and clean examples can train."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random

from .gates import _complete_gate
from .trajectory_feedback import Feedback


def historical_records(runs, *, statuses=None, error_types=None, min_severity=0., min_confidence=0.):
    """Read prior runs as offline metadata only. Never reconstruct an on-policy Entry."""
    for run in runs:
        for path in sorted(run.glob("group-*/buffer.json")):
            corpus = path.parent / "corrections.jsonl"
            for row in json.loads(path.read_bytes())["entries"]:
                if (statuses is not None and row["status"] not in statuses
                        or error_types is not None and row["error_type"] not in error_types
                        or row["severity_weight"] < min_severity or row["confidence_weight"] < min_confidence):
                    continue
                yield {**row, "mode": "off_policy", "archive": str(path.resolve()),
                       "group_corpus": str(corpus.resolve()) if row["status"] == "verified" and corpus.is_file() else None}


@dataclass(frozen=True)
class Entry:
    feedback: Feedback
    status: str
    result: dict | None

    @property
    def bucket(self):
        if self.status != "verified":
            return self.status
        return "hard_hand" if self.feedback.weights.severity_weight >= .75 else "ordinary"

    def mode(self, policy):
        return "on_policy" if policy == self.feedback.trajectory.rollout.policy_version else "off_policy"

    def record(self, policy):
        return {**self.feedback.record(), "status": self.status, "bucket": self.bucket, "mode": self.mode(policy),
                "feedback_path": str(self.feedback.trajectory.image.path.parent / "feedback.json"),
                "result": self.result}

    def check_training_pair(self):
        f = self.feedback
        f.verify()
        if self.status == "normal" and f.region is None and self.result is None:
            return
        if (self.status != "verified" or f.region is None or not self.result
                or self.result["feedback_binding"] != f.binding or self.result["arm"] != "corrector"
                or not _complete_gate(self.result["gate"]) or self.result["gate"]["passed"] is not True
                or self.result["gate"]["region_id"] != f.region["region_id"]
                or self.result["gate"]["reasons"] or self.result["gate"]["target"]["delta"] <= 0):
            raise ValueError("Only verified, feedback-aligned corrections may enter KD")


class CorrectionBuffer:
    """Keep failed attempts for analysis, never relabel a stale example as current."""

    def __init__(self, ratios=(.5, .3, .2)):
        if len(ratios) != 3 or not all(math.isfinite(x) and x >= 0 for x in ratios) or not any(ratios):
            raise ValueError("Expected nonnegative sampling weights for hard_hand, ordinary, normal")
        self.ratios = dict(zip(("hard_hand", "ordinary", "normal"), ratios, strict=True))
        self.entries: list[Entry] = []

    def add(self, feedback: Feedback, results: list[dict]) -> Entry | None:
        if feedback.region is None:
            if results:
                raise ValueError("Preservation examples cannot carry a correction")
            self.entries.append(Entry(feedback, "normal", None))
            return
        approved = []
        for result in results:
            if result["feedback_binding"] != feedback.binding or result["arm"] != "corrector":
                raise ValueError("Correction belongs to another trajectory or control arm")
            gate = result["gate"]
            if gate["passed"]:
                entry = Entry(feedback, "verified", result)
                entry.check_training_pair()
                approved.append(entry)
            else:
                status = "negative" if gate.get("degraded") else "unrepaired"
                self.entries.append(Entry(feedback, status, result))
        if approved:
            winner = max(approved, key=lambda e: e.result["gate"]["target"]["delta"])
            self.entries.append(winner)
            return winner
        elif not results:
            self.entries.append(Entry(feedback, "unrepaired", None))

    def sample(self, policy, rng: random.Random, count, *, error_types=None, min_severity=0., min_confidence=0.):
        pools = {name: [] for name in self.ratios}
        for entry in self.entries:
            f = entry.feedback
            if (entry.mode(policy) == "on_policy" and self.ratios.get(entry.bucket, 0) > 0
                    and (error_types is None or f.error_type in error_types)
                    and f.weights.severity_weight >= min_severity and f.weights.confidence_weight >= min_confidence):
                pools[entry.bucket].append(entry)
        chosen = []
        while len(chosen) < count:
            available = [k for k, group in pools.items() if group]
            # Reserve the last slot for a correction if the first draws were all preservation.
            if (len(chosen) == count - 1 and not any(e.status == "verified" for e in chosen)
                    and any(k != "normal" for k in available)):
                available = [k for k in available if k != "normal"]
            if not available:
                break
            key = rng.choices(available, weights=[self.ratios[k] for k in available])[0]
            pool = pools[key]
            chosen.append(pool.pop(rng.randrange(len(pool))))
        return chosen
