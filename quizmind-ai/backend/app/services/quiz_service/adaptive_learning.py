from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence


_BUCKET_WEIGHTS = {
    "weak": 0.60,
    "moderate": 0.25,
    "general": 0.15,
}


def analyze_learning_progress(
    attempts: Sequence[dict[str, Any]],
    section_by_chunk: dict[int, str],
    fallback_concept: str,
) -> dict[str, dict[str, Any]]:
    """Classify source concepts from a user's submitted answer history."""
    outcomes_by_concept: dict[str, list[bool]] = defaultdict(list)
    labels: dict[str, str] = {}

    for attempt in attempts:
        for answer in attempt.get("answers", []):
            outcome = answer.get("is_correct")
            if not isinstance(outcome, bool):
                continue

            concepts = {
                section_by_chunk.get(chunk_index, fallback_concept).strip()
                or fallback_concept
                for chunk_index in answer.get("source_chunk_indices", [])
                if isinstance(chunk_index, int) and not isinstance(chunk_index, bool)
            }
            if not concepts:
                concepts = {fallback_concept}

            for concept in concepts:
                key = concept.casefold()
                labels[key] = concept
                outcomes_by_concept[key].append(outcome)

    profile: dict[str, dict[str, Any]] = {}
    for key, outcomes in outcomes_by_concept.items():
        incorrect_count = outcomes.count(False)
        recent_outcomes = outcomes[-3:]
        recent_accuracy = sum(recent_outcomes) / len(recent_outcomes)
        accuracy = sum(outcomes) / len(outcomes)
        adjusted_accuracy = 0.65 * accuracy + 0.35 * recent_accuracy
        trailing_mistakes = 0
        for outcome in reversed(outcomes):
            if outcome:
                break
            trailing_mistakes += 1

        if (
            adjusted_accuracy < 0.60
            or trailing_mistakes >= 2
            or (incorrect_count >= 2 and outcomes[-1] is False)
        ):
            status = "weak"
        elif adjusted_accuracy >= 0.80 and outcomes[-1] is True:
            status = "strong"
        else:
            status = "moderate"

        repeated_mistake_boost = (
            min(0.20, 0.05 * max(0, incorrect_count - 1))
            if outcomes[-1] is False
            else 0.0
        )
        profile[key] = {
            "name": labels[key],
            "status": status,
            "accuracy": round(accuracy, 4),
            "recent_accuracy": round(recent_accuracy, 4),
            "attempt_count": len(outcomes),
            "incorrect_count": incorrect_count,
            "priority": round(
                max(0.0, 1.0 - adjusted_accuracy + repeated_mistake_boost), 4
            ),
        }

    return profile


def build_concept_buckets(
    chunks: Sequence[dict[str, Any]],
    profile: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Group persisted source chunks by weakness, moderate mastery, or general review."""
    buckets: dict[str, dict[str, Any]] = {
        name: {"concepts": [], "chunks": []}
        for name in _BUCKET_WEIGHTS
    }

    for concept in sorted(
        profile.values(),
        key=lambda item: (-item["priority"], item["name"].casefold()),
    ):
        bucket_name = concept["status"] if concept["status"] in {"weak", "moderate"} else "general"
        buckets[bucket_name]["concepts"].append(concept["name"])

    for chunk in chunks:
        section = str(chunk.get("section_title") or "General").strip() or "General"
        concept = profile.get(section.casefold())
        bucket_name = (
            concept["status"]
            if concept is not None and concept["status"] in {"weak", "moderate"}
            else "general"
        )
        buckets[bucket_name]["chunks"].append(chunk)

    # Keep a non-overlapping general set when possible; use all topic evidence
    # only when every available chunk belongs to a weak/moderate concept.
    if not buckets["general"]["chunks"]:
        buckets["general"]["chunks"] = list(chunks)

    for bucket in buckets.values():
        bucket["chunks"].sort(
            key=lambda chunk: (
                -profile.get(
                    str(chunk.get("section_title") or "General").casefold(),
                    {},
                ).get("priority", 0.0),
                chunk.get("chunk_index", 0),
            )
        )

    return {
        name: bucket
        for name, bucket in buckets.items()
        if bucket["chunks"]
    }


def allocate_question_counts(
    question_count: int,
    available_buckets: Sequence[str],
) -> dict[str, int]:
    """Allocate a requested count by 60/25/15 weights using largest remainders."""
    if question_count <= 0 or not available_buckets:
        return {}

    weights = {
        name: _BUCKET_WEIGHTS[name]
        for name in available_buckets
        if name in _BUCKET_WEIGHTS
    }
    if not weights:
        return {}

    total_weight = sum(weights.values())
    exact = {
        name: question_count * weight / total_weight
        for name, weight in weights.items()
    }
    allocation = {name: int(value) for name, value in exact.items()}
    remainder = question_count - sum(allocation.values())
    order = sorted(
        weights,
        key=lambda name: (-(exact[name] - allocation[name]), list(_BUCKET_WEIGHTS).index(name)),
    )
    for name in order[:remainder]:
        allocation[name] += 1
    return allocation


def select_reusable_questions(
    questions: Sequence[Any],
    outcomes_by_question: dict[int, list[bool]],
    profile: dict[str, dict[str, Any]],
    section_by_chunk: dict[int, str],
    limit: int,
    allowed_question_types: set[str] | None = None,
) -> list[Any]:
    """Select grounded, previously missed questions that target non-mastered concepts."""
    if limit <= 0:
        return []

    questions_per_quiz: dict[Any, int] = defaultdict(int)
    for question in questions:
        quiz_id = getattr(question, "quiz_id", None)
        group_key = quiz_id if quiz_id is not None else ("question", question.id)
        questions_per_quiz[group_key] += 1

    candidates: list[tuple[tuple[int, int, float, int], Any, Any]] = []
    for question in questions:
        outcomes = outcomes_by_question.get(question.id, [])
        if (
            not outcomes
            or outcomes[-1] is not False
            or not question.grounding_validation_passed
            or not question.source_chunk_indices
        ):
            continue

        if allowed_question_types is not None:
            question_type = {
                "multiple_choice": "mcq",
                "true_false": "true_false",
                "short_answer": "short_answer",
            }.get(question.question_type)
            if question_type not in allowed_question_types:
                continue

        quiz_id = getattr(question, "quiz_id", None)
        group_key = quiz_id if quiz_id is not None else ("question", question.id)
        if questions_per_quiz[group_key] <= 1:
            continue

        weak_concept_count = 0
        concept_priority = 0.0
        for chunk_index in question.source_chunk_indices:
            section = section_by_chunk.get(chunk_index, "").casefold()
            concept = profile.get(section)
            if concept is not None and concept["status"] == "weak":
                weak_concept_count += 1
                concept_priority = max(concept_priority, concept["priority"])
        if weak_concept_count == 0:
            continue

        candidates.append(
            (
                (
                    concept_priority,
                    outcomes.count(False),
                    weak_concept_count,
                    -question.id,
                ),
                question,
                group_key,
            )
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[Any] = []
    selected_per_quiz: dict[Any, int] = defaultdict(int)
    for _, question, group_key in candidates:
        if selected_per_quiz[group_key] >= questions_per_quiz[group_key] - 1:
            continue
        selected.append(question)
        selected_per_quiz[group_key] += 1
        if len(selected) == limit:
            break
    return selected


def adjusted_generated_counts(
    allocated_counts: dict[str, int],
    reused_weak_count: int,
) -> dict[str, int]:
    """Reserve weak-bucket slots already filled by reused review questions."""
    adjusted = dict(allocated_counts)
    if "weak" in adjusted:
        adjusted["weak"] = max(0, adjusted["weak"] - reused_weak_count)
    return adjusted
