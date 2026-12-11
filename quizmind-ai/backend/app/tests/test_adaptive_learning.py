from __future__ import annotations

from types import SimpleNamespace

from app.services.quiz_service.adaptive_learning import (
    adjusted_generated_counts,
    allocate_question_counts,
    analyze_learning_progress,
    build_concept_buckets,
    select_reusable_questions,
)


def test_learning_profile_weights_recent_performance_and_repeated_mistakes() -> None:
    attempts = [
        {
            "answers": [
                {"is_correct": False, "source_chunk_indices": [0]},
                {"is_correct": True, "source_chunk_indices": [1]},
                {"is_correct": True, "source_chunk_indices": [2]},
            ]
        },
        {
            "answers": [
                {"is_correct": True, "source_chunk_indices": [1]},
                {"is_correct": True, "source_chunk_indices": [2]},
            ]
        },
        {
            "answers": [
                {"is_correct": False, "source_chunk_indices": [0]},
            ]
        },
        {
            "answers": [
                {"is_correct": False, "source_chunk_indices": [1]},
                {"is_correct": True, "source_chunk_indices": [2]},
            ]
        },
    ]

    profile = analyze_learning_progress(
        attempts,
        {0: "Normalization", 1: "Indexing", 2: "Joins"},
        "Database Systems",
    )

    assert profile["normalization"]["status"] == "weak"
    assert profile["normalization"]["incorrect_count"] == 2
    assert profile["indexing"]["status"] == "moderate"
    assert profile["joins"]["status"] == "strong"

    improved_profile = analyze_learning_progress(
        attempts
        + [
            {
                "answers": [
                    {"is_correct": True, "source_chunk_indices": [0]},
                    {"is_correct": True, "source_chunk_indices": [0]},
                    {"is_correct": True, "source_chunk_indices": [0]},
                ]
            }
        ],
        {0: "Normalization", 1: "Indexing", 2: "Joins"},
        "Database Systems",
    )
    assert improved_profile["normalization"]["status"] == "moderate"


def test_adaptive_question_allocation_and_reuse_reserve() -> None:
    chunks = [
        {"chunk_index": 0, "section_title": "Weak"},
        {"chunk_index": 1, "section_title": "Moderate"},
        {"chunk_index": 2, "section_title": "Strong"},
    ]
    profile = {
        "weak": {"name": "Weak", "status": "weak", "priority": 0.9},
        "moderate": {"name": "Moderate", "status": "moderate", "priority": 0.4},
        "strong": {"name": "Strong", "status": "strong", "priority": 0.1},
    }

    buckets = build_concept_buckets(chunks, profile)
    allocated = allocate_question_counts(10, list(buckets))
    adjusted = adjusted_generated_counts(allocated, reused_weak_count=1)

    assert allocated == {"weak": 6, "moderate": 3, "general": 1}
    assert adjusted == {"weak": 5, "moderate": 3, "general": 1}
    assert sum(adjusted.values()) + 1 == 10


def test_only_missed_grounded_nonmastered_questions_are_reused() -> None:
    questions = [
        SimpleNamespace(
            id=1,
            quiz_id=10,
            question_type="multiple_choice",
            source_chunk_indices=[0],
            grounding_validation_passed=True,
        ),
        SimpleNamespace(
            id=2,
            quiz_id=10,
            question_type="multiple_choice",
            source_chunk_indices=[1],
            grounding_validation_passed=True,
        ),
        SimpleNamespace(
            id=3,
            quiz_id=11,
            question_type="multiple_choice",
            source_chunk_indices=[0],
            grounding_validation_passed=False,
        ),
        SimpleNamespace(
            id=4,
            quiz_id=12,
            question_type="multiple_choice",
            source_chunk_indices=[0],
            grounding_validation_passed=True,
        ),
    ]
    profile = {
        "weak": {"name": "Weak", "status": "weak", "priority": 0.9},
        "strong": {"name": "Strong", "status": "strong", "priority": 0.1},
    }

    selected = select_reusable_questions(
        questions,
        {1: [False, False], 2: [False], 3: [False], 4: [False]},
        profile,
        {0: "Weak", 1: "Strong"},
        limit=2,
    )

    assert [question.id for question in selected] == [1]

    filtered = select_reusable_questions(
        questions,
        {1: [False, False], 2: [False], 3: [False], 4: [False]},
        profile,
        {0: "Weak", 1: "Strong"},
        limit=2,
        allowed_question_types={"true_false"},
    )
    assert filtered == []
