from __future__ import annotations

from typing import Any


_QUESTION_TYPE_TO_MODEL = {
    "mcq": "multiple_choice",
    "true_false": "true_false",
    "short_answer": "short_answer",
}

_QUESTION_TYPE_FROM_MODEL = {
    model_type: generated_type
    for generated_type, model_type in _QUESTION_TYPE_TO_MODEL.items()
}


def question_options_by_key(question: Any) -> dict[str, str]:
    raw_options = question.options or []
    option_map: dict[str, str] = {}
    for index, option in enumerate(raw_options):
        if isinstance(option, dict):
            key = str(option.get("key") or "").strip()
            text = str(option.get("text") or "").strip()
        else:
            key = chr(ord("A") + index)
            text = str(option).strip()
        if key and text:
            option_map[key] = text
    return option_map


def generated_question_values(question: dict[str, Any]) -> dict[str, Any]:
    generated_type = str(question.get("question_type") or "").strip().lower()
    model_type = _QUESTION_TYPE_TO_MODEL.get(generated_type)
    if model_type is None:
        raise ValueError(f"Unsupported generated question type: {generated_type!r}.")

    answer = str(question.get("correct_answer") or "").strip()
    raw_options = question.get("options") or []
    options: list[dict[str, str]] = []
    correct_option: str | None = None

    if generated_type == "mcq":
        for index, raw_option in enumerate(raw_options):
            text = str(raw_option).strip()
            key = chr(ord("A") + index)
            options.append({"key": key, "text": text})
            if text.casefold() == answer.casefold():
                correct_option = key
        if correct_option is None:
            raise ValueError("Generated MCQ answer does not match an option.")
    elif generated_type == "true_false":
        options = [
            {"key": "True", "text": "True"},
            {"key": "False", "text": "False"},
        ]
        if answer.casefold() not in {"true", "false"}:
            raise ValueError("Generated true/false answer is invalid.")
        correct_option = answer.capitalize()

    return {
        "question_type": model_type,
        "prompt": str(question.get("question") or "").strip(),
        "options": options,
        "correct_option": correct_option,
        "correct_answer": answer,
        "explanation": str(question.get("explanation") or "").strip() or None,
        "source_chunk_indices": sorted(
            {int(index) for index in question.get("source_chunk_indices", [])}
        ),
    }


def evaluator_question(question: Any) -> dict[str, Any]:
    question_type = _QUESTION_TYPE_FROM_MODEL.get(question.question_type)
    if question_type is None:
        raise ValueError(
            f"Unsupported stored question type: {question.question_type!r}."
        )
    options_by_key = question_options_by_key(question)
    correct_answer = question.correct_answer
    if not correct_answer and question.correct_option:
        correct_answer = options_by_key.get(
            question.correct_option,
            question.correct_option,
        )
    return {
        "question_id": str(question.id),
        "question_type": question_type,
        "question": question.prompt,
        "options": list(options_by_key.values()),
        "correct_answer": correct_answer or "",
        "explanation": question.explanation or "",
        "source_chunk_indices": list(question.source_chunk_indices or []),
        "points": 1.0,
    }


def resolve_submitted_option(question: Any, selected_option: str) -> str:
    options = question_options_by_key(question)
    if selected_option not in options:
        raise ValueError("selected_option must match an available option key.")
    return options[selected_option]
