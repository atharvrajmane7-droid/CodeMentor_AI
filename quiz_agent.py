"""Authorized Quiz Agent for CodeMentor AI.

Reads student memories strictly through the `quiz_agent` read-only permission
scope to generate targeted diagnostic mini-quizzes on weak topics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from ai_tutor import _call_gemini, get_ai_mode
from memory_service import MemoryPermissionError, retrieve_relevant_memories

_QUIZ_BANK: dict[str, dict[str, Any]] = {
    "Loops": {
        "topic": "Loops",
        "question": "What does `list(range(1, 5))` produce in Python?",
        "options": ["[1, 2, 3, 4, 5]", "[1, 2, 3, 4]", "[0, 1, 2, 3, 4]", "[1, 2, 3]"],
        "answer_index": 1,
        "explanation": "`range(start, stop)` includes `start` (1) and stops before `stop` (5), giving `[1, 2, 3, 4]`.",
    },
    "Lists": {
        "topic": "Lists",
        "question": "What is `x` after running `nums = [3, 1, 2]; x = nums.sort()`?",
        "options": ["[1, 2, 3]", "[3, 1, 2]", "None", "TypeError"],
        "answer_index": 2,
        "explanation": "`.sort()` sorts the list in place and returns `None`.",
    },
    "Dictionaries": {
        "topic": "Dictionaries",
        "question": "Which expression safely returns `0` if `'score'` is missing from `d`?",
        "options": ["d['score']", "d.get('score', 0)", "d.find('score', 0)", "d.has('score')"],
        "answer_index": 1,
        "explanation": "`dict.get(key, default)` avoids `KeyError` and returns the default when the key is absent.",
    },
    "Functions": {
        "topic": "Functions",
        "question": "What does a Python function return if it reaches the end without a `return` statement?",
        "options": ["0", "''", "False", "None"],
        "answer_index": 3,
        "explanation": "Functions without an explicit `return` value implicitly return `None`.",
    },
    "Data types": {
        "topic": "Data types",
        "question": "What is the type of `x` after `x = input('Age: ')` when the user types `20`?",
        "options": ["int", "float", "str", "bool"],
        "answer_index": 2,
        "explanation": "`input()` always returns a `str`; convert it with `int(x)` before doing math.",
    },
    "If-else": {
        "topic": "If-else",
        "question": "Why does `if x == 1 or 2:` always evaluate as truthy in Python?",
        "options": [
            "`or` has higher precedence than `==`",
            "It parses as `(x == 1) or (2)`, and `2` is truthy",
            "`==` cannot be used with `or`",
            "Python requires parentheses around `1 or 2`",
        ],
        "answer_index": 1,
        "explanation": "Non-zero integers like `2` are truthy. Write `if x == 1 or x == 2:` or `if x in (1, 2):`.",
    },
}


class AuthorizedQuizAgent:
    """Quiz Agent with read-only, student-scoped access to persistent learning memory."""

    agent_name: str = "quiz_agent"

    def __init__(self, *, token_budget: int = 200) -> None:
        self.token_budget = token_budget

    def generate_targeted_quiz(
        self,
        student_id: int,
        *,
        acting_student_id: int | None = None,
        agent_name_override: str | None = None,
        model_callable: Callable[[str], str] | None = None,
        db_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Fetch student memories under `quiz_agent` scope and build a targeted quiz."""
        effective_agent = agent_name_override or self.agent_name
        mem_result = retrieve_relevant_memories(
            student_id,
            query_text="weakness mistake_pattern quiz",
            token_budget=self.token_budget,
            agent_name=effective_agent,
            acting_student_id=acting_student_id,
            db_path=db_path,
        )
        memories = mem_result["memories"]
        target_mem = next(
            (m for m in memories if m.get("memory_type") in ("weakness", "mistake_pattern")),
            memories[0] if memories else None,
        )
        target_topic = target_mem["topic"] if target_mem else "Loops"

        if model_callable is not None or get_ai_mode() == "gemini":
            prompt = (
                "Create ONE multiple-choice Python quiz question as strict JSON: "
                '{"topic": "...", "question": "...", "options": ["a","b","c","d"], '
                '"answer_index": 0, "explanation": "..."}.\n'
                f"Target topic: {target_topic}\n"
                f"Student memory context:\n{mem_result['formatted_context'] or 'No prior weaknesses recorded.'}"
            )
            try:
                raw = model_callable(prompt) if model_callable is not None else _call_gemini(prompt)
                if raw:
                    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                    data = json.loads(cleaned)
                    if (
                        isinstance(data, dict)
                        and isinstance(data.get("question"), str)
                        and isinstance(data.get("options"), list)
                        and len(data["options"]) >= 2
                        and isinstance(data.get("answer_index"), int)
                    ):
                        data["based_on_memory"] = target_mem["summary"] if target_mem else ""
                        data["tokens_used"] = mem_result["tokens_used"]
                        return data
            except Exception:
                pass

        quiz = dict(_QUIZ_BANK.get(target_topic, _QUIZ_BANK["Loops"]))
        quiz["based_on_memory"] = target_mem["summary"] if target_mem else ""
        quiz["tokens_used"] = mem_result["tokens_used"]
        return quiz


def request_quiz_for_student(
    student_id: int,
    *,
    agent_name: str = "quiz_agent",
    acting_student_id: int | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Public helper that enforces agent authorization before generating a quiz."""
    agent = AuthorizedQuizAgent()
    return agent.generate_targeted_quiz(
        student_id,
        acting_student_id=acting_student_id,
        agent_name_override=agent_name,
        db_path=db_path,
    )
