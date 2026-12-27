"""Live two-model demonstration of model-independent persistent memory access.

Uses real Gemini API calls (`gemini-2.5-flash` and `gemini-2.5-flash-lite`)
with a temporary SQLite database (never touches `codementor.db` and never prints
API keys). If any live call fails or falls back to rules, it is reported.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

import ai_tutor
from database import init_db
from memory_service import extract_memories_from_interaction, retrieve_relevant_memories
from question_bank import get_all_questions
from quiz_agent import AuthorizedQuizAgent

MODEL_A = "gemini-3.5-flash-lite"
MODEL_B = "gemini-3.1-flash-lite"


def _make_live_gemini_callable(model_name: str, api_key: str):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def _call(prompt: str) -> str:
        resp = client.models.generate_content(
            model=model_name,
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
            config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=500),
        )
        text = (getattr(resp, "text", None) or "").strip()
        if not text:
            raise RuntimeError(f"Empty response from {model_name}")
        return text

    return _call


def main() -> None:
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GEMINI_API_KEY not found in .env; cannot run live API demo.")
        return

    os.environ["CODEMENTOR_AI_MODE"] = "gemini"
    call_model_a = _make_live_gemini_callable(MODEL_A, api_key)
    call_model_b = _make_live_gemini_callable(MODEL_B, api_key)

    with tempfile.TemporaryDirectory() as tmpdir:
        db = Path(tmpdir) / "live_two_model_demo.db"
        init_db(db)

        # 1. Live Extraction with Model A (gemini-2.5-flash)
        print(f"=== 1. LIVE EXTRACTION ({MODEL_A}) ===")
        extract_res = extract_memories_from_interaction(
            student_id=1,
            conversation_text=(
                "Student: Why did `for i in range(1, 5): print(i)` stop at 4 instead of 5? "
                "I always forget the stop bound in range()."
            ),
            student_code="for i in range(1, 5):\n    print(i)",
            topic="Loops",
            model_callable=call_model_a,
            model_name=MODEL_A,
            db_path=db,
        )
        print("Extraction result:", json.dumps(extract_res, indent=2))
        if extract_res.get("model_source") != MODEL_A:
            print(f"WARNING: Extraction fell back to {extract_res.get('model_source')}")

        # 2. Live Adaptive Hint with Model A (gemini-2.5-flash)
        q_loops = next(q for q in get_all_questions() if q["topic"] == "Loops")
        os.environ["GEMINI_MODEL"] = MODEL_A
        print(f"\n=== 2. LIVE HINT ({MODEL_A}) ===")
        hint_a = ai_tutor.generate_hint(
            q_loops,
            hint_level=1,
            student_code="for i in range(1, 5):\n    print(i)",
            student_id=1,
            db_path=db,
        )
        err_a = ai_tutor.get_last_ai_error()
        print("Model:", MODEL_A, "| Fallback error:", err_a or "None (live API succeeded)")
        print(hint_a)

        # 3. Switch to Model B (gemini-2.5-flash-lite) reading the SAME persistent memory
        print(f"\n=== 3. MODEL-SWITCH RETRIEVAL & HINT ({MODEL_B}) ===")
        ctx_b = retrieve_relevant_memories(1, topic="Loops", token_budget=150, db_path=db)
        print("Retrieved memory context:\n" + (ctx_b["formatted_context"] or "(none)"))

        os.environ["GEMINI_MODEL"] = MODEL_B
        hint_b = ai_tutor.generate_hint(
            q_loops,
            hint_level=1,
            student_code="for i in range(1, 5):\n    print(i)",
            student_id=1,
            db_path=db,
        )
        err_b = ai_tutor.get_last_ai_error()
        print("Model:", MODEL_B, "| Fallback error:", err_b or "None (live API succeeded)")
        print(hint_b)

        # 4. Live Authorized Quiz Agent using Model B (gemini-2.5-flash-lite)
        print(f"\n=== 4. LIVE AUTHORIZED QUIZ AGENT ({MODEL_B}) ===")
        try:
            quiz_b = AuthorizedQuizAgent(token_budget=150).generate_targeted_quiz(
                1,
                acting_student_id=1,
                model_callable=call_model_b,
                db_path=db,
            )
            print("Quiz output:", json.dumps(quiz_b, indent=2))
        except Exception as exc:
            print(f"Quiz Agent live call failed: {exc}")


if __name__ == "__main__":
    main()
