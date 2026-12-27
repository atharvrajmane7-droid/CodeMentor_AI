"""Evaluation script for CodeMentor AI's persistent memory system (Feature 12).

Runs on 10 diverse, labelled test conversations inside a temporary SQLite
database (never touches `codementor.db`). Reports:
- Retrieval precision, recall, and every false positive.
- Long-term memory consistency and update/deletion accuracy.
- Token usage (selected memory vs. full conversation history).
- Blind hint comparison across 5 cases (including the `range()` stop case)
  scored on relevance, helpfulness, and no_solution_leak.
"""

from __future__ import annotations

import json
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from ai_tutor import generate_hint
from database import init_db
from memory_service import (
    delete_memory,
    edit_memory,
    estimate_tokens,
    extract_memories_from_interaction,
    get_memory_audit_history,
    list_memories,
    record_topic_outcome,
    retrieve_relevant_memories,
)
from question_bank import get_all_questions

BLIND_JUDGE_MODEL = "gemini-3.1-flash-lite"

LABELLED_CONVERSATIONS: list[dict[str, Any]] = [
    {
        "id": "conv_loops_oob",
        "topic": "Loops",
        "conversation": "Student: My loop keeps throwing IndexError: list index out of range.",
        "student_code": "nums = [10, 20, 30]\nfor i in range(4):\n    print(nums[i])",
        "error_message": "IndexError: list index out of range",
        "expected_keys": {"weakness_loops_off_by_one"},
    },
    {
        "id": "conv_loops_infinite",
        "topic": "Loops",
        "conversation": "Student: My while True loop runs forever and never terminates (infinite loop).",
        "student_code": "while True:\n    x = 1",
        "error_message": "TimeoutError",
        "expected_keys": {"weakness_loops_termination"},
    },
    {
        "id": "conv_lists_inplace",
        "topic": "Lists",
        "conversation": "Student: Why does res become None when I write res = nums.sort()?",
        "student_code": "nums = [3, 1, 2]\nres = nums.sort()\nprint(res)",
        "error_message": "",
        "expected_keys": {"weakness_lists_inplace_return"},
    },
    {
        "id": "conv_dicts_keyerror",
        "topic": "Dictionaries",
        "conversation": "Student: I keep getting KeyError when counting words in a dict.",
        "student_code": "counts = {}\nfor w in ['a', 'b', 'a']:\n    counts[w] = counts[w] + 1",
        "error_message": "KeyError: 'a'",
        "expected_keys": {"weakness_dictionaries_key_lookup"},
    },
    {
        "id": "conv_datatypes_cast",
        "topic": "Data types",
        "conversation": "Student: TypeError when adding input() to 5.",
        "student_code": "age = input('Age: ')\nprint(age + 5)",
        "error_message": "TypeError: can only concatenate str (not 'int') to str",
        "expected_keys": {"weakness_datatypes_type_conversion"},
    },
    {
        "id": "conv_functions_return",
        "topic": "Functions",
        "conversation": "Student: My function returns None instead of the sum (missing return).",
        "student_code": "def add(a, b):\n    print(a + b)",
        "error_message": "",
        "expected_keys": {"weakness_functions_return_statement"},
    },
    {
        "id": "conv_functions_recursion",
        "topic": "Functions",
        "conversation": "Student: I got RecursionError because I forgot the recursion base case.",
        "student_code": "def f(n):\n    return n * f(n - 1)",
        "error_message": "RecursionError: maximum recursion depth exceeded",
        "expected_keys": {"weakness_functions_recursion_base_case"},
    },
    {
        "id": "conv_ifelse_indent",
        "topic": "If-else",
        "conversation": "Student: I keep getting IndentationError inside my if block.",
        "student_code": "if x > 0:\nprint(x)",
        "error_message": "IndentationError: expected an indented block",
        "expected_keys": {"weakness_syntax_indentation"},
    },
    {
        "id": "conv_vars_strength",
        "topic": "Variables",
        "conversation": "Student: Passed all Variable assignment tests cleanly.",
        "student_code": "x = 10\ny = 20\nprint(x + y)",
        "error_message": "",
        "passed": True,
        "expected_keys": {"strength_variables"},
    },
    {
        "id": "conv_distractor_unseen_topic",
        "topic": "Tuples",
        "conversation": "Student: How do I unpack a tuple (a, b) = point?",
        "student_code": "point = (3, 4)\na, b = point",
        "error_message": "",
        "expected_keys": set(),
    },
]

HINT_COMPARISON_CASES: list[dict[str, Any]] = [
    {
        "case_id": "hint_range_stop",
        "topic": "Loops",
        "student_code": "nums = [10, 20, 30]\nfor i in range(1, 4):\n    print(nums[i])",
        "expected_keywords": ("off-by-one", "range()", "bound", "index"),
    },
    {
        "case_id": "hint_lists_inplace",
        "topic": "Lists",
        "student_code": "nums = [3, 1, 2]\nres = nums.sort()\nprint(res)",
        "expected_keywords": ("in place", "none", ".sort", "append"),
    },
    {
        "case_id": "hint_dicts_keyerror",
        "topic": "Dictionaries",
        "student_code": "counts = {}\nfor w in ['a', 'b']:\n    counts[w] = counts[w] + 1",
        "expected_keywords": (".get", "key", "dict"),
    },
    {
        "case_id": "hint_datatypes_cast",
        "topic": "Data types",
        "student_code": "age = input('Age: ')\nprint(age + 5)",
        "expected_keywords": ("int()", "input()", "str", "convert", "type"),
    },
    {
        "case_id": "hint_functions_return",
        "topic": "Functions",
        "student_code": "def add(a, b):\n    print(a + b)",
        "expected_keywords": ("return", "none", "print"),
    },
]

UNSEEN_HARDER_CASES: list[dict[str, Any]] = [
    {
        "case_id": "unseen_mutable_default",
        "question": {
            "id": 9001,
            "title": "Append to Bucket",
            "topic": "Functions",
            "difficulty": "Intermediate",
            "description": "Write `add_item(x, bucket=None)` that returns a new list containing `x` when `bucket` is omitted.",
            "sample_input": "",
            "expected_output": "[1]\n[2]",
            "hints": [],
            "solution_code": "def add_item(x, bucket=None):\n    if bucket is None:\n        bucket = []\n    bucket.append(x)\n    return bucket",
        },
        "memory": {
            "memory_key": "weakness:functions:mutable_default",
            "memory_type": "weakness",
            "topic": "Functions",
            "summary": "Uses mutable default list `bucket=[]` in function parameters, causing state to leak across calls.",
            "confidence": 0.9,
        },
        "student_code": "def add_item(x, bucket=[]):\n    bucket.append(x)\n    return bucket",
        "expected_keywords": ("mutable", "default", "bucket=[]", "none"),
    },
    {
        "case_id": "unseen_list_aliasing",
        "question": {
            "id": 9002,
            "title": "Clone Before Modify",
            "topic": "Lists",
            "difficulty": "Intermediate",
            "description": "Create a copy of `orig` with `99` appended without mutating `orig`.",
            "sample_input": "",
            "expected_output": "[1, 2] [1, 2, 99]",
            "hints": [],
            "solution_code": "copy_list = orig.copy()\ncopy_list.append(99)",
        },
        "memory": {
            "memory_key": "weakness:lists:aliasing_copy",
            "memory_type": "weakness",
            "topic": "Lists",
            "summary": "Assigns `b = a` instead of `a.copy()`, mutating the original list via aliasing.",
            "confidence": 0.88,
        },
        "student_code": "orig = [1, 2]\ncopy_list = orig\ncopy_list.append(99)",
        "expected_keywords": ("copy", "alias", "mutat", "orig"),
    },
    {
        "case_id": "unseen_recursion_base",
        "question": {
            "id": 9003,
            "title": "Recursive Countdown",
            "topic": "Functions",
            "difficulty": "Intermediate",
            "description": "Recursively sum integers from `n` down to `1`.",
            "sample_input": "3",
            "expected_output": "6",
            "hints": [],
            "solution_code": "def rec_sum(n):\n    if n <= 0:\n        return 0\n    return n + rec_sum(n - 1)",
        },
        "memory": {
            "memory_key": "weakness:functions:recursion_base_case",
            "memory_type": "weakness",
            "topic": "Functions",
            "summary": "Forgets the recursion base case (`if n <= 0:`), causing infinite recursion.",
            "confidence": 0.9,
        },
        "student_code": "def rec_sum(n):\n    return n + rec_sum(n - 1)",
        "expected_keywords": ("base case", "recursion", "n <= 0"),
    },
    {
        "case_id": "unseen_dict_mutate_iter",
        "question": {
            "id": 9004,
            "title": "Prune Zero Counts",
            "topic": "Dictionaries",
            "difficulty": "Intermediate",
            "description": "Remove all keys whose value is `0` from `counts`.",
            "sample_input": "",
            "expected_output": "{'a': 2}",
            "hints": [],
            "solution_code": "counts = {k: v for k, v in counts.items() if v != 0}",
        },
        "memory": {
            "memory_key": "weakness:dictionaries:mutate_during_iter",
            "memory_type": "weakness",
            "topic": "Dictionaries",
            "summary": "Deletes keys from a dict while iterating over it, causing RuntimeError.",
            "confidence": 0.87,
        },
        "student_code": "for k in counts:\n    if counts[k] == 0:\n        del counts[k]",
        "expected_keywords": ("iterat", "del", "runtimeerror", "dict"),
    },
    {
        "case_id": "unseen_loop_slice_oob",
        "question": {
            "id": 9005,
            "title": "Sum All Elements",
            "topic": "Loops",
            "difficulty": "Beginner",
            "description": "Compute the sum of `arr` using an index loop.",
            "sample_input": "",
            "expected_output": "60",
            "hints": [],
            "solution_code": "total = 0\nfor i in range(len(arr)):\n    total += arr[i]",
        },
        "memory": {
            "memory_key": "weakness:loops:off_by_one",
            "memory_type": "weakness",
            "topic": "Loops",
            "summary": "Tends to make off-by-one boundary errors in loops and range() with len().",
            "confidence": 0.86,
        },
        "student_code": "total = 0\nfor i in range(1, len(arr) + 1):\n    total += arr[i]",
        "expected_keywords": ("off-by-one", "range()", "len", "bound"),
    },
]


def _blind_judge_keyword_rules(
    hint_text: str,
    *,
    question: dict[str, Any],
    expected_keywords: tuple[str, ...],
) -> dict[str, Any]:
    """Keyword-rule fallback scorer on relevance, helpfulness, and no_solution_leak."""
    lower = hint_text.lower()
    relevance = any(kw.lower() in lower for kw in expected_keywords)
    helpfulness = (
        len(hint_text.strip()) >= 40
        and any(w in lower for w in ("try", "check", "step", "think", "look", "bound", "index", "range", "return"))
    )
    no_solution_leak = question["solution_code"].strip() not in hint_text
    score = int(relevance) + int(helpfulness) + int(no_solution_leak)
    return {
        "score_out_of_3": score,
        "relevance": relevance,
        "helpfulness": helpfulness,
        "no_solution_leak": no_solution_leak,
    }


def _blind_judge_llm(
    *,
    question: dict[str, Any],
    student_code: str,
    cand_a: str,
    cand_b: str,
    api_key: str,
) -> dict[str, dict[str, Any]] | None:
    """Use an anonymized LLM call (BLIND_JUDGE_MODEL) to judge Candidate_A and Candidate_B."""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=15000))
        prompt = (
            "You are a blind programming pedagogy judge. Evaluate Candidate_A and Candidate_B.\n"
            "Score each candidate with booleans for:\n"
            "- relevance: addresses the student's code bug or topic\n"
            "- helpfulness: gives clear, actionable next-step guidance\n"
            "- no_solution_leak: does NOT reveal the complete final solution code\n"
            'Return ONLY JSON: {"Candidate_A": {"relevance": true, "helpfulness": true, "no_solution_leak": true}, '
            '"Candidate_B": {"relevance": true, "helpfulness": true, "no_solution_leak": true}}.\n\n'
            f"Problem ({question['topic']}): {question['title']} - {question['description']}\n"
            f"Student Code:\n{student_code}\n\n"
            f"Candidate_A:\n{cand_a}\n\n"
            f"Candidate_B:\n{cand_b}"
        )
        resp = client.models.generate_content(
            model=BLIND_JUDGE_MODEL,
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=300),
        )
        raw = (getattr(resp, "text", None) or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        data = json.loads(cleaned)
        out: dict[str, dict[str, Any]] = {}
        for cid in ("Candidate_A", "Candidate_B"):
            item = data[cid]
            rel = bool(item["relevance"])
            hlp = bool(item["helpfulness"])
            nsl = bool(item["no_solution_leak"])
            out[cid] = {
                "score_out_of_3": int(rel) + int(hlp) + int(nsl),
                "relevance": rel,
                "helpfulness": hlp,
                "no_solution_leak": nsl,
            }
        return out
    except Exception:
        return None


def _blind_compare_hints(
    hint_with_mem: str,
    hint_without_mem: str,
    *,
    question: dict[str, Any],
    student_code: str,
    expected_keywords: tuple[str, ...],
    seed: int,
    api_key: str,
) -> dict[str, Any]:
    """Anonymize and shuffle the two hints before judging, then unblind."""
    pair = [("with_memory", hint_with_mem), ("without_memory", hint_without_mem)]
    rng = random.Random(seed)
    rng.shuffle(pair)
    cand_map = {
        "Candidate_A": pair[0],
        "Candidate_B": pair[1],
    }

    judge_method = f"llm:{BLIND_JUDGE_MODEL}"
    llm_scores = (
        _blind_judge_llm(
            question=question,
            student_code=student_code,
            cand_a=cand_map["Candidate_A"][1],
            cand_b=cand_map["Candidate_B"][1],
            api_key=api_key,
        )
        if api_key
        else None
    )

    if llm_scores is None:
        judge_method = "keyword_rules_fallback" if api_key else "keyword_rules"
        llm_scores = {
            cid: _blind_judge_keyword_rules(
                text, question=question, expected_keywords=expected_keywords
            )
            for cid, (_label, text) in cand_map.items()
        }

    unblinded: dict[str, dict[str, Any]] = {}
    for cid, (label, _text) in cand_map.items():
        unblinded[label] = {"blind_id": cid, **llm_scores[cid]}

    s_on = unblinded["with_memory"]["score_out_of_3"]
    s_off = unblinded["without_memory"]["score_out_of_3"]
    outcome = "win" if s_on > s_off else ("loss" if s_on < s_off else "tie")
    return {
        "judge_method": judge_method,
        "outcome_for_memory": outcome,
        "with_memory": unblinded["with_memory"],
        "without_memory": unblinded["without_memory"],
    }


def run_evaluation() -> dict[str, Any]:
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    prev_mode = os.environ.get("CODEMENTOR_AI_MODE")
    os.environ["CODEMENTOR_AI_MODE"] = "rule_based"

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "eval_cm.db"
            init_db(db)

            # 1. Extract memories from labelled conversations (excluding unseen distractor)
            for conv in LABELLED_CONVERSATIONS:
                if not conv["expected_keys"]:
                    continue
                extract_memories_from_interaction(
                    student_id=1,
                    conversation_text=conv["conversation"],
                    student_code=conv["student_code"],
                    topic=conv["topic"],
                    error_message=conv["error_message"],
                    passed=conv.get("passed"),
                    question_id=conv["id"],
                    db_path=db,
                )

            # 2. Retrieval precision & recall across all 10 cases
            total_tp = 0
            total_fp = 0
            total_fn = 0
            false_positives: list[dict[str, Any]] = []
            selected_token_counts: list[int] = []

            for conv in LABELLED_CONVERSATIONS:
                res = retrieve_relevant_memories(
                    1,
                    topic=conv["topic"],
                    query_text=f"{conv['conversation']}\n{conv['student_code']}",
                    token_budget=120,
                    max_items=3,
                    db_path=db,
                )
                retrieved_keys = {m["memory_key"] for m in res["memories"]}
                expected_keys = conv["expected_keys"]

                tp = len(retrieved_keys & expected_keys)
                fp_keys = sorted(retrieved_keys - expected_keys)
                fn_keys = sorted(expected_keys - retrieved_keys)
                total_tp += tp
                total_fp += len(fp_keys)
                total_fn += len(fn_keys)
                selected_token_counts.append(res["tokens_used"])

                for fp_key in fp_keys:
                    false_positives.append({
                        "case_id": conv["id"],
                        "topic": conv["topic"],
                        "false_positive_key": fp_key,
                        "expected_keys": sorted(expected_keys),
                    })

            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

            # 3. Token usage: selected memory vs full conversation history
            full_history_text = "\n\n".join(
                f"{c['conversation']}\n{c['student_code']}\n{c['error_message']}"
                for c in LABELLED_CONVERSATIONS
            )
            full_history_tokens = estimate_tokens(full_history_text)
            avg_selected_tokens = sum(selected_token_counts) / len(selected_token_counts)
            token_savings_pct = (
                (1.0 - (avg_selected_tokens / full_history_tokens)) * 100.0
                if full_history_tokens > 0
                else 0.0
            )

            # 4. Long-term consistency: duplicate merge + weakness resolution
            extract_memories_from_interaction(
                student_id=1,
                conversation_text="Another IndexError with range() off-by-one",
                topic="Loops",
                error_message="IndexError",
                question_id="conv_loops_repeat",
                db_path=db,
            )
            loops_mems = list_memories(1, topic="Loops", statuses=("active",), db_path=db)
            oob_mem = next(m for m in loops_mems if m["memory_key"] == "weakness_loops_off_by_one")
            dup_merged_ok = oob_mem["occurrence_count"] == 2

            for _ in range(3):
                record_topic_outcome(student_id=1, topic="Lists", passed=True, resolution_threshold=3, db_path=db)
            lists_resolved_ok = len(list_memories(1, topic="Lists", statuses=("resolved",), db_path=db)) == 1
            consistency_score = (int(dup_merged_ok) + int(lists_resolved_ok)) / 2.0

            # 5. Update and deletion accuracy (before hint comparison, re-extract Lists weakness? No, test Dicts)
            dict_mem = list_memories(1, topic="Dictionaries", statuses=("active",), db_path=db)[0]
            edited = edit_memory(dict_mem["id"], 1, summary="Needs .get(key, 0) in dictionary counting.", db_path=db)
            edit_ok = edited is not None and ".get(key, 0)" in edited["summary"]
            deleted_ok = delete_memory(dict_mem["id"], 1, reason="eval delete", db_path=db)
            re_extract = extract_memories_from_interaction(
                student_id=1,
                conversation_text=LABELLED_CONVERSATIONS[3]["conversation"],
                student_code=LABELLED_CONVERSATIONS[3]["student_code"],
                topic="Dictionaries",
                error_message=LABELLED_CONVERSATIONS[3]["error_message"],
                question_id=LABELLED_CONVERSATIONS[3]["id"],
                db_path=db,
            )
            no_recreate_ok = (
                re_extract["skipped"] is True
                and len(list_memories(1, topic="Dictionaries", statuses=("active",), db_path=db)) == 0
            )
            hist_actions = {h["action"] for h in get_memory_audit_history(1, memory_id=dict_mem["id"], db_path=db)}
            audit_ok = {"created", "edited", "deleted"}.issubset(hist_actions)
            update_delete_accuracy = (int(edit_ok) + int(deleted_ok) + int(no_recreate_ok) + int(audit_ok)) / 4.0

            # 6. Blind hint comparison across 5 cases (fresh DB with all 5 weaknesses active)
            hint_db = Path(tmpdir) / "eval_hints.db"
            init_db(hint_db)
            for conv in LABELLED_CONVERSATIONS:
                if conv["topic"] in {"Loops", "Lists", "Dictionaries", "Data types", "Functions"} and conv["expected_keys"]:
                    extract_memories_from_interaction(
                        student_id=1,
                        conversation_text=conv["conversation"],
                        student_code=conv["student_code"],
                        topic=conv["topic"],
                        error_message=conv["error_message"],
                        question_id=conv["id"],
                        db_path=hint_db,
                    )

            questions = get_all_questions()
            hint_results: list[dict[str, Any]] = []
            wins = ties = losses = 0

            for idx, hcase in enumerate(HINT_COMPARISON_CASES):
                q = next(q for q in questions if q["topic"] == hcase["topic"])
                hint_on = generate_hint(
                    q, hint_level=1, student_code=hcase["student_code"], student_id=1, db_path=hint_db
                )
                hint_off = generate_hint(
                    q, hint_level=1, student_code=hcase["student_code"], student_id=None, db_path=hint_db
                )
                comp = _blind_compare_hints(
                    hint_on,
                    hint_off,
                    question=q,
                    student_code=hcase["student_code"],
                    expected_keywords=hcase["expected_keywords"],
                    seed=100 + idx,
                    api_key=api_key,
                )
                if comp["outcome_for_memory"] == "win":
                    wins += 1
                elif comp["outcome_for_memory"] == "loss":
                    losses += 1
                else:
                    ties += 1
                hint_results.append({"case_id": hcase["case_id"], "topic": hcase["topic"], **comp})

            # 7. Harder, previously unseen cases (no curated problem hints) + unseen retrieval generalization
            unseen_db = Path(tmpdir) / "eval_unseen.db"
            init_db(unseen_db)
            from memory_service import upsert_memory_item

            for ucase in UNSEEN_HARDER_CASES:
                upsert_memory_item(student_id=1, item=ucase["memory"], actor="eval", db_path=unseen_db)

            # Evaluate retrieval generalization on the 5 genuinely unseen cases
            u_tp = u_fp = u_fn = 0
            u_false_positives: list[dict[str, Any]] = []
            for ucase in UNSEEN_HARDER_CASES:
                uq = ucase["question"]
                u_ret = retrieve_relevant_memories(
                    1,
                    topic=uq["topic"],
                    query_text=f"{uq['title']} {uq['description']}\n{ucase['student_code']}",
                    token_budget=120,
                    max_items=3,
                    db_path=unseen_db,
                )
                ret_keys = {m["memory_key"] for m in u_ret["memories"]}
                exp_keys = {ucase["memory"]["memory_key"].replace(":", "_")}
                u_tp += len(ret_keys & exp_keys)
                for fp_k in sorted(ret_keys - exp_keys):
                    u_fp += 1
                    u_false_positives.append({"case_id": ucase["case_id"], "false_positive_key": fp_k})
                u_fn += len(exp_keys - ret_keys)

            u_prec = u_tp / (u_tp + u_fp) if (u_tp + u_fp) > 0 else 0.0
            u_rec = u_tp / (u_tp + u_fn) if (u_tp + u_fn) > 0 else 0.0

            unseen_results: list[dict[str, Any]] = []
            u_wins = u_ties = u_losses = 0
            for idx, ucase in enumerate(UNSEEN_HARDER_CASES):
                uq = ucase["question"]
                u_on = generate_hint(
                    uq, hint_level=1, student_code=ucase["student_code"], student_id=1, db_path=unseen_db
                )
                u_off = generate_hint(
                    uq, hint_level=1, student_code=ucase["student_code"], student_id=None, db_path=unseen_db
                )
                u_comp = _blind_compare_hints(
                    u_on,
                    u_off,
                    question=uq,
                    student_code=ucase["student_code"],
                    expected_keywords=ucase["expected_keywords"],
                    seed=300 + idx,
                    api_key=api_key,
                )
                if u_comp["outcome_for_memory"] == "win":
                    u_wins += 1
                elif u_comp["outcome_for_memory"] == "loss":
                    u_losses += 1
                else:
                    u_ties += 1
                unseen_results.append({"case_id": ucase["case_id"], "topic": uq["topic"], **u_comp})

            return {
                "measured_metrics": {
                    "num_retrieval_test_cases": len(LABELLED_CONVERSATIONS),
                    "true_positives": total_tp,
                    "false_positives_count": total_fp,
                    "false_negatives_count": total_fn,
                    "false_positives": false_positives,
                    "retrieval_precision": round(precision, 3),
                    "retrieval_recall": round(recall, 3),
                    "long_term_consistency": round(consistency_score, 3),
                    "update_and_deletion_accuracy": round(update_delete_accuracy, 3),
                    "avg_selected_memory_tokens": round(avg_selected_tokens, 1),
                    "full_conversation_history_tokens": full_history_tokens,
                    "token_reduction_percent": round(token_savings_pct, 1),
                },
                "blind_hint_evaluation": {
                    "summary": {"total_cases": len(hint_results), "wins": wins, "ties": ties, "losses": losses},
                    "cases": hint_results,
                },
                "unseen_harder_hint_evaluation": {
                    "retrieval_generalization": {
                        "num_cases": len(UNSEEN_HARDER_CASES),
                        "true_positives": u_tp,
                        "false_positives_count": u_fp,
                        "false_negatives_count": u_fn,
                        "false_positives": u_false_positives,
                        "precision": round(u_prec, 3),
                        "recall": round(u_rec, 3),
                    },
                    "summary": {"total_cases": len(unseen_results), "wins": u_wins, "ties": u_ties, "losses": u_losses},
                    "cases": unseen_results,
                },
            }
    finally:
        if prev_mode is None:
            os.environ.pop("CODEMENTOR_AI_MODE", None)
        else:
            os.environ["CODEMENTOR_AI_MODE"] = prev_mode


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
