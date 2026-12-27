# CodeMentor AI – Your Personal Adaptive Coding Tutor

CodeMentor AI is an interactive, beginner-friendly Python learning platform built with **Python**, **Streamlit**, **SQLite**, **Plotly**, **Pygments**, and **Python AST**.

Students solve programming challenges in an integrated code editor on the left while an adaptive AI Tutor guides them on the right using progressive hints, concept explanations, and static mistake detection—without immediately revealing complete solutions.

---

## Features

- **Dashboard**: Welcome banner, total attempted/solved questions, learning level, overall progress bar, strongest/weakest topics, Plotly mastery charts, recent activity feed, and personalized next question recommendation.
- **Learn Programming (Split-Screen Workspace)**:
  - **Left Workspace**: Problem statement, sample input/output, Python code editor, Pygments syntax-highlighted preview with line numbers, **Run Code**, **Submit Answer**, **Reset Code**, isolated execution output, line-numbered error reporting, and live **AST Mistake Detection**.
  - **Right AI Tutor**: Chat-style tutor, **Hint 1** (small clue), **Hint 2** (concept explanation), **Hint 3** (detailed direction), code review button, and solution guard (only reveals solutions when explicitly requested after an attempt).
- **Isolated Code Execution**: Runs student code in an isolated Python subprocess (`python -I -B`) with strict timeouts (preventing infinite loops from freezing the app) and AST safety checks blocking dangerous modules/calls.
- **Static AST Mistake Detection**: Detects indentation errors, undefined variables, assignment (`=`) vs. comparison (`==`), incorrect `or` conditions, invalid `range()` / `len()` loops, missing `return` statements, in-place list method assignments (`.append()`, `.sort()`), and unused variables.
- **Practice Questions Bank**: 42 original Python problems across 10 topics (`Variables`, `Data types`, `Operators`, `If-else`, `Loops`, `Strings`, `Lists`, `Tuples`, `Dictionaries`, `Functions`) and 3 difficulty levels (`Beginner`, `Intermediate`, `Advanced`).
- **My Progress & My Weaknesses**: Real SQLite-backed analytics showing topic mastery percentages, difficulty progress, submission logs, and targeted practice recommendations.
- **Profile & Settings**: Editable student profile, Dark/Light theme switcher, and safe progress reset.
- **Persistent Student Memory & Memory Manager**: Extracts schema-validated learning memories (weaknesses, mistake patterns, strengths, preferences), resolves weaknesses after 3 consecutive correct attempts, retrieves relevant memories within a token budget, and provides a UI to view, edit, delete (with tombstones & audit history), and export/import JSON.
- **Authorized Quiz Agent**: Generates targeted diagnostic quizzes using read-only, student-scoped memory access (`quiz_agent`), while blocking unauthorized agents and cross-student access.

---

## Technology Stack

- **Frontend / App Framework**: Streamlit
- **Database**: SQLite (`sqlite3`)
- **Static Analysis**: Python `ast`
- **Syntax Highlighting**: Pygments
- **Data Visualization**: Plotly & Pandas
- **Future AI Integration**: Google Gemini API (architecture ready via `ai_tutor.py` and `.env.example`)

---

## Project Structure

```text
CodeMentor_AI/
├── app.py                  # Main Streamlit entry point & sidebar navigation
├── database.py             # SQLite schema, persistence, and queries
├── ai_tutor.py             # Rule-based tutor engine & Gemini-ready interface
├── code_analyzer.py        # Python AST static mistake detector
├── code_executor.py        # Isolated subprocess code runner & test grader
├── question_bank.py        # 42 original Python questions + test cases + hints
├── progress_tracker.py     # Real-time dashboard metrics & recommendations
├── memory_service.py       # Persistent memory extraction, retrieval, permissions & JSON portability
├── quiz_agent.py           # Authorized read-only Quiz Agent
├── evaluate_memory.py      # Evaluation script on labelled conversations
├── demo_second_model.py    # Model-independent memory access demo
├── DEMO_SCRIPT.md          # 2-minute live demonstration script
├── requirements.txt        # Python dependencies
├── .env.example            # Future Gemini API configuration template
├── .gitignore
├── README.md
├── assets/
│   └── style.css           # Custom responsive & theme-aware CSS
├── pages/
│   ├── __init__.py
│   ├── dashboard.py
│   ├── learn.py
│   ├── practice.py
│   ├── progress.py
│   ├── weaknesses.py
│   ├── profile.py
│   ├── memory.py
│   └── settings.py
└── tests/
    ├── test_database.py
    ├── test_analyzer.py
    ├── test_question_bank.py
    ├── test_memory_system.py
    └── test_tutor.py
```

---

## Installation & Running

1. Navigate to the project folder:
   ```bash
   cd CodeMentor_AI
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the application:
   ```bash
   streamlit run app.py
   ```
4. Run the test suite:
   ```bash
   py -3.13 -m pytest -v
   ```
5. Run the memory evaluation script (uses temporary DB, never modifies `codementor.db`):
   ```bash
   py -3.13 evaluate_memory.py
   ```
6. Run the second-model demonstration:
   ```bash
   py -3.13 demo_second_model.py
   ```

---

## Persistent Memory Architecture & Evaluation

- **Storage (`database.py`)**: `student_memories`, `memory_history` (audit trail), `memory_tombstones` (prevents recreation of deleted memories), and `processed_memory_chats`.
- **Permissions (`memory_service.py`)**: Only authorized agents (`tutor_agent`, `quiz_agent`, `memory_manager`, `system`) can access memories within their allowed scopes, and all queries enforce strict `student_id` isolation.
- **Evaluation (`evaluate_memory.py`)**:
  - Retrieval: 0.9 precision and 1.0 recall on 10 cases used during tuning; 0.833 precision and 1.0 recall on 5 additional cases.
  - Hints: 0 wins, 5 ties on the original 5 cases; 2 wins, 3 ties on the 5 additional cases. These samples are too small to prove an improvement. (Rule-based `Hint 1` mode, blind judge `gemini-3.1-flash-lite`; does not evaluate Gemini-generated hints.)
  - Tests: The latest run passed 52/52, though the C/C++ test has failed intermittently on Windows with temp-file permission errors.
- **Second-Model Demo (`demo_second_model.py`)**:
  - Verified live with `gemini-3.5-flash-lite` (extraction & Hint 1) and `gemini-3.1-flash-lite` (model-switch Hint 1 & Authorized Quiz Agent).
- **Known Environment Note (Windows)**:
  - `tests/test_analyzer.py::test_multi_language_execution_and_grading` can intermittently fail on Windows (`Permission denied` / 10s timeout when `gcc`/`g++` writes `solution.exe` in `%TEMP%`).

---

## Gemini API Setup (Free Tier)

`ai_tutor.py` uses the official **Google Gen AI Python SDK** (`google-genai`) with the free-tier `gemini-3.5-flash-lite` model, and automatically falls back to the local rule-based + AST tutor if the key is missing, invalid, rate-limited, or offline.

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and paste your free-tier key from Google AI Studio:
   ```env
   CODEMENTOR_AI_MODE=gemini
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
3. Never commit `.env` or hardcode your API key in source files (`.env` is in `.gitignore`).
4. Launch the app (`streamlit run app.py`) and verify connectivity under **Settings → Test Gemini API Connection**.

---

## AI Coding Tools Used During Development

- Designed and implemented with AI-assisted full-stack engineering in Antigravity IDE.
