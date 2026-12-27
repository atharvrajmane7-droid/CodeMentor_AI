# CodeMentor AI – 2-Minute Demonstration Script

**Goal:** Demonstrate a student mistake, application restart persistence, personalized hint, memory portability (JSON export/import), and deletion with tombstone protection.

---

### 0:00 – 0:25 | Student Mistake & Memory Extraction
1. Open **AI Tutor** (`streamlit run app.py`) and select a `Loops` challenge.
2. Enter code with an off-by-one bug:
   ```python
   nums = [10, 20, 30]
   for i in range(4):
       print(nums[i])
   ```
3. Click **Submit** (observe `IndexError: list index out of range`).
4. Behind the scenes, `extract_memories_from_interaction()` extracts and validates `weakness_loops_off_by_one` into SQLite (`student_memories`) and logs `created` in `memory_history`.

### 0:25 – 0:50 | Application Restart Persistence
1. Stop the Streamlit server (`Ctrl+C`) and restart it (`streamlit run app.py`).
2. Open **Memory Manager** from the sidebar.
3. Show that `weakness_loops_off_by_one` is still present with its confidence score and occurrence count—proving cross-session SQLite persistence.

### 0:50 – 1:20 | Personalized Adaptive Hint
1. Return to **AI Tutor** on a `Loops` problem and click **Hint 1**.
2. Show the personalized hint referencing the student's recorded off-by-one weakness without revealing the complete solution.
3. Optionally open **Skill Assessment → Generate Targeted Quiz** to show the **Authorized Quiz Agent** (`quiz_agent` read-only scope) targeting `Loops`.

### 1:20 – 1:40 | Memory Portability (JSON Export & Import)
1. Open **Memory Manager → Portable JSON Export & Import**.
2. Click **Export Memories (JSON)** to download `codementor_memories_student_1.json`.
3. Upload the JSON file into **Import Memories (JSON)** and click **Import Uploaded JSON** to demonstrate schema-validated portability across databases/accounts.

### 1:40 – 2:00 | Deletion & Tombstone Protection
1. In **Memory Manager**, expand a memory and click **Delete Memory**.
2. Open **Change History (Audit Log)** to show the `created` and `deleted` entries.
3. Explain that `memory_tombstones` and `processed_memory_chats` ensure the deleted memory is never recreated from old chat transcripts.
