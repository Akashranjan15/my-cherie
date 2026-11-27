import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import agent_loop, api, config, grounding, memory as cherie_memory


def make_jobbot_fixture(root: Path):
    pkg = root / "jobbot"
    sources = pkg / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sources / "__init__.py").write_text(
        '''import logging
log = logging.getLogger("jobbot.sources")

def fetch_all(cfg):
    seen_urls = set()
    deduped = []
    return deduped, []
''',
        encoding="utf-8",
    )
    (pkg / "db.py").write_text(
        '''import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  fingerprint TEXT NOT NULL,
  title TEXT,
  status TEXT DEFAULT 'new'
);
"""

class JobDB:
    def __init__(self, path):
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)

    def upsert_many(self, jobs):
        self.conn.executemany(
            "INSERT INTO jobs (id, fingerprint, title) VALUES (?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET title = excluded.title",
            [(j.id, j.fingerprint, j.title) for j in jobs],
        )
        self.conn.commit()
        return len(jobs), len(jobs)

    def find(self, query, limit=20):
        like = f"%{query.lower()}%"
        return self.conn.execute(
            "SELECT * FROM jobs WHERE lower(title) LIKE ? LIMIT ?",
            (like, limit),
        ).fetchall()

    def set_status(self, job_id, status):
        cur = self.conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))
        self.conn.commit()
        return cur.rowcount > 0
''',
        encoding="utf-8",
    )
    (pkg / "http.py").write_text(
        '''import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def build_session():
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session
''',
        encoding="utf-8",
    )
    (pkg / "main.py").write_text(
        '''import logging

def cmd_run(args):
    logging.info("running")
    return 0

def main(argv=None):
    return 0
''',
        encoding="utf-8",
    )
    (pkg / "tailor.py").write_text(
        '''def build_resume_prompt(job, resume_md):
    return f"{job['title']}\\n{resume_md}"
''',
        encoding="utf-8",
    )
    (pkg / "telegram.py").write_text(
        '''def build_keyboard(job_id):
    return {"inline_keyboard": []}
''',
        encoding="utf-8",
    )
    (sources / "linkedin.py").write_text(
        '''API = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"

def fetch(cfg):
    return []
''',
        encoding="utf-8",
    )


class GroundingVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_jobbot_fixture(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rejects_invented_symbols_and_fabricated_snippets(self):
        hallucinated = """# Bug Analysis Report

## Critical Bugs

### 1. Race Condition in Job Upsert (db.py)
**File:** `jobbot/db.py`, lines 75-85 (`upsert_job` method)
**Severity:** HIGH
**Description:** The `upsert_job` method checks `source_id` non-atomically.

```python
# Current non-atomic pattern:
cur.execute("SELECT id FROM jobs WHERE source_id = ?", (job.source_id,))
row = cur.fetchone()
```

**Fix:** Use `INSERT ... ON CONFLICT(source_id) DO UPDATE`.

### 2. SQL Injection in Search (db.py)
**File:** `jobbot/db.py`, lines 115-135 (`search_jobs` method)
**Severity:** HIGH
**Description:** `search_jobs` interpolates `ORDER BY`.

```python
# Vulnerable pattern:
query = f\"\"\"
    SELECT * FROM jobs ORDER BY {sort_by}
\"\"\"
```

### 3. Silent Failure in HTTP Requests (http.py)
**File:** `jobbot/http.py`, lines 10-25
**Severity:** MEDIUM
**Description:** `fetch_json` swallows exceptions.

```python
try:
    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()
except Exception:
    return None
```

### 4. LinkedIn Voyager API (sources/linkedin.py)
**File:** `jobbot/sources/linkedin.py`
**Severity:** HIGH
**Description:** Uses `linkedin.com/voyager/api/...` endpoints with cookies.
"""
        res = grounding.verify_bug_report_grounding(hallucinated, workspace_root=self.root)
        self.assertFalse(res["ok"])
        self.assertEqual(res["checked_findings"], 4)
        self.assertEqual(len(res["valid_findings"]), 0)
        self.assertEqual(len(res["failed_findings"]), 4)
        joined = "\n".join(res["errors"])
        self.assertIn("upsert_job", joined)
        self.assertIn("search_jobs", joined)
        self.assertIn("fetch_json", joined)
        self.assertIn("voyager/api", joined)
        self.assertIn("0 verified confirmed bugs remained", res["filtered_report"])

    def test_accepts_grounded_report_with_verbatim_snippet(self):
        grounded = """# Bug Analysis Report

## Confirmed Bugs

### 1. Missing Row Validation in Status Update (db.py)
**File:** `jobbot/db.py`, lines 35-38 (`JobDB.set_status` method)
**Severity:** LOW
**Description:** `set_status` executes an update without checking allowed status values.

```python
    def set_status(self, job_id, status):
        cur = self.conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))
        self.conn.commit()
        return cur.rowcount > 0
```

**Fix:** Validate `status` against an allowed enum before executing SQL.
"""
        res = grounding.verify_bug_report_grounding(
            grounded,
            workspace_root=self.root,
            read_files_seen={"jobbot/db.py"},
        )
        self.assertTrue(res["ok"], msg=f"Unexpected errors: {res['errors']}")
        self.assertEqual(res["checked_findings"], 1)
        self.assertEqual(len(res["valid_findings"]), 1)

    def test_accepts_zero_bugs_found_report(self):
        clean_report = """# Bug Analysis Report

## Confirmed Bugs
0 confirmed bugs found after inspecting all modules.

## Verified Active Safeguards
- `jobbot/db.py` uses `ON CONFLICT(id) DO UPDATE` and parameterized queries.
- `jobbot/http.py` configures `Retry` with exponential backoff.

## Architectural Suggestions
### 1. Add Unit Tests
Zero tests exist in this repository.
"""
        res = grounding.verify_bug_report_grounding(
            clean_report,
            workspace_root=self.root,
            read_files_seen={"jobbot/db.py", "jobbot/http.py"},
        )
        self.assertTrue(res["ok"], msg=f"Unexpected errors: {res['errors']}")
        self.assertEqual(res["checked_findings"], 0)

    def test_blocks_unread_file_citation_in_session(self):
        grounded_text = """## Confirmed Bugs

### 1. Example Finding (db.py)
**File:** `jobbot/db.py`, lines 35-38 (`JobDB.set_status`)
**Severity:** LOW
**Description:** Calls `set_status`.

```python
        cur = self.conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))
```
"""
        res_unread = grounding.verify_bug_report_grounding(
            grounded_text,
            workspace_root=self.root,
            read_files_seen=set(),
        )
        self.assertFalse(res_unread["ok"])
        self.assertIn("not read with `read_file`", "\n".join(res_unread["errors"]))

    def test_run_agent_loop_blocks_ungrounded_write_and_preserves_reads(self):
        # Populate 18 files worth of messages in history (<55k tokens) and verify:
        # 1. Attempting to write ungrounded bugs.md is blocked and file is not written.
        # 2. Reading real file + writing grounded bugs.md succeeds.
        bad_report = """# Bug Analysis Report

## Critical Bugs

### 1. Fake Bug (db.py)
**File:** `jobbot/db.py`, lines 1-10 (`upsert_job`)
**Severity:** HIGH
**Description:** Non-atomic `upsert_job`.

```python
# Current non-atomic pattern:
cur.execute("SELECT id FROM jobs WHERE source_id = ?", (job.source_id,))
```
"""
        good_report = """# Bug Analysis Report

## Confirmed Bugs

### 1. Unchecked Status String (db.py)
**File:** `jobbot/db.py`, lines 35-38 (`JobDB.set_status`)
**Severity:** LOW
**Description:** `set_status` accepts arbitrary status strings.

```python
    def set_status(self, job_id, status):
        cur = self.conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))
        self.conn.commit()
        return cur.rowcount > 0
```
"""
        scripted_responses = iter([
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "bugs.md", "content": bad_report})}}
                ]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "jobbot/db.py"})}}
                ]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c3", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "bugs.md", "content": good_report})}}
                ]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c4", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps({"summary": "Verified report written to bugs.md."})}}
                ]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        ])

        memory = cherie_memory.ProjectMemory(self.root)
        ckpt = cherie_memory.CheckpointManager(str(self.root))
        cfg = dict(config.DEFAULT_CONFIG)
        cfg["api_key"] = "test-key"
        cfg["stream"] = False
        tracker = api.TokenTracker(str(self.root), cfg)

        def fake_api(messages, config, **kwargs):
            # Verify context compaction did NOT strip read_file outputs prematurely
            for m in messages:
                if m.get("role") == "tool" and "File: jobbot/db.py" in str(m.get("content", "")):
                    self.assertNotIn("Context compacted", m["content"])
            return next(scripted_responses)

        with mock.patch.object(config, "WORKSPACE_ROOT", str(self.root)), \
             mock.patch.object(api, "call_nvidia_api", side_effect=fake_api), \
             mock.patch("os.getcwd", return_value=str(self.root)):
            # Patch resolve_in_workspace target path check cleanly by running inside root
            old_cwd = Path.cwd()
            try:
                import os
                os.chdir(self.root)
                final_msgs = agent_loop.run_agent_loop(
                    "analyze and write bugs.md",
                    cfg,
                    memory,
                    ckpt,
                    tracker,
                    max_iterations=8,
                )
            finally:
                os.chdir(old_cwd)

        # Verify first write_file was rejected with grounding error
        tool_msgs = [m["content"] for m in final_msgs if m.get("role") == "tool"]
        self.assertTrue(any("GROUNDING VERIFICATION FAILED" in m for m in tool_msgs))
        # Verify final written bugs.md contains only the verified finding
        written = (self.root / "bugs.md").read_text(encoding="utf-8")
        self.assertIn("JobDB.set_status", written)
        self.assertNotIn("upsert_job", written)

    def test_auto_drops_ungrounded_findings_after_retry_limit_and_preserves_20_msg_reads(self):
        # Simulate reading 10 files (20+ messages) then repeatedly attempting an ungrounded write
        bad_and_good = """# Bug Analysis Report

## Confirmed Bugs

### 1. Invented Bug (http.py)
**File:** `jobbot/http.py`, lines 1-5 (`fetch_json`)
**Severity:** HIGH
**Description:** `fetch_json` silently ignores errors.

```python
def fetch_json(url):
    return None
```

### 2. Unchecked Status String (db.py)
**File:** `jobbot/db.py`, lines 35-38 (`JobDB.set_status`)
**Severity:** LOW
**Description:** `set_status` executes update without enum validation.

```python
    def set_status(self, job_id, status):
        cur = self.conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))
        self.conn.commit()
        return cur.rowcount > 0
```
"""
        steps = [
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "jobbot/db.py"})}},
                    {"id": "r2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "jobbot/http.py"})}},
                ]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        ]
        # Pad 9 benign command turns so len(messages) > 20 while tokens stay < 55k
        for idx in range(9):
            steps.append({
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"p{idx}", "type": "function", "function": {"name": "list_directory", "arguments": json.dumps({"path": "jobbot" if idx % 2 == 0 else "jobbot/sources"})}}
                ]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            })
        # 3 attempts to write mixed report (2 rejections, 3rd auto-drops Invented Bug)
        for attempt in range(3):
            steps.append({
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"w{attempt}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "bugs.md", "content": bad_and_good})}}
                ]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            })
        steps.append({
            "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "done", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps({"summary": "Filtered report saved to bugs.md."})}}
            ]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        })

        step_iter = iter(steps)
        saw_long_history_intact = False

        def fake_api(messages, config, **kwargs):
            nonlocal saw_long_history_intact
            if len(messages) > 16:
                for m in messages:
                    if m.get("role") == "tool" and "File: jobbot/db.py" in str(m.get("content", "")):
                        self.assertIn("def upsert_many", m["content"])
                        self.assertNotIn("Context compacted", m["content"])
                        saw_long_history_intact = True
            return next(step_iter)

        memory = cherie_memory.ProjectMemory(self.root)
        ckpt = cherie_memory.CheckpointManager(str(self.root))
        cfg = dict(config.DEFAULT_CONFIG)
        cfg["api_key"] = "test-key"
        cfg["stream"] = False
        tracker = api.TokenTracker(str(self.root), cfg)

        with mock.patch.object(config, "WORKSPACE_ROOT", str(self.root)), \
             mock.patch.object(api, "call_nvidia_api", side_effect=fake_api):
            import os
            old_cwd = Path.cwd()
            try:
                os.chdir(self.root)
                agent_loop.run_agent_loop("audit and write bugs.md", cfg, memory, ckpt, tracker, max_iterations=20)
            finally:
                os.chdir(old_cwd)

        self.assertTrue(saw_long_history_intact)
        written = (self.root / "bugs.md").read_text(encoding="utf-8")
        self.assertNotIn("fetch_json", written)
        self.assertIn("JobDB.set_status", written)
        self.assertIn("Dropped 1 ungrounded finding(s)", written)

    def test_finish_task_blocks_ungrounded_bug_summary(self):
        ungrounded_summary = """## Critical Bugs

### 1. Fake Bug (db.py)
**File:** `jobbot/db.py` (`upsert_job`)
**Severity:** HIGH
**Description:** Uses `upsert_job`.

```python
cur.execute("SELECT id FROM jobs WHERE source_id = ?", (job.source_id,))
```
"""
        steps = iter([
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "f1", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps({"summary": ungrounded_summary})}}
                ]}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "f2", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps({"summary": "0 confirmed bugs found after verification."})}}
                ]}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
        ])

        memory = cherie_memory.ProjectMemory(self.root)
        ckpt = cherie_memory.CheckpointManager(str(self.root))
        cfg = dict(config.DEFAULT_CONFIG)
        cfg["api_key"] = "test-key"
        cfg["stream"] = False
        tracker = api.TokenTracker(str(self.root), cfg)

        with mock.patch.object(config, "WORKSPACE_ROOT", str(self.root)), \
             mock.patch.object(api, "call_nvidia_api", side_effect=lambda *a, **kw: next(steps)):
            import os
            old_cwd = Path.cwd()
            try:
                os.chdir(self.root)
                final_msgs = agent_loop.run_agent_loop("audit repo", cfg, memory, ckpt, tracker, max_iterations=6)
            finally:
                os.chdir(old_cwd)

        tool_msgs = [m["content"] for m in final_msgs if m.get("role") == "tool"]
        self.assertTrue(any("GROUNDING VERIFICATION FAILED" in m for m in tool_msgs))

    def test_reconciles_executive_summary_counts_and_drops_orphan_ids(self):
        report = """# Bug Audit Report

## Executive Summary
Found 6 total findings across the repository.

| Severity | Count |
|---|---|
| Critical | 0 |
| High | 3 |
| Medium | 2 |
| Low | 1 |
| **Total** | **6** |

## Confirmed Bugs

### H1: Invented Upsert Race (db.py)
**File:** `jobbot/db.py`, lines 1-5 (`upsert_job`)
**Severity:** HIGH
**Description:** Fake `upsert_job`.

```python
cur.execute("SELECT id FROM jobs WHERE source_id = ?", (job.source_id,))
```

### H2: Unchecked Status Value (db.py)
**File:** `jobbot/db.py`, lines 33-36 (`JobDB.set_status`)
**Severity:** HIGH
**Description:** `set_status` accepts arbitrary status strings.

```python
    def set_status(self, job_id, status):
        cur = self.conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))
        self.conn.commit()
        return cur.rowcount > 0
```

### H4: Fake HTTP Silence (http.py)
**File:** `jobbot/http.py`, lines 1-5 (`fetch_json`)
**Severity:** HIGH
**Description:** Fake `fetch_json`.

```python
def fetch_json(url):
    return None
```

### M2: Unsanitized LIKE Query (db.py)
**File:** `jobbot/db.py`, lines 26-31 (`JobDB.find`)
**Severity:** MEDIUM
**Description:** `find` passes raw `query` into SQL `LIKE`.

```python
    def find(self, query, limit=20):
        like = f"%{query.lower()}%"
        return self.conn.execute(
            "SELECT * FROM jobs WHERE lower(title) LIKE ? LIMIT ?",
            (like, limit),
        ).fetchall()
```

### M8: Invented Timeout Bug (http.py)
**File:** `jobbot/http.py`, lines 1-4 (`missing_fn`)
**Severity:** MEDIUM
**Description:** Fake `missing_fn`.

```python
requests.get(url)
```

### L1: Invented Tailoring Crash (tailor.py)
**File:** `jobbot/tailor.py`, lines 1-3 (`bad_tailor`)
**Severity:** LOW
**Description:** Fake `bad_tailor`.

```python
raise RuntimeError("fake")
```

## Recommended Immediate Fixes
- **H1**: Fix non-atomic `upsert_job`.
- **H2, H4**: Guard `set_status` and HTTP retries.
- **M2**: Escape SQL LIKE wildcards in `find`.
- **M8, L1**: Fix `missing_fn` and `bad_tailor`.
"""
        res = grounding.verify_bug_report_grounding(
            report,
            workspace_root=self.root,
            read_files_seen={"jobbot/db.py", "jobbot/http.py", "jobbot/tailor.py"},
        )
        self.assertFalse(res["ok"])
        self.assertEqual(len(res["valid_findings"]), 2)
        self.assertEqual(len(res["failed_findings"]), 4)
        filtered = res["filtered_report"]
        self.assertIn("Found 2 total findings", filtered)
        self.assertIn("| High | 1 |", filtered)
        self.assertIn("| Medium | 1 |", filtered)
        self.assertIn("| Low | 0 |", filtered)
        self.assertIn("| **Total** | **2** |", filtered)
        for orphan in ("H1", "H4", "M8", "L1"):
            self.assertNotRegex(filtered, rf"\b{orphan}\b")
        self.assertIn("H2", filtered)
        self.assertIn("M2", filtered)

    def test_rejects_paraphrased_verbatim_code_mislabeled_symbol_and_recalculates_lines(self):
        ctrl_dir = self.root / "controllers"
        model_dir = self.root / "models"
        ctrl_dir.mkdir()
        model_dir.mkdir()
        (ctrl_dir / "orderController.js").write_text(
            "async function decideRefund(req, res) {\n"
            "  const order = await Order.findById(req.params.id);\n"
            "  if (!order) return res.status(404).json({ error: 'Not found' });\n"
            "  order.refundDecisionNote = req.body.note;\n"
            "  return res.json(order);\n"
            "}\n",
            encoding="utf-8",
        )
        (ctrl_dir / "authController.js").write_text(
            "// Auth handlers\n"
            "function helper() {\n"
            "  return true;\n"
            "}\n"
            "\n"
            "async function register(req, res) {\n"
            "  const user = await createUser(req.body);\n"
            "  return res.status(201).json(user);\n"
            "}\n"
            "\n"
            "async function logoutCustomer(req, res) {\n"
            "  req.session = null;\n"
            "  return res.status(200).json({ ok: true });\n"
            "}\n",
            encoding="utf-8",
        )
        (model_dir / "Customer.js").write_text(
            "const CustomerSchema = new Schema({\n"
            "  email: String,\n"
            "  phoneOtpHash: String\n"
            "});\n",
            encoding="utf-8",
        )

        bad_js_report = """## Confirmed Bugs

### H1: Paraphrased Refund Note (controllers/orderController.js)
**File:** `controllers/orderController.js`, lines 1-6 (`decideRefund`)
**Severity:** HIGH
**Description:** Updates refund without checking status.

**Verbatim Code:**
```js
if (!order) return res.status(400).json({ error: 'Not found' });
order.refundDecisionBy = req.user.id;
```

### H2: Mislabeled Register Lines (controllers/authController.js)
**File:** `controllers/authController.js`, lines 6-9 (`register`)
**Severity:** HIGH
**Description:** Session clearing in `register` fails to revoke cookie.

```js
async function logoutCustomer(req, res) {
  req.session = null;
  return res.status(200).json({ ok: true });
}
```

### M1: Unindexed Customer OTP Expiry (models/Customer.js)
**File:** `models/Customer.js`, lines 1-4
**Severity:** MEDIUM
**Description:** `phoneOtpExpires` is stored as plain string.

```js
  phoneOtpHash: String
```
"""
        bad_res = grounding.verify_bug_report_grounding(
            bad_js_report,
            workspace_root=self.root,
            read_files_seen={
                "controllers/orderController.js",
                "controllers/authController.js",
                "models/Customer.js",
            },
        )
        self.assertFalse(bad_res["ok"])
        self.assertEqual(len(bad_res["valid_findings"]), 0)
        self.assertEqual(len(bad_res["failed_findings"]), 3)
        err_blob = "\n".join(bad_res["errors"])
        self.assertIn("res.status(400)", err_blob)
        self.assertIn("logoutCustomer", err_blob)
        self.assertIn("phoneOtpExpires", err_blob)

        # Now test valid JS finding with drifted line numbers (2-4 instead of actual 7-8)
        drifted_report = """## Confirmed Bugs

### H3: Missing Input Validation in `register` (controllers/authController.js)
**File:** `controllers/authController.js`, lines 2-4 (`register`)
**Severity:** HIGH
**Description:** Passes raw `req.body` into `createUser`.

```js
  const user = await createUser(req.body);
  return res.status(201).json(user);
```
"""
        drift_res = grounding.verify_bug_report_grounding(
            drifted_report,
            workspace_root=self.root,
            read_files_seen={"controllers/authController.js"},
        )
        self.assertTrue(drift_res["ok"], msg=f"Unexpected errors: {drift_res['errors']}")
        self.assertIn("lines 7-8", drift_res["filtered_report"])
        self.assertNotIn("lines 2-4", drift_res["filtered_report"])

    def test_cross_file_negative_claim_requires_model_schema_inspection(self):
        routes_dir = self.root / "routes"
        models_dir = self.root / "models"
        routes_dir.mkdir()
        models_dir.mkdir()
        (models_dir / "Campaign.js").write_text(
            "const mongoose = require('mongoose');\n"
            "const CampaignSchema = new mongoose.Schema({\n"
            "  discountCode: String,\n"
            "  discountCodeNormalized: { type: String, trim: true, uppercase: true }\n"
            "});\n"
            "CampaignSchema.pre('save', function(next) {\n"
            "  if (this.discountCode) this.discountCodeNormalized = this.discountCode.trim().toUpperCase();\n"
            "  next();\n"
            "});\n"
            "module.exports = mongoose.model('Campaign', CampaignSchema);\n",
            encoding="utf-8",
        )
        (routes_dir / "orderRoutes.js").write_text(
            "const Campaign = require('../models/Campaign');\n"
            "async function applyDiscount(req, res) {\n"
            "  const code = req.body.code.trim().toUpperCase();\n"
            "  const campaign = await Campaign.findOne({ discountCodeNormalized: code });\n"
            "  return res.json(campaign);\n"
            "}\n",
            encoding="utf-8",
        )

        negative_claim_report = """## Confirmed Bugs

### M1: Campaign Code Normalization Not Enforced on Write (routes/orderRoutes.js)
**File:** `routes/orderRoutes.js`, lines 2-5 (`applyDiscount`)
**Severity:** MEDIUM
**Description:** `discountCodeNormalized` normalization is not enforced on write when creating campaigns.

```js
  const campaign = await Campaign.findOne({ discountCodeNormalized: code });
```
"""
        # Reading only orderRoutes.js without Campaign.js must block the unchecked negative claim
        res_unread_model = grounding.verify_bug_report_grounding(
            negative_claim_report,
            workspace_root=self.root,
            read_files_seen={"routes/orderRoutes.js"},
        )
        self.assertFalse(res_unread_model["ok"])
        self.assertIn("models/Campaign.js", "\n".join(res_unread_model["errors"]))
        self.assertIn("read_file", "\n".join(res_unread_model["errors"]))

        # Even if Campaign.js was read, ignoring its pre('save') hook while accusing orderRoutes.js is flagged
        res_ignored_hook = grounding.verify_bug_report_grounding(
            negative_claim_report,
            workspace_root=self.root,
            read_files_seen={"routes/orderRoutes.js", "models/Campaign.js"},
        )
        self.assertFalse(res_ignored_hook["ok"])
        self.assertIn("models/Campaign.js", "\n".join(res_ignored_hook["errors"]))


if __name__ == "__main__":
    unittest.main()
