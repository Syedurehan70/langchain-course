"""Run the whole 04_intro_to_rag pipeline once and print a PASS/FAIL summary.

Usage, from the repo root:

    .venv\\Scripts\\python 04_intro_to_rag\\verify_pipeline.py              # safe: no deletes, no re-ingest
    .venv\\Scripts\\python 04_intro_to_rag\\verify_pipeline.py --recreate   # wipe the index, re-ingest, then check

Steps: lock check, create_index, ingestion, sanity_check, main.
Ingestion only runs with --recreate, because running it against an index that
already holds the data adds duplicate vectors.

Output is a short summary. Keys are never printed: the scripts' own output is
shown only for a step that failed, and only its last lines.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TIMEOUT_SECONDS = 300
SETTLE_SECONDS = 10  # Pinecone serverless is eventually consistent after upserts


def run(cmd):
    """Run a command from the repo root. Returns (returncode, output, seconds)."""
    # Child output goes through a pipe; force UTF-8 so non-ASCII characters in
    # model answers can't crash the child on a Windows code page.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    start = time.time()
    try:
        done = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return None, f"timed out after {TIMEOUT_SECONDS}s", time.time() - start
    return done.returncode, done.stdout + done.stderr, time.time() - start


def ascii_tail(text, lines=15):
    tail = text.strip().splitlines()[-lines:]
    return "\n".join(line.encode("ascii", "replace").decode() for line in tail)


class Report:
    def __init__(self):
        self.rows = []  # (step, status, note, detail)

    def add(self, step, status, note="", detail=""):
        self.rows.append((step, status, note, detail))

    @property
    def failed(self):
        return any(status == "FAIL" for _, status, _, _ in self.rows)

    def show(self):
        print("\n" + "=" * 70)
        print("PIPELINE CHECK")
        print("=" * 70)
        for step, status, note, _ in self.rows:
            print(f"[{status:<4}] {step:<14} {note}")
        for step, status, _, detail in self.rows:
            if status == "FAIL" and detail:
                print(f"\n--- last lines of '{step}' ---\n{detail}")
        print("=" * 70)
        print("RESULT:", "FAIL" if self.failed else "OK")


def script_step(report, name, args=()):
    """Run a project script; returns (ok, output)."""
    code, output, secs = run([sys.executable, str(HERE / f"{name}.py"), *args])
    if code == 0:
        report.add(name, "PASS", f"{secs:.0f}s")
        return True, output
    reason = "timeout" if code is None else f"exit code {code}"
    report.add(name, "FAIL", f"{reason} after {secs:.0f}s", ascii_tail(output))
    return False, output


def main(recreate):
    report = Report()

    # 1. Lock file matches the pyproject files
    if shutil.which("uv"):
        code, output, secs = run(["uv", "lock", "--check"])
        if code == 0:
            report.add("lock check", "PASS", f"{secs:.0f}s")
        else:
            report.add("lock check", "FAIL", "`uv lock --check` failed; if the lock is stale, run `uv lock`", ascii_tail(output))
    else:
        report.add("lock check", "SKIP", "uv not found on PATH")

    # 2. Index exists with the right dimension (or is rebuilt)
    ok, _ = script_step(report, "create_index", ["--recreate"] if recreate else [])
    if not ok:
        for step in ("ingestion", "sanity_check", "main"):
            report.add(step, "SKIP", "create_index failed")
        report.show()
        return 1

    # 3. Ingestion (only on a fresh index, to avoid duplicate vectors)
    if recreate:
        ok, _ = script_step(report, "ingestion")
        if not ok:
            # A just-created index can need a moment before it accepts writes.
            time.sleep(SETTLE_SECONDS)
            report.rows.pop()
            ok, _ = script_step(report, "ingestion")
        if not ok:
            for step in ("sanity_check", "main"):
                report.add(step, "SKIP", "ingestion failed")
            report.show()
            return 1
        time.sleep(SETTLE_SECONDS)
    else:
        report.add("ingestion", "SKIP", "index not recreated; re-ingesting would add duplicate vectors")

    # 4. Retrieval returns the right section
    ok, output = script_step(report, "sanity_check")
    if ok and "chroma" not in output.lower():
        report.rows.pop()
        report.add("sanity_check", "FAIL", "ran, but no returned chunk mentions Chroma", ascii_tail(output))

    # 5. Full generation run, including the refusal tests
    ok, output = script_step(report, "main")
    if ok:
        problems = []
        if "[LEAK]" in output:
            problems.append("refusal test LEAK")
        if output.count("[PASS]") != 2:
            problems.append(f"expected 2 refusal PASS lines, found {output.count('[PASS]')}")
        if problems:
            report.rows.pop()
            report.add("main", "FAIL", "; ".join(problems), ascii_tail(output, 25))
        elif "LangSmithError" in output:
            report.rows.pop()
            report.add("main", "WARN", "answers fine, but LangSmith trace uploads failed")

    report.show()
    return 1 if report.failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="delete and rebuild the Pinecone index, then re-ingest (wipes all vectors)",
    )
    sys.exit(main(parser.parse_args().recreate))
