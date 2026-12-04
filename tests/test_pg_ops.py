"""PostgreSQL operations end to end: seeding, failure cleanup, the fingerprint-driven schema migration (including five
processes booting at once), the SQLite -> PostgreSQL migration tool, and backup/restore.

Needs CARBONX_TEST_PG (an admin URL) and the PostgreSQL client tools. Each scenario runs in a child process because it
needs a real SQLite file next to a real PostgreSQL URL, which the suite's database virtualisation would otherwise remap."""
import json
import os
import shutil
import subprocess
import sys

import pytest

ADMIN = os.environ.get("CARBONX_TEST_PG")
pytestmark = pytest.mark.skipif(not ADMIN, reason="set CARBONX_TEST_PG to a PostgreSQL admin URL to run")
HERE = os.path.dirname(os.path.abspath(__file__))


def scenario(name, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "CARBONX_TEST_PG"}
    r = subprocess.run([sys.executable, os.path.join(HERE, "pg_ops_scenarios.py"), name, ADMIN, str(tmp_path)],
                       env=env, capture_output=True, text=True, timeout=600)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, (r.returncode, r.stdout[-800:], r.stderr[-1500:])
    return json.loads(line[-1][7:])


def test_migration_tool_copies_the_ledger_exactly(tmp_path):
    r = scenario("migrate", tmp_path)
    assert r["problems"] == []
    assert r["blocks"] == r["want_blocks"] > 0
    assert r["head"] == r["want_head"]
    assert r["rows"] > 100
    assert r["refused_second"] and r["force_ok"]
    assert r["append_only"]


def test_a_failed_seed_leaves_nothing_behind_and_existing_data_is_protected(tmp_path):
    r = scenario("seed_failure", tmp_path)
    assert r == {"raised": True, "left_behind": False, "rebuilt": True, "refused_existing": True}


def test_fingerprint_migration_is_a_noop_when_current_and_safe_when_five_processes_boot_together(tmp_path):
    r = scenario("fingerprint", tmp_path)
    assert r["current_is_noop"] and r["stale_reruns"] and r["then_noop"]
    assert r["concurrent_errors"] == [] and r["booted"] == 5
    assert r["ran"] >= 1 and r["tables_ok"] and r["fingerprint_set"]


@pytest.mark.skipif(shutil.which("pg_dump") is None or shutil.which("pg_restore") is None, reason="PostgreSQL client tools not installed")
def test_backup_restores_to_the_same_ledger_with_triggers_intact(tmp_path):
    r = scenario("backup", tmp_path)
    assert r["integrity"] == "ok" and r["ledger_ok"] and r["refuses_overwrite"]
    assert r["restore_rc"] == 0, r["restore_err"]
    assert r["same_head"] and r["blocks"] > 0
    assert r["append_only_after_restore"]
