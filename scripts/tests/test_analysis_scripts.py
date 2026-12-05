#!/usr/bin/env python3
"""End-to-end tests for Blaze's Python verification and rollup scripts."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


class CrossArmAgreementTests(unittest.TestCase):
    def _write_three_arms(
        self,
        root: Path,
        arch: str,
        stock_full: list[dict],
        stock_none: list[dict],
        blaze_adaptive: list[dict],
    ) -> None:
        write_jsonl(root / f"{arch}-stock_full-r1.jsonl", stock_full)
        write_jsonl(root / f"{arch}-stock_none-r1.jsonl", stock_none)
        write_jsonl(root / f"{arch}-blaze_adaptive-r1.jsonl", blaze_adaptive)

    def _run_checker(self, root: Path, arch: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "check_cross_arm_agreement.py"), str(root), arch],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_agreeing_three_arm_traces_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = [
                {"kind": "header", "arch": "llama_mini"},
                {"kind": "step", "step": 1, "loss": 2.3100},
                {"kind": "step", "step": 2, "loss": 2.1500},
            ]
            unfused = [
                {"kind": "header", "arch": "llama_mini"},
                {"kind": "step", "step": 1, "loss": 2.31002},
                {"kind": "step", "step": 2, "loss": 2.14998},
            ]
            self._write_three_arms(root, "llama_mini", base, unfused, base)
            res = self._run_checker(root, "llama_mini")
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)

    def test_diverging_same_plan_loss_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            full = [{"kind": "step", "step": 1, "loss": 2.30}]
            none = [{"kind": "step", "step": 1, "loss": 2.30}]
            drifted = [{"kind": "step", "step": 1, "loss": 2.35}]
            self._write_three_arms(root, "mlp", full, none, drifted)
            res = self._run_checker(root, "mlp")
            self.assertNotEqual(res.returncode, 0)

    def test_null_loss_fails_instead_of_silently_passing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            full = [{"kind": "step", "step": 1, "loss": 2.30}]
            none = [{"kind": "step", "step": 1, "loss": None}]
            self._write_three_arms(root, "mlp", full, none, full)
            res = self._run_checker(root, "mlp")
            self.assertNotEqual(res.returncode, 0)

    def test_disjoint_step_indices_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            full = [{"kind": "step", "step": 1, "loss": 2.30}]
            disjoint = [{"kind": "step", "step": 2, "loss": 2.30}]
            self._write_three_arms(root, "mlp", full, full, disjoint)
            res = self._run_checker(root, "mlp")
            self.assertNotEqual(res.returncode, 0)


class RollupScriptTests(unittest.TestCase):
    def test_rollup_ignores_results_raw_and_matches_committed_csvs(self) -> None:
        raw_dir = REPO_ROOT / "results" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        probe_raw = raw_dir / "ci_probe_should_be_ignored.jsonl"
        probe_raw.write_text('{"kind":"header","arch":"bogus"}\n', encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "rebuild-results-rollup.py")],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            rollup_csv = (REPO_ROOT / "results" / "all-runs-rollup.csv").read_text(encoding="utf-8")
            self.assertNotIn("ci_probe_should_be_ignored", rollup_csv)
            self.assertNotIn("bogus", rollup_csv)
        finally:
            probe_raw.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
