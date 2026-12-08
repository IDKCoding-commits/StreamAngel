# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""Core unit and public-readiness tests for StreamAngel."""
from __future__ import annotations

import os
import py_compile
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _FakeToxicityModel:
    def __init__(self, scores_by_text: dict[str, dict[str, float]] | None = None):
        self.scores_by_text = scores_by_text or {}

    def predict(self, text: str) -> dict[str, float]:
        return self.scores_by_text.get(
            text,
            {
                "toxicity": 0.01,
                "severe_toxicity": 0.0,
                "obscene": 0.0,
                "identity_attack": 0.0,
                "insult": 0.0,
                "threat": 0.0,
            },
        )


class TestPublicReadiness(unittest.TestCase):
    def test_all_python_files_compile_and_have_copyright(self) -> None:
        py_files = sorted(
            p for p in ROOT.rglob("*.py")
            if "streamvenv" not in p.parts and ".git" not in p.parts
        )
        self.assertGreater(len(py_files), 0)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)
            first_lines = "\n".join(path.read_text(encoding="utf-8").splitlines()[:3])
            self.assertIn(
                "Copyright (c) 2026 Dante Edmiston",
                first_lines,
                f"Missing copyright header in {path.relative_to(ROOT)}",
            )

    def test_no_secrets_or_local_home_paths_in_tracked_files(self) -> None:
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True
        ).splitlines()
        secret_re = re.compile(
            r"(api_key|secret|password|token|passwd)\s*=\s*[\x27\"][^\x27\"]{6,}[\x27\"]",
            re.IGNORECASE,
        )
        for rel in tracked:
            path = ROOT / rel
            if path.suffix in {".wav", ".pkl", ".png", ".jpg"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            self.assertNotIn("/home/dante", text, f"Local home path found in {rel}")
            if path.name != "test_streamangel_core.py":
                self.assertIsNone(secret_re.search(text), f"Possible secret in {rel}")

    def test_readme_and_license_consistent(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("proprietary", readme.lower())
        self.assertIn("All Rights Reserved", license_text)
        self.assertNotIn("intentionally private", readme.lower())
        self.assertNotIn("functions.py", readme)


class TestHeadlessImportsAndConfig(unittest.TestCase):
    def test_headless_imports(self) -> None:
        env = {**os.environ, "DISPLAY": ""}
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import nemo_speech_rocm, cleaning, chunking, main",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_default_config_json_valid(self) -> None:
        import cleaning

        cfg = cleaning.read_json(ROOT / "config.json")
        self.assertIsNotNone(cfg)
        assert cfg is not None
        for key in ("t", "st", "o", "id", "i", "th"):
            self.assertIn(key, cfg)
            self.assertGreaterEqual(float(cfg[key]), 0.0)
            self.assertLessEqual(float(cfg[key]), 1.0)


class TestCleaningAndChunking(unittest.TestCase):
    def test_clean_text_removes_swears_case_insensitively(self) -> None:
        import cleaning

        self.assertEqual(
            cleaning.clean_text("What the Heck, heck!", ["heck"]),
            "What the , !",
        )

    def test_audio_cleaner_flags_swears_and_toxic_segments(self) -> None:
        import cleaning

        transcript = {
            "words": [
                {"word": "hello", "start": 0.0, "end": 0.4},
                {"word": "darn", "start": 0.5, "end": 0.8},
            ],
            "segments": [
                {"text": "hello darn", "start": 0.0, "end": 1.0},
                {"text": "awful threat", "start": 1.0, "end": 2.0},
            ],
        }
        thresholds = {"t": 0.5, "st": 0.5, "o": 0.5, "id": 0.5, "i": 0.5, "th": 0.5}
        model = _FakeToxicityModel(
            {"awful threat": {"toxicity": 0.9, "threat": 0.8}}
        )
        words, segments = cleaning.audio_cleaner(
            transcript,
            {"swears": ["darn"]},
            thresholds,
            model,
        )
        self.assertEqual(len(words), 1)
        self.assertEqual(words[0].word, "darn")
        self.assertEqual(len(segments), 1)
        self.assertEqual((segments[0].start, segments[0].end), (1.0, 2.0))

    def test_chunkyify_rejects_non_positive_length(self) -> None:
        import chunking

        with self.assertRaises(ValueError):
            chunking.chunkyify("nonexistent.wav", target_length_sec=0)


if __name__ == "__main__":
    unittest.main()
