"""Opt-in live smoke test: real tiny model, real CPU training, real publish.

NOT run by default and NOT run during the 0.4.0 development session (no network or ML stack was
available there). Run it yourself before relying on the training path:

    pip install -e ".[train,dev]"
    SHIKHI_LIVE=1 python -m pytest tests/live -v -m live

It downloads ``sshleifer/tiny-gpt2`` (a few MB) from the Hugging Face Hub.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

import shikhi

LIVE = os.environ.get("SHIKHI_LIVE") == "1"
MODEL = os.environ.get("SHIKHI_LIVE_MODEL", "sshleifer/tiny-gpt2")

try:  # pragma: no cover - environment dependent
    import datasets  # noqa: F401
    import peft  # noqa: F401
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False

try:
    import pytest
    live_mark = pytest.mark.live
except ImportError:  # unittest-only environments
    def live_mark(obj):
        return obj

PROGRAM = f'''
mission "live cpu smoke"
knowledge "d.csv" named d
divide d 75/25 into trainset, testset seed 1
brain "{MODEL}"
teach brain with trainset epochs 1 lora 4 bits 32 device cpu batch 2 max_length 64
quiz brain on testset save "eval.json"
smoke_test brain
publish brain to "out"
'''


@live_mark
@unittest.skipUnless(LIVE and HAVE_STACK, "set SHIKHI_LIVE=1 and install shikhi-lang[train] to run")
class LiveCpuSmoke(unittest.TestCase):
    def test_train_evaluate_publish_cpu(self):
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                rows = "\n".join(f"What is {i}+{i}?,{2 * i}" for i in range(1, 13))
                Path("d.csv").write_text("instruction,output\n" + rows + "\n", encoding="utf-8")
                st = shikhi.execute(PROGRAM)
                kinds = [kind for kind, _ in st.steps]
                for expected in ("TRAINED", "QUIZ", "SMOKE", "PUBLISH"):
                    self.assertIn(expected, kinds)
                report = json.loads(Path("eval.json").read_text(encoding="utf-8"))
                self.assertEqual(report["base_model"], MODEL)
                manifest = json.loads(Path("out/shikhi_publish_manifest.json").read_text(encoding="utf-8"))
                self.assertIn("adapter_config.json", manifest["files"])
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main(verbosity=2)
