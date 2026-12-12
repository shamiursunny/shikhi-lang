import contextlib
import io
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shikhi


class CliTests(unittest.TestCase):
    def test_run_subcommand_accepts_ai_file(self):
        program = Path(__file__).resolve().parents[1] / "examples" / "test.ai"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            shikhi.main(["run", str(program), "--plan"])
        self.assertIn("SHIKHI v", output.getvalue())
        self.assertIn("loaded 4 rows", output.getvalue())
        self.assertIn("3 for training / 1 for testing", output.getvalue())

    def test_legacy_direct_file_form_remains_supported(self):
        program = Path(__file__).resolve().parents[1] / "examples" / "test.ai"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            shikhi.main([str(program), "--check"])
        self.assertIn("syntax OK", output.getvalue())

    def test_non_ai_extension_is_rejected(self):
        with self.assertRaises(SystemExit) as raised:
            shikhi.main(["not_a_program.txt"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
