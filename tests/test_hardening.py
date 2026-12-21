"""Tests for the 0.4.0 hardening work: lexer, strict parser, errors, security, data limits."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import shikhi
from shikhi import agent, data, exporting, inference, lexer, lowbit, parser, security
from shikhi.config import teach_config
from shikhi.errors import (ShikhiConfigError, ShikhiDataError, ShikhiDependencyError, ShikhiError,
                           ShikhiSecurityError, ShikhiSyntaxError)
from shikhi.training import _tokenize_supervised_rows, render_chat_ids


class InTempDir(unittest.TestCase):
    def setUp(self):
        self._previous = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        os.chdir(self._previous)
        self._tmp.cleanup()


class LexerTests(unittest.TestCase):
    def test_bangla_survives_escapes(self):
        self.assertEqual(lexer.sval('"বাংলা \\\\ \\"ঠিক\\""'), 'বাংলা \\ "ঠিক"')

    def test_newline_tab_and_unknown_escapes(self):
        self.assertEqual(lexer.sval('"a\\nb\\tc"'), "a\nb\tc")
        self.assertEqual(lexer.sval('"C:\\data\\file.csv"'), "C:\\data\\file.csv")

    def test_unclosed_string_reports_column(self):
        with self.assertRaises(ShikhiSyntaxError) as ctx:
            lexer.tokenize('mission "oops')
        self.assertEqual(ctx.exception.column, 8)

    def test_trailing_backslash_does_not_hang_or_close(self):
        with self.assertRaises(ShikhiSyntaxError):
            lexer.tokenize('mission "abc\\')

    def test_comment_markers_inside_strings_are_kept(self):
        self.assertEqual(lexer.strip_comment('talk "# not a comment" # real'), 'talk "# not a comment"')
        self.assertEqual(lexer.strip_comment('talk "say \\" # hi" # c'), 'talk "say \\" # hi"')

    def test_token_columns(self):
        tokens = lexer.tokenize('teach brain  with d')
        self.assertEqual([t.col for t in tokens], [0, 6, 13, 18])


class StrictParserTests(unittest.TestCase):
    def assertSyntax(self, line, fragment):
        with self.assertRaises(ShikhiSyntaxError) as ctx:
            parser.parse_statement(line)
        self.assertIn(fragment, str(ctx.exception))
        return ctx.exception

    def test_mistyped_teach_option_is_an_error_with_suggestion(self):
        exc = self.assertSyntax("teach brain with d epohcs 3", "unknown teach option")
        self.assertIn("epochs", exc.hint)
        self.assertEqual(exc.column, 19)

    def test_non_numeric_values_rejected(self):
        self.assertSyntax("teach brain with d epochs abc", "expects an integer")
        self.assertSyntax("teach brain with d lr fast", "expects a number")

    def test_duplicate_option_rejected(self):
        self.assertSyntax("teach brain with d epochs 1 epochs 2", "more than once")

    def test_teach_number_first_forms_still_work(self):
        self.assertEqual(parser.parse_statement("teach brain with d for 5 epochs")[1]["epochs"], 5)
        self.assertEqual(parser.parse_statement("শেখাও মস্তিষ্ক সাথে d 7 বার")[1]["epochs"], 7)

    def test_stray_words_rejected_in_other_commands(self):
        self.assertSyntax('knowledge "a.csv" named x extra', 'unknown option "extra"')
        self.assertSyntax("report a b", "exactly one dataset")
        self.assertIn("did you mean", self.assertSyntax('merge brain too "x"', "unknown option").hint)
        self.assertSyntax("clean d remove_empty 5", "no extra arguments")
        self.assertSyntax('lowbit "m.gguf" precision 2 backend llamacpp device cpu colour red', "unknown option")

    def test_unknown_command_suggests(self):
        exc = self.assertSyntax("knowlege x", "unknown command")
        self.assertIn("knowledge", exc.hint)

    def test_divide_rejects_trailing_garbage_after_seed(self):
        self.assertSyntax("divide d 80/20 into a, b seed 1 extra", "unexpected text")

    def test_collects_multiple_errors_with_line_numbers(self):
        errors = parser.collect_syntax_errors('mission "ok"\nbogus\n\nteach brain with d epohcs 1\n')
        self.assertEqual([e.line for e in errors], [2, 4])
        self.assertIn("^", str(errors[1]))

    def test_section_labels_are_ignored(self):
        self.assertTrue(parser.validate_program('data:\nmission "x"\n'))
        with self.assertRaises(ShikhiSyntaxError):
            parser.validate_program("not a label:\n")


class ErrorTests(unittest.TestCase):
    def test_error_codes_and_exit_codes(self):
        self.assertEqual((ShikhiSyntaxError.code, ShikhiSyntaxError.exit_code), ("E_SYNTAX", 2))
        self.assertEqual(ShikhiDependencyError.exit_code, 3)
        self.assertEqual(ShikhiError.exit_code, 1)
        for cls in (ShikhiConfigError, ShikhiDataError, ShikhiSecurityError, ShikhiDependencyError, ShikhiSyntaxError):
            self.assertTrue(issubclass(cls, ShikhiError))

    def test_located_keeps_class_and_serialises(self):
        exc = ShikhiConfigError("bad", column=2, hint="try x").located(7, "src")
        self.assertIsInstance(exc, ShikhiConfigError)
        self.assertEqual(exc.to_dict(), {"code": "E_CONFIG", "message": "bad", "line": 7, "column": 2,
                                         "source": "src", "hint": "try x"})
        self.assertIn("line 7: bad", str(exc))
        self.assertIs(exc.located(9, "other"), exc)

    def test_runtime_errors_never_leak_tracebacks(self):
        with patch.dict(shikhi.HANDLERS, {"mission": lambda st, a: 1 / 0}):
            with self.assertRaises(ShikhiError) as ctx:
                shikhi.execute('mission "x"')
        self.assertIn("line 1", str(ctx.exception))
        self.assertEqual(ctx.exception.code, "E_RUNTIME")


class SecurityTests(InTempDir):
    def test_output_path_rules(self):
        for bad in ("/abs/x", "../x", "a/../../x", ""):
            with self.subTest(bad=bad), self.assertRaises(ShikhiSecurityError):
                security.safe_output_path(bad)
        Path("exists.txt").write_text("x")
        with self.assertRaisesRegex(ShikhiSecurityError, "already exists"):
            security.safe_output_path("exists.txt")
        self.assertEqual(security.safe_output_path("new/out.txt"), Path("new/out.txt").resolve())
        self.assertFalse(Path("new").exists())  # validation never touches the disk

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as outside:
            try:
                os.symlink(outside, "link")
            except OSError:
                self.skipTest("cannot create symlink")
            with self.assertRaisesRegex(ShikhiSecurityError, "inside the current project"):
                security.safe_output_path("link/out.json")

    def test_atomic_write_never_overwrites_and_leaves_no_temp_files(self):
        target = Path("sub/out.txt")
        security.atomic_write_text(target, "বাংলা")
        self.assertEqual(target.read_text(encoding="utf-8"), "বাংলা")
        with self.assertRaises(ShikhiSecurityError):
            security.atomic_write_text(target, "again")
        self.assertEqual(target.read_text(encoding="utf-8"), "বাংলা")
        self.assertEqual([p.name for p in Path("sub").iterdir()], ["out.txt"])

    def test_env_number_validation(self):
        with patch.dict(os.environ, {"SHIKHI_MAX_ROWS": "abc"}), self.assertRaises(ShikhiConfigError):
            security.max_rows()
        with patch.dict(os.environ, {"SHIKHI_MAX_ROWS": "0"}), self.assertRaises(ShikhiConfigError):
            security.max_rows()
        self.assertEqual(security.max_rows(), security.DEFAULT_MAX_ROWS)

    def test_safe_name(self):
        self.assertEqual(security.safe_name(" ok_1-x "), "ok_1-x")
        with self.assertRaises(ShikhiConfigError):
            security.safe_name("a b")


class DataTests(InTempDir):
    def test_jsonl_loading_and_errors(self):
        Path("d.jsonl").write_text('{"instruction":"q","output":"a"}\n\n{"instruction":"q2","output":"বাংলা"}\n',
                                   encoding="utf-8")
        rows = data.load_knowledge("d.jsonl")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["output"], "বাংলা")
        Path("bad.jsonl").write_text('{"instruction":"q","output":"a"}\n{oops\n', encoding="utf-8")
        with self.assertRaisesRegex(ShikhiDataError, "line 2 is not valid JSON"):
            data.load_knowledge("bad.jsonl")

    def test_unsupported_extension_and_missing_file(self):
        Path("x.xml").write_text("<a/>")
        with self.assertRaisesRegex(ShikhiDataError, "unsupported file type"):
            data.load_knowledge("x.xml")
        with self.assertRaisesRegex(ShikhiDataError, "file not found"):
            data.load_knowledge("nope.csv")

    def test_file_size_limit(self):
        Path("big.csv").write_text("instruction,output\n" + "q,a\n" * 2000)
        with patch.dict(os.environ, {"SHIKHI_MAX_DATA_MB": "0.001"}), self.assertRaisesRegex(ShikhiSecurityError, "limit"):
            data.load_knowledge("big.csv")
        self.assertEqual(len(data.load_knowledge("big.csv")), 2000)

    def test_row_limit(self):
        Path("r.csv").write_text("instruction,output\nq,a\nq2,a2\nq3,a3\n")
        with patch.dict(os.environ, {"SHIKHI_MAX_ROWS": "2"}), self.assertRaisesRegex(ShikhiSecurityError, "rows"):
            data.load_knowledge("r.csv")

    def test_malformed_csv_rows_rejected(self):
        Path("m.csv").write_text("instruction,output\nq,a,EXTRA\n")
        with self.assertRaisesRegex(ShikhiDataError, "invalid column name"):
            data.load_knowledge("m.csv")

    def test_split_is_deterministic_and_complete(self):
        rows = [{"instruction": str(i), "output": "x"} for i in range(17)]
        a = data.split_rows(rows, [70, 20, 10], seed=7)
        b = data.split_rows(rows, [70, 20, 10], seed=7)
        self.assertEqual(a, b)
        self.assertEqual(sum(len(p) for p in a), 17)
        self.assertTrue(all(a))
        self.assertNotEqual(a, data.split_rows(rows, [70, 20, 10], seed=8))

    def test_clean_operations(self):
        rows = [{"text": "a"}, {"text": "a"}, {"text": ""}, {"text": "long text"}]
        self.assertEqual(len(data.clean_rows(rows, "remove_duplicates")), 3)
        self.assertEqual(len(data.clean_rows(rows, "remove_empty")), 3)
        self.assertEqual(len(data.clean_rows(rows, "max_chars", 3)), 3)
        with self.assertRaises(ShikhiConfigError):
            data.clean_rows(rows, "max_chars", 0)


class CommandSafetyTests(InTempDir):
    def _adapter(self):
        Path("adapter").mkdir()
        Path("adapter/adapter_config.json").write_text("{}")
        Path("adapter/weights.bin").write_bytes(b"abc")

    def test_publish_writes_verifiable_manifest_and_refuses_overwrite(self):
        self._adapter()
        st = shikhi.State()
        st.adapter_dir, st.model_id = "adapter", "org/model"
        shikhi.do_publish(st, {"dir": "out"})
        manifest = json.loads(Path("out", exporting.MANIFEST_NAME).read_text())
        self.assertEqual(manifest["base_model"], "org/model")
        self.assertEqual(manifest["files"]["weights.bin"], exporting.sha256_file(Path("adapter/weights.bin")))
        self.assertNotIn(exporting.MANIFEST_NAME, manifest["files"])
        with self.assertRaisesRegex(ShikhiError, "already exists"):
            shikhi.do_publish(st, {"dir": "out"})

    def test_publish_rejects_escape(self):
        self._adapter()
        st = shikhi.State()
        st.adapter_dir = "adapter"
        with self.assertRaises(ShikhiSecurityError):
            shikhi.do_publish(st, {"dir": "../evil"})

    def test_quiz_report_is_written_atomically_and_never_overwritten(self):
        st = shikhi.State()
        st.datasets["t"] = [{"instruction": "q", "output": "a"}]
        result = {"examples": 1, "exact_match": 1.0, "token_f1": 1.0}
        with patch.object(inference, "evaluate_dataset", return_value=result):
            shikhi.do_quiz(st, {"data": "t", "report": "rep/final.json"})
            with self.assertRaisesRegex(ShikhiError, "already exists"):
                shikhi.do_quiz(st, {"data": "t", "report": "rep/final.json"})
        self.assertEqual(json.loads(Path("rep/final.json").read_text())["results"], result)

    def test_agent_make_writes_csv_that_round_trips(self):
        reply = '{"instruction": "প্রশ্ন, একটি", "output": "উত্তর \\"ঠিক\\""}\nnot json\n{"instruction": "", "output": "x"}'
        with patch.object(agent, "agent_chat", return_value=reply):
            st = shikhi.execute('agent "pollinations"\nagent make 3 examples about "t" named gen')
        self.assertEqual(st.datasets["gen"], [{"instruction": "প্রশ্ন, একটি", "output": 'উত্তর "ঠিক"'}])
        self.assertEqual(data.load_knowledge("gen.csv"), st.datasets["gen"])

    def test_export_validates_before_touching_disk(self):
        with patch.dict(os.environ, {"LLAMA_CPP_DIR": self._tmp.name}):
            Path("convert_hf_to_gguf.py").write_text("")
            Path("merged").mkdir()
            with self.assertRaisesRegex(ShikhiConfigError, "must end in .gguf"):
                exporting.export_gguf("merged", "f16", "newdir/model.bin")
        self.assertFalse(Path("newdir").exists())

    def test_tool_timeout_is_reported(self):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("x", 5)), \
                self.assertRaisesRegex(ShikhiError, "timed out"):
            exporting.run_tool(["x"], "GGUF conversion", Path("out.gguf"))

    def test_agent_requires_https_and_key(self):
        st = shikhi.State()
        st.agent.update(base_url="http://insecure.example/v1", api_key_env=None)
        with self.assertRaisesRegex(ShikhiConfigError, "https"):
            agent.agent_chat(st, "s", "u")
        st.agent.update(base_url="https://x.example/v1", api_key_env="SHIKHI_TEST_KEY_MISSING")
        with self.assertRaisesRegex(ShikhiDependencyError, "SHIKHI_TEST_KEY_MISSING"):
            agent.agent_chat(st, "s", "u")

    def test_agent_response_size_cap(self):
        st = shikhi.State()
        st.agent.update(base_url="https://x.example/v1", api_key_env=None)

        class Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        with patch.dict(os.environ, {"SHIKHI_MAX_AGENT_BYTES": "1024"}), \
                patch("urllib.request.urlopen", return_value=Resp(b"x" * 5000)), \
                self.assertRaisesRegex(ShikhiError, "size limit"):
            agent.agent_chat(st, "s", "u")

    def test_agent_retries_then_succeeds(self):
        import urllib.error
        st = shikhi.State()
        st.agent.update(base_url="https://x.example/v1", api_key_env=None)
        good = io.BytesIO(json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode())
        good.__enter__ = lambda s=good: s
        good.__exit__ = lambda *a: False
        err = urllib.error.HTTPError("https://x", 503, "busy", {}, io.BytesIO(b"busy"))
        with patch("urllib.request.urlopen", side_effect=[err, good]), patch("time.sleep") as sleep:
            self.assertEqual(agent.agent_chat(st, "s", "u"), "hi")
        sleep.assert_called_once()
        bad = urllib.error.HTTPError("https://x", 401, "no", {}, io.BytesIO(b"denied"))
        with patch("urllib.request.urlopen", side_effect=bad), patch("time.sleep") as sleep, \
                self.assertRaisesRegex(ShikhiError, "HTTP 401"):
            agent.agent_chat(st, "s", "u")
        sleep.assert_not_called()


class ChatTemplateTests(unittest.TestCase):
    class Tok:
        chat_template = "x"
        eos_token = "<e>"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
            return text + ("<assistant>" if add_generation_prompt else "")

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [ord(c) for c in text]}

    def test_inference_prompt_matches_training_prompt(self):
        tok = self.Tok()
        prompt, add_special = inference.build_prompt(tok, "hi")
        self.assertEqual((prompt, add_special), ("<user>hi<assistant>", False))
        row = {"instruction": "hi", "output": "yo"}
        item = _tokenize_supervised_rows(tok, [row], max_length=500)[0]
        prompt_ids = [ord(c) for c in prompt]
        self.assertEqual(item["labels"][:len(prompt_ids)], [-100] * len(prompt_ids))
        self.assertTrue(all(label != -100 for label in item["labels"][len(prompt_ids):]))

    def test_fallback_prompt_without_template(self):
        class Plain:
            chat_template = None
        prompt, add_special = inference.build_prompt(Plain(), "q")
        self.assertEqual(prompt, "### Instruction:\nq\n\n### Response:\n")
        self.assertTrue(add_special)

    def test_mapping_and_tensor_like_outputs_are_accepted(self):
        class Tensorish(list):
            def tolist(self): return list(self)

        class Mapped:
            chat_template = "x"
            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                return {"input_ids": Tensorish([1, 2, 3])}
        self.assertEqual(render_chat_ids(Mapped(), [{"role": "user", "content": "x"}], True), [1, 2, 3])

    def test_system_message_is_included(self):
        tok = self.Tok()
        item = _tokenize_supervised_rows(tok, [{"instruction": "i", "output": "o", "system": "S"}], 500)[0]
        self.assertTrue("<system>S" in "".join(chr(i) for i in item["input_ids"]))


class ConfigTests(unittest.TestCase):
    def test_resume_and_bool_validation(self):
        with self.assertRaises(ShikhiConfigError):
            teach_config({"data": "d", "resume": ""})
        with self.assertRaises(ShikhiConfigError):
            teach_config({"data": "d", "epochs": True})
        self.assertEqual(teach_config({"data": "d", "resume": "ckpt/x"})["resume"], "ckpt/x")

    def test_defaults_are_complete(self):
        cfg = teach_config({"data": "d"})
        self.assertEqual((cfg["epochs"], cfg["bits"], cfg["device"], cfg["grad_accum"]), (3, 4, "auto", 1))


class LowbitCachingTests(unittest.TestCase):
    def test_engine_is_created_once(self):
        created = []

        class FakeLlama:
            def __init__(self, **kw): created.append(kw)
            def create_chat_completion(self, **kw):
                return {"choices": [{"message": {"content": " ok "}}]}

        fake = type(sys)("llama_cpp")
        fake.Llama = FakeLlama
        st = shikhi.State()
        st.lowbit_config = {"model": "m.gguf", "precision": "2", "backend": "llamacpp", "device": "cpu"}
        with patch.dict(sys.modules, {"llama_cpp": fake}):
            self.assertEqual(lowbit.lowbit_generate(st, "a"), "ok")
            self.assertEqual(lowbit.lowbit_generate(st, "b"), "ok")
        self.assertEqual(len(created), 1)


class CliTests(InTempDir):
    def _write(self, name, text):
        Path(name).write_text(text, encoding="utf-8")

    def _main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                shikhi.main(list(argv))
            except SystemExit as exc:
                code = exc.code or 0
        return code, out.getvalue(), err.getvalue()

    def test_json_plan_output(self):
        self._write("p.ai", 'mission "বাংলা"\n')
        code, out, _ = self._main("run", "p.ai", "--plan", "--json")
        payload = json.loads(out)
        self.assertEqual((code, payload["ok"], payload["mode"], payload["mission"]), (0, True, "plan", "বাংলা"))
        self.assertEqual(payload["version"], shikhi.__version__)

    def test_check_reports_all_errors_with_exit_code_2(self):
        self._write("p.ai", 'bogus\nmission "ok"\nteach brain with d epohcs 1\n')
        code, _, err = self._main("p.ai", "--check")
        self.assertEqual(code, 2)
        self.assertIn("line 1", err)
        self.assertIn("line 3", err)
        code, _, err = self._main("p.ai", "--check", "--json")
        report = json.loads(err)
        self.assertEqual([e["line"] for e in report["errors"]], [1, 3])
        self.assertEqual(report["errors"][0]["code"], "E_SYNTAX")

    def test_runtime_and_dependency_exit_codes(self):
        self._write("a.ai", 'knowledge "missing.csv"\n')
        code, _, err = self._main("a.ai")
        self.assertEqual(code, 1)
        self.assertIn("file not found", err)
        self._write("b.ai", 'lowbit "m.gguf" precision 2 backend llamacpp device cpu\n')
        Path("m.gguf").write_bytes(b"x")
        self._write("c.ai", 'lowbit "m.gguf" precision 2 backend llamacpp device cpu\ntalk "hi"\n')
        with patch.dict(sys.modules, {"llama_cpp": None}):
            code, _, err = self._main("c.ai")
        self.assertEqual(code, 3)
        self.assertIn("llama-cpp-python", err)

    def test_workdir_option(self):
        Path("proj").mkdir()
        Path("proj/d.csv").write_text("instruction,output\nq,a\n")
        self._write("w.ai", 'knowledge "d.csv" named d\n')
        code, out, _ = self._main("w.ai", "--plan", "--workdir", "proj")
        self.assertEqual(code, 0)
        self.assertIn("loaded 1 rows", out)

    def test_doctor(self):
        code, out, _ = self._main("doctor", "--json")
        report = json.loads(out)
        self.assertEqual((code, report["shikhi"]), (0, shikhi.__version__))
        self.assertIn("torch", report["packages"])
        code, out, _ = self._main("doctor")
        self.assertIn("training stack", out)

    def test_broken_pipe_exits_quietly(self):
        from shikhi import cli
        with patch.object(cli, "_main", side_effect=BrokenPipeError), self.assertRaises(SystemExit) as ctx:
            cli.main(["x.ai"])
        self.assertEqual(ctx.exception.code, 1)

    def test_missing_program_file(self):
        code, _, err = self._main("nope.ai")
        self.assertEqual(code, 1)
        self.assertIn("cannot read program", err)

    def test_python_dash_m_entry_point(self):
        env = {**os.environ, "PYTHONPATH": str(Path(shikhi.__file__).resolve().parents[1])}
        done = subprocess.run([sys.executable, "-m", "shikhi", "--version"], capture_output=True, text=True, env=env)
        self.assertEqual(done.returncode, 0)
        self.assertIn(shikhi.__version__, done.stdout)


class VersionTests(unittest.TestCase):
    def test_single_source_of_truth(self):
        from shikhi import _version
        self.assertEqual(shikhi.__version__, _version.__version__)
        self.assertEqual(shikhi.VERSION, _version.__version__)
        root = Path(__file__).resolve().parents[1]
        self.assertIn('"shikhi._version.__version__"', (root / "pyproject.toml").read_text())
        self.assertIn(f"## {_version.__version__}", (root / "CHANGELOG.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
