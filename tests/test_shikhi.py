"""Regression tests for Shikhi Stage 1. Standard library only."""
import os
import tempfile
import unittest
from unittest.mock import patch
import shikhi


def run_program(text, dry_run=True):
    return shikhi.run(text, dry_run=dry_run)


class ParserTests(unittest.TestCase):
    def test_english_bangla_aliases(self):
        self.assertEqual(shikhi.parse_statement('লক্ষ্য "সহকারী"')[0], "mission")
        self.assertEqual(shikhi.parse_statement('তথ্য "x.csv" নাম qa')[1]["name"], "qa")
        self.assertEqual(shikhi.parse_statement("ভাগ qa 80/20 মধ্যে train, test")[1]["left"], "train")
        self.assertEqual(shikhi.parse_statement("শেখাও মস্তিষ্ক সাথে qa 4 বার")[1]["epochs"], 4)
        self.assertEqual(shikhi.parse_statement("পরীক্ষা মস্তিষ্ক উপর test")[1]["data"], "test")

    def test_malformed_statements_raise_shikhi_error(self):
        for line in ("", "knowledge", "divide qa banana into a, b",
                     "divide qa 80/30 into a, b", "teach", "agent make 2 examples about x",
                     'agent make 0 examples about "x" named y'):
            if line == "":
                continue
            with self.subTest(line=line), self.assertRaises(shikhi.ShikhiError):
                shikhi.parse_statement(line)

    def test_quoted_hash_and_unclosed_quote(self):
        self.assertEqual(shikhi.strip_comment('mission "a # b" # c'), 'mission "a # b"')
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.parse_statement('mission "unfinished')

    def test_teach_options(self):
        _, args = shikhi.parse_statement("teach brain with train epochs 5 lora 8 bits 16 lr 0.001 batch 4")
        self.assertEqual((args["epochs"], args["lora"], args["bits"], args["lr"], args["batch"]),
                         (5, 8, 16, 0.001, 4))
        self.assertEqual(args["device"], "auto")

    def test_teach_tpu_device_option(self):
        _, args = shikhi.parse_statement("teach brain with train bits 16 device tpu")
        self.assertEqual(args["device"], "tpu")
        self.assertEqual(shikhi._teach_config(args)["device"], "tpu")

    def test_tpu_rejects_unimplemented_low_precision_training(self):
        with self.assertRaisesRegex(shikhi.ShikhiError, "4-bit and 8-bit TPU training"):
            shikhi._teach_config({"data": "train", "bits": 4, "device": "tpu"})

    def test_tpu_probe_fails_closed_without_tpu(self):
        class NoTPUTorch:
            @staticmethod
            def ones(*args, **kwargs):
                raise RuntimeError("no TPU device")
        with self.assertRaisesRegex(shikhi.ShikhiError, "TPU was requested"):
            shikhi._require_tpu(NoTPUTorch)

    def test_tpu_probe_executes_and_materialises(self):
        class FakeTensor:
            shape = (2, 2)
            def __matmul__(self, other): return self
            def cpu(self): return self
        class FakeTPUTorch:
            @staticmethod
            def ones(*args, **kwargs):
                if kwargs.get("device") != "tpu": raise AssertionError("wrong device")
                return FakeTensor()
        shikhi._require_tpu(FakeTPUTorch)

    def test_tpu_requires_transformers_five_or_newer(self):
        with self.assertRaisesRegex(shikhi.ShikhiError, "requires Transformers 5.x"):
            shikhi._require_tpu_transformers_version(type("T", (), {"__version__": "4.57.0"}))
        shikhi._require_tpu_transformers_version(type("T", (), {"__version__": "5.0.0"}))


    def test_original_core_examples_parse(self):
        cases = [
            ('mission "Bangla help desk"', "mission"),
            ('knowledge "my data.csv" named d', "knowledge"),
            ('divide mydata 90/10 into trainset, testset', "divide"),
            ('brain "org/model-1b"', "brain"),
            ('teach brain with trainset for 5 epochs', "teach"),
            ('quiz brain on testset', "quiz"),
            ('publish brain to "my folder"', "publish"),
            ('কথা "ভূমি রেকর্ড কীভাবে চেক করব?"', "talk"),
            ('agent make 30 examples about "land records bd" named landdata', "agent"),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(shikhi.parse_statement(line)[0], expected)

    def test_publish_default_and_bangla_named(self):
        self.assertEqual(shikhi.parse_statement("publish brain")[1]["dir"], "shikhi_output")
        self.assertEqual(shikhi.parse_statement('তথ্য "qa.csv" نام qa')[1]["name"], "qa")


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.csv = os.path.join(self.tmp.name, "qa.csv")
        with open(self.csv, "w", encoding="utf-8") as f:
            f.write("instruction,output\nপ্রশ্ন,উত্তর\nদ্বিতীয়,জবাব\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_valid_csv(self):
        self.assertEqual(len(shikhi.load_knowledge(self.csv)), 2)

    def test_reject_bad_schema_and_json_shape(self):
        path = os.path.join(self.tmp.name, "bad.csv")
        with open(path, "w") as f:
            f.write("question,answer\nq,a\n")
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.load_knowledge(path)
        path = os.path.join(self.tmp.name, "bad.json")
        with open(path, "w") as f:
            f.write('[1,2]')
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.load_knowledge(path)

    def test_split_preserves_rows_and_rejects_collisions(self):
        st = shikhi.State()
        st.datasets["qa"] = shikhi.load_knowledge(self.csv)
        shikhi.do_divide(st, {"name":"qa", "pct":50, "left":"train", "right":"test"})
        self.assertEqual(len(st.datasets["train"]) + len(st.datasets["test"]), 2)
        self.assertEqual(len(st.datasets["train"]), 1)
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_divide(st, {"name":"train", "pct":50, "left":"test", "right":"other"})

    def test_split_requires_at_least_two_rows(self):
        st = shikhi.State()
        st.datasets["one"] = [{"instruction":"x", "output":"y"}]
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_divide(st, {"name":"one", "pct":90, "left":"a", "right":"b"})

    def test_show_empty_dataset_does_not_crash(self):
        st = shikhi.State()
        st.datasets["empty"] = []
        shikhi.do_show(st, {"text":"empty"})
        self.assertIn("(empty)", st.steps[-1][1])


class RunnerTests(unittest.TestCase):
    def test_check_is_syntax_only(self):
        with patch.object(shikhi, "HANDLERS", side_effect=AssertionError("handler ran")):
            st = shikhi.run('knowledge "missing.csv" named data', check_only=True)
        self.assertTrue(st.check_only)

    def test_plan_does_not_call_network(self):
        with patch.object(shikhi, "agent_chat", side_effect=AssertionError("network called")):
            st = run_program('agent "pollinations"\nagent make 5 examples about "topic" named gen')
        self.assertFalse(any("created" in msg for _, msg in st.steps))

    def test_line_numbered_errors(self):
        with self.assertRaises(shikhi.ShikhiError) as ctx:
            run_program('mission "ok"\nknowledge')
        self.assertIn("line 2", str(ctx.exception))

    def test_teach_requires_model_and_valid_config(self):
        st = shikhi.State()
        st.datasets["d"] = [{"instruction":"q", "output":"a"}]
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_teach(st, {"data":"d"})
        st.model_id = "org/model"
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_teach(st, {"data":"d", "epochs":0})


if __name__ == "__main__":
    unittest.main(verbosity=2)

class Stage2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def test_adapter_tokenizer_falls_back_to_base_model(self):
        calls = []
        expected = object()
        class FakeAutoTokenizer:
            @classmethod
            def from_pretrained(cls, source):
                calls.append(source)
                if source == "adapter":
                    raise OSError("adapter has no tokenizer files")
                return expected
        result = shikhi._load_adapter_tokenizer(FakeAutoTokenizer, "adapter", "org/base")
        self.assertIs(result, expected)
        self.assertEqual(calls, ["adapter", "org/base"])

    def test_adapter_tokenizer_prefers_adapter_assets(self):
        expected = object()
        calls = []
        class FakeAutoTokenizer:
            @classmethod
            def from_pretrained(cls, source):
                calls.append(source)
                return expected
        result = shikhi._load_adapter_tokenizer(FakeAutoTokenizer, "adapter", "org/base")
        self.assertIs(result, expected)
        self.assertEqual(calls, ["adapter"])

    def test_adapter_tokenizer_reports_failure_when_both_sources_fail(self):
        class FakeAutoTokenizer:
            @classmethod
            def from_pretrained(cls, source):
                raise OSError("not available: " + source)
        with self.assertRaisesRegex(shikhi.ShikhiError, "adapter.*base model"):
            shikhi._load_adapter_tokenizer(FakeAutoTokenizer, "adapter", "org/base")

    def _state_with_adapter(self):
        st = shikhi.State()
        st.model_id = "org/test-model"
        adapter = os.path.join(self.tmp.name, "adapter")
        os.mkdir(adapter)
        with open(os.path.join(adapter, "adapter_config.json"), "w") as f:
            f.write("{}")
        st.adapter_dir = adapter
        return st

    def test_teach_invokes_training_only_in_live_mode(self):
        st = shikhi.State()
        st.model_id = "org/test-model"
        st.datasets["train"] = [{"instruction": "Q", "output": "A"}]
        args = {"data": "train", "epochs": 1, "lora": 8, "bits": 16, "lr": 0.0002, "batch": 1}
        with patch.object(shikhi, "real_train") as train:
            st.dry_run = True
            shikhi.do_teach(st, args)
            train.assert_not_called()
            st.dry_run = False
            shikhi.do_teach(st, args)
            train.assert_called_once_with(st)

    def test_training_text_formats_instruction_records(self):
        text = shikhi._training_text({"instruction": "Question", "input": "Context", "output": "Answer"})
        self.assertIn("Question", text)
        self.assertIn("Context", text)
        self.assertIn("Answer", text)

    def test_quiz_metrics_with_mocked_generation(self):
        st = self._state_with_adapter()
        st.datasets["test"] = [{"instruction": "Q1", "output": "the correct answer"},
                                {"instruction": "Q2", "output": "another answer"}]
        with patch.object(shikhi, "generate_answer", side_effect=["the correct answer", "another answer"]):
            result = shikhi.evaluate_dataset(st, "test")
        self.assertEqual(result["examples"], 2)
        self.assertEqual(result["exact_match"], 1.0)
        self.assertEqual(result["token_f1"], 1.0)

    def test_quiz_requires_instruction_and_output(self):
        st = shikhi.State()
        st.datasets["test"] = [{"text": "only text"}]
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.evaluate_dataset(st, "test")

    def test_talk_calls_generation_backend(self):
        st = shikhi.State()
        with patch.object(shikhi, "generate_answer", return_value="A verified answer") as generate:
            shikhi.do_talk(st, {"text": "Question?"})
        generate.assert_called_once_with(st, "Question?")
        self.assertIn("A verified answer", st.steps[-1][1])

    def test_publish_copies_adapter_and_refuses_overwrite(self):
        st = self._state_with_adapter()
        shikhi.do_publish(st, {"dir": "published_model"})
        self.assertTrue(os.path.isfile("published_model/adapter_config.json"))
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_publish(st, {"dir": "published_model"})

    def test_publish_requires_adapter_and_rejects_traversal(self):
        st = shikhi.State()
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_publish(st, {"dir": "out"})
        st = self._state_with_adapter()
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_publish(st, {"dir": "../outside"})

    def test_plan_quiz_talk_publish_do_not_call_runtime_or_copy(self):
        st = shikhi.State()
        st.dry_run = True
        st.datasets["test"] = [{"instruction": "Q", "output": "A"}]
        with patch.object(shikhi, "generate_answer", side_effect=AssertionError("model called")), \
             patch.object(shikhi.shutil, "copytree", side_effect=AssertionError("copy called")):
            shikhi.do_quiz(st, {"data": "test"})
            shikhi.do_talk(st, {"text": "Q"})
            shikhi.do_publish(st, {"dir": "out"})

    def test_run_teach_then_quiz_uses_training_and_evaluation(self):
        program = '''
mission "test"
brain "org/test-model"
'''
        st = shikhi.State()
        st.model_id = "org/test-model"
        st.datasets["train"] = [{"instruction": "Q", "output": "A"}]
        st.datasets["test"] = [{"instruction": "Q", "output": "A"}]
        with patch.object(shikhi, "real_train") as train, \
             patch.object(shikhi, "generate_answer", return_value="A"):
            shikhi.do_teach(st, {"data": "train", "epochs": 1, "lora": 8, "bits": 16, "lr": 0.0002, "batch": 1})
            train.assert_called_once_with(st)
            result = shikhi.evaluate_dataset(st, "test")
        self.assertEqual(result["exact_match"], 1.0)

    def test_lora_target_module_detection_for_split_and_fused_layouts(self):
        class DummyModel:
            def __init__(self, names):
                self.names = names
            def named_modules(self):
                return [(name, object()) for name in self.names]
        self.assertEqual(shikhi._find_lora_target_modules(DummyModel(
            ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
             "model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.o_proj"])),
            ["q_proj", "k_proj", "v_proj", "o_proj"])
        self.assertEqual(shikhi._find_lora_target_modules(DummyModel(["transformer.h.0.attn.c_attn"])),
                         ["c_attn"])
        with self.assertRaises(shikhi.ShikhiError):
            shikhi._find_lora_target_modules(DummyModel(["some.other.layer"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
