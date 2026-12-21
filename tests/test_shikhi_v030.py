"""Regression tests for the Shikhi 0.3.0 data-preparation milestone."""
import datetime
import os
import tempfile
import unittest
from unittest.mock import patch
import shikhi
from shikhi import inference


class DataPreparation030Tests(unittest.TestCase):
    def test_two_way_split_is_seeded_and_preserves_every_row(self):
        source = [{"instruction": f"q{i}", "output": f"a{i}"} for i in range(20)]
        first = shikhi.State()
        second = shikhi.State()
        first.datasets["raw"] = list(source)
        second.datasets["raw"] = list(source)
        first.sources["raw"] = {"provider": "huggingface", "dataset": "org/data", "license": "Apache-2.0"}
        args = {"name": "raw", "ratios": [80, 20], "destinations": ["train", "test"], "seed": 17}
        shikhi.do_divide(first, args)
        shikhi.do_divide(second, args)
        self.assertEqual(first.datasets, second.datasets)
        self.assertEqual(len(first.datasets["train"]), 16)
        self.assertEqual(len(first.datasets["test"]), 4)
        combined = first.datasets["train"] + first.datasets["test"]
        self.assertEqual({row["instruction"] for row in combined}, {row["instruction"] for row in source})
        self.assertEqual(first.sources["train"]["license"], "Apache-2.0")
        self.assertEqual(first.sources["train"]["split_ratio"], 80)
        self.assertEqual(first.sources["test"]["seed"], 17)

    def test_three_way_split_produces_train_validation_test(self):
        st = shikhi.State()
        st.datasets["raw"] = [{"instruction": f"q{i}", "output": f"a{i}"} for i in range(100)]
        kw, args = shikhi.parse_statement("divide raw 80/10/10 into train, valid, test seed 42")
        self.assertEqual(kw, "divide")
        shikhi.do_divide(st, args)
        self.assertEqual([len(st.datasets[name]) for name in ("train", "valid", "test")], [80, 10, 10])
        sets = [{row["instruction"] for row in st.datasets[name]} for name in ("train", "valid", "test")]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])

    def test_split_rejects_too_few_rows_and_name_collisions(self):
        st = shikhi.State()
        st.datasets["raw"] = [{"instruction": "q", "output": "a"}]
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_divide(st, {"name": "raw", "ratios": [80, 10, 10],
                                  "destinations": ["train", "valid", "test"], "seed": 42})
        st.datasets["train"] = []
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.do_divide(st, {"name": "raw", "ratios": [50, 50],
                                  "destinations": ["train", "test"], "seed": 42})

    def test_clean_removes_duplicates_and_reports_quality(self):
        st = shikhi.State()
        st.datasets["data"] = [
            {"instruction": "Q", "output": "A"},
            {"instruction": "Q", "output": "A"},
            {"instruction": "Q2", "output": ""},
            {"instruction": None, "output": None},
        ]
        shikhi.do_clean(st, {"name": "data", "operation": "remove_duplicates"})
        self.assertEqual(len(st.datasets["data"]), 3)
        report = shikhi.dataset_report(st.datasets["data"])
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["duplicates"], 0)
        self.assertEqual(report["empty_cells"], 3)

    def test_clean_max_chars_and_empty_rows(self):
        st = shikhi.State()
        st.datasets["data"] = [{"text": ""}, {"text": "short"}, {"text": "this is long"}]
        shikhi.do_clean(st, {"name": "data", "operation": "remove_empty"})
        self.assertEqual(len(st.datasets["data"]), 2)
        shikhi.do_clean(st, {"name": "data", "operation": "max_chars", "limit": 5})
        self.assertEqual(st.datasets["data"], [{"text": "short"}])

    def test_parser_accepts_clean_and_report_english_and_bangla(self):
        self.assertEqual(shikhi.parse_statement("clean train remove_duplicates")[0], "clean")
        self.assertEqual(shikhi.parse_statement("পরিষ্কার train remove_empty")[0], "clean")
        self.assertEqual(shikhi.parse_statement("report train")[0], "report")
        self.assertEqual(shikhi.parse_statement("প্রতিবেদন train")[0], "report")



    def test_fallback_training_masks_prompt_and_trains_completion(self):
        class TinyTokenizer:
            chat_template = None
            eos_token = "<eos>"
            def __call__(self, text, **kwargs):
                return {"input_ids": list(range(1, len(text.split()) + 1))}
        tokenizer = TinyTokenizer()
        rows = [{"instruction": "What is Shikhi?", "input": "Context", "output": "A language"}]
        item = shikhi._tokenize_supervised_rows(tokenizer, rows, max_length=100)[0]
        self.assertEqual(item["attention_mask"], [1] * len(item["input_ids"]))
        masked = [value for value in item["labels"] if value == -100]
        targets = [value for value in item["labels"] if value != -100]
        self.assertTrue(masked)
        self.assertTrue(targets)
        self.assertEqual(len(item["labels"]), len(item["input_ids"]))

    def test_native_chat_template_masks_user_turn(self):
        class ChatTokenizer:
            chat_template = "mock-template"
            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                return [1, 2, 3, 4, 5] if messages[-1]["role"] == "assistant" else [1, 2, 3]
        item = shikhi._tokenize_supervised_rows(
            ChatTokenizer(), [{"instruction": "question", "output": "answer"}], max_length=20
        )[0]
        self.assertEqual(item["labels"], [-100, -100, -100, 4, 5])

    def test_text_only_training_keeps_all_tokens_as_targets(self):
        class TinyTokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": [1, 2, 3]}
        item = shikhi._tokenize_supervised_rows(TinyTokenizer(), [{"text": "corpus text"}])[0]
        self.assertEqual(item["labels"], [1, 2, 3])

    def test_teach_parser_exposes_validation_checkpoint_and_seed_options(self):
        _, args = shikhi.parse_statement(
            "teach brain with trainset epochs 2 save_steps 50 keep_checkpoints 2 validation validset resume auto seed 123"
        )
        self.assertEqual(args["save_steps"], 50)
        self.assertEqual(args["keep_checkpoints"], 2)
        self.assertEqual(args["validation"], "validset")
        self.assertEqual(args["resume"], "auto")
        self.assertEqual(args["seed"], 123)
        cfg = shikhi._teach_config(args)
        self.assertEqual(cfg["save_steps"], 50)
        self.assertEqual(cfg["validation"], "validset")




    def test_gguf_export_uses_local_converter_and_checks_output(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                llama = os.path.join(directory, "llama.cpp")
                os.makedirs(llama, exist_ok=True)
                converter = os.path.join(llama, "convert_hf_to_gguf.py")
                open(converter, "w", encoding="utf-8").close()
                merged = os.path.join(directory, "merged")
                os.makedirs(merged)
                os.environ["LLAMA_CPP_DIR"] = llama
                st = shikhi.State()
                st.merged_dir = merged
                def fake_run(command, **kwargs):
                    output = command[command.index("--outfile") + 1]
                    with open(output, "wb") as handle:
                        handle.write(b"GGUF")
                with patch("subprocess.run", side_effect=fake_run):
                    shikhi.do_export(st, {"format": "gguf", "precision": "f16", "file": "out/model.gguf"})
                self.assertTrue(os.path.isfile("out/model.gguf"))
                self.assertEqual(st.exported_file, os.path.abspath("out/model.gguf"))
            finally:
                os.chdir(previous)
                os.environ.pop("LLAMA_CPP_DIR", None)

    def test_gguf_quantize_uses_local_binary_and_checks_output(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                llama = os.path.join(directory, "llama.cpp")
                binary_dir = os.path.join(llama, "build", "bin")
                os.makedirs(binary_dir)
                quantizer = os.path.join(binary_dir, "llama-quantize")
                open(quantizer, "w", encoding="utf-8").close()
                with open("input.gguf", "wb") as handle:
                    handle.write(b"GGUF")
                os.environ["LLAMA_CPP_DIR"] = llama
                st = shikhi.State()
                def fake_run(command, **kwargs):
                    with open(command[2], "wb") as handle:
                        handle.write(b"QUANT")
                with patch("subprocess.run", side_effect=fake_run):
                    shikhi.do_quantize(st, {"input": "input.gguf", "type": "q4_k_m", "output": "out/model-q4.gguf"})
                self.assertTrue(os.path.isfile("out/model-q4.gguf"))
                self.assertEqual(st.exported_file, os.path.abspath("out/model-q4.gguf"))
            finally:
                os.chdir(previous)
                os.environ.pop("LLAMA_CPP_DIR", None)



    def test_quiz_can_save_a_json_evaluation_report(self):
        _, args = shikhi.parse_statement('quiz brain on testset save "reports/final.json"')
        self.assertEqual(args["report"], "reports/final.json")
        st = shikhi.State()
        st.model_id = "org/model"
        st.datasets["testset"] = [{"instruction": "Q", "output": "A"}]
        result = {"examples": 1, "exact_match": 1.0, "token_f1": 1.0}
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                with patch.object(inference, "evaluate_dataset", return_value=result):
                    shikhi.do_quiz(st, args)
                import json
                with open("reports/final.json", encoding="utf-8") as handle:
                    payload = json.load(handle)
                self.assertEqual(payload["base_model"], "org/model")
                self.assertEqual(payload["results"], result)
            finally:
                os.chdir(previous)

    def test_download_parser_and_plan_are_offline(self):
        _, args = shikhi.parse_statement('download "BanglaLLM/bangla-alpaca" split train named bangla limit 10000')
        self.assertEqual(args, {"dataset": "BanglaLLM/bangla-alpaca", "split": "train",
                                "name": "bangla", "limit": 10000})
        st = shikhi.State()
        st.dry_run = True
        shikhi.do_download(st, args)
        self.assertEqual(st.datasets, {})
        self.assertEqual(st.steps[0][0], "DOWNLOAD")

    def test_download_records_source_and_reported_license(self):
        import types
        class FakeDataset:
            rows = [{"instruction": "Q", "output": "A"}, {"instruction": "Q2", "output": "A2"}]
            def __len__(self): return len(self.rows)
            def select(self, indices):
                clone = FakeDataset()
                clone.rows = [self.rows[i] for i in indices]
                return clone
            def __iter__(self): return iter(self.rows)
        fake = types.ModuleType("datasets")
        fake.load_dataset_builder = lambda dataset_id: types.SimpleNamespace(
            info=types.SimpleNamespace(license="Apache-2.0"))
        fake.load_dataset = lambda dataset_id, split: FakeDataset()
        st = shikhi.State()
        with patch.dict("sys.modules", {"datasets": fake}):
            shikhi.do_download(st, {"dataset": "org/data", "split": "train", "name": "data", "limit": 1})
        self.assertEqual(len(st.datasets["data"]), 1)
        self.assertEqual(st.sources["data"]["license"], "Apache-2.0")
        self.assertEqual(st.sources["data"]["rows"], 1)

    def test_model_lifecycle_commands_parse(self):
        self.assertEqual(shikhi.parse_statement('load "adapter_dir" base "org/model"')[0], "load")
        self.assertEqual(shikhi.parse_statement('merge brain to "merged_model"')[0], "merge")
        self.assertEqual(shikhi.parse_statement('export brain format gguf precision f16 to "model.gguf"')[0], "export")
        self.assertEqual(shikhi.parse_statement('quantize "model.gguf" to q4_k_m "model-q4.gguf"')[0], "quantize")
        self.assertEqual(shikhi.parse_statement("smoke_test brain")[0], "smoke_test")


    def test_smoke_test_brain_uses_default_prompt(self):
        _, args = shikhi.parse_statement("smoke_test brain")
        self.assertEqual(args["prompt"], "Reply with the word READY.")

    def test_output_path_rejects_traversal_and_absolute_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            os.chdir(directory)
            try:
                with self.assertRaises(shikhi.ShikhiError):
                    shikhi._safe_output_path("../outside")
                with self.assertRaises(shikhi.ShikhiError):
                    shikhi._safe_output_path(os.path.join(directory, "absolute.gguf"))
                self.assertEqual(shikhi._safe_output_path("inside/model.gguf").name, "model.gguf")
            finally:
                os.chdir(previous)

    def test_model_lifecycle_plan_does_not_execute_backends(self):
        st = shikhi.State()
        st.dry_run = True
        shikhi.do_load(st, {"adapter": "missing"})
        shikhi.do_merge(st, {"dir": "merged"})
        shikhi.do_export(st, {"file": "model.gguf", "precision": "f16", "format": "gguf"})
        shikhi.do_quantize(st, {"input": "missing.gguf", "output": "out.gguf", "type": "q4_k_m"})
        shikhi.do_smoke_test(st, {})
        self.assertEqual([kind for kind, _ in st.steps],
                         ["LOAD", "MERGE", "EXPORT", "QUANTIZE", "SMOKE"])


    def test_dataset_report_and_manifest_accept_datetime_fields(self):
        rows = [{"instruction": "Q", "output": "A",
                 "created_at": datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)}]
        report = shikhi.dataset_report(rows)
        manifest = shikhi._experiment_manifest("org/model", {"data": "train"}, rows)
        self.assertEqual(report["rows"], 1)
        self.assertEqual(len(manifest["train_dataset_sha256"]), 64)

    def test_checkpoint_manifest_tracks_model_data_and_material_config(self):
        cfg = {"data": "train", "epochs": 2, "resume": "auto", "bits": 16}
        rows = [{"instruction": "Q", "output": "A"}]
        first = shikhi._experiment_manifest("org/model", cfg, rows)
        same = shikhi._experiment_manifest("org/model", dict(cfg, resume="none"), rows)
        changed_data = shikhi._experiment_manifest("org/model", cfg, [{"instruction": "Q2", "output": "A"}])
        changed_model = shikhi._experiment_manifest("org/other", cfg, rows)
        self.assertEqual(first, same)
        self.assertNotEqual(first["train_dataset_sha256"], changed_data["train_dataset_sha256"])
        self.assertNotEqual(first["model_id"], changed_model["model_id"])

    def test_teach_checkpoint_options_are_validated(self):
        with self.assertRaises(shikhi.ShikhiError):
            shikhi._teach_config({"data": "train", "save_steps": 0})
        with self.assertRaises(shikhi.ShikhiError):
            shikhi._teach_config({"data": "train", "keep_checkpoints": 0})

    def test_split_parser_rejects_invalid_percentages(self):
        for program in (
            "divide raw 80/30 into train, test",
            "divide raw 80/10/5 into train, valid, test",
            "divide raw 80/10/10 into train, valid, test seed nope",
        ):
            with self.subTest(program=program), self.assertRaises(shikhi.ShikhiError):
                shikhi.parse_statement(program)


if __name__ == "__main__":
    unittest.main(verbosity=2)
