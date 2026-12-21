"""Tests for low-bit inference configuration and backend dispatch."""
import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock
import shutil

import shikhi
from shikhi import agent, inference, interpreter, lowbit, training


class LowBitConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = os.path.join(self.tmp.name, "model.gguf")
        with open(self.model, "wb") as f:
            f.write(b"test fixture; not a real GGUF model")

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_lowbit_command(self):
        kw, args = shikhi.parse_statement(
            f'lowbit "{self.model}" precision 2 backend llamacpp device cpu')
        self.assertEqual(kw, "lowbit")
        self.assertEqual((args["precision"], args["backend"], args["device"]),
                         ("2", "llamacpp", "cpu"))

    def test_configure_2bit_cpu(self):
        st = shikhi.State()
        shikhi.configure_lowbit(st, {"model": self.model, "precision": "2",
                                     "backend": "llamacpp", "device": "cpu"})
        self.assertEqual(st.lowbit_config["device"], "cpu")

    def test_configure_2bit_gpu(self):
        st = shikhi.State()
        shikhi.configure_lowbit(st, {"model": self.model, "precision": "2",
                                     "backend": "llamacpp", "device": "gpu"})
        self.assertEqual(st.lowbit_config["device"], "gpu")

    def test_configure_bitnet_158_cpu(self):
        st = shikhi.State()
        shikhi.configure_lowbit(st, {"model": self.model, "precision": "1.58",
                                     "backend": "bitnet", "device": "cpu"})
        self.assertEqual(st.lowbit_config["backend"], "bitnet")

    def test_bitnet_gpu_is_rejected_explicitly(self):
        st = shikhi.State()
        with self.assertRaisesRegex(shikhi.ShikhiError, "not exposed"):
            shikhi.configure_lowbit(st, {"model": self.model, "precision": "1.58",
                                         "backend": "bitnet", "device": "gpu"})

    def test_precision_backend_mismatch_rejected(self):
        st = shikhi.State()
        with self.assertRaises(shikhi.ShikhiError):
            shikhi.configure_lowbit(st, {"model": self.model, "precision": "1.58",
                                         "backend": "llamacpp", "device": "cpu"})

    def test_missing_model_rejected(self):
        st = shikhi.State()
        with self.assertRaisesRegex(shikhi.ShikhiError, "not found"):
            shikhi.configure_lowbit(st, {"model": self.model + ".missing", "precision": "2",
                                         "backend": "llamacpp", "device": "cpu"})

    def test_llamacpp_cpu_dispatch_mocked(self):
        st = shikhi.State()
        shikhi.configure_lowbit(st, {"model": self.model, "precision": "2",
                                     "backend": "llamacpp", "device": "cpu"})
        fake_module = MagicMock()
        fake_model = MagicMock()
        fake_model.create_chat_completion.return_value = {
            "choices": [{"message": {"content": "mock answer"}}]}
        fake_module.Llama.return_value = fake_model
        with patch.dict("sys.modules", {"llama_cpp": fake_module}):
            self.assertEqual(shikhi.lowbit_generate(st, "hello"), "mock answer")
        fake_module.Llama.assert_called_once()
        self.assertEqual(fake_module.Llama.call_args.kwargs["n_gpu_layers"], 0)

    def test_llamacpp_gpu_dispatch_mocked(self):
        st = shikhi.State()
        shikhi.configure_lowbit(st, {"model": self.model, "precision": "2",
                                     "backend": "llamacpp", "device": "gpu"})
        fake_module = MagicMock()
        fake_module.llama_supports_gpu_offload.return_value = True
        fake_model = MagicMock()
        fake_model.create_chat_completion.return_value = {
            "choices": [{"message": {"content": "mock gpu answer"}}]}
        fake_module.Llama.return_value = fake_model
        with patch.dict("sys.modules", {"llama_cpp": fake_module}):
            self.assertEqual(shikhi.lowbit_generate(st, "hello"), "mock gpu answer")
        self.assertEqual(fake_module.Llama.call_args.kwargs["n_gpu_layers"], -1)

    def test_talk_uses_configured_lowbit_backend(self):
        st = shikhi.State()
        st.lowbit_config = {"model": self.model, "precision": "2",
                            "backend": "llamacpp", "device": "cpu"}
        with (
            patch.object(lowbit, "lowbit_generate", return_value="low-bit answer") as lowbit_mock,
            patch.object(inference, "generate_answer") as standard,
        ):
            shikhi.do_talk(st, {"text": "hello"})
        lowbit_mock.assert_called_once_with(st, "hello")
        standard.assert_not_called()
        self.assertIn("low-bit answer", st.steps[-1][1])

    def test_bitnet_runner_dispatch_mocked(self):
        st = shikhi.State()
        shikhi.configure_lowbit(st, {"model": self.model, "precision": "1.58",
                                     "backend": "bitnet", "device": "cpu"})
        runner = os.path.join(self.tmp.name, "run_inference.py")
        with open(runner, "w") as f:
            f.write("# mocked runner")
        completed = MagicMock(stdout="BitNet answer\n")
        with patch.dict(os.environ, {"BITNET_RUNNER": runner}), \
             patch("subprocess.run", return_value=completed) as run:
            self.assertEqual(shikhi.lowbit_generate(st, "hello"), "BitNet answer")
        self.assertIn("-m", run.call_args.args[0])
        self.assertNotIn("--device", run.call_args.args[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
