"""Mocked low-bit inference matrix; no real model weights or GPU are used."""
from __future__ import annotations
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import shikhi  # noqa: E402


def main():
    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp, "fixture.gguf")
        model.write_bytes(b"mock fixture only; not a real GGUF model")
        for device, expected_layers in (("cpu", 0), ("gpu", -1)):
            state = shikhi.State()
            shikhi.configure_lowbit(state, {"model": str(model), "precision": "2",
                "backend": "llamacpp", "device": device})
            fake = MagicMock()
            fake.llama_supports_gpu_offload.return_value = True
            fake_model = MagicMock()
            fake_model.create_chat_completion.return_value = {
                "choices": [{"message": {"content": f"mock {device} response"}}]}
            fake.Llama.return_value = fake_model
            with patch.dict("sys.modules", {"llama_cpp": fake}):
                answer = shikhi.lowbit_generate(state, "test prompt")
            assert answer == f"mock {device} response"
            assert fake.Llama.call_args.kwargs["n_gpu_layers"] == expected_layers
            print(f"PASS 2-bit GGUF dispatch / {device.upper()} (mocked)")
            passed += 1

        state = shikhi.State()
        shikhi.configure_lowbit(state, {"model": str(model), "precision": "1.58",
            "backend": "bitnet", "device": "cpu"})
        runner = Path(tmp, "run_inference.py")
        runner.write_text("# mock runner")
        with patch.dict(os.environ, {"BITNET_RUNNER": str(runner)}), \
             patch("subprocess.run", return_value=MagicMock(stdout="mock BitNet response")):
            assert shikhi.lowbit_generate(state, "test prompt") == "mock BitNet response"
        print("PASS 1.58-bit BitNet / CPU (mocked)")
        passed += 1

        try:
            shikhi.configure_lowbit(shikhi.State(), {"model": str(model), "precision": "1.58",
                "backend": "bitnet", "device": "gpu"})
        except shikhi.ShikhiError as exc:
            assert "not exposed" in str(exc)
            print("PASS 1.58-bit BitNet / GPU correctly reports unsupported")
            passed += 1
        else:
            raise AssertionError("BitNet GPU should not be claimed supported")
    print(f"\n{passed}/4 low-bit simulation scenarios passed")


if __name__ == "__main__":
    main()
