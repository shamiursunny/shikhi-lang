#!/usr/bin/env python3
"""
Shikhi checkpoint interruption and fresh-process recovery qualification.

Run in Kaggle from the repository root:
    python tests/kaggle_checkpoint_recovery_qualification.py --mode single
    python tests/kaggle_checkpoint_recovery_qualification.py --mode ddp

The test creates an isolated workspace and synthetic data. It deliberately
interrupts training immediately after the first saved checkpoint, verifies
optimizer/scheduler/trainer state, then resumes in a second OS process.
It is a qualification test, not a production certification tool.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any


SCRIPT = Path(__file__).resolve()


def write_inputs(root: Path) -> tuple[Path, Path]:
    data = root / "recovery.csv"
    program = root / "recovery.ai"
    with data.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["instruction", "output"])
        writer.writeheader()
        for i in range(40):
            writer.writerow({
                "instruction": f"Give the fixed recovery response for sample {i}.",
                "output": "Shikhi recovery checkpoint verified.",
            })
    program.write_text(
        f'knowledge "{data}" named recoverydata\n'
        "brain \"distilgpt2\"\n"
        "teach brain with recoverydata epochs 2 lora 8 bits 16 device gpu "
        "batch 2 save_steps 1 keep_checkpoints 4 resume auto seed 42\n",
        encoding="utf-8",
    )
    return data, program


def launch(root: Path, mode: str, stage: str, nproc: int) -> subprocess.CompletedProcess:
    evidence = root / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "SHIKHI_RECOVERY_ROOT": str(root),
        "SHIKHI_RECOVERY_EVIDENCE": str(evidence),
        "SHIKHI_RECOVERY_STAGE": stage,
    })
    command = [sys.executable, "-m", "torch.distributed.run",
               "--standalone", "--nnodes=1", f"--nproc_per_node={nproc}",
               str(SCRIPT), "--worker"]
    print("RUN:", " ".join(command), flush=True)
    return subprocess.run(command, env=env, check=False)


def inspect_checkpoint(root: Path) -> dict[str, Any]:
    directory = root / ".shikhi" / "checkpoints"
    candidates = []
    for path in directory.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and path.is_dir():
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return {"found": False, "directory": str(directory)}
    step, checkpoint = max(candidates, key=lambda item: item[0])
    required = ["trainer_state.json", "optimizer.pt", "scheduler.pt"]
    checks = {name: (checkpoint / name).is_file() for name in required}
    state = {}
    state_path = checkpoint / "trainer_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    return {
        "found": True, "path": str(checkpoint), "step_from_name": step,
        "global_step": state.get("global_step"),
        "required_files": checks,
        "all_required_files_present": all(checks.values()),
        "state": state,
    }


def run_driver(mode: str) -> int:
    import torch

    nproc = 1 if mode == "single" else 2
    if not torch.cuda.is_available() or torch.cuda.device_count() < nproc:
        print(f"FAIL: mode={mode} requires {nproc} visible CUDA GPU(s).")
        return 2

    root = Path(tempfile.mkdtemp(prefix=f"shikhi_recovery_{mode}_")).resolve()
    _, program = write_inputs(root)
    print("Workspace:", root, flush=True)

    interrupted = launch(root, mode, "interrupt", nproc)
    checkpoint = inspect_checkpoint(root)
    interrupt_evidence = []
    for path in sorted((root / "evidence").glob("interrupt_rank_*.json")):
        interrupt_evidence.append(json.loads(path.read_text(encoding="utf-8")))

    interruption_observed = (
        interrupted.returncode == 0
        and checkpoint.get("found") is True
        and checkpoint.get("all_required_files_present") is True
        and checkpoint.get("global_step", 0) >= 1
        and len(interrupt_evidence) == nproc
        and all(item.get("controlled_interruption") is True for item in interrupt_evidence)
    )

    resume_result = None
    final_checkpoint = None
    resume_evidence = []
    final_adapter = root / ".shikhi" / "trained_adapter"
    if interruption_observed:
        # A new torchrun invocation creates entirely new Python worker processes.
        resume_result = launch(root, mode, "resume", nproc)
        final_checkpoint = inspect_checkpoint(root)
        for path in sorted((root / "evidence").glob("resume_rank_*.json")):
            resume_evidence.append(json.loads(path.read_text(encoding="utf-8")))

    adapter_files = {
        name: (final_adapter / name).is_file()
        for name in ["adapter_config.json", "adapter_model.safetensors", "shikhi_model.json"]
    }
    resume_pass = bool(
        interruption_observed
        and resume_result is not None
        and resume_result.returncode == 0
        and final_checkpoint
        and final_checkpoint.get("global_step", 0) > checkpoint.get("global_step", 0)
        and len(resume_evidence) == nproc
        and all(item.get("training_completed") is True for item in resume_evidence)
        and all(item.get("resume_from_checkpoint_argument") for item in resume_evidence)
        and all(adapter_files.values())
    )
    summary = {
        "mode": mode,
        "nproc_per_node": nproc,
        "workspace": str(root),
        "interruption_process_exit_code": interrupted.returncode,
        "controlled_interruption_and_checkpoint_pass": interruption_observed,
        "checkpoint_before_resume": checkpoint,
        "interruption_worker_evidence": interrupt_evidence,
        "resume_process_exit_code": resume_result.returncode if resume_result else None,
        "checkpoint_after_resume": final_checkpoint,
        "resume_worker_evidence": resume_evidence,
        "final_adapter_checks": adapter_files,
        "resume_and_final_artifact_pass": resume_pass,
        "production_ready": False,
        "production_readiness": "NOT CERTIFIED",
    }
    (root / "evidence" / "recovery_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str), flush=True)
    return 0 if resume_pass else 1


def run_worker() -> int:
    root = Path(os.environ["SHIKHI_RECOVERY_ROOT"]).resolve()
    evidence_dir = Path(os.environ["SHIKHI_RECOVERY_EVIDENCE"]).resolve()
    stage = os.environ["SHIKHI_RECOVERY_STAGE"]
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    evidence_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    import transformers.trainer as trainer_module
    from transformers import Trainer as TrainerClass

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(local_rank)

    evidence: dict[str, Any] = {
        "stage": stage, "rank": rank, "local_rank": local_rank,
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "controlled_interruption": False,
        "training_completed": False,
        "error": None,
    }

    class ControlledInterruption(RuntimeError):
        pass

    original_init = TrainerClass.__init__
    original_train = TrainerClass.train

    def audited_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        evidence["trainer_initialized"] = True
        evidence["trainer_world_size"] = getattr(self.args, "world_size", None)
        if stage == "interrupt":
            from transformers import TrainerCallback

            class StopAfterFirstCheckpoint(TrainerCallback):
                def on_save(self, args, state, control, **callback_kwargs):
                    if state.global_step >= 1:
                        evidence["controlled_interruption"] = True
                        evidence["interrupted_global_step"] = state.global_step
                        raise ControlledInterruption(
                            "intentional qualification interruption after checkpoint save"
                        )
                    return control

            self.add_callback(StopAfterFirstCheckpoint())

    def audited_train(self, *args, **kwargs):
        evidence["resume_from_checkpoint_argument"] = kwargs.get("resume_from_checkpoint")
        result = original_train(self, *args, **kwargs)
        evidence["training_completed"] = True
        evidence["final_global_step"] = getattr(self.state, "global_step", None)
        evidence["train_metrics"] = getattr(result, "metrics", None)
        return result

    TrainerClass.__init__ = audited_init
    TrainerClass.train = audited_train
    try:
        import shikhi
        program = root / "recovery.ai"
        os.chdir(root)
        shikhi.run(program.read_text(encoding="utf-8"))
        evidence["shikhi_run_completed"] = True
    except ControlledInterruption as exc:
        evidence["error"] = repr(exc)
    except Exception as exc:
        evidence["error"] = repr(exc)
        evidence["traceback"] = traceback.format_exc()
    finally:
        TrainerClass.__init__ = original_init
        TrainerClass.train = original_train
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            try:
                torch.distributed.destroy_process_group()
            except Exception as exc:
                evidence["cleanup_error"] = repr(exc)
        path = evidence_dir / f"{stage}_rank_{rank}.json"
        path.write_text(json.dumps(evidence, indent=2, default=str), encoding="utf-8")
        print(f"Evidence written: {path}", flush=True)

    if stage == "interrupt":
        return 0 if evidence.get("controlled_interruption") else 1
    return 0 if evidence.get("training_completed") else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "ddp"], default="single")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    return run_worker() if args.worker else run_driver(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
