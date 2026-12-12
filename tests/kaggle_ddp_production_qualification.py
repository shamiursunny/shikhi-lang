#!/usr/bin/env python3
"""
Shikhi DDP and production-readiness qualification harness.

Single-node Kaggle:
    python tests/kaggle_ddp_production_qualification.py --launch-local

Multi-node:
    Set SHIKHI_DDP_WORKDIR, SHIKHI_DDP_PROGRAM and
    SHIKHI_DDP_EVIDENCE_DIR to paths accessible to every host, then run
    --worker under torchrun on each host. See README for launch details.

This is a diagnostic test, not a production certification tool.
TPU is intentionally excluded.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).resolve()


def write_synthetic_dataset(path: Path, count: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["instruction", "output"])
        writer.writeheader()
        for i in range(count):
            if i % 2 == 0:
                instruction = f"What does Shikhi support in example {i}?"
                output = "Shikhi supports bilingual English and Bangla AI workflows."
            else:
                instruction = f"Shikhi ki support kore example {i}?"
                output = "Shikhi English ebong Bangla AI workflow support kore."
            writer.writerow({"instruction": instruction, "output": output})


def write_program(dataset: Path, path: Path) -> None:
    program = f'''
knowledge "{dataset}" named rawdata
divide rawdata 80/10/10 into trainset, validset, testset seed 42
brain "distilgpt2"
teach brain with trainset epochs 3 lora 8 bits 16 device gpu batch 2 save_steps 10 resume none
quiz brain on testset
'''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(program.strip() + "\n", encoding="utf-8")


def run_baseline_checks() -> dict[str, Any]:
    """Run local static, dependency and regression checks without training."""
    repo_root = SCRIPT.parent.parent
    checks: dict[str, Any] = {}

    commands = {
        "python_compileall": [
            sys.executable, "-m", "compileall", "-q",
            str(repo_root / "shikhi.py"), str(repo_root / "tests"),
        ],
        "pip_dependency_consistency": [
            sys.executable, "-m", "pip", "check",
        ],
        "pytest_regression_suite": [
            sys.executable, "-m", "pytest", "-q",
        ],
        "shikhi_syntax_check": [
            sys.executable, str(repo_root / "shikhi.py"),
            "run", "examples/test.ai", "--check",
        ],
        "shikhi_plan_check": [
            sys.executable, str(repo_root / "shikhi.py"),
            "run", "examples/test.ai", "--plan",
        ],
    }

    for name, command in commands.items():
        try:
            result = subprocess.run(
                command,
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=1200,
                check=False,
            )
            checks[name] = {
                "passed": result.returncode == 0,
                "exit_code": result.returncode,
                "stdout_tail": result.stdout[-2500:],
                "stderr_tail": result.stderr[-2500:],
            }
        except subprocess.TimeoutExpired as exc:
            checks[name] = {
                "passed": False,
                "status": "timeout",
                "timeout_seconds": 1200,
                "stdout_tail": str(exc.stdout)[-1500:] if exc.stdout else "",
                "stderr_tail": str(exc.stderr)[-1500:] if exc.stderr else "",
            }
        except Exception as exc:
            checks[name] = {
                "passed": False,
                "status": "execution_error",
                "error": repr(exc),
            }

    try:
        audit = subprocess.run(
            [sys.executable, "-m", "pip_audit", "--version"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        checks["pip_audit_tool"] = {
            "available": audit.returncode == 0,
            "version_output": (audit.stdout or audit.stderr).strip(),
            "note": "Tool availability check only; vulnerability scan is not run automatically.",
        }
    except Exception as exc:
        checks["pip_audit_tool"] = {
            "available": False,
            "note": "pip-audit is not available or could not be checked.",
            "error": repr(exc),
        }

    required = [
        "python_compileall",
        "pip_dependency_consistency",
        "pytest_regression_suite",
        "shikhi_syntax_check",
        "shikhi_plan_check",
    ]
    checks["baseline_checks_pass"] = all(
        checks.get(name, {}).get("passed") is True for name in required
    )
    return checks


def run_local_launcher(workdir_arg: str | None) -> int:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("FAIL: local DDP qualification requires at least two CUDA GPUs.")
        return 2

    root = (
        Path(workdir_arg).expanduser().resolve()
        if workdir_arg
        else Path(tempfile.mkdtemp(prefix="shikhi_ddp_"))
    )
    root.mkdir(parents=True, exist_ok=True)
    evidence_dir = root / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    dataset = root / "qualification.csv"
    program = root / "qualification.ai"
    write_synthetic_dataset(dataset)
    write_program(dataset, program)

    env = os.environ.copy()
    env["SHIKHI_DDP_WORKDIR"] = str(root)
    env["SHIKHI_DDP_EVIDENCE_DIR"] = str(evidence_dir)
    env["SHIKHI_DDP_PROGRAM"] = str(program)

    command = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nnodes=1",
        f"--nproc_per_node={torch.cuda.device_count()}",
        str(SCRIPT), "--worker",
    ]

    print("=" * 72)
    print("SHIKHI DDP QUALIFICATION: SINGLE NODE")
    print("Workspace:", root)
    print("Visible GPUs:", torch.cuda.device_count())
    print("Command:", " ".join(command))
    print("=" * 72)

    started = time.time()
    completed = subprocess.run(command, env=env, check=False)
    duration = time.time() - started

    rank_results = []
    for result_file in sorted(evidence_dir.glob("rank_*.json")):
        try:
            rank_results.append(
                json.loads(result_file.read_text(encoding="utf-8"))
            )
        except Exception as exc:
            rank_results.append({
                "rank_file": str(result_file),
                "read_error": repr(exc),
            })

    expected_world = torch.cuda.device_count()
    observed_ranks = {
        item.get("rank") for item in rank_results if "rank" in item
    }
    all_ranks_reported = observed_ranks == set(range(expected_world))
    all_ddp = bool(rank_results) and all(
        item.get("trainer_wrapper_is_ddp") is True
        and item.get("process_group_initialized") is True
        and item.get("world_size") == expected_world
        and item.get("training_completed") is True
        for item in rank_results
    )
    rank_errors = [
        item for item in rank_results
        if item.get("error") or item.get("read_error")
    ]

    adapter_dir = root / ".shikhi" / "trained_adapter"
    required = [
        "adapter_config.json",
        "adapter_model.safetensors",
        "shikhi_model.json",
    ]
    artifact_checks = {
        name: (adapter_dir / name).is_file() for name in required
    }
    artifacts_valid = all(artifact_checks.values())

    baseline_checks = run_baseline_checks()

    summary = {
        "single_node_ddp_pass": (
            completed.returncode == 0
            and all_ranks_reported
            and all_ddp
            and not rank_errors
        ),
        "launcher_exit_code": completed.returncode,
        "wall_time_seconds": round(duration, 3),
        "all_ranks_reported": all_ranks_reported,
        "all_workers_used_ddp": all_ddp,
        "rank_errors": rank_errors,
        "artifact_checks": artifact_checks,
        "artifacts_valid": artifacts_valid,
        "baseline_checks": baseline_checks,
        "baseline_checks_pass": baseline_checks["baseline_checks_pass"],
        "multi_node_tested": False,
        "tpu_tested": False,
        "production_ready": False,
        "production_readiness": "NOT CERTIFIED",
        "production_gate_blockers": [
            "True multi-node run on at least two hosts is not included in a Kaggle single-node run.",
            "Checkpoint resume and fresh-process recovery remain separate tests.",
            "Representative held-out quality/generalization review is required.",
            "Security review and a dependency vulnerability scan are required.",
            "Reproducibility, failure recovery and operational monitoring require separate evidence.",
        ],
        "workspace": str(root),
        "rank_evidence": rank_results,
    }

    (evidence_dir / "qualification_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("QUALIFICATION SUMMARY")
    print(json.dumps(summary, indent=2, default=str))
    print("=" * 72)

    print("\nTRUE MULTI-NODE TEMPLATE")
    print("Run on both hosts with the same shared paths:")
    print("export SHIKHI_DDP_WORKDIR=/shared/shikhi-ddp")
    print("export SHIKHI_DDP_PROGRAM=/shared/shikhi-ddp/qualification.ai")
    print("export SHIKHI_DDP_EVIDENCE_DIR=/shared/shikhi-ddp/evidence")
    print("torchrun --nnodes=2 --nproc_per_node=1 \\")
    print("  --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR \\")
    print("  --master_port=29500 tests/kaggle_ddp_production_qualification.py --worker")
    print("Use NODE_RANK=0 on host 0 and NODE_RANK=1 on host 1.")
    print("Both hosts need compatible environments and access to the shared paths.")

    return 0 if (summary["single_node_ddp_pass"] and artifacts_valid and baseline_checks["baseline_checks_pass"]) else 1


def prepare_multinode(workdir_arg: str | None) -> int:
    if not workdir_arg:
        print("--prepare-multinode requires --workdir on shared storage.")
        return 2
    root = Path(workdir_arg).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    evidence_dir = root / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    dataset = root / "qualification.csv"
    program = root / "qualification.ai"
    write_synthetic_dataset(dataset)
    write_program(dataset, program)
    print("Prepared shared multi-node workspace:", root)
    print("SHIKHI_DDP_WORKDIR=", root)
    print("SHIKHI_DDP_PROGRAM=", program)
    print("SHIKHI_DDP_EVIDENCE_DIR=", evidence_dir)
    print("Make these exact paths available on every host.")
    print("Remove stale rank_*.json files from evidence/ before a new cluster run.")
    return 0


def run_worker() -> int:
    workdir = Path(os.environ["SHIKHI_DDP_WORKDIR"]).resolve()
    evidence_dir = Path(os.environ["SHIKHI_DDP_EVIDENCE_DIR"]).resolve()
    program_path = Path(os.environ["SHIKHI_DDP_PROGRAM"]).resolve()
    evidence_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    from transformers import Trainer as OriginalTrainer

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this worker.")
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} exceeds visible GPU count "
            f"{torch.cuda.device_count()}."
        )
    torch.cuda.set_device(local_rank)

    evidence: dict[str, Any] = {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "hostname": os.environ.get("HOSTNAME"),
        "cuda_device": torch.cuda.current_device(),
        "gpu_name": torch.cuda.get_device_name(local_rank),
        "trainer_initialized": False,
        "trainer_wrapper": None,
        "trainer_wrapper_is_ddp": False,
        "process_group_initialized": False,
        "training_completed": False,
        "global_step": None,
        "train_metrics": None,
        "peak_allocated_bytes": None,
        "error": None,
    }

    class AuditedTrainer(OriginalTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            evidence["trainer_initialized"] = True
            evidence["trainer_n_gpu"] = self.args.n_gpu
            evidence["trainer_world_size"] = self.args.world_size
            evidence["trainer_local_rank"] = self.args.local_rank
            evidence["parallel_mode"] = str(self.args.parallel_mode)

        def train(self, *args, **kwargs):
            result = super().train(*args, **kwargs)
            evidence["training_completed"] = True
            evidence["global_step"] = self.state.global_step
            evidence["train_metrics"] = getattr(result, "metrics", None)
            wrapped = getattr(self, "model_wrapped", None)
            evidence["trainer_wrapper"] = (
                type(wrapped).__name__ if wrapped is not None else None
            )
            evidence["trainer_wrapper_is_ddp"] = isinstance(
                wrapped, torch.nn.parallel.DistributedDataParallel
            )
            evidence["process_group_initialized"] = (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
            )
            return result

    original_trainer = transformers.Trainer
    started = time.time()

    try:
        transformers.Trainer = AuditedTrainer
        import shikhi

        os.chdir(workdir)
        shikhi.run(program_path.read_text(encoding="utf-8"))
        evidence["shikhi_run_completed"] = True

    except Exception as exc:
        evidence["error"] = repr(exc)
        evidence["traceback"] = traceback.format_exc()
        evidence["shikhi_run_completed"] = False

    finally:
        transformers.Trainer = original_trainer
        try:
            torch.cuda.synchronize(local_rank)
            evidence["peak_allocated_bytes"] = (
                torch.cuda.max_memory_allocated(local_rank)
            )
        except Exception:
            pass
        evidence["duration_seconds"] = round(time.time() - started, 4)
        evidence["process_group_initialized_after_run"] = (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )
        output = evidence_dir / f"rank_{rank}.json"
        output.write_text(
            json.dumps(evidence, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"Rank {rank} evidence written: {output}", flush=True)

    return 0 if evidence.get("training_completed") else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--launch-local", action="store_true")
    group.add_argument("--worker", action="store_true")
    group.add_argument("--prepare-multinode", action="store_true")
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    if args.worker:
        return run_worker()
    if args.prepare_multinode:
        return prepare_multinode(args.workdir)
    return run_local_launcher(args.workdir)


if __name__ == "__main__":
    raise SystemExit(main())
