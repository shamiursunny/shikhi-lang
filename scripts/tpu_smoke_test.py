"""Minimal real-device TorchTPU smoke test. Requires a provisioned TPU VM."""
try:
    import torch
except ImportError as exc:
    raise SystemExit(f"FAIL: PyTorch is not installed: {exc}")

try:
    x = torch.ones((2, 2), device="tpu")
    y = x @ x
    result = y.cpu()  # synchronise/materialise execution before reporting PASS
except Exception as exc:
    raise SystemExit(
        "FAIL: TorchTPU device probe failed. Confirm this is a provisioned TPU VM "
        f"and torch_tpu is installed. Details: {exc}"
    )

if tuple(result.shape) != (2, 2) or not bool(torch.all(result == 2)):
    raise SystemExit(f"FAIL: unexpected TPU matrix result: {result}")

print(f"PASS: matrix multiplication executed on {x.device}")
print(result)
print("This validates a basic TPU tensor operation only; it does not validate a model.")
