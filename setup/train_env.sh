#!/usr/bin/env bash
# Training environment: Unsloth + TRL + PEFT
# Target: single RTX 3090 (24GB, sm_86), Linux, CUDA 12.x
set -euo pipefail

ENV_DIR="${1:-.venv-train}"

# shellcheck disable=SC1091
source "$(dirname "$0")/_uv.sh"

echo "==> Checking NVIDIA driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo "==> Creating venv at ${ENV_DIR}"
rm -rf "${ENV_DIR}"
uv venv --python "${PY_VERSION}" "${ENV_DIR}"
# shellcheck disable=SC1091
source "${ENV_DIR}/bin/activate"

# torch FIRST, from the CUDA-tagged PyTorch index. Letting unsloth resolve
# torch on its own pulls the cu130 wheel from PyPI, which this driver cannot
# load ("driver is too old", torch.cuda.is_available() == False).
echo "==> Installing torch ${TORCH_VERSION}+${CUDA_TAG}"
uv pip install --index-url "${TORCH_INDEX}" \
  "torch==${TORCH_VERSION}" torchvision

# The constraint stops the next resolve from swapping in the PyPI cu130 build.
# unsafe-best-match lets uv take non-torch packages from PyPI while still
# preferring the CUDA index for anything it carries.
CONSTRAINTS="${ENV_DIR}/constraints.txt"
printf 'torch==%s\n' "${TORCH_VERSION}" > "${CONSTRAINTS}"

echo "==> Installing unsloth + training stack"
uv pip install -c "${CONSTRAINTS}" \
  --index-url "${TORCH_INDEX}" \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  unsloth trl peft accelerate datasets

# FlashAttention-2 works on Ampere. Optional but gives a real speedup.
# Two things make or break this build:
#   1. ninja - without it the build is single-threaded and takes HOURS
#   2. MAX_JOBS - each parallel nvcc job eats ~2-3GB of system RAM.
#      Unbounded, it will OOM-kill the machine on most desktops.
# It also needs --no-build-isolation so it can import the torch we just
# installed, which in turn means setuptools/wheel must be in the env.
echo "==> Build deps for flash-attn"
uv pip install -c "${CONSTRAINTS}" setuptools wheel ninja psutil

if [[ -n "${SKIP_FLASH_ATTN:-}" ]]; then
  echo "==> SKIP_FLASH_ATTN set - skipping (xformers fallback)"
elif command -v nvcc >/dev/null 2>&1; then
  TOTAL_RAM_GB=$(free -g | awk '/^Mem:/{print $2}')
  NPROC=$(nproc)
  # ~2.5GB RAM per job, never exceed core count, at least 1
  MAX_JOBS=$(( TOTAL_RAM_GB / 3 ))
  [[ "${MAX_JOBS}" -gt "${NPROC}" ]] && MAX_JOBS="${NPROC}"
  [[ "${MAX_JOBS}" -lt 1 ]] && MAX_JOBS=1
  export MAX_JOBS

  echo "==> Building flash-attn with MAX_JOBS=${MAX_JOBS}"
  echo "    (${TOTAL_RAM_GB}GB RAM, ${NPROC} cores - this takes 20-60 min)"
  uv pip install -c "${CONSTRAINTS}" flash-attn --no-build-isolation || \
    echo "!! flash-attn failed - continuing without it (xformers fallback)"
else
  echo "!! nvcc not found - skipping flash-attn (xformers fallback)"
fi

echo "==> Logging + eval helpers"
uv pip install -c "${CONSTRAINTS}" wandb scikit-learn pandas

echo "==> Freezing versions"
uv pip freeze > requirements-train.lock.txt

echo "==> Sanity check"
python - <<'PY'
import unsloth  # noqa: F401  -- import first so its patches apply
import torch, transformers, trl, peft

assert torch.cuda.is_available(), (
    f"torch {torch.__version__} cannot see the GPU - almost certainly a "
    "CUDA build/driver mismatch. Check the +cuXXX suffix above."
)

print("torch       ", torch.__version__)
print("device      ", torch.cuda.get_device_name(0))
print("bf16 support", torch.cuda.is_bf16_supported())
print("transformers", transformers.__version__)
print("trl         ", trl.__version__)
print("peft        ", peft.__version__)

x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite((x @ x).sum()).item()
print("gpu matmul  ok")
PY

# The uv cache hardlinks into the venv, so pruning does not break it and
# reclaims anything unreferenced. This box runs close to a full disk.
echo "==> Pruning uv cache"
uv cache prune 2>&1 | tail -2
df -h "${PWD}" | tail -1

echo
echo "Done. Activate with: source ${ENV_DIR}/bin/activate"
