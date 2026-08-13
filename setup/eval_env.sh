#!/usr/bin/env bash
# Inference environment: vLLM
# Used for (a) baseline eval, (b) CoT distillation from a teacher model.
# Kept SEPARATE from the training env on purpose - vLLM and Unsloth
# pin conflicting torch versions.
set -euo pipefail

ENV_DIR="${1:-.venv-eval}"

# vLLM ships prebuilt CUDA extensions, so its wheel dictates the CUDA major
# version - it is not negotiable via the torch pin. The current release (0.26)
# links against libcudart.so.13, i.e. CUDA 13, which needs driver 580+.
# 0.11.0 is the newest release still built against CUDA 12.8, and it pairs
# with torch 2.8.0 - both fine on driver 550.
VLLM_VERSION="${VLLM_VERSION:-0.11.0}"
# Set before sourcing _uv.sh, which only fills in a default.
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"

# shellcheck disable=SC1091
source "$(dirname "$0")/_uv.sh"

echo "==> Creating venv at ${ENV_DIR}"
rm -rf "${ENV_DIR}"
uv venv --python "${PY_VERSION}" "${ENV_DIR}"
# shellcheck disable=SC1091
source "${ENV_DIR}/bin/activate"

# Same trap as the training env: left alone, the resolver takes torch 2.11
# from PyPI, which is the cu130 build this driver cannot load.
echo "==> Installing torch ${TORCH_VERSION}+${CUDA_TAG}"
uv pip install --index-url "${TORCH_INDEX}" \
  "torch==${TORCH_VERSION}" torchvision torchaudio

# transformers 5.x dropped Tokenizer.all_special_tokens_extended, which
# vLLM 0.11 still calls - installing the eval helpers afterwards would
# otherwise silently upgrade it and break tokenizer init at load time.
CONSTRAINTS="${ENV_DIR}/constraints.txt"
{
  printf 'torch==%s\n' "${TORCH_VERSION}"
  printf 'transformers<5\n'
} > "${CONSTRAINTS}"

echo "==> Installing vLLM ${VLLM_VERSION}"
uv pip install -c "${CONSTRAINTS}" \
  --index-url "${TORCH_INDEX}" \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "vllm==${VLLM_VERSION}"

echo "==> Eval helpers"
uv pip install -c "${CONSTRAINTS}" datasets scikit-learn pandas transformers

echo "==> Freezing versions"
uv pip freeze > requirements-eval.lock.txt

echo "==> Sanity check"
python - <<'PY'
import torch, vllm

assert torch.cuda.is_available(), (
    f"torch {torch.__version__} cannot see the GPU - check the +cuXXX suffix."
)

print("torch ", torch.__version__)
print("vllm  ", vllm.__version__)
print("device", torch.cuda.get_device_name(0))
PY

echo
echo "Done. Activate with: source ${ENV_DIR}/bin/activate"
echo "NOTE: vLLM reserves a fixed VRAM pool. Kill any vLLM process"
echo "      before starting a training run, or you will OOM."
