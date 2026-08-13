#!/usr/bin/env bash
# Shared bootstrap: guarantees `uv` is on PATH. Sourced by the env scripts.
#
# Why uv and not pip:
#   On this network `pypi.org` is blocked by SNI-based DPI - the TCP connect
#   succeeds but the TLS handshake never completes, so pip hangs and retries
#   until it gives up. uv uses a different TLS stack and gets through.
#   (files.pythonhosted.org, the CDN holding the actual wheels, is NOT blocked.)
#   uv is also 10-50x faster, which matters when torch alone is ~2.5GB.

PY_VERSION="${PY_VERSION:-3.10}"

# Large wheels (torch is ~1GB, vllm similar) blow past uv's 30s default.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"

# Driver 550 supports CUDA 12.4. Under CUDA minor-version compatibility a
# cu128 build still runs (verified: bf16 + GPU matmul OK on the 3090).
# What does NOT work is cu130 - CUDA 13 is a major bump needing driver 580+,
# and that is exactly what PyPI serves by default for torch 2.11.
# So torch always comes from the pinned PyTorch index, never from PyPI.
TORCH_VERSION="${TORCH_VERSION:-2.11.0}"
CUDA_TAG="${CUDA_TAG:-cu128}"
TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"

export PATH="${HOME}/.local/bin:${PATH}"

if ! command -v uv >/dev/null 2>&1; then
  echo "==> uv not found - installing"
  # -4 forces IPv4: this host resolves AAAA records but has no IPv6 route.
  curl -4 -LsSf --max-time 60 https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "!! uv installation failed" >&2
  exit 1
fi

echo "==> $(uv --version), target Python ${PY_VERSION}"
