#!/usr/bin/env bash
# ============================================================
# Environment setup for AI-Powered Fashion Design Assistant
# Usage:
#   ./scripts/setup_env.sh            # CPU-only torch
#   ./scripts/setup_env.sh cu121      # CUDA 12.1 build
#   ./scripts/setup_env.sh cu118      # CUDA 11.8 build
# ============================================================
set -euo pipefail

# Resolve project root (parent of this script's dir)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

VENV_DIR=".venv"
CUDA_TAG="${1:-cpu}"   # cpu | cu118 | cu121

echo "==> Project root: ${PROJECT_ROOT}"
echo "==> Torch build:  ${CUDA_TAG}"

# 1. Python check
if ! command -v python >/dev/null 2>&1; then
  echo "ERROR: python not found on PATH." >&2
  exit 1
fi
python --version

# 2. Create virtual environment
if [ ! -d "${VENV_DIR}" ]; then
  echo "==> Creating virtual environment in ${VENV_DIR}"
  python -m venv "${VENV_DIR}"
else
  echo "==> Reusing existing virtual environment ${VENV_DIR}"
fi

# 3. Activate (handles both POSIX and Git-Bash-on-Windows layouts)
if [ -f "${VENV_DIR}/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
elif [ -f "${VENV_DIR}/Scripts/activate" ]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/Scripts/activate"
else
  echo "ERROR: could not find venv activate script." >&2
  exit 1
fi

# 4. Upgrade pip tooling
echo "==> Upgrading pip / setuptools / wheel"
python -m pip install --upgrade pip setuptools wheel

# 5. Install torch first from the correct index
if [ "${CUDA_TAG}" = "cpu" ]; then
  echo "==> Installing CPU torch"
  pip install torch torchvision
else
  echo "==> Installing torch for ${CUDA_TAG}"
  pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi

# 6. Install the rest of the dependencies
echo "==> Installing project requirements"
pip install -r requirements.txt

# 7. Prepare .env
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "==> Created .env from .env.example (fill in your API keys)"
fi

echo ""
echo "============================================================"
echo " Setup complete."
echo " Activate the environment with:"
echo "   source ${VENV_DIR}/bin/activate        # Linux/macOS/Git Bash"
echo "   ${VENV_DIR}\\Scripts\\activate           # Windows CMD/PowerShell"
echo ""
echo " Quick checks:"
echo "   python -c \"import torch; print('CUDA:', torch.cuda.is_available())\""
echo "   uvicorn api.main:app --reload"
echo "============================================================"
