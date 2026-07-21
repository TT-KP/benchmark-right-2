#!/usr/bin/env bash
# Launch this Poker44 miner using THIS fork's .env (port / wallet / repo / commit).
# It sources .env, maps the POKER44_* names onto the variables the stock
# scripts/miner/run/run_miner.sh consumes, pins the served commit, and hands off.
# Blank .env identity fields fall back to the per-miner defaults baked into
# neurons/miner.py (so the served manifest is never empty).
set -euo pipefail
cd "$(dirname "$0")"

# --- load operator config (prefer .env; fall back to miner.env) ---
if [ -f .env ]; then
  # shellcheck disable=SC1091
  source ./.env
elif [ -f miner.env ]; then
  # shellcheck disable=SC1091
  source ./miner.env
else
  echo "Error: no .env (or miner.env) found. Copy miner.env.example and fill it in."; exit 1
fi

# --- map POKER44_* (this fork) -> run_miner.sh variables ---
export NETUID="${POKER44_NETUID:-126}"
export WALLET_NAME="${POKER44_WALLET_NAME:-${WALLET_NAME:-}}"
export HOTKEY="${POKER44_WALLET_HOTKEY:-${HOTKEY:-}}"
export AXON_PORT="${POKER44_AXON_PORT:-${AXON_PORT:-9002}}"
export PM2_NAME="${POKER44_PM2_NAME:-poker44_miner_b1}"
export ALLOWED_VALIDATOR_HOTKEYS="${ALLOWED_VALIDATOR_HOTKEYS:-}"

# --- model identity (read by neurons/miner.py via os.getenv) ---
# Export ONLY non-empty values so blank .env entries keep the code's defaults.
[ -n "${POKER44_MODEL_REPO_URL:-}" ]     && export POKER44_MODEL_REPO_URL
[ -n "${POKER44_MODEL_NAME:-}" ]         && export POKER44_MODEL_NAME
[ -n "${POKER44_MODEL_VERSION:-}" ]      && export POKER44_MODEL_VERSION
[ -n "${POKER44_MODEL_ARTIFACT_URL:-}" ] && export POKER44_MODEL_ARTIFACT_URL

# Served commit: use .env value if set, else pin to current git HEAD so the served
# commit always matches the running code.
if [ -n "${POKER44_MODEL_REPO_COMMIT:-}" ]; then
  export POKER44_MODEL_REPO_COMMIT
else
  export POKER44_MODEL_REPO_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo '')"
fi

# --- public-verifiability checks (manifest transparency) ---
case "${POKER44_MODEL_REPO_URL:-}" in
  ""|*"Poker44/Poker44-subnet"*)
    echo "WARNING: POKER44_MODEL_REPO_URL is empty or points at upstream — manifest will be 'opaque'. Set it in .env." ;;
esac
BR="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo main)"
if git fetch origin "$BR" >/dev/null 2>&1 && git merge-base --is-ancestor HEAD "origin/$BR" 2>/dev/null; then
  echo "OK: HEAD $(git rev-parse --short HEAD 2>/dev/null) is published on origin/$BR."
else
  echo "WARNING: HEAD is NOT pushed to origin/$BR — push so validators can verify your served code."
fi

echo "Launching miner: netuid=$NETUID wallet=$WALLET_NAME hotkey=$HOTKEY port=$AXON_PORT pm2=$PM2_NAME"
exec bash ./scripts/miner/run/run_miner.sh
