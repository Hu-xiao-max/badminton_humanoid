#!/usr/bin/env bash
# Usage: scripts/train.sh <gpu> <run-name> [extra mjlab train args...]
#   TASK=Badminton-G1-Attack   running and smashing (default: Badminton-G1)
#   WARM_START=path/model.pt   start from the networks of another run
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
gpu=$1; name=$2; shift 2
exec train "${TASK:-Badminton-G1}" --gpu-ids "[$gpu]" --env.scene.num-envs 8192 --agent.run-name "$name" "$@"
