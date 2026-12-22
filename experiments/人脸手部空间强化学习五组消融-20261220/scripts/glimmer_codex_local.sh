#!/usr/bin/env bash
set -eu
export CODEX_HOME=/data/shangguanrz/tools/glimmer-20261222/isolated-codex
mkdir -p -m 700 "$CODEX_HOME"
cd "$CODEX_HOME"
exec "$HOME/.local/bin/codex" exec --ephemeral --ignore-user-config --ignore-rules --skip-git-repo-check -s read-only \
  -c 'model_provider="glimmer_local"' -c 'model_providers.glimmer_local.name="glimmer_local"' \
  -c 'model_providers.glimmer_local.base_url="http://127.0.0.1:18302/v1"' \
  -c 'model_providers.glimmer_local.wire_api="responses"' \
  -c 'analytics.enabled=false' -m glimmer "$@" </dev/null
