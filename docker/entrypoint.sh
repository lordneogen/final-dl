#!/bin/sh
set -eu

# The bind-mounted cache directories belong to the user that started the container, so they are
# created lazily here instead of at build time.
mkdir -p /workspace/.cache/huggingface/hub /workspace/.cache/pip /workspace/logs

echo "python: $(python --version 2>&1)"
echo "cuda visible: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no nvidia-smi in this container')"

exec "$@"
