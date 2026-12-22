#!/usr/bin/env bash
set -euo pipefail
cd /data/shangguanrz/tools/glimmer-20261222
export LD_LIBRARY_PATH="$PWD/driver/usr/lib/x86_64-linux-gnu:$PWD/llama-b13595:/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8/cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64"
export CUDA_VISIBLE_DEVICES=GPU-0201739f-3526-3e03-20da-8dc3872b56ec
model=/data/shangguanrz/models/Muse-Glimmer-1.5-30B-Q8_0
name=Muse-Glimmer-1.5-30B-Q8_0.gguf
exec 9>glimmer.lock
flock -n 9 || exit 1
sha256sum -c <<EOF
96a42f913739867535d7d8ee2037ac74f7d2d8d858f08da9afb511af79459af5  $model/$name
c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48  $model/mmproj-$name
EOF
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
if ((free < 52000)); then
    echo "GPU 2 only has $free MiB free, deferred" >&2
    exit 75
fi
exec ./llama-b13595/llama-server -m "$model/$name" --mmproj "$model/mmproj-$name" \
    --host 127.0.0.1 --port 18302 --alias glimmer --no-webui -ngl 999 \
    --parallel 1 -c 98304 --image-max-tokens "${IMAGE_MAX_TOKENS:-4096}" --reasoning-effort low --jinja -t 8
