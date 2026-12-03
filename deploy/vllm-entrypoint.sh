#!/bin/sh
set -eu
# The upstream CUDA 12.9 image can contain a CUDA 13 TorchCodec wheel.
if ! python3 -c 'from importlib.metadata import version; assert version("torchcodec") == "0.16.0+cu129"' 2>/dev/null; then
    uv pip install --system --no-index --no-deps --reinstall /opt/sverka/wheels/torchcodec-*.whl
fi
exec vllm serve "$@"
