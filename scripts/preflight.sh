#!/usr/bin/env bash
set -euo pipefail
directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$directory/scripts/release.env"
target="${1:?Укажите каталог установки}"
gpu="${2:?Укажите UUID A100}"
mode="${3:-before}"
die() { printf '%s\n' "$*" >&2; exit 1; }
[[ "$(uname -m)" == x86_64 ]] || die "Нужен Linux x86_64."
[[ "$gpu" =~ ^GPU-[0-9a-fA-F-]+$ ]] || die "Укажите UUID из nvidia-smi -L."
docker info >/dev/null
docker compose version >/dev/null
info="$(nvidia-smi -i "$gpu" --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits)" ||
    die "GPU $gpu не найден."
IFS=, read -r name driver vram <<< "$info"
vram="${vram// /}"
[[ "$name" == *A100* && "$vram" =~ ^[0-9]+$ && "$vram" -ge 39000 && "$vram" -lt 60000 ]] ||
    die "Нужна NVIDIA A100 с 40 ГБ, обнаружена: $info."
driver="${driver// /}"
[[ "$(printf '%s\n' 525.60.13 "$driver" | sort -V | head -1)" == 525.60.13 ]] ||
    die "Драйвер $driver ниже минимальной версии семейства CUDA 12."
if [[ "$mode" == after ]]; then
    visible="$(docker run --rm --pull never --network none --gpus "device=$gpu" --entrypoint nvidia-smi "$VLLM_IMAGE" -L)" ||
        die "Проверка NVIDIA Container Toolkit или совместимости CUDA-образа не прошла."
    [[ "$visible" == *"$gpu"* && "$(grep -c '^GPU ' <<< "$visible")" == 1 ]] ||
        die "Контейнер должен видеть ровно выбранную A100."
    docker run --rm --pull never --network none --gpus "device=$gpu" --entrypoint python3 "$VLLM_IMAGE" \
        -c 'import torch; assert torch.cuda.device_count() == 1; a = torch.ones(32, device="cuda"); assert (a + 1).sum().item() == 64; torch.cuda.synchronize()' ||
        die "CUDA-контекст или запуск ядра на выбранной A100 не прошли проверку."
    docker run --rm --pull never --network none --gpus "device=$gpu" \
        -v "$target/deploy/vllm-entrypoint.sh:/opt/sverka/vllm-entrypoint.sh:ro" \
        -v "$target/deploy/wheels:/opt/sverka/wheels:ro" --entrypoint /bin/sh "$VLLM_IMAGE" \
        /opt/sverka/vllm-entrypoint.sh --help >/dev/null ||
        die "Старт CLI vLLM с офлайн-исправлением TorchCodec не прошёл."
else
    docker_root="$(docker info --format '{{.DockerRootDir}}')"
    space() { df -B1 --output=avail -- "$1" | tail -1; }
    device() { df -P -- "$1" | awk 'NR == 2 {print $1}'; }
    if [[ "$(device "$target")" == "$(device "$docker_root")" ]]; then
        (( $(space "$target") >= 85000000000 )) || die "Нужно 85 ГБ на общей файловой системе Docker и моделей."
    else
        (( $(space "$docker_root") >= 60000000000 )) || die "Нужно 60 ГБ в хранилище Docker."
        (( $(space "$target") >= 25000000000 )) || die "Нужно 25 ГБ в каталоге установки."
    fi
fi
printf 'Проверка %s пройдена. %s\n' "$mode" "$info"
