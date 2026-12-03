#!/usr/bin/env bash
# Run on the online build machine from the extracted source tree.
set -euo pipefail
source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$source_dir/scripts/release.env"
bundle="$(realpath -m -- "${1:?Укажите каталог сборки sverka-$RELEASE}")"
if [[ "$bundle" == "$source_dir" || "$bundle" == "$source_dir/"* || "$source_dir" == "$bundle/"* ]]; then
    printf 'Каталог комплекта должен быть вне дерева исходников.\n' >&2
    exit 1
fi
if [[ -e "$bundle/MANIFEST.json" ]]; then
    printf 'Комплект уже запечатан. Используйте новый каталог сборки.\n' >&2
    exit 1
fi
command -v crane >/dev/null
docker image inspect "$APP_IMAGE" "$NGINX_IMAGE" >/dev/null
nginx_id="$(docker image inspect --format '{{.Id}}' "$NGINX_IMAGE")"
if [[ "$nginx_id" != "${NGINX_REF##*@}" && "$nginx_id" != "$NGINX_CONFIG" ]]; then
    printf 'Локальный образ %s отличается от закреплённого образа %s.\n' "$NGINX_IMAGE" "$NGINX_REF" >&2
    exit 1
fi

setup="$bundle/setup"
qwen="$bundle/models/qwen"
e5="$bundle/models/e5"
images="$bundle/images"
mkdir -p -- "$qwen" "$e5/onnx" "$images" "$setup/deploy/wheels" "$setup/scripts"
cp -- "$source_dir"/{README.md,compose.yaml,.env.example,acceptance.example.json} "$setup/"
cp -- "$source_dir"/deploy/{nginx.conf,vllm-entrypoint.sh} "$setup/deploy/"
cp -- "$source_dir"/scripts/{acceptance.py,bundle.py,import-offline.sh,preflight.sh,prepare-offline.sh,release.env} "$setup/scripts/"
if [[ ! -f "$setup/source.zip" ]]; then
    (
        cd -- "$(dirname -- "$source_dir")"
        base="${source_dir##*/}"
        rm -f -- "$setup/source.part.zip"
        zip -q -r "$setup/source.part.zip" "$base"/{.dockerignore,.env.example,.gitignore,Dockerfile,README.md,acceptance.example.json,app,compose.yaml,deploy,requirements-dev.txt,requirements.txt,scripts,tests} \
            -x '*/__pycache__/*' '*/.pytest_cache/*' '*.pyc' '*/.DS_Store'
        mv -T -- "$setup/source.part.zip" "$setup/source.zip"
    )
fi

wheel="$setup/deploy/wheels/$TORCHCODEC_WHEEL"
if [[ ! -s "$wheel" ]]; then
    curl --fail --silent --show-error --location --retry 4 --connect-timeout 30 \
        --output "$wheel.part" "https://download.pytorch.org/whl/cu129/${TORCHCODEC_WHEEL//+/%2B}"
    printf '%s  %s\n' "$TORCHCODEC_SHA256" "$wheel.part" | sha256sum --strict -c -
    mv -T -- "$wheel.part" "$wheel"
else
    printf '%s  %s\n' "$TORCHCODEC_SHA256" "$wheel" | sha256sum --strict -c -
fi

fetch() {
    local repo="$1" revision="$2" name="$3" dir="$4" file part
    file="$dir/$name"
    part="$file.part"
    [[ ! -s "$file" ]] || return 0
    printf 'Загрузка %s/%s\n' "$repo" "$name"
    curl --fail --silent --show-error --location --retry 8 --retry-all-errors \
        --connect-timeout 30 --speed-limit 16384 --speed-time 120 --continue-at - \
        --output "$part" "https://huggingface.co/$repo/resolve/$revision/$name?download=true"
    mv -T -- "$part" "$file"
}

for name in LICENSE README.md config.json generation_config.json tokenizer.json tokenizer_config.json \
            merges.txt vocab.json model.safetensors.index.json; do
    fetch Qwen/Qwen3-32B-AWQ "$QWEN_REV" "$name" "$qwen"
done
for name in README.md tokenizer.json onnx/model.onnx; do
    fetch intfloat/multilingual-e5-small "$E5_REV" "$name" "$e5"
done

downloads=()
for shard in 00001 00002 00003 00004; do
    fetch Qwen/Qwen3-32B-AWQ "$QWEN_REV" "model-$shard-of-00004.safetensors" "$qwen" &
    downloads+=("$!")
done
(
    if [[ ! -s "$images/vllm.tar" ]]; then
        crane pull --platform linux/amd64 "$VLLM_REF" "$images/vllm.tar.part"
        mv -T -- "$images/vllm.tar.part" "$images/vllm.tar"
    fi
) &
downloads+=("$!")
if [[ ! -s "$images/app-and-nginx.tar.gz" ]]; then
    docker image save "$APP_IMAGE" "$NGINX_IMAGE" | gzip -1 > "$images/app-and-nginx.tar.gz.part"
    mv -T -- "$images/app-and-nginx.tar.gz.part" "$images/app-and-nginx.tar.gz"
fi
failed=0
for pid in "${downloads[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 )) || exit 1

python3 - "$bundle" "$QWEN_REV" "$E5_REV" <<'PYREMOTE'
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

bundle, qwen_rev, e5_rev = sys.argv[1:]
for repo, revision, folder, names in (
    ("Qwen/Qwen3-32B-AWQ", qwen_rev, "qwen",
     {f"model-{shard:05d}-of-00004.safetensors" for shard in range(1, 5)}),
    ("intfloat/multilingual-e5-small", e5_rev, "e5", {"onnx/model.onnx"}),
):
    with urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", timeout=45) as response:
        remote = {item["rfilename"]: item for item in json.load(response)["siblings"]}
    for name in sorted(names):
        file = Path(bundle) / "models" / folder / name
        expected = remote[name]["lfs"]
        with file.open("rb") as stream:
            if file.stat().st_size != expected["size"] or hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                raise SystemExit(f"Размер или исходный SHA-256 не совпадает: {file}")
        print(f"Подтверждён исходный SHA-256: {file}", flush=True)
PYREMOTE
python3 "$source_dir/scripts/bundle.py" image-rootfs "$images/app-and-nginx.tar.gz" "$NGINX_CONFIG" "$NGINX_IMAGE" >/dev/null
python3 "$source_dir/scripts/bundle.py" image-rootfs "$images/vllm.tar" "$VLLM_CONFIG" "$VLLM_EXPORT_TAG" "$VLLM_IMAGE" >/dev/null
python3 "$source_dir/scripts/bundle.py" seal "$bundle"
sync -f -- "$bundle"
python3 "$source_dir/scripts/bundle.py" verify "$bundle"
