#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
bundle="$(cd -- "$scripts/../.." && pwd -P)"

usage() {
    printf '%s\n' 'Использование:' \
        '  bash setup/scripts/import-offline.sh --verify-only' \
        '  bash setup/scripts/import-offline.sh --install-dir КАТАЛОГ --gpu-uuid GPU-UUID'
}
die() { printf '%s\n' "$*" >&2; exit 1; }

case "${1:-}:$#" in
    --help:1) usage; exit 0 ;;
    --verify-only:1) exec python3 "$scripts/bundle.py" verify "$bundle" ;;
    --install-dir:4) [[ "$3" == --gpu-uuid ]] || { usage >&2; exit 2; } ;;
    *) usage >&2; exit 2 ;;
esac

install_dir="$2"
gpu="$4"
parent="$(realpath -e -- "$(dirname -- "$install_dir")")" ||
    die "Сначала создайте родительский каталог для $install_dir."
target="${parent%/}/$(basename -- "$install_dir")"
[[ "$target" != "$bundle" && "$target" != "$bundle/"* ]] ||
    die "Каталог установки должен быть вне комплекта."
[[ ! -e "$target" && ! -L "$target" ]] ||
    die "Каталог установки уже существует: $target"

python3 "$scripts/bundle.py" verify "$bundle"
source "$scripts/release.env"
nginx_rootfs="$(python3 "$scripts/bundle.py" image-rootfs "$bundle/images/app-and-nginx.tar.gz" "$NGINX_CONFIG" "$NGINX_IMAGE")"
vllm_rootfs="$(python3 "$scripts/bundle.py" image-rootfs "$bundle/images/vllm.tar" "$VLLM_CONFIG" "$VLLM_EXPORT_TAG" "$VLLM_IMAGE")"
bash "$scripts/preflight.sh" "$parent" "$gpu"
stage="$(mktemp -d -- "$parent/.$(basename -- "$target").stage.XXXXXXXX")"
cleanup() {
    local status=$?
    if [[ -d "$stage" ]]; then
        rm -rf -- "$stage"
    fi
    if (( status != 0 )); then
        printf 'Импорт прерван. После устранения ошибки повторите команду для %s.\n' "$target" >&2
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'Копируем файлы установки в %s.\n' "$stage"
cp -R -- "$bundle/setup/." "$stage/"
chmod -R a+rX -- "$stage/deploy"
cp -- "$bundle/MANIFEST.json" "$stage/RELEASE-MANIFEST.json"
sed "s/^GPU_UUID=.*/GPU_UUID=$gpu/" "$stage/.env.example" > "$stage/.env"
(cd -- "$stage" && docker compose config -q)

load_log="$stage/.docker-load.log"
load_images() {
    printf 'Загружаем %s.\n' "$1"
    docker image load -i "$bundle/images/$1" > "$load_log" || {
        cat -- "$load_log" >&2
        die "Docker не смог импортировать $1."
    }
    cat -- "$load_log"
}
check_image() {
    grep -Fqx -- "Loaded image: $1" "$load_log" ||
        die "В загруженном архиве отсутствует тег: $1."
    [[ "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$1")" == linux/amd64 ]] ||
        die "Образ $1 не соответствует платформе linux/amd64."
    # Docker classic reports the config ID while containerd can report a manifest ID.
    if [[ -n "${2:-}" && "$(docker image inspect --format '{{json .RootFS.Layers}}' "$1")" != "$2" ]]; then
        die "Слои загруженного образа $1 отличаются от проверенного архива."
    fi
}
load_images app-and-nginx.tar.gz
check_image "$APP_IMAGE"
check_image "$NGINX_IMAGE" "$nginx_rootfs"
load_images vllm.tar
if grep -Fqx -- "Loaded image: $VLLM_EXPORT_TAG" "$load_log"; then
    check_image "$VLLM_EXPORT_TAG" "$vllm_rootfs"
    docker image tag "$VLLM_EXPORT_TAG" "$VLLM_IMAGE"
else
    check_image "$VLLM_IMAGE" "$vllm_rootfs"
fi
rm -- "$load_log"
bash "$scripts/preflight.sh" "$stage" "$gpu" after

printf 'Копируем модели в %s.\n' "$stage"
cp -R -- "$bundle/models" "$stage/"
chmod -R a+rX -- "$stage/models"
sync -f -- "$stage"
mv -nT -- "$stage" "$target"
[[ ! -e "$stage" ]] || die "Во время импорта каталог установки уже был создан: $target"
printf 'Установка подготовлена в %s. Укажите BIND_IP в .env и запустите docker compose up -d --pull never.\n' "$target"
