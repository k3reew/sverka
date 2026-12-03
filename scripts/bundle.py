"""Seal or verify the one-volume Sverka release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from secrets import token_hex
import tarfile


VERSION = "2.1.0"
MANIFEST = "MANIFEST.json"
REQUIRED = {
    "images/app-and-nginx.tar.gz",
    "images/vllm.tar",
    "models/e5/README.md",
    "models/e5/tokenizer.json",
    "models/e5/onnx/model.onnx",
    "setup/.env.example",
    "setup/README.md",
    "setup/acceptance.example.json",
    "setup/compose.yaml",
    "setup/deploy/nginx.conf",
    "setup/deploy/vllm-entrypoint.sh",
    "setup/deploy/wheels/torchcodec-0.16.0+cu129-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
    "setup/scripts/acceptance.py",
    "setup/scripts/bundle.py",
    "setup/scripts/import-offline.sh",
    "setup/scripts/preflight.sh",
    "setup/scripts/prepare-offline.sh",
    "setup/scripts/release.env",
    "setup/source.zip",
    *(f"models/qwen/{name}" for name in (
        "LICENSE", "README.md", "config.json", "generation_config.json",
        "merges.txt", "model.safetensors.index.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json",
    )),
    *(f"models/qwen/model-{shard:05d}-of-00004.safetensors" for shard in range(1, 5)),
}
DIRECTORIES = {
    directory.as_posix()
    for filename in REQUIRED
    for directory in Path(filename).parents
}


def file_inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Нужен каталог комплекта: {root}")
    files = set()

    def walk(directory):
        for file in directory.iterdir():
            path = file.relative_to(root).as_posix()
            if file.is_symlink():
                raise ValueError(f"Символическая ссылка: {path}")
            if file.is_dir() and path in DIRECTORIES:
                walk(file)
            elif file.is_file() and path in REQUIRED | {MANIFEST}:
                if file.stat().st_size == 0:
                    raise ValueError(f"Пустой файл: {path}")
                files.add(path)
            else:
                raise ValueError(f"Лишний файл, каталог или специальный объект: {path}")

    walk(root)
    missing = REQUIRED - files
    if missing:
        raise ValueError("Не хватает файлов: " + ", ".join(sorted(missing)))
    return files - {MANIFEST}


def fingerprint(file, *, expected_bytes=None):
    digest = hashlib.sha256()
    size = 0
    with file.open("rb") as stream:
        if expected_bytes is not None and os.fstat(stream.fileno()).st_size != expected_bytes:
            raise ValueError(f"Размер не совпадает: {file}")
        while chunk := stream.read(8 * 1024**2):
            size += len(chunk)
            digest.update(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def seal(root):
    manifest = root / MANIFEST
    files = file_inventory(root)
    if manifest.exists():
        raise ValueError(f"Манифест уже существует: {manifest}")
    entries = []
    for path in sorted(files):
        print(f"Хешируем {path}", flush=True)
        entries.append({"path": path, **fingerprint(root / path)})
    pending = root / f".{MANIFEST}.{token_hex(8)}.part"
    try:
        with pending.open("x", encoding="utf-8") as stream:
            json.dump({"version": VERSION, "files": entries}, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(manifest)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Создан {manifest}. Файлов в манифесте: {len(entries)}.", flush=True)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Повтор поля манифеста: {key}")
        result[key] = value
    return result


def verify(root):
    files = file_inventory(root)
    data = json.loads((root / MANIFEST).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or data.get("version") != VERSION or not isinstance(data.get("files"), list):
        raise ValueError(f"Некорректный манифест комплекта {VERSION}.")
    entries = {}
    for entry in data["files"]:
        if not isinstance(entry, dict) or entry.keys() != {"path", "bytes", "sha256"}:
            raise ValueError("Некорректная запись в манифесте.")
        path, size, sha256 = entry["path"], entry["bytes"], entry["sha256"]
        # Only the known relative paths can reach file operations.
        if not isinstance(path, str) or path not in files or path in entries:
            raise ValueError(f"Недопустимый или повторный путь в манифесте: {path!r}")
        if type(size) is not int or size <= 0 or not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ValueError(f"Некорректный размер или SHA-256: {path}")
        entries[path] = {"bytes": size, "sha256": sha256}
    if entries.keys() != files:
        raise ValueError("В манифесте отсутствуют файлы: " + ", ".join(sorted(files - entries.keys())))
    for path, expected in sorted(entries.items()):
        if fingerprint(root / path, expected_bytes=expected["bytes"]) != expected:
            raise ValueError(f"Размер или SHA-256 не совпадает: {path}")
        print(f"OK {path}", flush=True)
    print(f"Проверены {len(entries)} файлов.", flush=True)


def image_rootfs(path, expected_digest, tags):
    def read_member(archive, name):
        member = archive.getmember(name)
        if not member.isfile() or not 0 < member.size <= 1024**2:
            raise ValueError(f"Некорректный файл образа: {name}")
        with archive.extractfile(member) as stream:
            return stream.read()

    try:
        with tarfile.open(path) as archive:
            manifest = json.loads(read_member(archive, "manifest.json"))
            matches = [item for item in manifest if set(tags).intersection(item["RepoTags"] or [])]
            if len(matches) != 1:
                raise ValueError(f"Архив не содержит однозначного тега: {', '.join(tags)}")
            config = read_member(archive, matches[0]["Config"])
        if "sha256:" + hashlib.sha256(config).hexdigest() != expected_digest:
            raise ValueError(f"SHA-256 конфигурации образа не совпадает: {', '.join(tags)}")
        rootfs = json.loads(config)["rootfs"]["diff_ids"]
        if not rootfs:
            raise ValueError(f"Нет слоёв образа: {', '.join(tags)}")
        print(json.dumps(rootfs, separators=(",", ":")))
    except (tarfile.TarError, KeyError, TypeError) as error:
        raise ValueError(f"Некорректный архив образа: {path} ({error})") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("seal", "verify"):
        actions.add_parser(action).add_argument("bundle_root", type=Path)
    image = actions.add_parser("image-rootfs")
    image.add_argument("archive", type=Path)
    image.add_argument("config_digest")
    image.add_argument("tags", nargs="+")
    args = parser.parse_args()
    try:
        if args.action == "image-rootfs":
            image_rootfs(args.archive, args.config_digest, args.tags)
        else:
            (seal if args.action == "seal" else verify)(args.bundle_root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка комплекта: {error}\n")


if __name__ == "__main__":
    main()
