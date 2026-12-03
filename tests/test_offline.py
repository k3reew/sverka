import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest


PROJECT = Path(__file__).resolve().parents[1]
WHEEL = "torchcodec-0.16.0+cu129-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
GPU = "GPU-12345678-1234-1234-1234-123456789abc"
ROOTFS = ["sha256:" + "a" * 64]
IMAGE_CONFIG = b'{"rootfs":{"diff_ids":["sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]}}'
CONFIG_DIGEST = "sha256:" + hashlib.sha256(IMAGE_CONFIG).hexdigest()


def image_archive(path, mode, *tags):
    with tarfile.open(path, mode) as archive:
        config_name = CONFIG_DIGEST.split(":")[1] + ".json"
        entries = {
            "manifest.json": json.dumps([
                {"Config": config_name, "RepoTags": list(tags), "Layers": []}
            ]).encode(),
            config_name: IMAGE_CONFIG,
        }
        for name, data in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "sverka-2.1.0"
    setup = root / "setup"
    setup.mkdir(parents=True)
    for name in ("README.md", "compose.yaml", ".env.example", "acceptance.example.json"):
        shutil.copyfile(PROJECT / name, setup / name)
    for name in ("deploy", "scripts"):
        shutil.copytree(PROJECT / name, setup / name, ignore=shutil.ignore_patterns("__pycache__"))
    names = [
        "setup/source.zip",
        f"setup/deploy/wheels/{WHEEL}", "models/e5/README.md",
        "models/e5/tokenizer.json", "models/e5/onnx/model.onnx",
    ]
    names.extend("models/qwen/" + name for name in (
        "LICENSE", "README.md", "config.json", "generation_config.json",
        "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
        "model.safetensors.index.json",
        *(f"model-{shard:05d}-of-00004.safetensors" for shard in range(1, 5)),
    ))
    for name in names:
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"offline fixture")
    images = root / "images"
    images.mkdir()
    image_archive(images / "app-and-nginx.tar.gz", "w:gz", "doccompare-app:2.1.0", "nginx:1.30.7-alpine")
    image_archive(images / "vllm.tar", "w", "vllm/vllm-openai:i-was-a-digest")
    release_env = setup / "scripts/release.env"
    release_env.write_text(
        release_env.read_text().rstrip() + f"\nNGINX_CONFIG={CONFIG_DIGEST}\nVLLM_CONFIG={CONFIG_DIGEST}\n"
    )
    return root


def command(*args, env=None):
    return subprocess.run(args, capture_output=True, text=True, env=env, check=False)


def bundle_cli(bundle, action):
    return command(sys.executable, PROJECT / "scripts/bundle.py", action, bundle)


def seal(bundle):
    result = bundle_cli(bundle, "seal")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("change", ["extra", "tamper", "symlink", "traversal", "duplicate", "wrong-type"])
def test_verify_requires_safe_paths_and_exact_file_coverage(bundle, change):
    seal(bundle)
    result = bundle_cli(bundle, "verify")
    assert result.returncode == 0, result.stderr
    model = bundle / "models/e5/onnx/model.onnx"
    if change == "extra":
        (model.parent / "unexpected.bin").write_text("extra")
    elif change == "tamper":
        model.write_bytes(b"altered fixture")
    elif change == "symlink":
        outside = bundle.parent / "outside"
        model.rename(outside)
        model.symlink_to(outside)
    else:
        manifest = bundle / "MANIFEST.json"
        data = json.loads(manifest.read_text())
        if change == "duplicate":
            data["files"].append(data["files"][0])
        elif change == "traversal":
            data["files"][0]["path"] = "../outside"
        else:
            data["files"][0]["bytes"] = True
        manifest.write_text(json.dumps(data))
    assert bundle_cli(bundle, "verify").returncode != 0


def test_seal_rejects_missing_runtime_file(bundle):
    (bundle / "models/qwen/model-00003-of-00004.safetensors").unlink()
    assert bundle_cli(bundle, "seal").returncode != 0
    assert not (bundle / "MANIFEST.json").exists()


def shell_stubs(**functions):
    return {
        f"BASH_FUNC_{name}%%": f"() {{\n{body}\n}}"
        for name, body in functions.items()
    }


def test_archive_checks_config_for_the_expected_tag(bundle):
    script = PROJECT / "scripts/bundle.py"
    archive = bundle / "images/vllm.tar"
    tag = "vllm/vllm-openai:i-was-a-digest"
    result = command(sys.executable, script, "image-rootfs", archive, CONFIG_DIGEST, tag)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ROOTFS
    result = command(sys.executable, script, "image-rootfs", archive, "sha256:" + "0" * 64, tag)
    assert result.returncode != 0


def test_verify_only_needs_no_docker(bundle, tmp_path):
    seal(bundle)
    unexpected = tmp_path / "docker-was-called"
    env = {
        **os.environ,
        **shell_stubs(docker='touch "$UNEXPECTED_CALL"; return 42'),
        "UNEXPECTED_CALL": str(unexpected),
    }
    result = command("bash", bundle / "setup/scripts/import-offline.sh", "--verify-only", env=env)
    assert result.returncode == 0, result.stderr
    assert not unexpected.exists()


def test_interrupted_install_keeps_target_absent_and_can_be_retried(bundle, tmp_path):
    seal(bundle)
    stubs = {
        "docker": """
case "$*" in
  'info --format {{.DockerRootDir}}') printf '%s\n' "$STUB_DOCKER_ROOT" ;;
  'info'|'compose version'|'compose config -q') ;;
  'image load -i '*app-and-nginx.tar.gz) printf '%s\n' 'Loaded image: doccompare-app:2.1.0' 'Loaded image: nginx:1.30.7-alpine' ;;
  'image load -i '*vllm.tar)
    if [ -e "$STUB_DOCKER_ROOT/fail-once" ]; then
      rm -- "$STUB_DOCKER_ROOT/fail-once"
      kill -TERM "$BASHPID"
      return 1
    fi
    printf '%s\n' 'Loaded image: vllm/vllm-openai:i-was-a-digest' ;;
  'image inspect --format {{.Os}}/{{.Architecture}} '*) printf '%s\n' linux/amd64 ;;
  'image inspect --format {{json .RootFS.Layers}} '*) printf '["sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]\n' ;;
  'image tag vllm/vllm-openai:i-was-a-digest vllm/vllm-openai:v0.32.0-cu129-ubuntu2404') ;;
  'run --rm --pull never --network none '*'-L') printf 'GPU 0: NVIDIA A100 (UUID: %s)\n' "$STUB_GPU" ;;
  'run --rm --pull never --network none '*) ;;
  *) printf 'unexpected docker invocation: %s\n' "$*" >&2; return 42 ;;
esac
""",
        "nvidia-smi": "printf '%s\\n' 'NVIDIA A100-SXM4-40GB, 575.57.08, 40536'\n",
        "df": """
case "$1" in
  -B1) printf '%s\n' 'Avail' '100000000000' ;;
  -P) printf '%s\n' 'Filesystem Blocks Used Available Capacity Mounted' '/dev/test 100 0 100 0% /' ;;
  *) return 42 ;;
esac
""",
    }
    (tmp_path / "fail-once").touch()
    env = {
        **os.environ,
        **shell_stubs(**stubs),
        "STUB_DOCKER_ROOT": str(tmp_path),
        "STUB_GPU": GPU,
    }
    target = tmp_path / "installed"
    invocation = (
        "bash", bundle / "setup/scripts/import-offline.sh",
        "--install-dir", target, "--gpu-uuid", GPU,
    )
    first = command(*invocation, env=env)
    assert first.returncode != 0
    assert not target.exists()
    assert not list(tmp_path.glob(".installed.stage.*"))

    result = command(*invocation, env=env)
    assert result.returncode == 0, result.stderr
    assert f"GPU_UUID={GPU}\n" in (target / ".env").read_text()
    assert (target / "models/e5/onnx/model.onnx").read_bytes() == b"offline fixture"
    assert (target / "RELEASE-MANIFEST.json").read_bytes() == (bundle / "MANIFEST.json").read_bytes()
    assert command(*invocation, env=env).returncode != 0
    assert f"GPU_UUID={GPU}\n" in (target / ".env").read_text()
