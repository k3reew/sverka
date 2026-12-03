"""Run on the operator network. Use separately annotated, local documents."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import ssl
import subprocess
from time import monotonic, sleep

import httpx


SIDES = ("left", "right")
CHANGES = {"changed", "left_only", "right_only"}


def normalize(text):
    return " ".join(text.split())


def evidence(finding, side):
    return [block for block in (finding[side], *finding.get("related_" + side, ())) if block]


def matches(expected, finding):
    if expected["kind"] != finding["kind"] and not (expected["kind"] == "moved" and finding["moved"]):
        return False
    if not set(expected.get("topics", [])) <= set(finding["topics"]):
        return False
    for side in SIDES:
        if side not in expected:
            continue
        marked = expected[side] if isinstance(expected[side], list) else [expected[side]]
        blocks = evidence(finding, side)
        for citation in marked:
            if not any(normalize(citation["text"]) in normalize(block["text"])
                       and citation.get("page", block["page"]) == block["page"] for block in blocks):
                return False
    return True


def score(expected, findings):
    predicted = [item for item in findings if item["kind"] in CHANGES]
    marked = [item for item in expected if item["kind"] in CHANGES]
    mapping = {}
    candidates = [[index for index, finding in enumerate(predicted) if matches(item, finding)] for item in marked]

    def claim(target, visited):
        for index in candidates[target]:
            if index in visited:
                continue
            visited.add(index)
            if index not in mapping or claim(mapping[index], visited):
                mapping[index] = target
                return True
        return False

    true_positives = sum(claim(index, set()) for index in range(len(marked)))
    missing = sum(not any(matches(item, finding) for finding in findings)
                  for item in expected if item["kind"] not in CHANGES)
    return true_positives, len(predicted), len(marked), missing


def sample_gpu(uuid):
    if not uuid:
        return None
    raw = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=memory.used",
                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
    return int(raw.strip())


def compare_files(client, left, right, timeout, gpu):
    started = monotonic()
    peak = sample_gpu(gpu)
    with ExitStack() as stack:
        files = {side: (file.name, stack.enter_context(file.open("rb")))
                 for side, file in zip(SIDES, (left, right))}
        response = client.post("/api/comparisons", files=files).raise_for_status()
    url = "/api/comparisons/" + response.json()["id"]
    while monotonic() - started < timeout:
        status = client.get(url).raise_for_status().json()
        if peak is not None:
            peak = max(peak, sample_gpu(gpu))
        if status["status"] in {"failed", "cancelled"}:
            raise RuntimeError(f"Сравнение завершилось ошибкой на этапе {status['stage']}")
        if status["status"] == "completed":
            break
        sleep(1)
    else:
        raise RuntimeError("Превышен лимит времени приёмочного прогона.")

    report = status["report"]
    for side in SIDES:
        pages = set()
        for item in report["findings"]:
            for block in evidence(item, side):
                if not block["text"] or not 1 <= block["page"] <= report[side]["pages"]:
                    raise AssertionError("Неверная привязка цитаты к странице.")
                pages.add(block["page"])
        for page in sorted(pages):
            image = client.get(f"{url}/pages/{side}/{page}.png").raise_for_status()
            if not image.content.startswith(b"\x89PNG"):
                raise AssertionError("Предпросмотр не вернул PNG.")
    if not client.get(url + "/report.pdf").raise_for_status().content.startswith(b"%PDF"):
        raise AssertionError("Экспорт не вернул PDF.")
    return report, round(monotonic() - started, 2), peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--ca-file")
    parser.add_argument("--gpu-uuid", help="Укажите при запуске на хосте с доступом к nvidia-smi.")
    parser.add_argument("--timeout", type=int, default=7200, help="Секунд на одну пару.")
    parser.add_argument("--load-pair", type=Path, nargs=2, metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    if len(cases) < 20 or not any(item["kind"] in CHANGES for case in cases for item in case["expected"]):
        parser.error("Нужно минимум 20 размеченных пар с существенными изменениями в наборе.")
    for case in cases:
        for item in case["expected"]:
            if not any(side in item for side in SIDES):
                parser.error("Нужен хотя бы один проверяемый фрагмент для каждой разметки.")
    correct = predicted = marked = missing = 0
    tls = ssl.create_default_context(cafile=args.ca_file)
    with httpx.Client(base_url=args.base_url, verify=tls, trust_env=False, timeout=180) as client:
        for index, case in enumerate(cases, start=1):
            left, right = (args.manifest.parent / case[side] for side in SIDES)
            report, elapsed, peak = compare_files(client, left, right, args.timeout, args.gpu_uuid)
            tp, found, total, omitted = score(case["expected"], report["findings"])
            correct += tp
            predicted += found
            marked += total
            missing += omitted
            print(json.dumps({"pair": index, "matched": tp, "found": found, "expected": total,
                              "missing_other": omitted, "seconds": elapsed, "peak_vram_mib": peak}), flush=True)
        if args.load_pair:
            report, elapsed, peak = compare_files(client, *args.load_pair, args.timeout, args.gpu_uuid)
            if [report[side]["pages"] for side in SIDES] != [100, 100]:
                raise SystemExit("Для нагрузочного теста нужны два документа по 100 страниц.")
            print(json.dumps({"load_test_seconds": elapsed, "peak_vram_mib": peak}), flush=True)
    precision = correct / predicted if predicted else 0
    recall = correct / marked
    print(json.dumps({"precision": precision, "recall": recall, "missing_other": missing}), flush=True)
    return 0 if precision >= .90 and recall >= .90 and missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
