"""A single comparison. The web process owns its deadline and process group."""
from dataclasses import asdict
import errno
import json
import logging
import os
from pathlib import Path
import sys
from time import monotonic

from app.compare import compare
from app.documents import DocumentError, prepare
from app.inference import InferenceError, LocalInference
from app.report import LABELS, make_pdf

LOG = logging.getLogger("doccompare.worker")
NO_SPACE = "Недостаточно места для обработки файлов. Освободите место и повторите сравнение."
FAILED = "Не удалось завершить сравнение. Повторите попытку или обратитесь к администратору."
CAPACITY_ERRORS = {errno.ENOSPC, errno.EDQUOT, errno.EFBIG}


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def run(folder: Path, paths: list[Path], names: list[str]) -> int:
    started = stage_started = monotonic()
    stage = "start"
    status_path = folder / "worker.json"
    inference = LocalInference()

    def state(next_stage: str, **metrics) -> None:
        nonlocal stage, stage_started
        now = monotonic()
        LOG.info("stage=%s seconds=%.2f next=%s", stage, now - stage_started, next_stage)
        stage, stage_started = next_stage, now
        write_json(status_path, {"stage": stage, **metrics})

    def judge(edges):
        state("analyze", checked=0, candidates=len(edges))

        def progress(checked, candidates):
            write_json(status_path, {"stage": stage, "checked": checked, "candidates": candidates})

        return inference.judge(edges, progress)

    try:
        state("extract_left")
        left = prepare(paths[0], paths[0].parent, "l")
        state("extract_right")
        right = prepare(paths[1], paths[1].parent, "r")
        state("match")
        findings = compare(left.blocks, right.blocks, inference.embed, judge,
                           left_incomplete=bool(left.unreadable), right_incomplete=bool(right.unreadable))
        state("report")
        counts = dict.fromkeys(LABELS, 0)
        for item in findings:
            counts[item.kind] += 1
        report = {"left": {"name": names[0], "pages": left.pages, "unreadable": left.unreadable},
                  "right": {"name": names[1], "pages": right.pages, "unreadable": right.unreadable},
                  "counts": counts, "findings": [asdict(item) for item in findings]}
        make_pdf(report, folder / "report.tmp.pdf")
        (folder / "report.tmp.pdf").replace(folder / "report.pdf")
        write_json(folder / "report.json", report)
        LOG.info("stage=report seconds=%.2f total_seconds=%.2f code=ok", monotonic()-stage_started, monotonic()-started)
        return 0
    except (DocumentError, InferenceError) as exc:
        message = str(exc)
        code = "document" if isinstance(exc, DocumentError) else "model"
    except OSError as exc:
        code = "no_space" if exc.errno in CAPACITY_ERRORS else "io"
        message = NO_SPACE if code == "no_space" else FAILED
    except Exception:
        code, message = "worker", FAILED
    LOG.warning("stage=%s seconds=%.2f code=%s", stage, monotonic()-started, code)
    try:
        write_json(status_path, {"stage": stage, "error": message, "error_code": code})
    except OSError:
        pass
    return 73 if code == "no_space" else 1


if __name__ == "__main__":
    # PDF libraries can include source content in their diagnostic messages.
    logging.basicConfig(handlers=[logging.NullHandler()])
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    os.environ["DOCCOMPARE_JOB_GROUP"] = "1"
    directory = Path(sys.argv[1])
    metadata = json.loads((directory / "input.json").read_text(encoding="utf-8"))
    sys.exit(run(directory, [directory / name for name in metadata["paths"]], metadata["names"]))
