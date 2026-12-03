import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import sys
from time import monotonic
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from app.documents import MAX_FILE, render_page
from app.inference import LocalInference
from app.worker import CAPACITY_ERRORS, FAILED, NO_SPACE, write_json


STATIC = Path(__file__).parent / "static"
BODY_LIMIT = MAX_FILE * 2 + 1024**2
BODY_ERROR = "Размер файлов превышает 100 МБ на документ."
READINESS_ERRORS = {
    "model_files": "Файлы модели недоступны на сервере.",
    "model_name": "Сервер запустил модель, отличающуюся от настроенной.",
    "inference": "Модель запускается или не отвечает. Дождитесь её готовности.",
}
LOGGER = logging.getLogger("uvicorn.error")


@dataclass
class Job:
    id: str
    folder: Path
    status: str = "running"
    stage: str = "upload"
    names: tuple[str, str] = ("", "")
    checked: int = 0
    candidates: int = 0
    report: dict | None = None
    error: str | None = None
    expires_at: str | None = None
    expires: float = float("inf")
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    error_code: str | None = None

    def update(self) -> dict:
        try:
            data = json.loads((self.folder / "worker.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or "stage" not in data:
            return {}
        self.stage = data["stage"]
        self.checked = data.get("checked", 0)
        self.candidates = data.get("candidates", 0)
        return data

    def snapshot(self) -> dict:
        if self.status == "running":
            self.update()
        return {"id": self.id, "status": self.status, "stage": self.stage, "checked": self.checked,
                "names": self.names, "candidates": self.candidates, "report": self.report,
                "error": self.error, "error_code": self.error_code, "expires_at": self.expires_at}


class RequestLimits:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def headers(message):
            if message["type"] == "http.response.start":
                message["headers"].extend([
                    (b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"content-security-policy", b"default-src 'self'; object-src 'none'; "
                     b"base-uri 'none'; form-action 'self'; frame-ancestors 'none'"),
                ])
            await send(message)

        if scope["method"] not in {"POST", "DELETE"}:
            await self.app(scope, receive, headers)
            return
        incoming = dict(scope["headers"])
        origin = incoming.get(b"origin", b"").decode("latin1")
        host = incoming.get(b"host", b"").decode("latin1")
        try:
            cross_origin = origin and (urlsplit(origin).netloc.lower() != host.lower()
                                       or urlsplit(origin).scheme not in {"http", "https"})
        except ValueError:
            cross_origin = True
        if cross_origin or incoming.get(b"sec-fetch-site") in {b"cross-site", b"same-site"}:
            await JSONResponse({"detail": "Запрос с другого сайта отклонён."}, 403)(scope, receive, headers)
            return
        length = incoming.get(b"content-length", b"0")
        if length.isdigit() and int(length) > BODY_LIMIT:
            await JSONResponse({"detail": BODY_ERROR}, 413)(scope, receive, headers)
            return
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > BODY_LIMIT:
                raise MultiPartException(BODY_ERROR)
            return message

        await self.app(scope, limited_receive, headers)


async def readiness_reason(inference: LocalInference) -> str | None:
    assets = (inference.embedding_path / "tokenizer.json", inference.embedding_path / "onnx/model.onnx",
              Path(os.getenv("QWEN_TOKENIZER_PATH", "/models/qwen/tokenizer.json")))
    if not all(path.is_file() and os.access(path, os.R_OK) for path in assets):
        return "model_files"
    try:
        async with httpx.AsyncClient(base_url=inference.url, timeout=3, trust_env=False) as client:
            (await client.get("/health")).raise_for_status()
            models = (await client.get("/v1/models")).raise_for_status().json()["data"]
            if not any(model["id"] == inference.model for model in models):
                return "model_name"
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        return "inference"
    return None


def unavailable(reason: str) -> JSONResponse:
    return JSONResponse({"status": "unavailable", "reason": reason, "detail": READINESS_ERRORS[reason]}, 503)


@asynccontextmanager
async def upload_form(request: Request):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise MultiPartException("Expected multipart form")
    parser = MultiPartParser(request.headers, request.stream(), max_files=2, max_fields=0)
    try:
        yield await parser.parse()
    finally:
        # Starlette only closes these files on its own multipart errors.
        for stream in parser._files_to_close_on_error:
            stream.close()


async def save_upload(upload: UploadFile, directory: Path) -> Path:
    filename = (upload.filename or "").replace("\\", "/").split("/")[-1]
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise HTTPException(422, "Загрузите файл DOCX или PDF.")
    if upload.size is not None and upload.size > MAX_FILE:
        raise HTTPException(413, BODY_ERROR)
    start = await upload.read(1024)
    if (suffix == ".pdf" and b"%PDF-" not in start) or (suffix == ".docx" and not start.startswith(b"PK\x03\x04")):
        raise HTTPException(422, f"Содержимое файла не соответствует формату {suffix.upper()}.")
    directory.mkdir(mode=0o700)
    destination = directory / ("source" + suffix)
    copied = len(start)
    with destination.open("xb") as stream:
        stream.write(start)
        while chunk := await upload.read(1024**2):
            copied += len(chunk)
            if copied > MAX_FILE:
                raise HTTPException(413, BODY_ERROR)
            stream.write(chunk)
    return destination


async def supervise(job: Job, command: tuple[str, ...], deadline: float, retention: float) -> None:
    started = monotonic()
    code, message = None, None
    process = None
    tasks = set()
    try:
        process = await asyncio.create_subprocess_exec(
            *command, str(job.folder), stdin=asyncio.subprocess.DEVNULL, start_new_session=True)
        exit_task = asyncio.create_task(process.wait())
        cancel_task = asyncio.create_task(job.stop.wait())
        tasks = {exit_task, cancel_task}
        done, _ = await asyncio.wait(tasks, timeout=deadline, return_when=asyncio.FIRST_COMPLETED)
        if job.stop.is_set():
            code, message = "cancelled", "Сравнение отменено."
        elif not done:
            code, message = "timeout", "Превышено допустимое время обработки."
        elif exit_task.result() == 0 and (job.folder / "report.pdf").is_file():
            job.report = json.loads((job.folder / "report.json").read_text(encoding="utf-8"))
        else:
            result = job.update()
            code = result.get("error_code", "no_space" if process.returncode == 73 else "worker")
            message = result.get("error", NO_SPACE if code == "no_space" else FAILED)
    except OSError as exc:
        code = "no_space" if exc.errno in CAPACITY_ERRORS else "io"
        message = NO_SPACE if code == "no_space" else FAILED
    except Exception:
        code, message = "worker", FAILED
    finally:
        for task in tasks:
            task.cancel()
        if process is not None:
            # Kill the group even if the worker already exited and left an OCR child.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        job.error_code, job.error = code, message
        if code:
            job.report = None
            job.status = "cancelled" if code == "cancelled" else "failed"
            try:
                shutil.rmtree(job.folder)
            except OSError:
                LOGGER.warning("cleanup code=io")
        else:
            job.stage, job.status = "completed", "completed"
        job.expires = monotonic() + retention
        job.expires_at = (datetime.now(timezone.utc) + timedelta(seconds=retention)).isoformat()
        LOGGER.info("comparison code=%s seconds=%.2f", code or "ok", monotonic()-started)


def create_app(base: Path | None = None, retention: float = 3600, *, deadline: float = 7200,
               upload_deadline: float = 180,
               worker_command: tuple[str, ...] = (sys.executable, "-m", "app.worker")) -> FastAPI:
    root = (base or Path(os.getenv("WORKSPACE_PATH", "/tmp/doccompare-state"))).absolute()
    inference = LocalInference()
    jobs: dict[str, Job] = {}
    active: Job | None = None
    worker: asyncio.Task | None = None

    def remove(job: Job) -> None:
        try:
            shutil.rmtree(job.folder)
        except FileNotFoundError:
            pass
        except OSError:
            LOGGER.warning("cleanup code=io")
            return
        jobs.pop(job.id, None)

    @asynccontextmanager
    async def lifespan(_):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for entry in root.iterdir():
            if entry.is_dir() and not entry.is_symlink() and entry.name.startswith("job-"):
                try:
                    UUID(entry.name.removeprefix("job-"))
                except ValueError:
                    continue
                shutil.rmtree(entry)
        jobs.clear()

        async def expire():
            while True:
                for job in list(jobs.values()):
                    if job.expires <= monotonic():
                        remove(job)
                await asyncio.sleep(5)

        sweeper = asyncio.create_task(expire())
        try:
            yield
        finally:
            sweeper.cancel()
            with suppress(asyncio.CancelledError):
                await sweeper
            if worker:
                if active:
                    active.stop.set()
                await worker

    service = FastAPI(title="Сравнение документов", docs_url=None, redoc_url=None, openapi_url=None,
                      lifespan=lifespan)
    service.add_middleware(RequestLimits)
    service.mount("/assets", StaticFiles(directory=STATIC), name="assets")

    @service.get("/")
    async def home():
        return FileResponse(STATIC / "index.html")

    @service.get("/healthz")
    async def health():
        return {"status": "ok"}

    @service.get("/readyz")
    async def readiness():
        reason = await readiness_reason(inference)
        return unavailable(reason) if reason else {"status": "ready"}

    @service.post("/api/comparisons", status_code=202)
    async def submit(request: Request):
        nonlocal active, worker
        if active is not None:
            raise HTTPException(409, "Сравнение уже выполняется. Дождитесь завершения.")
        key = str(uuid4())
        job = Job(key, root / f"job-{key}")
        active = job
        submitted = False
        try:
            if reason := await readiness_reason(inference):
                return unavailable(reason)
            async with asyncio.timeout(upload_deadline), upload_form(request) as form:
                sides = ("left", "right")
                if set(form) != set(sides) or not all(isinstance(form[side], UploadFile) for side in sides):
                    raise HTTPException(422, "Выберите по одному файлу для каждой стороны.")
                job.folder.mkdir(mode=0o700)
                paths = [await save_upload(form[side], job.folder / side) for side in sides]
                job.names = tuple("".join(ch for ch in (form[side].filename or "").replace("\\", "/")
                                          .split("/")[-1] if ch.isprintable())[:250] or path.name
                                  for side, path in zip(sides, paths))
                write_json(job.folder / "input.json", {"names": job.names,
                            "paths": [str(path.relative_to(job.folder)) for path in paths]})
                if await request.is_disconnected():
                    raise ClientDisconnect()
            jobs[key] = job

            async def run():
                nonlocal active
                try:
                    await supervise(job, worker_command, deadline, retention)
                finally:
                    active = None

            worker = asyncio.create_task(run())
            submitted = True
            return {"id": key}
        except TimeoutError:
            LOGGER.info("upload code=timeout")
            raise HTTPException(408, "Время загрузки истекло. Загрузите оба файла за три минуты.") from None
        except ClientDisconnect:
            LOGGER.info("upload code=disconnect")
            raise HTTPException(400, "Соединение прервалось во время загрузки.") from None
        except OSError as error:
            if error.errno in CAPACITY_ERRORS:
                LOGGER.warning("upload code=no_space")
                raise HTTPException(507, NO_SPACE) from None
            raise
        except MultiPartException as error:
            if error.message == BODY_ERROR:
                raise HTTPException(413, BODY_ERROR) from None
            raise HTTPException(422, "Загрузите ровно два файла DOCX или PDF.") from None
        finally:
            if not submitted:
                active = None
                if job.folder.exists():
                    try:
                        shutil.rmtree(job.folder)
                    except OSError:
                        LOGGER.warning("upload cleanup code=io")

    def find_job(job_id: UUID) -> Job:
        job = jobs.get(str(job_id))
        if not job or job.expires <= monotonic():
            raise HTTPException(404, "Сравнение не найдено или срок хранения истёк.")
        return job

    @service.get("/api/comparisons/{job_id}")
    async def status(job_id: UUID):
        return find_job(job_id).snapshot()

    @service.delete("/api/comparisons/{job_id}", status_code=202)
    async def cancel(job_id: UUID):
        job = find_job(job_id)
        if job.status != "running":
            raise HTTPException(409, "Сравнение уже завершено.")
        job.stop.set()
        return {"status": "cancelling"}

    @service.get("/api/comparisons/{job_id}/pages/{side}/{page}.png")
    async def preview(job_id: UUID, side: Literal["left", "right"], page: int):
        job = find_job(job_id)
        if not job.report or not 1 <= page <= job.report[side]["pages"]:
            raise HTTPException(404, "Страница недоступна.")
        try:
            data = await asyncio.to_thread(render_page, job.folder / side / "preview.pdf", page - 1)
        except Exception:
            raise HTTPException(404, "Страница недоступна.") from None
        return Response(data, media_type="image/png")

    @service.get("/api/comparisons/{job_id}/report.pdf")
    async def download(job_id: UUID):
        job = find_job(job_id)
        if not job.report:
            raise HTTPException(404, "Отчёт ещё недоступен.")
        return FileResponse(job.folder / "report.pdf", media_type="application/pdf", filename="comparison.pdf")

    return service


app = create_app()
