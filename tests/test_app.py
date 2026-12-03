import asyncio
from io import BytesIO

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas

from app.compare import Block, ModelVote, compare
from app.documents import DocumentError, extract, validate_pdf
from app.server import create_app
from scripts.acceptance import matches


@pytest.fixture
def ready(monkeypatch):
    async def available(_):
        return None

    monkeypatch.setattr("app.server.readiness_reason", available)


def make_pdf(path, *lines):
    pdf = Canvas(str(path))
    for line in lines:
        pdf.drawString(40, 780, line)
    pdf.save()


def blocks(side, *lines):
    return [Block(f"{side}{i}", 1, line) for i, line in enumerate(lines, 1)]


def test_duplicates_number_changes_and_semantic_comparison():
    left = blocks("l", "Policy", "Policy", "1. Submit in 10 days", "Old appendix")
    right = blocks("r", "Policy", "2. Submit in 20 days", "New address")

    def embed(lines):
        vectors = {"1. Submit in 10 days": [1, 0, 0], "2. Submit in 20 days": [1, 0, 0],
                   "Old appendix": [0, 1, 0], "New address": [0, 0, 1], "Policy": [0, 1, 0]}
        return np.array([vectors[line] for line in lines])

    def judge(edges):
        return [ModelVote(id=edge.id, kind="changed" if edge.left.id == "l3" else "unrelated",
                          topics=["deadline"] if edge.left.id == "l3" else [],
                          explanation="Срок увеличили до 20 дней." if edge.left.id == "l3" else "")
                for edge in edges]

    result = compare(left, right, embed, judge)
    assert [item.kind for item in result] == ["same", "left_only", "changed", "left_only", "right_only"]
    assert result[2].left.text == "1. Submit in 10 days"
    assert result[2].right.text == "2. Submit in 20 days"
    assert result[2].topics == ["deadline"]


def test_pdf_page_reference_and_unreadable_page(tmp_path):
    path = tmp_path / "source.pdf"
    pdf = Canvas(str(path))
    pdf.drawString(40, 780, "First paragraph")
    pdf.showPage()
    pdf.rect(40, 500, 400, 200, fill=1)
    pdf.showPage()
    pdf.save()
    document = extract(path, path, "l")
    assert document.blocks[0].text == "First paragraph"
    assert document.blocks[0].page == 1
    assert document.unreadable == [2]


def test_encrypted_and_oversize_pdf(tmp_path):
    for pages, encrypted in [(1, True), (101, False)]:
        path = tmp_path / "test.pdf"
        writer = PdfWriter()
        for _ in range(pages):
            writer.add_blank_page(595, 842)
        if encrypted:
            writer.encrypt("secret")
        writer.write(path)
        try:
            validate_pdf(path)
        except DocumentError as error:
            assert ("паролем" if encrypted else "100") in str(error)
        else:
            raise AssertionError("PDF accepted")


def test_upload_report_preview_and_restart(tmp_path, ready):
    from time import monotonic, sleep
    source = tmp_path / "source.pdf"
    make_pdf(source, "Identical clause")
    data = source.read_bytes()
    state = tmp_path / "state"
    with TestClient(create_app(state)) as client:
        response = client.post("/api/comparisons", files={
            "left": ("old.pdf", data, "application/pdf"), "right": ("new.pdf", data, "application/pdf")})
        assert response.status_code == 202, response.text
        endpoint = "/api/comparisons/" + response.json()["id"]
        deadline = monotonic() + 15
        while monotonic() < deadline:
            status = client.get(endpoint).json()
            if status["status"] in {"completed", "failed"}:
                break
            sleep(.05)
        assert status["status"] == "completed", status
        assert status["report"]["findings"][0]["kind"] == "same"
        assert status["report"]["findings"][0]["left"]["text"] == "Identical clause"
        assert client.get(endpoint + "/pages/left/1.png").content.startswith(b"\x89PNG")
        assert client.get(endpoint + "/pages/left/2.png").status_code == 404
        pdf = client.get(endpoint + "/report.pdf")
        assert pdf.content.startswith(b"%PDF")
        assert "Identical clause" in PdfReader(BytesIO(pdf.content)).pages[0].extract_text()
        assert pdf.headers["cache-control"] == "no-store"
        invalid = client.post("/api/comparisons", files={"left": ("x.pdf", b"not PDF"), "right": ("new.pdf", data)})
        assert invalid.status_code == 422
    with TestClient(create_app(state)) as client:
        assert client.get(endpoint).status_code == 404
        assert list(state.iterdir()) == []


def test_swapped_requirements_still_compared_at_their_original_anchor():
    left = [Block("l1", 1, "1. Use form 10", "Administration"),
            Block("l2", 1, "2. Use form 20", "Warehouse")]
    right = [Block("r1", 1, "1. Use form 20", "Administration"),
             Block("r2", 1, "2. Use form 10", "Warehouse")]

    def embed(lines):
        return np.array([[1, 0] if line.endswith("10") else [0, 1] for line in lines])

    def judge(edges):
        return [ModelVote(id=edge.id, kind="changed" if edge.left.section == edge.right.section else "rephrased",
                          topics=["amount"], explanation="Обновилась применяемая форма.") for edge in edges]

    result = compare(left, right, embed, judge)
    assert [(item.kind, item.left.id, item.right.id) for item in result] == [
        ("changed", "l1", "r1"), ("changed", "l2", "r2")]


def test_missing_opposite_pages_never_imply_definitive_absence():
    result = compare([], blocks("r", "Policy"), None, None, left_incomplete=True)
    assert result[0].kind == "uncertain"
    assert result[0].right.text == "Policy"


def test_reordering_and_renumbering_without_semantic_calls():
    left = blocks("l", "1. Issue passes", "2. Store receipts", "3. Notify staff")
    right = blocks("r", "1. Store receipts", "2. Notify staff", "3. Issue passes")
    result = compare(left, right, None, None)
    assert [item.kind for item in result] == ["rephrased"] * 3
    assert [item.moved for item in result] == [True, False, False]


def test_competing_edges_keep_two_supported_pairs(monkeypatch):
    from app.compare import Edge
    left = blocks("l", "Old A", "Old B")
    right = blocks("r", "New A", "New B")
    edges = [Edge(left[0], right[0], .995), Edge(left[0], right[1], .970), Edge(left[1], right[0], .939)]
    monkeypatch.setattr("app.compare.semantic_edges", lambda *_: edges)

    def judge(candidates):
        return [ModelVote(id=edge.id, kind="changed", topics=["other"], explanation="Уточнение нормы.")
                for edge in candidates]

    assert [(item.left.id, item.right.id) for item in compare(left, right, None, judge)] == [
        ("l1", "r2"), ("l2", "r1")]


def wait_for_job(client, endpoint):
    from time import monotonic, sleep

    limit = monotonic() + 10
    while monotonic() < limit:
        result = client.get(endpoint).json()
        if result["status"] != "running":
            return result
        sleep(.05)
    raise AssertionError("Worker did not finish")


def test_inference_failure_releases_slot(tmp_path, monkeypatch, ready):
    monkeypatch.setenv("E5_MODEL_PATH", str(tmp_path / "missing"))
    left, right = tmp_path / "left.pdf", tmp_path / "right.pdf"
    make_pdf(left, "1. Complete in 10 days")
    make_pdf(right, "1. Complete in 20 days")
    files = {"left": (left.name, left.read_bytes()), "right": (right.name, right.read_bytes())}
    with TestClient(create_app(tmp_path / "state")) as client:
        assert client.post("/api/comparisons", files=files, headers={"origin": "https://elsewhere.example"}).status_code == 403
        response = client.post("/api/comparisons", files=files)
        assert response.status_code == 202
        endpoint = "/api/comparisons/" + response.json()["id"]
        result = wait_for_job(client, endpoint)
        assert result["status"] == "failed" and result["error_code"] == "model"
        assert client.get(endpoint + "/report.pdf").status_code == 404
        assert client.post("/api/comparisons", files=files).status_code == 202


def test_cancel_and_timeout_stop_descendants_and_free_slot(tmp_path, ready):
    import sys
    from time import monotonic, sleep

    source = tmp_path / "source.pdf"
    make_pdf(source, "Valid")
    files = {side: (source.name, source.read_bytes()) for side in ("left", "right")}
    script = """
import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(60)
"""
    for mode in ("cancelled", "timeout"):
        marker = tmp_path / (mode + ".pid")
        app = create_app(tmp_path / mode, deadline=1.5 if mode == "timeout" else 10,
                         worker_command=(sys.executable, "-c", script, str(marker)))
        with TestClient(app) as client:
            submission = client.post("/api/comparisons", files=files)
            endpoint = "/api/comparisons/" + submission.json()["id"]
            limit = monotonic() + 3
            while not marker.exists() and monotonic() < limit:
                sleep(.025)
            assert marker.exists()
            from pathlib import Path
            stat = Path("/proc") / marker.read_text() / "stat"
            assert client.post("/api/comparisons", files=files).status_code == 409
            if mode == "cancelled":
                assert client.delete(endpoint, headers={"origin": "http://elsewhere.example"}).status_code == 403
                assert client.delete(endpoint).status_code == 202
            result = wait_for_job(client, endpoint)
            assert result["error_code"] == mode and not result["report"]
            for _ in range(40):
                try:
                    if stat.read_text().split(") ", 1)[1].startswith("Z"):
                        break
                except FileNotFoundError:
                    break
                sleep(.025)
            else:
                raise AssertionError("Child still running")
            assert client.post("/api/comparisons", files=files).status_code == 202


def test_disk_exhaustion_returns_explicit_error(tmp_path, monkeypatch, ready):
    from errno import ENOSPC

    source = tmp_path / "source.pdf"
    make_pdf(source, "Valid")
    files = {side: (source.name, source.read_bytes()) for side in ("left", "right")}

    def no_space(*args):
        raise OSError(ENOSPC, "synthetic ENOSPC")

    with TestClient(create_app(tmp_path / "state")) as client:
        with monkeypatch.context() as failure:
            failure.setattr("app.server.write_json", no_space)
            result = client.post("/api/comparisons", files=files)
            assert result.status_code == 507
            assert list((tmp_path / "state").iterdir()) == []
        assert client.post("/api/comparisons", files=files).status_code == 202


def test_worker_crash_with_stale_progress_cleans_files(tmp_path, ready):
    import sys

    source = tmp_path / "source.pdf"
    make_pdf(source, "Valid")
    files = {side: (source.name, source.read_bytes()) for side in ("left", "right")}
    script = """
from pathlib import Path
import os, sys
folder = Path(sys.argv[1])
(folder / 'worker.json').write_text('[]')
(folder / 'report.pdf').write_bytes(b'%PDF-incomplete')
os._exit(1)
"""
    root = tmp_path / "state"
    with TestClient(create_app(root, worker_command=(sys.executable, "-c", script))) as client:
        response = client.post("/api/comparisons", files=files)
        endpoint = "/api/comparisons/" + response.json()["id"]
        result = wait_for_job(client, endpoint)
        assert result["status"] == "failed" and result["error_code"] == "worker"
        assert client.get(endpoint + "/report.pdf").status_code == 404
        assert list(root.iterdir()) == []
        assert client.post("/api/comparisons", files=files).status_code == 202


def test_parse_error_does_not_log_document_bytes(tmp_path, ready, capfd):
    data = b"PRIV8\n%PDF-1.7\n"
    files = {side: (side + ".pdf", data) for side in ("left", "right")}
    with TestClient(create_app(tmp_path / "state")) as client:
        response = client.post("/api/comparisons", files=files)
        assert response.status_code == 202
        result = wait_for_job(client, "/api/comparisons/" + response.json()["id"])
        assert result["error_code"] == "document"
    log = capfd.readouterr().err
    assert "code=document" in log
    assert "PRIV8" not in log


def test_model_output_with_invented_identifiers_is_rejected():
    import json
    import httpx
    import pytest
    from app.inference import InferenceError, LocalInference

    def answer(request):
        body = json.loads(request.content)
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        assert "json" in body["structured_outputs"]
        invalid = json.dumps({"findings": [{"id": "invented", "kind": "changed",
                                            "explanation": "Ошибка", "topics": []}]})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": invalid}}]})

    with httpx.Client(base_url="http://fixture", transport=httpx.MockTransport(answer)) as client:
        with pytest.raises(InferenceError):
            LocalInference().request_votes(client, [{"id": "l1:r1"}])


def test_expired_report_files_are_removed(tmp_path, ready):
    from time import monotonic, sleep
    source = tmp_path / "source.pdf"
    make_pdf(source, "Shared text")
    data = source.read_bytes()
    root = tmp_path / "state"
    with TestClient(create_app(root, retention=.15)) as client:
        response = client.post("/api/comparisons", files={
            "left": ("left.pdf", data), "right": ("right.pdf", data)})
        assert response.status_code == 202
        endpoint = "/api/comparisons/" + response.json()["id"]
        deadline = monotonic() + 7
        while monotonic() < deadline and (list(root.iterdir()) or client.get(endpoint).status_code != 404):
            sleep(.05)
        assert list(root.iterdir()) == []
        assert client.get(endpoint + "/report.pdf").status_code == 404


def test_quantities_and_negation_cannot_be_dismissed_as_rephrasing():
    from app.compare import Edge, credible_finding

    edge = Edge(Block("l1", 1, "Не добавлять более 5 мг."),
                Block("r1", 1, "Добавлять более 5 г."), 1.0)
    vote = ModelVote(id=edge.id, kind="rephrased", explanation="Уточнили текст.", topics=[])
    result = credible_finding(edge, vote)
    assert result.kind == "uncertain"
    assert set(result.checks) == {"Единицы измерения", "Отрицания и исключения"}


def test_split_and_merge_retain_the_original_page_references():
    single = [Block("l1", 1, "1. Подать отчёт за десять дней и уведомить руководителя отдела.", "Отчётность")]
    pair = [Block("r1", 2, "1. Подать отчёт за десять дней.", "Отчётность"),
            Block("r2", 3, "2. Уведомить руководителя отдела.", "Отчётность")]
    for left, right, side in ((single, pair, "right"), (pair, single, "left")):
        result = compare(left, right, None, None)
        assert len(result) == 1 and result[0].kind == "uncertain"
        assert getattr(result[0], side).page == 2
        assert [block.page for block in getattr(result[0], "related_" + side)] == [3]


def test_liveness_is_independent_of_readiness(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("E5_MODEL_PATH", str(tmp_path / "missing"))
    with TestClient(create_app(tmp_path / "state")) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503


def test_unready_submission_does_not_consume_body(tmp_path, monkeypatch):
    monkeypatch.setenv("E5_MODEL_PATH", str(tmp_path / "missing"))
    root = tmp_path / "state"

    async def payload():
        pytest.fail("Недоступная модель не должна принимать тело запроса.")
        yield b""

    async def check():
        app = create_app(root)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for _ in range(2):
                response = await client.post("/api/comparisons", content=payload())
                assert response.status_code == 503
                assert response.json()["reason"] == "model_files"
            assert list(root.iterdir()) == []

    asyncio.run(check())


@pytest.mark.parametrize("disconnect", [False, True])
def test_interrupted_upload_closes_spool_and_frees_slot(tmp_path, ready, monkeypatch, disconnect):
    from starlette import formparsers
    from starlette.requests import ClientDisconnect

    spools = []
    original_spool = formparsers.SpooledTemporaryFile

    def track_spool(*args, **kwargs):
        stream = original_spool(*args, **kwargs)
        spools.append(stream)
        return stream

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track_spool)
    monkeypatch.setattr(formparsers.MultiPartParser, "spool_max_size", 1)
    root = tmp_path / "state"
    source = tmp_path / "source.pdf"
    make_pdf(source, "Identical clause")

    async def payload():
        yield b'--b\r\nContent-Disposition: form-data; name="left"; filename="a.pdf"\r\n\r\n%PDF-1.4\r\n'
        if disconnect:
            raise ClientDisconnect()
        await asyncio.sleep(10)

    async def check():
        app = create_app(root, upload_deadline=.2)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            result = await client.post("/api/comparisons", content=payload(),
                                       headers={"Content-Type": "multipart/form-data; boundary=b"})
            assert result.status_code == (400 if disconnect else 408)
            assert spools and all(stream.closed for stream in spools)
            assert list(root.iterdir()) == []
            files = {side: (source.name, source.read_bytes()) for side in ("left", "right")}
            assert (await client.post("/api/comparisons", files=files)).status_code == 202

    asyncio.run(check())


def test_acceptance_checks_secondary_citations_and_their_pages():
    finding = {"kind": "uncertain", "topics": [], "moved": False, "left": None,
               "right": {"text": "Подать отчёт", "page": 2},
               "related_right": [{"text": "Уведомить руководителя", "page": 3}]}
    expected = {"kind": "uncertain", "right": [{"text": "Подать отчёт", "page": 2},
                                               {"text": "Уведомить руководителя", "page": 3}]}
    assert matches(expected, finding)
    assert matches({"kind": "uncertain", "right": expected["right"][1]}, finding)
    expected["right"][1]["page"] = 2
    assert not matches(expected, finding)


def test_disconnect_after_body_discards_stored_files(tmp_path, ready):
    root = tmp_path / "state"
    source = tmp_path / "source.pdf"
    make_pdf(source, "Shared text")
    files = {side: (source.name, source.read_bytes()) for side in ("left", "right")}

    async def disconnected(scope, receive, send):
        async def abort_after_body():
            nonlocal finished
            if finished:
                return {"type": "http.disconnect"}
            message = await receive()
            finished = message["type"] == "http.request" and not message.get("more_body")
            return message

        finished = False
        await app(scope, abort_after_body, send)

    async def check():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=disconnected), base_url="http://test"
        ) as client:
            for _ in range(2):
                assert (await client.post("/api/comparisons", files=files)).status_code == 400
                assert list(root.iterdir()) == []

    app = create_app(root)
    asyncio.run(check())
