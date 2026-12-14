"""Unit tests for LocalArtifactStore, VercelBlobArtifactStore, and key validation."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest

from backend.app.artifacts import (
    LocalArtifactStore,
    VercelBlobArtifactStore,
    create_artifact_store,
    validate_key,
)
from backend.app.config import Settings
from backend.app.dispatcher import JobDispatcher
from backend.app.gpu_client import GPUClient, GPUClientError
from backend.app.sse import EventBroker
from backend.app.store import SQLiteStore


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "../secret.txt",
        "jobs/../../etc/passwd",
        "/absolute/path.mp4",
        "jobs/./file.json",
        "jobs\\win\\file.mp4",
        "jobs/bad\x00key.png",
        "jobs//double.png",
    ],
)
def test_validate_key_rejects_traversal(bad_key: str) -> None:
    with pytest.raises(ValueError):
        validate_key(bad_key)


def test_local_artifact_store_crud_and_streaming(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")

    k1 = store.put_bytes("jobs/j1/result.json", b'{"ok":true}', content_type="application/json")
    assert k1 == "jobs/j1/result.json"
    assert store.exists(k1)
    assert store.get_bytes(k1) == b'{"ok":true}'
    assert store.get_public_url(k1) is None

    st = store.stat(k1)
    assert st is not None
    assert st.size == len(b'{"ok":true}')
    assert st.content_type == "application/json"

    lp = store.local_path(k1)
    assert lp is not None and lp.is_file()

    # put_file
    src = tmp_path / "sample.mp4"
    src.write_bytes(b"0000ftypisom" + b"x" * 2048)
    store.put_file("jobs/j1/live.mp4", src, content_type="video/mp4")
    assert b"".join(store.open_stream("jobs/j1/live.mp4", chunk_size=512)) == src.read_bytes()

    # put_stream with file-like & iterable
    store.put_stream("jobs/j1/files/k/sheet.jpg", io.BytesIO(b"\xff\xd8\xff\xd9"), content_type="image/jpeg")
    store.put_stream("jobs/j2/map.png", [b"\x89PNG", b"\r\n\x1a\n"], content_type="image/png")

    # list_keys excludes internal .meta directory
    all_keys = store.list_keys()
    assert all_keys == [
        "jobs/j1/files/k/sheet.jpg",
        "jobs/j1/live.mp4",
        "jobs/j1/result.json",
        "jobs/j2/map.png",
    ]
    assert store.list_keys("jobs/j1/") == [
        "jobs/j1/files/k/sheet.jpg",
        "jobs/j1/live.mp4",
        "jobs/j1/result.json",
    ]

    # path-traversal rejected by store methods too
    with pytest.raises(ValueError):
        store.put_bytes("../escape.txt", b"no")
    with pytest.raises(ValueError):
        store.local_path("/etc/passwd")

    # delete_prefix
    deleted = store.delete_prefix("jobs/j1/")
    assert deleted == 3
    assert store.list_keys() == ["jobs/j2/map.png"]
    assert not store.exists("jobs/j1/result.json")


def test_vercel_blob_artifact_store_with_mock_transport(tmp_path: Path) -> None:
    blobs: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.lstrip("/")
        if request.method == "PUT":
            assert request.headers.get("authorization") == "Bearer test-rw-token"
            ct = request.headers.get("x-content-type", "application/octet-stream")
            url = f"https://cdn.vercel-storage.test/{path}"
            blobs[path] = {"pathname": path, "url": url, "size": len(request.content), "contentType": ct, "body": request.content}
            return httpx.Response(200, json={"url": url, "pathname": path, "contentType": ct})
        if request.method == "GET" and request.url.host == "blob.vercel-storage.com":
            prefix = request.url.params.get("prefix", "")
            matched = [
                {k: v for k, v in b.items() if k != "body"}
                for p, b in sorted(blobs.items())
                if p.startswith(prefix)
            ]
            return httpx.Response(200, json={"blobs": matched, "hasMore": False})
        if request.method == "GET" and request.url.host == "cdn.vercel-storage.test":
            b = blobs.get(path)
            if not b:
                return httpx.Response(404)
            return httpx.Response(200, content=b["body"], headers={"content-type": b["contentType"]})
        if request.method == "POST" and path == "delete":
            body = json.loads(request.content.decode("utf-8"))
            urls = set(body.get("urls", []))
            to_del = [k for k, v in blobs.items() if v["url"] in urls]
            for k in to_del:
                del blobs[k]
            return httpx.Response(200, json={"deleted": len(to_del)})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = VercelBlobArtifactStore(token="test-rw-token", client=client)
    try:
        store.put_bytes("jobs/j1/result.json", b'{"demo":1}', content_type="application/json")
        assert store.local_path("jobs/j1/result.json") is None
        assert store.exists("jobs/j1/result.json")
        assert store.get_bytes("jobs/j1/result.json") == b'{"demo":1}'
        assert b"".join(store.open_stream("jobs/j1/result.json")) == b'{"demo":1}'
        assert store.get_public_url("jobs/j1/result.json") == "https://cdn.vercel-storage.test/jobs/j1/result.json"

        st = store.stat("jobs/j1/result.json")
        assert st is not None and st.size == 10 and st.content_type == "application/json"

        src = tmp_path / "vid.mp4"
        src.write_bytes(b"mp4-bytes")
        store.put_file("jobs/j1/live.mp4", src, content_type="video/mp4")
        assert store.list_keys("jobs/j1/") == ["jobs/j1/live.mp4", "jobs/j1/result.json"]

        with pytest.raises(ValueError):
            store.put_bytes("../bad", b"x")

        assert store.delete_prefix("jobs/j1/") == 2
        assert store.list_keys() == []
    finally:
        client.close()


def test_create_artifact_store_factory(tmp_path: Path) -> None:
    s_local = Settings(data_dir=tmp_path, artifact_store="local")
    assert isinstance(create_artifact_store(s_local), LocalArtifactStore)

    s_vb = Settings(
        data_dir=tmp_path,
        artifact_store="vercel_blob",
        blob_read_write_token="tok-123",
    )
    assert isinstance(create_artifact_store(s_vb), VercelBlobArtifactStore)

    with pytest.raises(ValueError):
        create_artifact_store(Settings(data_dir=tmp_path, artifact_store="unknown"))


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_gpu_client_archive_download_and_zip_slip(tmp_path: Path) -> None:
    good_zip = _make_zip_bytes(
        {
            "result.json": b'{"ok":true}',
            "files/cam/vlm_inputs/t1/sheet.jpg": b"\xff\xd8\xff\xe0",
        }
    )
    evil_zip = _make_zip_bytes({"../evil.txt": b"boom"})

    async def _run() -> None:
        store = LocalArtifactStore(tmp_path / "artifacts")

        def good_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/internal/jobs/j1/artifacts-archive":
                return httpx.Response(
                    200,
                    content=good_zip,
                    headers={"content-type": "application/zip", "x-artifact-key": "gallery_clip"},
                )
            return httpx.Response(404)

        gpu = GPUClient(
            base_url="http://gpu.test",
            token="tok",
            transport=httpx.MockTransport(good_handler),
        )
        try:
            ok, art_key = await gpu.download_artifacts_archive_to_store("j1", store, "jobs/j1", is_site=False)
            assert ok is True
            assert art_key == "gallery_clip"
            assert store.get_bytes("jobs/j1/result.json") == b'{"ok":true}'
            assert store.get_bytes("jobs/j1/files/cam/vlm_inputs/t1/sheet.jpg") == b"\xff\xd8\xff\xe0"
        finally:
            await gpu.aclose()

        def evil_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/internal/jobs/j2/artifacts-archive":
                return httpx.Response(200, content=evil_zip, headers={"content-type": "application/zip"})
            return httpx.Response(404)

        gpu_bad = GPUClient(
            base_url="http://gpu.test",
            token="tok",
            transport=httpx.MockTransport(evil_handler),
        )
        try:
            with pytest.raises(ValueError):
                await gpu_bad.download_artifacts_archive_to_store("j2", store, "jobs/j2", is_site=False)
            assert store.list_keys("jobs/j2/") == []
        finally:
            await gpu_bad.aclose()

    asyncio.run(_run())


def test_dispatcher_sync_job_artifacts_archive_fallback(tmp_path: Path) -> None:
    files = {f"files/f{i}.txt": f"payload-{i}".encode() for i in range(12)}

    async def _run() -> None:
        settings = Settings(data_dir=tmp_path)
        state = SQLiteStore(tmp_path / "db.sqlite3")
        artifacts = LocalArtifactStore(tmp_path / "artifacts")
        broker = EventBroker()

        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/internal/jobs/j-fallback/artifacts-archive":
                return httpx.Response(404, json={"detail": "Not found"})
            if req.url.path == "/internal/jobs/j-fallback/artifacts":
                return httpx.Response(
                    200,
                    json={"files": [{"rel_path": k, "size": len(v)} for k, v in files.items()]},
                )
            prefix = "/internal/jobs/j-fallback/artifacts/"
            if req.url.path.startswith(prefix):
                rel = req.url.path[len(prefix) :]
                if rel in files:
                    return httpx.Response(200, content=files[rel])
            return httpx.Response(404)

        gpu = GPUClient(
            base_url="http://gpu.test",
            token="tok",
            transport=httpx.MockTransport(handler),
        )
        disp = JobDispatcher(settings, state, artifacts, gpu, broker)
        try:
            state.create_job(
                {
                    "job_id": "j-fallback",
                    "status": "running",
                    "job_type": "single",
                    "name": "cam1",
                    "created_at": 1.0,
                    "updated_at": 1.0,
                }
            )
            await disp._sync_job_artifacts("j-fallback", is_site=False, gpu_status={"result": {"ok": True}})
            for k, expected in files.items():
                assert artifacts.get_bytes(f"jobs/j-fallback/{k}") == expected
        finally:
            await gpu.aclose()

    asyncio.run(_run())


def test_gpu_client_streaming_error_reads_body(tmp_path: Path) -> None:
    async def _run() -> None:
        store = LocalArtifactStore(tmp_path / "artifacts")

        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/internal/jobs/j-524/artifacts-archive":
                return httpx.Response(
                    524,
                    content=b"<html><title>524: A timeout occurred</title><body>Cloudflare Tunnel errorCode: 524</body></html>",
                    headers={"content-type": "text/html"},
                )
            if req.url.path == "/internal/jobs/j-500/artifacts-archive":
                return httpx.Response(500, json={"detail": "zip failed"})
            if req.url.path == "/internal/jobs/j-file-500/artifacts/result.json":
                return httpx.Response(500, json={"detail": "file read error"})
            return httpx.Response(404)

        gpu = GPUClient(
            base_url="http://gpu.test",
            token="tok",
            transport=httpx.MockTransport(handler),
        )
        try:
            with pytest.raises(GPUClientError) as exc_524:
                await gpu.download_artifacts_archive_to_store("j-524", store, "jobs/j-524", is_site=False)
            assert exc_524.value.status_code == 524
            assert "524" in exc_524.value.detail

            with pytest.raises(GPUClientError) as exc_500:
                await gpu.download_artifacts_archive_to_store("j-500", store, "jobs/j-500", is_site=False)
            assert exc_500.value.status_code == 500
            assert "zip failed" in exc_500.value.detail

            with pytest.raises(GPUClientError) as exc_file:
                await gpu.download_artifact_to_store(
                    "j-file-500", "result.json", store, "jobs/j-file-500/result.json", is_site=False
                )
            assert exc_file.value.status_code == 500
            assert "file read error" in exc_file.value.detail
        finally:
            await gpu.aclose()

    asyncio.run(_run())


def test_dispatcher_sync_job_artifacts_fallback_on_archive_524_and_auth_fail(tmp_path: Path) -> None:
    files = {"result.json": b'{"events":[]}', "files/k1/vlm_inputs/t1/sheet.jpg": b"\xff\xd8\xff"}

    async def _run() -> None:
        settings = Settings(data_dir=tmp_path)
        state = SQLiteStore(tmp_path / "db.sqlite3")
        artifacts = LocalArtifactStore(tmp_path / "artifacts")
        broker = EventBroker()

        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/internal/jobs/j-524/artifacts-archive":
                return httpx.Response(
                    524,
                    content=b"<html><title>524 Timeout</title></html>",
                    headers={"content-type": "text/html"},
                )
            if req.url.path == "/internal/jobs/j-524/artifacts":
                return httpx.Response(
                    200,
                    json={"key": "k1", "files": [{"rel_path": k, "size": len(v)} for k, v in files.items()]},
                )
            prefix = "/internal/jobs/j-524/artifacts/"
            if req.url.path.startswith(prefix):
                rel = req.url.path[len(prefix) :]
                if rel in files:
                    return httpx.Response(200, content=files[rel])

            if req.url.path == "/internal/jobs/j-401/artifacts-archive":
                return httpx.Response(401, json={"detail": "Invalid token"})
            if req.url.path == "/internal/jobs/j-401/artifacts":
                return httpx.Response(
                    200,
                    json={"key": "k2", "files": [{"rel_path": "result.json", "size": 2}]},
                )
            return httpx.Response(404)

        gpu = GPUClient(
            base_url="http://gpu.test",
            token="tok",
            transport=httpx.MockTransport(handler),
        )
        disp = JobDispatcher(settings, state, artifacts, gpu, broker)
        try:
            for jid in ("j-524", "j-401"):
                state.create_job(
                    {
                        "job_id": jid,
                        "status": "running",
                        "job_type": "single",
                        "name": "cam1",
                        "created_at": 1.0,
                        "updated_at": 1.0,
                    }
                )

            await disp._sync_job_artifacts("j-524", is_site=False, gpu_status={"key": "k1"})
            job_524 = state.get_job("j-524")
            assert job_524 is not None
            assert job_524["status"] == "done"
            assert job_524["artifacts_synced"] is True
            for k, expected in files.items():
                assert artifacts.get_bytes(f"jobs/j-524/{k}") == expected

            await disp._sync_job_artifacts("j-401", is_site=False, gpu_status={"key": "k2"})
            job_401 = state.get_job("j-401")
            assert job_401 is not None
            assert job_401["status"] == "error"
            assert "Invalid token" in str(job_401.get("error") or "")
        finally:
            await gpu.aclose()

    asyncio.run(_run())
