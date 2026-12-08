"""Unit tests for VLM client optimizations in exhibitflow_gpu.vlm."""
from __future__ import annotations

import base64
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from exhibitflow_gpu import settings, vlm as ev


class _MockServerState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.client_addrs: list[tuple[str, int]] = []
        self.handler_fn = None
        self.drop_next_post = False
        self.keep_alive = True


def _start_mock_server(state: _MockServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive" if state.keep_alive else "close")
                self.end_headers()
                self.wfile.write(body)
                if not state.keep_alive:
                    self.close_connection = True
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            req_json = json.loads(raw.decode("utf-8"))
            state.requests.append(req_json)
            state.client_addrs.append(self.client_address)

            if state.drop_next_post:
                state.drop_next_post = False
                self.close_connection = True
                self.connection.close()
                return

            if state.handler_fn is not None:
                resp_obj = state.handler_fn(req_json, len(state.requests))
            else:
                resp_obj = {
                    "choices": [{"message": {"content": '{"label": "touching", "confidence": 0.92}'}}],
                    "usage": {"prompt_tokens": 1800, "completion_tokens": 12},
                    "timings": {
                        "cache_n": 64,
                        "prompt_n": 1736,
                        "prompt_ms": 210.5,
                        "predicted_n": 12,
                        "predicted_ms": 140.25,
                        "prompt_per_second": 8247.0,
                        "predicted_per_second": 85.56,
                    },
                }
            body = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive" if state.keep_alive else "close")
            self.end_headers()
            self.wfile.write(body)
            if not state.keep_alive:
                self.close_connection = True

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


@pytest.fixture()
def mock_llama():
    state = _MockServerState()
    srv, url = _start_mock_server(state)
    try:
        yield url, state
    finally:
        srv.shutdown()
        srv.server_close()


def _make_sample_jpeg(tmp_path: Path, name: str = "f0.jpg", size: tuple[int, int] = (256, 192)) -> Path:
    p = tmp_path / name
    Image.new("RGB", size, (80, 110, 140)).save(p, format="JPEG", quality=92)
    return p


def _short_task(img_path: Path) -> dict[str, Any]:
    prompt = ev._short_template().format(n=1, dt=0.5, tid=4, before_note=settings.BEFORE_NOTE)
    return {
        "images": [str(img_path)],
        "times": [0.5],
        "prompt": prompt,
        "system": settings.SYSTEM_PROMPT,
        "short_json": True,
    }


def test_decode_mode_stop_brace_and_full_timings(mock_llama, tmp_path: Path) -> None:
    url, state = mock_llama
    # Simulate llama-server stripping the stop string "}"
    state.handler_fn = lambda req, n: {
        "choices": [{"message": {"content": '{"label": "touching", "confidence": 0.88'}}],
        "usage": {"prompt_tokens": 1850, "completion_tokens": 14},
        "timings": {
            "cache_n": 70,
            "prompt_n": 1780,
            "prompt_ms": 195.4,
            "predicted_n": 14,
            "predicted_ms": 162.8,
            "prompt_per_second": 9109.5,
            "predicted_per_second": 86.0,
        },
    }
    img = _make_sample_jpeg(tmp_path)
    client = ev.LlamaCppVLM(server_url=url, decode_mode="stop_brace", short_json=True)
    try:
        text, n_in, extra = client.infer(_short_task(img))
    finally:
        client.close()

    assert state.requests[0]["stop"] == ["}"]
    assert state.requests[0]["cache_prompt"] is True
    assert text.endswith("}")
    parsed = ev.parse_response(text)
    assert parsed is not None
    assert parsed["label"] == "touching"
    assert parsed["confidence"] == pytest.approx(0.88)
    assert n_in == 1850
    assert extra["cache_n"] == 70
    assert extra["prompt_n"] == 1780
    assert extra["prompt_ms"] == pytest.approx(195.4)
    assert extra["predicted_n"] == 14
    assert extra["predicted_ms"] == pytest.approx(162.8)
    assert extra["prompt_tok_per_s"] == pytest.approx(9109.5)
    assert extra["output_tok_per_s"] == pytest.approx(86.0)
    assert extra["n_output_tokens"] == 14
    assert extra["prefill_s"] == pytest.approx(0.195, abs=0.001)
    assert extra["decode_mode"] == "stop_brace"
    assert extra["decode_fallbacks"] == 0


def test_decode_mode_early_stop_label_logprobs_and_key_swap_retry(mock_llama, tmp_path: Path, monkeypatch) -> None:
    url, state = mock_llama
    monkeypatch.setattr(settings, "VLM_MIN_CONF", 0.0)
    img = _make_sample_jpeg(tmp_path)

    # 1) Normal path: stops right after "touching" before `",`
    lp_touch = math.log(0.95)
    lp_ing = math.log(0.98)
    state.handler_fn = lambda req, n: {
        "choices": [
            {
                "message": {"content": '{"label": "touching'},
                "logprobs": {
                    "content": [
                        {"token": '{"', "logprob": -0.01},
                        {"token": "label", "logprob": -0.01},
                        {"token": '": "', "logprob": -0.01},
                        {"token": "touch", "logprob": lp_touch},
                        {"token": "ing", "logprob": lp_ing},
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 1700, "completion_tokens": 5},
        "timings": {"prompt_ms": 180.0, "predicted_ms": 55.0, "predicted_n": 5},
    }
    client = ev.LlamaCppVLM(server_url=url, decode_mode="early_stop_label", short_json=True)
    try:
        text, _, extra = client.infer(_short_task(img))
        assert state.requests[-1]["stop"] == ['",', '"}', "}"]
        assert state.requests[-1]["logprobs"] is True
        parsed = ev.parse_response(text)
        assert parsed["label"] == "touching"
        assert parsed["confidence"] == pytest.approx(round(0.95 * 0.98, 4), abs=1e-4)
        assert extra["decode_fallbacks"] == 0

        # 2) Key-swap fallback path: model outputs confidence first, triggering 1-shot retry with stop=["}"]
        call_seq = {"n": 0}

        def swap_handler(req, _n):
            call_seq["n"] += 1
            if call_seq["n"] == 1:
                return {
                    "choices": [{"message": {"content": '{"confidence": 0.91'}}],
                    "usage": {"prompt_tokens": 1700, "completion_tokens": 6},
                    "timings": {"prompt_ms": 180.0, "predicted_ms": 60.0},
                }
            return {
                "choices": [{"message": {"content": '{"confidence": 0.91, "label": "holding"'}}],
                "usage": {"prompt_tokens": 1700, "completion_tokens": 12},
                "timings": {"cache_n": 1700, "prompt_ms": 5.0, "predicted_ms": 120.0},
            }

        state.handler_fn = swap_handler
        text2, _, extra2 = client.infer(_short_task(img))
        assert call_seq["n"] == 2
        assert state.requests[-1]["stop"] == ["}"]
        parsed2 = ev.parse_response(text2)
        assert parsed2["label"] == "holding"
        assert parsed2["confidence"] == pytest.approx(0.91)
        assert extra2["decode_fallbacks"] == 1

        # 3) Gating when VLM_MIN_CONF > 0: gracefully downgrades to stop_brace
        monkeypatch.setattr(settings, "VLM_MIN_CONF", 0.5)
        state.handler_fn = lambda req, n: {
            "choices": [{"message": {"content": '{"label": "normal", "confidence": 0.82'}}],
            "usage": {"prompt_tokens": 1700, "completion_tokens": 10},
        }
        text3, _, extra3 = client.infer(_short_task(img))
        assert state.requests[-1]["stop"] == ["}"]
        assert "logprobs" not in state.requests[-1]
        assert extra3["decode_mode"] == "stop_brace"
        assert ev.parse_response(text3)["confidence"] == pytest.approx(0.82)
    finally:
        client.close()


def test_decode_mode_assistant_prefill_and_default(mock_llama, tmp_path: Path) -> None:
    url, state = mock_llama
    img = _make_sample_jpeg(tmp_path)

    lp_steal = math.log(0.90)
    lp_ing = math.log(0.96)
    state.handler_fn = lambda req, n: {
        "choices": [
            {
                "message": {"content": "stealing"},
                "logprobs": {
                    "content": [
                        {"token": "steal", "logprob": lp_steal},
                        {"token": "ing", "logprob": lp_ing},
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 1705, "completion_tokens": 2},
        "timings": {"prompt_ms": 175.0, "predicted_ms": 22.0, "predicted_n": 2},
    }
    client = ev.LlamaCppVLM(server_url=url, decode_mode="assistant_prefill", short_json=True)
    try:
        text, _, extra = client.infer(_short_task(img))
        req = state.requests[-1]
        assert req["messages"][-1] == {"role": "assistant", "content": '{"label": "'}
        assert req["max_tokens"] == 4
        assert req["stop"] == ['"', "}", "\n"]
        assert req["logprobs"] is True
        parsed = ev.parse_response(text)
        assert parsed["label"] == "stealing"
        assert parsed["confidence"] == pytest.approx(round(0.90 * 0.96, 4), abs=1e-4)
        assert extra["decode_mode"] == "assistant_prefill"
    finally:
        client.close()

    # Legacy default mode sends no stop, no logprobs, no assistant prefill
    state.handler_fn = lambda req, n: {
        "choices": [{"message": {"content": '{"label": "normal", "confidence": 0.77}'}}],
        "usage": {"prompt_tokens": 1700, "completion_tokens": 16},
    }
    c_def = ev.LlamaCppVLM(server_url=url, decode_mode="default", cache_prompt=False, short_json=True)
    try:
        c_def.infer(_short_task(img))
        req = state.requests[-1]
        assert "stop" not in req
        assert "logprobs" not in req
        assert req["messages"][-1]["role"] == "user"
        assert req["cache_prompt"] is False
    finally:
        c_def.close()


def test_http_keep_alive_reuses_connection_and_auto_reconnects(mock_llama, tmp_path: Path) -> None:
    url, state = mock_llama
    img = _make_sample_jpeg(tmp_path)
    client = ev.LlamaCppVLM(server_url=url, short_json=True)
    try:
        client.infer(_short_task(img))
        client.infer(_short_task(img))
        assert len(state.client_addrs) == 2
        # Same TCP source port proves HTTP/1.1 keep-alive connection reuse
        assert state.client_addrs[0] == state.client_addrs[1]

        # Force abrupt disconnect -> client must auto-reconnect & succeed in 1 retry
        state.drop_next_post = True
        text, _, _ = client.infer(_short_task(img))
        assert ev.parse_response(text)["label"] == "touching"
        assert len(state.client_addrs) == 4
        assert state.client_addrs[3] != state.client_addrs[1]
    finally:
        client.close()


def test_measure_gpu_mem_modes(mock_llama, tmp_path: Path, monkeypatch) -> None:
    url, _ = mock_llama
    img = _make_sample_jpeg(tmp_path)

    for mode, expected_calls, expected_val in [
        ("once", 1, 8.83),
        ("always", 3, 8.83),
        ("never", 0, None),
    ]:
        calls = {"n": 0}
        client = ev.LlamaCppVLM(server_url=url, measure_gpu_mem=mode, short_json=True)
        client.gpus = ["0"]

        def fake_mem():
            calls["n"] += 1
            return 8.83

        monkeypatch.setattr(client, "_gpu_mem_gb", fake_mem)
        try:
            vals = [client.infer(_short_task(img))[2]["peak_mem_gb"] for _ in range(3)]
        finally:
            client.close()
        assert calls["n"] == expected_calls
        assert vals == [expected_val, expected_val, expected_val]


def test_raw_jpeg_passthrough_and_fallbacks(mock_llama, tmp_path: Path, monkeypatch) -> None:
    url, state = mock_llama
    jpg_small = _make_sample_jpeg(tmp_path, "small.jpg", size=(256, 192))
    raw_b64 = base64.b64encode(jpg_small.read_bytes()).decode()

    # 1) Passthrough=True on <= max_pixels JPEG must NOT call load_image and sends exact raw bytes
    called = {"load": 0}
    orig_load = ev.load_image

    def spy_load(p, mp):
        called["load"] += 1
        return orig_load(p, mp)

    monkeypatch.setattr(ev, "load_image", spy_load)
    client = ev.LlamaCppVLM(server_url=url, max_pixels=512 * 512, raw_jpeg_passthrough=True, short_json=True)
    try:
        client.infer(_short_task(jpg_small))
        user_msg = next(m for m in state.requests[-1]["messages"] if m["role"] == "user")
        img_url = user_msg["content"][1]["image_url"]["url"]
        assert img_url == "data:image/jpeg;base64," + raw_b64
        assert called["load"] == 0

        # 2) Non-JPEG (PNG) falls back to load_image
        png_path = tmp_path / "f.png"
        Image.new("RGB", (128, 128), (10, 20, 30)).save(png_path, format="PNG")
        client.infer(_short_task(png_path))
        assert called["load"] == 1

        # 3) Oversized JPEG (> max_pixels) falls back to load_image
        jpg_big = _make_sample_jpeg(tmp_path, "big.jpg", size=(640, 640))
        client.infer(_short_task(jpg_big))
        assert called["load"] == 2
    finally:
        client.close()

    # 4) Passthrough=False always uses load_image
    c_off = ev.LlamaCppVLM(server_url=url, max_pixels=512 * 512, raw_jpeg_passthrough=False, short_json=True)
    try:
        c_off.infer(_short_task(jpg_small))
        assert called["load"] == 3
    finally:
        c_off.close()


def test_hoist_static_prompt_moves_rubric_before_images(mock_llama, tmp_path: Path) -> None:
    url, state = mock_llama
    img = _make_sample_jpeg(tmp_path)

    c_no = ev.LlamaCppVLM(server_url=url, hoist_static_prompt=False, short_json=True)
    c_yes = ev.LlamaCppVLM(server_url=url, hoist_static_prompt=True, short_json=True)
    try:
        c_no.infer(_short_task(img))
        req_no = state.requests[-1]
        assert req_no["messages"][0]["content"] == settings.SYSTEM_PROMPT
        assert "Classify ONLY" in req_no["messages"][1]["content"][-1]["text"]

        c_yes.infer(_short_task(img))
        req_yes = state.requests[-1]
        sys_msg = req_yes["messages"][0]["content"]
        user_tail = req_yes["messages"][1]["content"][-1]["text"]
        assert settings.SYSTEM_PROMPT in sys_msg
        assert "Classify ONLY" in sys_msg
        assert "Answer JSON only:" in sys_msg
        assert "ID 4" in user_tail
        assert "Classify ONLY" not in user_tail
    finally:
        c_no.close()
        c_yes.close()


def test_vlm_worker_deferred_io_overlap_and_wait_until_idle(tmp_path: Path, monkeypatch) -> None:
    io_started = threading.Event()
    infer_started = threading.Event()
    io_finished = threading.Event()
    overlap_seen = {"both_active": False}
    io_done_before_cb = {"ok": False}

    class SlowModel:
        devices = []

        def infer(self, task):
            infer_started.set()
            # Wait briefly to confirm deferred_io runs concurrently while infer() executes
            if io_started.wait(timeout=1.0):
                overlap_seen["both_active"] = True
            time.sleep(0.05)
            return '{"label": "touching", "confidence": 0.9}', 100, {"generate_s": 0.05}

    out_file = tmp_path / "sheet.jpg"

    def export_fn(defer_io=False):
        assert defer_io is True

        def deferred():
            io_started.set()
            infer_started.wait(timeout=1.0)
            time.sleep(0.02)
            out_file.write_bytes(b"sheet")
            io_finished.set()

        return {"images": [str(tmp_path / "a.jpg")], "times": [0.1], "_deferred_io": deferred}

    w = ev.VLMWorker({"backend": "dry_run"})
    monkeypatch.setattr(ev, "build", lambda kind, spec: SlowModel())
    monkeypatch.setattr(ev, "adapt_task", lambda t, spec: t)
    w.start()
    try:
        assert w.wait_until_idle(timeout=1.0) is True
        task = {
            "task_id": "t1",
            "video_key": "v1",
            "segment": "seg0",
            "images": [],
            "times": [],
            "prompt": "p",
            "t_emit": time.perf_counter(),
            "_export": export_fn,
        }
        cb_done = threading.Event()

        def cb(t, rec):
            io_done_before_cb["ok"] = io_finished.is_set() and out_file.is_file()
            cb_done.set()

        w.submit(task, cb)
        assert w.wait_until_idle(timeout=5.0) is True
        assert cb_done.is_set()
        assert overlap_seen["both_active"] is True
        assert io_done_before_cb["ok"] is True
        assert out_file.is_file()
    finally:
        w.stop()


def test_vlm_worker_legacy_zero_arg_export_and_idle_timeout(monkeypatch) -> None:
    class FastModel:
        devices = []

        def infer(self, task):
            return '{"label": "normal", "confidence": 0.8}', 50, {}

    w = ev.VLMWorker({"backend": "dry_run"})
    monkeypatch.setattr(ev, "build", lambda kind, spec: FastModel())
    monkeypatch.setattr(ev, "adapt_task", lambda t, spec: t)
    w.gate.clear()
    w.start()
    try:
        w.loaded.wait(timeout=5.0)
        called = {"legacy": False}

        def legacy_export():
            called["legacy"] = True
            return {"images": ["x.jpg"], "times": [0.0]}

        task = {
            "task_id": "t2",
            "video_key": "v1",
            "segment": "seg1",
            "images": [],
            "times": [],
            "prompt": "p",
            "t_emit": time.perf_counter(),
            "_export": legacy_export,
        }
        w.submit(task, lambda t, r: None)
        # Gate closed -> wait_until_idle must time out cleanly
        assert w.wait_until_idle(timeout=0.05) is False
        w.gate.set()
        assert w.wait_until_idle(timeout=5.0) is True
        assert called["legacy"] is True
    finally:
        w.stop()


def test_standalone_llama_cpp_uses_build_llama_server_cmd(tmp_path: Path, monkeypatch) -> None:
    launched_cmds: list[list[str]] = []

    class FakeProc:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kw):
        launched_cmds.append(list(cmd))
        return FakeProc()

    monkeypatch.setattr(ev, "ensure_llama_server", lambda: ("/usr/bin/llama-server", {}))
    monkeypatch.setattr(ev.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(ev._KeepAliveHTTPClient, "get_status", lambda self, path, timeout=5: 200)
    monkeypatch.setattr(settings, "WORK", tmp_path)
    monkeypatch.delenv("EF_VLM_URL", raising=False)

    client_512 = ev.LlamaCppVLM(
        model_path=str(tmp_path / "qwen3.gguf"),
        mmproj_path=str(tmp_path / "mmproj.gguf"),
        device="cpu",
        max_side=512,
        port=18089,
    )
    try:
        cmd = launched_cmds[-1]
        assert cmd[0] == "/usr/bin/llama-server"
        assert cmd[cmd.index("-c") + 1] == "4096"
        assert cmd[cmd.index("-b") + 1] == "2048"
        assert cmd[cmd.index("-ub") + 1] == "1024"
        assert cmd[cmd.index("-np") + 1] == "1"
        assert cmd[cmd.index("-fa") + 1] == "on"
        assert "-t" in cmd
    finally:
        client_512.close()

    client_768 = ev.LlamaCppVLM(
        model_path=str(tmp_path / "qwen3.gguf"),
        mmproj_path=str(tmp_path / "mmproj.gguf"),
        device="cpu",
        max_side=768,
        port=18090,
        extra_args="--cache-reuse 256",
    )
    try:
        cmd = launched_cmds[-1]
        assert cmd[cmd.index("-c") + 1] == "8192"
        assert "--cache-reuse" in cmd and "256" in cmd
    finally:
        client_768.close()


def test_unknown_label_no_double_invalid_prefix(mock_llama, tmp_path: Path, monkeypatch) -> None:
    url, state = mock_llama
    monkeypatch.setattr(settings, "VLM_MIN_CONF", 0.0)
    img = _make_sample_jpeg(tmp_path)
    lp_foo = math.log(0.73)

    state.handler_fn = lambda req, n: {
        "choices": [
            {
                "message": {"content": '{"label": "foo'},
                "logprobs": {
                    "content": [
                        {"token": '{"label": "', "logprob": -0.01},
                        {"token": "foo", "logprob": lp_foo},
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2},
    }

    for mode in ("early_stop_label", "assistant_prefill"):
        client = ev.LlamaCppVLM(server_url=url, decode_mode=mode, short_json=True)
        try:
            text, _, _ = client.infer(_short_task(img))
        finally:
            client.close()
        parsed = ev.parse_response(text)
        assert parsed is not None
        assert parsed["label"] == "invalid:foo"
        assert parsed["confidence"] == pytest.approx(0.73, abs=1e-4)


def test_vlm_worker_forwards_n_images_to_export(monkeypatch) -> None:
    seen_export = {}

    def export_fn(defer_io=False, n_images=None):
        seen_export["defer_io"] = defer_io
        seen_export["n_images"] = n_images
        return {"images": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"], "times": [0.0, 0.2, 0.4, 0.6]}

    class StubModel:
        devices = []

        def infer(self, task):
            return '{"label": "normal", "confidence": 0.9}', 80, {}

    w = ev.VLMWorker({"backend": "dry_run", "n_images": 4})
    monkeypatch.setattr(ev, "build", lambda kind, spec: StubModel())
    monkeypatch.setattr(ev, "adapt_task", lambda t, spec: t)
    w.start()
    try:
        task = {
            "task_id": "t_nimg",
            "video_key": "v1",
            "segment": "seg_nimg",
            "images": [],
            "times": [],
            "prompt": "p",
            "t_emit": time.perf_counter(),
            "_export": export_fn,
        }
        w.submit(task, lambda t, r: None)
        assert w.wait_until_idle(timeout=5.0) is True
    finally:
        w.stop()

    assert seen_export == {"defer_io": True, "n_images": 4}


def test_resized_32px_align_quality_and_asymmetric_before(tmp_path: Path) -> None:
    from PIL import Image

    src_dir = tmp_path / "clip0" / "marked"
    src_dir.mkdir(parents=True)
    # 720x505 (non-32-aligned) before + 2 sequence frames
    paths = []
    for idx, name in enumerate(("00_before_f00001.jpg", "01_f00010.jpg", "02_f00020.jpg")):
        p = src_dir / name
        Image.new("RGB", (720, 505), (idx * 40, 100, 150)).save(p, format="JPEG", quality=95)
        paths.append(str(p))

    task = {
        "task_id": "t_align",
        "tid": 3,
        "images": paths,
        "times": [None, 0.0, 0.4],
        "has_before": True,
        "prompt": "The 3 images are consecutive frames (about 0.40s apart, in order) ID 3",
    }

    # 1) Legacy resize (align=0, q=92) writes into marked_512 and preserves exact scaling (512x359)
    ad_legacy = ev.adapt_task(task, {"n_images": 8, "max_side": 512, "short_json": True})
    assert Path(ad_legacy["images"][0]).parent.name == "marked_512"
    with Image.open(ad_legacy["images"][1]) as im:
        assert im.size == (512, 359)

    # 2) Round-2 resize (align=32, q=82, before_max_side=320): isolated dirs & exact 32-px multiples
    ad_r2 = ev.adapt_task(
        task,
        {
            "n_images": 8,
            "max_side": 448,
            "before_max_side": 320,
            "align_side": 32,
            "jpeg_quality": 82,
            "short_json": True,
        },
    )
    assert Path(ad_r2["images"][0]).parent.name == "marked_320_a32_q82"
    assert Path(ad_r2["images"][1]).parent.name == "marked_448_a32_q82"
    with Image.open(ad_r2["images"][0]) as im_b:
        wb, hb = im_b.size
        assert wb % 32 == 0 and hb % 32 == 0 and max(wb, hb) <= 320
    with Image.open(ad_r2["images"][1]) as im_f:
        wf, hf = im_f.size
        assert wf % 32 == 0 and hf % 32 == 0 and max(wf, hf) <= 448


