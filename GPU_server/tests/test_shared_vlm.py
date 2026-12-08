"""Unit tests for SharedVLMServer singleton and LlamaCppVLM shared server mode."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from exhibitflow_gpu.vlm_server import SharedVLMServer


class _MockLlamaHandler(BaseHTTPRequestHandler):
    requests_seen: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        self.requests_seen.append(f"GET {self.path}")
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length)
        self.requests_seen.append(f"POST {self.path}")
        if self.path == "/v1/chat/completions":
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "label": "touching",
                                    "confidence": 0.91,
                                    "evidence": "Hand contacted exhibit",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 18},
                "timings": {"prompt_ms": 25.0, "predicted_per_second": 42.0},
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


@pytest.fixture()
def mock_vlm_server():
    _MockLlamaHandler.requests_seen = []
    srv = HTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", _MockLlamaHandler.requests_seen
    finally:
        srv.shutdown()
        srv.server_close()


def test_shared_vlm_server_singleton_and_status(mock_vlm_server) -> None:
    url, seen = mock_vlm_server
    s1 = SharedVLMServer.instance()
    s2 = SharedVLMServer.instance()
    assert s1 is s2

    s1.close()
    try:
        resolved = s1.ensure_started({"server_url": url, "repo_id": "test/Qwen3-VL-8B-Instruct-GGUF"})
        assert resolved == url
        st = s1.status()
        assert st["state"] == "ready"
        assert st["url"] == url
        assert st["shared"] is True
        assert "GET /health" in seen
    finally:
        s1.close()
        assert s1.status()["state"] == "stopped"


def test_llama_cpp_vlm_reuses_shared_server(mock_vlm_server, tmp_path: Path) -> None:
    from PIL import Image
    from exhibitflow_gpu.vlm import LlamaCppVLM

    url, seen = mock_vlm_server
    img_path = tmp_path / "frame.jpg"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(img_path, format="JPEG")

    vlm = LlamaCppVLM(server_url=url, startup_timeout=5.0)
    assert vlm.shared_server is True
    assert vlm.proc is None
    assert vlm.server_url == url
    assert "GET /health" in seen

    text, n_tok, meta = vlm.infer(
        {
            "images": [img_path],
            "times": [0.5],
            "prompt": "Classify interaction.",
            "system": "Be concise.",
        }
    )
    assert "POST /v1/chat/completions" in seen
    assert "touching" in text
    assert n_tok == 120
    assert meta["n_output_tokens"] == 18

    # close() must be a no-op when using shared server
    vlm.close()
    assert vlm.server_url == url


def _flag_val(cmd: list[str], flag: str) -> str:
    idx = cmd.index(flag)
    return cmd[idx + 1]


def test_build_llama_server_cmd_defaults_and_auto_ctx() -> None:
    from exhibitflow_gpu.vlm_server import build_llama_server_cmd

    cmd_512_np1 = build_llama_server_cmd(
        "/nonexistent/llama-server",
        "/models/qwen.gguf",
        "/models/mmproj.gguf",
        max_side=512,
        n_parallel=1,
    )
    assert cmd_512_np1[:5] == ["/nonexistent/llama-server", "-m", "/models/qwen.gguf", "--mmproj", "/models/mmproj.gguf"]
    assert _flag_val(cmd_512_np1, "-ngl") == "99"
    assert _flag_val(cmd_512_np1, "-c") == "4096"
    assert _flag_val(cmd_512_np1, "-np") == "1"
    assert _flag_val(cmd_512_np1, "-b") == "4096"
    assert _flag_val(cmd_512_np1, "-ub") == "2048"
    assert 1 <= int(_flag_val(cmd_512_np1, "-t")) <= 8
    assert _flag_val(cmd_512_np1, "--host") == "127.0.0.1"
    assert _flag_val(cmd_512_np1, "--port") == "8089"
    assert _flag_val(cmd_512_np1, "-fa") == "on"
    assert "-kvu" not in cmd_512_np1

    # Auto ctx scaling: 512px * np=2 -> 8192; 768px * np=1 -> 8192; 768px * np=2 -> 16384
    cmd_512_np2 = build_llama_server_cmd("/nonexistent/llama-server", "/m.gguf", max_side=512, n_parallel=2)
    assert _flag_val(cmd_512_np2, "-c") == "8192"

    cmd_768_np1 = build_llama_server_cmd("/nonexistent/llama-server", "/m.gguf", max_side=768, n_parallel=1)
    assert _flag_val(cmd_768_np1, "-c") == "8192"

    cmd_768_np2 = build_llama_server_cmd("/nonexistent/llama-server", "/m.gguf", max_side=768, n_parallel=2)
    assert _flag_val(cmd_768_np2, "-c") == "16384"

    # Explicit ctx_size and flash_attn=False + extra_args string override
    cmd_custom = build_llama_server_cmd(
        "/nonexistent/llama-server",
        "/m.gguf",
        ctx_size=12288,
        batch_size=4096,
        ubatch_size=2048,
        threads=4,
        flash_attn=False,
        extra_args="--cache-type-k q8_0 -b 1024",
    )
    assert _flag_val(cmd_custom, "-c") == "12288"
    assert _flag_val(cmd_custom, "-ub") == "2048"
    assert _flag_val(cmd_custom, "-t") == "4"
    assert "-fa" not in cmd_custom
    assert cmd_custom.count("-b") == 1
    assert _flag_val(cmd_custom, "-b") == "1024"
    assert "--cache-type-k" in cmd_custom


def test_build_llama_server_cmd_help_gated_kvu_and_server_info(tmp_path: Path) -> None:
    import stat

    from exhibitflow_gpu.vlm_server import _HELP_CACHE, build_llama_server_cmd, parse_llama_server_info

    fake_bin = tmp_path / "fake_llama_server.sh"
    fake_bin.write_text("#!/bin/sh\necho '  -kvu, --kv-unified  use single unified KV buffer'\n", encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    _HELP_CACHE.pop(str(fake_bin), None)

    cmd_np2 = build_llama_server_cmd(str(fake_bin), "/m.gguf", n_parallel=2)
    assert "-kvu" in cmd_np2

    cmd_np1 = build_llama_server_cmd(str(fake_bin), "/m.gguf", n_parallel=1)
    assert "-kvu" not in cmd_np1

    cmd_optout = build_llama_server_cmd(str(fake_bin), "/m.gguf", n_parallel=2, extra_args="--no-kv-unified")
    assert "-kvu" not in cmd_optout
    assert "--no-kv-unified" in cmd_optout

    sample_log = (
        "llama_context: Flash Attention enabled\n"
        "clip_ctx: flash attention is enabled\n"
        "llama_context: n_batch = 2048\n"
        "llama_context: n_ubatch = 1024\n"
    )
    info = parse_llama_server_info(sample_log)
    assert "FA LLM=enabled" in info
    assert "ảnh=enabled" in info
    assert "n_batch=2048" in info
    assert "n_ubatch=1024" in info


def test_vlm_cfg_defaults_and_env_overrides(monkeypatch) -> None:
    from exhibitflow_gpu import runner, settings

    assert settings.VLM_CFG is settings.MODELS["vlm"]
    assert settings.VLM_CFG["n_images"] == 7
    assert settings.VLM_CFG["max_side"] == 512
    assert runner.DEFAULT_SETTINGS["vlm_n_images"] == 7
    assert settings.VLM_CFG["cache_prompt"] is True
    assert settings.VLM_CFG["decode_mode"] == "assistant_prefill"
    assert settings.VLM_CFG["hoist_static_prompt"] is False
    assert settings.VLM_CFG["raw_jpeg_passthrough"] is True
    assert settings.VLM_CFG["measure_gpu_mem"] == "once"
    assert settings.VLM_CFG["ctx_size"] is None
    assert settings.VLM_CFG["batch_size"] == 4096
    assert settings.VLM_CFG["ubatch_size"] == 2048
    assert settings.VLM_CFG["threads"] is None
    assert settings.VLM_CFG["mtmd_batch_max_tokens"] == 4096
    assert settings.VLM_CFG["align_side"] == 32
    assert settings.VLM_CFG["jpeg_quality"] == 82
    assert settings.VLM_CFG["before_max_side"] == 320
    assert settings.VLM_CFG["extra_args"] == ""

    monkeypatch.setenv("EF_VLM_CACHE_PROMPT", "false")
    monkeypatch.setenv("EF_VLM_DECODE_MODE", "early_stop_label")
    monkeypatch.setenv("EF_VLM_HOIST_STATIC_PROMPT", "1")
    monkeypatch.setenv("EF_VLM_RAW_JPEG_PASSTHROUGH", "0")
    monkeypatch.setenv("EF_VLM_MEASURE_GPU_MEM", "never")
    monkeypatch.setenv("EF_VLM_CTX_SIZE", "8192")
    monkeypatch.setenv("EF_VLM_BATCH_SIZE", "2048")
    monkeypatch.setenv("EF_VLM_UBATCH_SIZE", "1024")
    monkeypatch.setenv("EF_VLM_THREADS", "6")
    monkeypatch.setenv("EF_VLM_MTMD_BATCH_MAX_TOKENS", "2048")
    monkeypatch.setenv("EF_VLM_ALIGN_SIDE", "0")
    monkeypatch.setenv("EF_VLM_JPEG_QUALITY", "92")
    monkeypatch.setenv("EF_VLM_BEFORE_MAX_SIDE", "none")
    monkeypatch.setenv("EF_VLM_EXTRA_ARGS", "--cache-type-k q8_0")

    over = settings.read_vlm_env_overrides()
    assert over == {
        "cache_prompt": False,
        "decode_mode": "early_stop_label",
        "hoist_static_prompt": True,
        "raw_jpeg_passthrough": False,
        "measure_gpu_mem": "never",
        "ctx_size": 8192,
        "batch_size": 2048,
        "ubatch_size": 1024,
        "threads": 6,
        "mtmd_batch_max_tokens": 2048,
        "align_side": 0,
        "jpeg_quality": 92,
        "before_max_side": None,
        "extra_args": "--cache-type-k q8_0",
    }

    # Invalid enum/int values safely fall back to defaults
    monkeypatch.setenv("EF_VLM_DECODE_MODE", "bogus_mode")
    monkeypatch.setenv("EF_VLM_MEASURE_GPU_MEM", "invalid")
    monkeypatch.setenv("EF_VLM_CTX_SIZE", "not_a_number")
    over_fallback = settings.read_vlm_env_overrides()
    assert over_fallback["decode_mode"] == "assistant_prefill"
    assert over_fallback["measure_gpu_mem"] == "once"
    assert over_fallback["ctx_size"] is None


def test_default_yaml_has_vlm_cat_a_defaults() -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    raw = yaml_path.read_text(encoding="utf-8")
    try:
        import yaml

        data = yaml.safe_load(raw)
        vlm = data["models"]["vlm"]
    except ModuleNotFoundError:
        vlm = {}
        in_vlm = False
        for line in raw.splitlines():
            stripped = line.split("#", 1)[0].rstrip()
            if not stripped.strip():
                continue
            if stripped.strip() == "vlm:":
                in_vlm = True
                continue
            if in_vlm and not line.startswith("    "):
                break
            if in_vlm and ":" in stripped:
                k, v = stripped.strip().split(":", 1)
                v = v.strip()
                if v == "true":
                    vlm[k] = True
                elif v == "false":
                    vlm[k] = False
                elif v == "null":
                    vlm[k] = None
                elif v.isdigit():
                    vlm[k] = int(v)
                else:
                    vlm[k] = v.strip('"').strip("'")
    assert vlm["n_images"] == 7
    assert vlm["max_side"] == 512
    assert vlm["cache_prompt"] is True
    assert vlm["decode_mode"] == "assistant_prefill"
    assert vlm["hoist_static_prompt"] is False
    assert vlm["raw_jpeg_passthrough"] is True
    assert vlm["measure_gpu_mem"] == "once"
    assert vlm["ctx_size"] is None
    assert vlm["batch_size"] == 4096
    assert vlm["ubatch_size"] == 2048
    assert vlm["threads"] is None
    assert vlm["mtmd_batch_max_tokens"] == 4096
    assert vlm["align_side"] == 32
    assert vlm["jpeg_quality"] == 82
    assert vlm["before_max_side"] == 320
    assert vlm["extra_args"] == ""


def test_bench_vlm_ab_scoring_formatting_and_dry_run(tmp_path: Path) -> None:
    from scripts import bench_vlm_ab

    # Verify exact 29-clip baseline metrics: 16 TP / 0 FP / 10 FN / 3 TN
    gt_map = {f"pos_{i}": True for i in range(26)} | {f"neg_{i}": False for i in range(3)}
    records = []
    for i in range(16):
        records.append({
            "task_id": f"pos_{i}", "status": "ok", "label": "touching",
            "prep_s": 0.01, "generate_s": 0.90, "prompt_ms": 620.0,
            "predicted_ms": 180.0, "cache_n": 64, "wall_s": 0.92, "peak_mem_gb": 7.14,
        })
    for i in range(16, 26):
        records.append({
            "task_id": f"pos_{i}", "status": "ok", "label": "normal",
            "prep_s": 0.02, "generate_s": 0.95, "prompt_ms": 640.0,
            "predicted_ms": 200.0, "cache_n": 64, "wall_s": 0.98, "peak_mem_gb": 7.14,
        })
    for i in range(3):
        records.append({
            "task_id": f"neg_{i}", "status": "ok", "label": "normal",
            "prep_s": 0.01, "generate_s": 0.88, "prompt_ms": 600.0,
            "predicted_ms": 170.0, "cache_n": 64, "wall_s": 0.90, "peak_mem_gb": 7.14,
        })

    row = bench_vlm_ab.summarize_profile_run("cat_a", "Cat A defaults", records, gt_map)
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (16, 0, 10, 3)
    assert row["accuracy"] == 0.655
    assert row["precision"] == 1.0
    assert row["recall"] == 0.615
    assert row["f1"] == 0.762
    assert row["peak_vram_gb"] == 7.14
    assert row["cache_n_mean"] == 64.0
    assert row["cache_n_p50"] == 64.0

    md = bench_vlm_ab.format_markdown_table([row])
    assert "| `cat_a` | 16/0/10/3 | 0.655 | 1.000 | 0.615 | 0.762 |" in md
    assert "| 7.14 |" in md

    # Verify JSON & CSV ground truth loaders + dry-run CLI end-to-end
    tasks_dir = tmp_path / "clips"
    clip_a = tasks_dir / "clip_a" / "marked"
    clip_b = tasks_dir / "clip_b" / "marked"
    clip_a.mkdir(parents=True)
    clip_b.mkdir(parents=True)
    (clip_a / "001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (clip_b / "001.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    gt_json = tmp_path / "gt.json"
    gt_json.write_text(json.dumps({"clip_a": "touching", "clip_b": "normal"}), encoding="utf-8")
    assert bench_vlm_ab.load_ground_truth(gt_json) == {"clip_a": True, "clip_b": False}

    gt_csv = tmp_path / "gt.csv"
    gt_csv.write_text("clip_id,label\nclip_a,1\nclip_b,normal\n", encoding="utf-8")
    assert bench_vlm_ab.load_ground_truth(gt_csv) == {"clip_a": True, "clip_b": False}

    out_dir = tmp_path / "reports"
    rc = bench_vlm_ab.main([
        "--tasks-dir", str(tasks_dir),
        "--gt", str(gt_csv),
        "--profiles", "baseline,cat_a",
        "--out", str(out_dir),
        "--dry-run",
    ])
    assert rc == 0
    assert (out_dir / "vlm_ab_benchmark.md").is_file()
    assert (out_dir / "vlm_ab_benchmark.json").is_file()
    assert (out_dir / "vlm_ab_benchmark.csv").is_file()


def test_bench_vlm_ab_warmup_avoids_cache_contamination() -> None:
    from scripts import bench_vlm_ab

    class _FakeModel:
        def __init__(self) -> None:
            self.cache_prompt = True
            self.calls: list[tuple[str, bool]] = []

        def infer(self, task: dict) -> tuple[str, int, dict]:
            self.calls.append((task["task_id"], self.cache_prompt))
            return '{"label": "normal", "confidence": 0.9}', 10, {}

    # Multiple tasks -> warms up on tasks[-1] with cache_prompt=True so tasks[0]'s images aren't cached
    m_multi = _FakeModel()
    tasks = [{"task_id": "clip_0"}, {"task_id": "clip_1"}, {"task_id": "clip_2"}]
    bench_vlm_ab._run_warmup(m_multi, tasks, {}, warmup_runs=1, adapt_fn=lambda t, _: t)
    assert m_multi.calls == [("clip_2", True)]
    assert m_multi.cache_prompt is True

    # Single task -> temporarily disables cache_prompt during warmup, then restores it
    m_single = _FakeModel()
    bench_vlm_ab._run_warmup(m_single, [{"task_id": "clip_0"}], {}, warmup_runs=1, adapt_fn=lambda t, _: t)
    assert m_single.calls == [("clip_0", False)]
    assert m_single.cache_prompt is True


def test_mtmd_batch_max_tokens_help_gated_and_round2_bench(tmp_path: Path) -> None:
    import stat

    from exhibitflow_gpu.vlm_server import _HELP_CACHE, build_llama_server_cmd
    from scripts import bench_vlm_ab

    fake_bin = tmp_path / "fake_llama_mtmd.sh"
    fake_bin.write_text("#!/bin/sh\necho '  --mtmd-batch-max-tokens N  max image tokens'\n", encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    _HELP_CACHE.pop(str(fake_bin), None)

    cmd = build_llama_server_cmd(str(fake_bin), "/m.gguf", mtmd_batch_max_tokens=4096)
    assert _flag_val(cmd, "--mtmd-batch-max-tokens") == "4096"

    # Binary without flag omits it safely
    fake_old = tmp_path / "fake_llama_old.sh"
    fake_old.write_text("#!/bin/sh\necho '  --ctx-size N'\n", encoding="utf-8")
    fake_old.chmod(fake_old.stat().st_mode | stat.S_IEXEC)
    _HELP_CACHE.pop(str(fake_old), None)
    cmd_old = build_llama_server_cmd(str(fake_old), "/m.gguf", mtmd_batch_max_tokens=4096)
    assert "--mtmd-batch-max-tokens" not in cmd_old

    # All Round-2 & Round-3 profiles exist and stay isolated from production defaults
    for pname in (
        "r2_mtmd_align",
        "r2_before_320",
        "r2_8f_448",
        "r2_6f_512",
        "r2_6f_448",
        "r2_8f_384",
        "r2_4b_8f_512",
        "r3_7f_512_b320",
        "r3_6f_512_b320",
    ):
        assert pname in bench_vlm_ab.PROFILES
    assert bench_vlm_ab.PROFILES["baseline"]["vlm"]["before_max_side"] is None
    assert bench_vlm_ab.PROFILES["baseline"]["vlm"]["mtmd_batch_max_tokens"] == 0
    assert bench_vlm_ab.PROFILES["r2_mtmd_align"]["vlm"]["before_max_side"] is None
    assert bench_vlm_ab.PROFILES["r3_7f_512_b320"]["vlm"]["n_images"] == 7
    assert bench_vlm_ab.PROFILES["r3_7f_512_b320"]["vlm"]["before_max_side"] == 320

    # Stratified selection preserves ALL positives and uniformly samples negatives
    tasks = []
    gt_map = {}
    for i in range(5):
        tid = f"pos_{i}"
        tasks.append({"task_id": tid})
        gt_map[tid] = True
    for i in range(15):
        tid = f"neg_{i:02d}"
        tasks.append({"task_id": tid})
        gt_map[tid] = False

    sub = bench_vlm_ab.select_stratified_tasks(tasks, gt_map, max_tasks=10, seed=42)
    assert len(sub) == 10
    sub_ids = [t["task_id"] for t in sub]
    assert all(f"pos_{i}" in sub_ids for i in range(5))
    sub_ids_2 = [t["task_id"] for t in bench_vlm_ab.select_stratified_tasks(tasks, gt_map, max_tasks=10, seed=42)]
    assert sub_ids == sub_ids_2 and len(set(sub_ids)) == 10

    # End-to-end dry-run with --stratified-max and --ref-profile
    tasks_dir = tmp_path / "clips_r2"
    gt_csv = tmp_path / "gt_r2.csv"
    csv_lines = ["task_id,label"]
    for i in range(4):
        tid = f"clip_{i}"
        mdir = tasks_dir / tid / "marked"
        mdir.mkdir(parents=True)
        (mdir / "001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        csv_lines.append(f"{tid},{'touching' if i < 2 else 'normal'}")
    gt_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "rep_r2"
    rc = bench_vlm_ab.main([
        "--tasks-dir", str(tasks_dir),
        "--gt", str(gt_csv),
        "--profiles", "assistant_prefill,r2_mtmd_align",
        "--stratified-max", "3",
        "--ref-profile", "assistant_prefill",
        "--out", str(out_dir),
        "--dry-run",
    ])
    assert rc == 0
    rep = json.loads((out_dir / "vlm_ab_benchmark.json").read_text(encoding="utf-8"))
    assert rep["ref_profile"] == "assistant_prefill"
    assert rep["n_tasks_run"] == 3
    assert rep["n_tasks_total"] == 4
    assert rep["baseline_agreement"]["r2_mtmd_align"]["n_compared"] == 3



