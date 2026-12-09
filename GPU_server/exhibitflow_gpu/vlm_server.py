"""Shared single VLM server manager (`llama-server` for Qwen3-VL-8B-Instruct-GGUF).

Spawns and owns at most ONE `llama-server` process across runs, engine reloads,
and parallel `cam_worker` subprocesses.
"""
import atexit
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from . import settings

DEFAULT_VLM_PORT = 8089
DEFAULT_VLM_NP = 2
DEFAULT_VLM_BATCH_SIZE = 4096
DEFAULT_VLM_UBATCH_SIZE = 2048

_HELP_CACHE: dict[str, str] = {}
_HELP_CACHE_LOCK = threading.Lock()


def _parse_extra_args(extra_args) -> list[str]:
    if not extra_args:
        return []
    if isinstance(extra_args, str):
        return shlex.split(extra_args)
    out: list[str] = []
    for item in extra_args:
        if item is None:
            continue
        s = str(item)
        if s:
            out.append(s)
    return out


def _has_flag(args: list[str], *flags: str) -> bool:
    for tok in args:
        for flag in flags:
            if tok == flag or tok.startswith(flag + '='):
                return True
    return False


def _probe_llama_help(server_bin: str, extra_env: dict | None = None) -> str:
    """Probe `llama-server --help` once per executable path to gate optional flags safely."""
    key = str(server_bin)
    with _HELP_CACHE_LOCK:
        if key in _HELP_CACHE:
            return _HELP_CACHE[key]
    text = ''
    try:
        if key and os.path.isfile(key) and os.access(key, os.X_OK):
            env = {**os.environ, **extra_env} if extra_env else None
            res = subprocess.run(
                [key, '--help'],
                env=env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            text = (res.stdout or '') + '\n' + (res.stderr or '')
    except Exception:
        text = ''
    if text:
        with _HELP_CACHE_LOCK:
            _HELP_CACHE[key] = text
    return text


def parse_llama_server_info(log: str) -> str:
    """Parse Flash Attention and batch/ubatch status from llama-server startup logs."""
    last = lambda pat: (re.findall(pat, log) or ['?'])[-1]
    llm_fa = last(r'flash_attn\s*=\s*(\w+)')
    if re.search(r'Flash Attention not supported', log):
        llm_fa = 'disabled (không hỗ trợ)'
    elif re.search(r': Flash Attention enabled', log):
        llm_fa = 'enabled'
    img_fa = last(r'flash attention is (enabled|disabled)')
    nb_, nub = last(r'n_batch\s*=\s*(\d+)'), last(r'n_ubatch\s*=\s*(\d+)')
    return f'FA LLM={llm_fa} ảnh={img_fa} | n_batch={nb_} n_ubatch={nub}'


def resolve_llama_ctx_size(ctx_size, *, n_parallel: int = 1, max_side: int = 512) -> int:
    """Resolve context size; auto-size when ctx_size is None or 'auto'."""
    n_par = max(1, int(n_parallel or 1))
    if ctx_size is not None:
        s = str(ctx_size).strip().lower()
        if s and s not in ('none', 'null', 'auto'):
            return int(ctx_size)
    side = int(max_side or 512)
    per_slot = 8192 if side > 512 else 4096
    return per_slot * n_par


def build_llama_server_cmd(
    server_bin,
    model_path,
    mmproj_path=None,
    *,
    host: str = '127.0.0.1',
    port: int = DEFAULT_VLM_PORT,
    ctx_size: int | str | None = None,
    n_parallel: int = 1,
    n_gpu_layers: int = 99,
    batch_size: int | None = None,
    ubatch_size: int | None = None,
    threads: int | None = None,
    flash_attn: bool | str = True,
    max_side: int = 512,
    mtmd_batch_max_tokens: int | None = None,
    assistant_prefill=None,
    extra_args=None,
    server_env: dict | None = None,
) -> list[str]:
    """Build a unified, optimized `llama-server` CLI command."""
    n_par = max(1, int(n_parallel or 1))
    resolved_ctx = resolve_llama_ctx_size(ctx_size, n_parallel=n_par, max_side=max_side)
    resolved_batch = DEFAULT_VLM_BATCH_SIZE if batch_size is None else int(batch_size)
    resolved_ubatch = DEFAULT_VLM_UBATCH_SIZE if ubatch_size is None else int(ubatch_size)
    resolved_threads = min(8, os.cpu_count() or 4) if threads is None else max(1, int(threads))
    extra = _parse_extra_args(extra_args)

    cmd = [str(server_bin), '-m', str(model_path)]
    if mmproj_path:
        cmd += ['--mmproj', str(mmproj_path)]
    cmd += ['-ngl', str(int(n_gpu_layers))]
    if not _has_flag(extra, '-c', '--ctx-size'):
        cmd += ['-c', str(resolved_ctx)]
    if not _has_flag(extra, '-np', '--parallel'):
        cmd += ['-np', str(n_par)]
    if not _has_flag(extra, '-b', '--batch-size'):
        cmd += ['-b', str(resolved_batch)]
    if not _has_flag(extra, '-ub', '--ubatch-size'):
        cmd += ['-ub', str(resolved_ubatch)]
    if not _has_flag(extra, '-t', '--threads'):
        cmd += ['-t', str(resolved_threads)]
    cmd += ['--host', str(host), '--port', str(int(port))]

    fa_val: str | None = None
    if isinstance(flash_attn, bool):
        fa_val = 'on' if flash_attn else None
    elif flash_attn is not None:
        s = str(flash_attn).strip()
        if s and s.lower() not in ('0', 'false', 'off', 'no', 'none'):
            fa_val = 'on' if s.lower() in ('1', 'true', 'yes') else s
    if fa_val and not _has_flag(extra, '-fa', '--flash-attn'):
        cmd += ['-fa', fa_val]

    need_kvu = n_par > 1 and not _has_flag(extra, '-kvu', '--kv-unified', '-no-kvu', '--no-kv-unified')
    need_mtmd_batch = (
        mtmd_batch_max_tokens is not None
        and int(mtmd_batch_max_tokens) > 0
        and not _has_flag(extra, '--mtmd-batch-max-tokens')
    )
    need_prefill = bool(assistant_prefill) and not _has_flag(extra, '--prefill-assistant')
    if need_kvu or need_mtmd_batch or need_prefill:
        help_text = _probe_llama_help(str(server_bin), extra_env=server_env)
        if need_kvu and ('--kv-unified' in help_text or '-kvu' in help_text):
            cmd += ['-kvu']
        if need_mtmd_batch and '--mtmd-batch-max-tokens' in help_text:
            cmd += ['--mtmd-batch-max-tokens', str(int(mtmd_batch_max_tokens))]
        if need_prefill and '--prefill-assistant' in help_text:
            cmd += ['--prefill-assistant']

    if extra:
        cmd += extra
    return cmd


class SharedVLMServer:
    """Thread-safe singleton managing a single shared `llama-server` process."""

    _instance = None
    _cls_lock = threading.Lock()

    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None
        self._log = None
        self._log_path = None
        self._url = None
        self._model_id = None
        self._state = 'stopped'   # stopped | starting | ready | error
        self._error = None
        self._port = None
        self._n_parallel = DEFAULT_VLM_NP
        self._gpus = []
        self._external = False
        self._server_info_str = ''
        atexit.register(self.close)

    @classmethod
    def instance(cls) -> 'SharedVLMServer':
        with cls._cls_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @staticmethod
    def _is_healthy(url: str, timeout: float = 3.0) -> bool:
        try:
            with urllib.request.urlopen(f'{url.rstrip("/")}/health', timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def _log_tail(self, n: int = 3000) -> str:
        try:
            if self._log is not None and not self._log.closed:
                self._log.flush()
            if self._log_path is not None and Path(self._log_path).is_file():
                return Path(self._log_path).read_text(errors='replace')[-n:]
        except Exception:
            pass
        return ''

    def _server_info(self) -> str:
        return parse_llama_server_info(self._log_tail(10 ** 7))

    def _cleanup_proc_locked(self):
        p = self._proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
                try:
                    p.wait(5)
                except Exception:
                    pass
        self._proc = None
        if self._log is not None and not self._log.closed:
            try:
                self._log.close()
            except Exception:
                pass
        self._log = None

    def ensure_started(self, spec: dict | None = None) -> str:
        """Ensure the shared llama-server is running and healthy; return its base URL."""
        spec = dict(spec or settings.MODELS.get('vlm') or {})
        ext_url = spec.get('server_url') or os.environ.get('EF_VLM_URL')
        startup_timeout = float(spec.get('startup_timeout', 900))

        with self._lock:
            # Reuse already-running managed process if still alive and healthy
            if self._proc is not None and self._proc.poll() is None and self._url:
                if self._is_healthy(self._url, timeout=3.0):
                    self._state = 'ready'
                    return self._url
                # Process alive but unhealthy -> restart cleanly
                self._cleanup_proc_locked()

            if self._proc is not None and self._proc.poll() is not None:
                self._cleanup_proc_locked()

            # External server URL provided (e.g. EF_VLM_URL or spec['server_url'])
            if ext_url:
                url = str(ext_url).rstrip('/')
                self._state = 'starting'
                self._error = None
                self._external = True
                self._url = url
                self._model_id = spec.get('repo_id') or str(spec.get('model_path') or 'external')
                t0 = time.perf_counter()
                while not self._is_healthy(url, timeout=3.0):
                    if time.perf_counter() - t0 > min(startup_timeout, 60.0):
                        self._state = 'error'
                        self._error = f'Shared VLM server at {url} did not respond to /health'
                        raise RuntimeError(self._error)
                    time.sleep(0.3)
                self._state = 'ready'
                return self._url

            # Spawn one managed llama-server process
            from .vlm import ensure_llama_server, fetch_gguf

            self._external = False
            self._state = 'starting'
            self._error = None
            vlm_defaults = getattr(settings, 'VLM_CFG', None) or settings.MODELS.get('vlm') or {}
            port = int(spec.get('port') or os.environ.get('EF_VLM_PORT') or DEFAULT_VLM_PORT)
            n_parallel = max(1, int(spec.get('n_parallel') or os.environ.get('EF_VLM_NP') or DEFAULT_VLM_NP))
            ctx_size = spec.get('ctx_size')
            if ctx_size is None:
                ctx_size = spec.get('ctx')
            if ctx_size is None:
                ctx_size = vlm_defaults.get('ctx_size')
            max_side = int(spec.get('max_side') or vlm_defaults.get('max_side') or 512)
            batch_size = spec.get('batch_size') if spec.get('batch_size') is not None else vlm_defaults.get('batch_size', DEFAULT_VLM_BATCH_SIZE)
            ubatch_size = spec.get('ubatch_size') if spec.get('ubatch_size') is not None else vlm_defaults.get('ubatch_size', DEFAULT_VLM_UBATCH_SIZE)
            threads = spec.get('threads') if spec.get('threads') is not None else vlm_defaults.get('threads')
            mtmd_batch_max_tokens = spec.get('mtmd_batch_max_tokens') if spec.get('mtmd_batch_max_tokens') is not None else vlm_defaults.get('mtmd_batch_max_tokens')
            assistant_prefill = spec.get('assistant_prefill') if 'assistant_prefill' in spec else vlm_defaults.get('assistant_prefill', 'missing_only')
            n_gpu_layers = int(spec.get('n_gpu_layers', vlm_defaults.get('n_gpu_layers', 99)))
            device = spec.get('device', vlm_defaults.get('device', settings.GPU_B))
            flash_attn = spec.get('flash_attn', vlm_defaults.get('flash_attn', 'on'))
            extra_args = spec.get('extra_args') if spec.get('extra_args') is not None else vlm_defaults.get('extra_args', '')

            try:
                exe, xenv = ensure_llama_server()
                if spec.get('model_path'):
                    model = str(spec['model_path'])
                    proj = str(spec.get('mmproj_path') or '')
                    mname = Path(model).name
                    pname = Path(proj).name if proj else ''
                    model_id = f'{Path(model).parent}/{mname}' + (f' + {pname}' if pname else '')
                else:
                    repo_id = spec.get('repo_id') or 'unsloth/Qwen3-VL-8B-Instruct-GGUF'
                    quant_file = spec.get('quant_file') or 'Q4_K_M'
                    mmproj = spec.get('mmproj') or 'F16'
                    model, proj, mname, pname = fetch_gguf(repo_id, quant_file, mmproj)
                    model_id = f'{repo_id}/{mname} + {pname}'

                env = {**os.environ, **xenv}
                vis = [v for v in (settings.CUDA_VISIBLE_DEVICES_0 or ','.join(map(str, range(settings.N_GPU)))).split(',') if v]
                dev = str(device)
                if dev.startswith('cuda:') and vis:
                    idx = int(dev.split(':')[1])
                    gpus = [vis[idx]] if idx < len(vis) else vis[:1]
                elif dev == 'auto' and settings.N_GPU and vis:
                    gpus = vis[:settings.N_GPU]
                else:
                    gpus, n_gpu_layers = [], 0
                env['CUDA_VISIBLE_DEVICES'] = ','.join(gpus)

                settings.WORK.mkdir(parents=True, exist_ok=True)
                self._log_path = settings.WORK / f'llama_server_{port}.log'
                resolved_ctx = resolve_llama_ctx_size(ctx_size, n_parallel=n_parallel, max_side=max_side)
                cmd = build_llama_server_cmd(
                    exe,
                    model,
                    proj or None,
                    host='127.0.0.1',
                    port=port,
                    ctx_size=resolved_ctx,
                    n_parallel=n_parallel,
                    n_gpu_layers=n_gpu_layers,
                    batch_size=batch_size,
                    ubatch_size=ubatch_size,
                    threads=threads,
                    flash_attn=flash_attn,
                    max_side=max_side,
                    mtmd_batch_max_tokens=mtmd_batch_max_tokens,
                    assistant_prefill=assistant_prefill,
                    extra_args=extra_args,
                    server_env=xenv,
                )

                self._port = port
                self._n_parallel = n_parallel
                self._gpus = gpus
                self._model_id = model_id
                self._url = f'http://127.0.0.1:{port}'
                self._log = open(self._log_path, 'w')
                self._proc = subprocess.Popen(cmd, env=env, stdout=self._log, stderr=subprocess.STDOUT)

                t0 = time.perf_counter()
                while True:
                    if self._proc.poll() is not None:
                        tail = self._log_tail()
                        raise RuntimeError(f'llama-server dừng (mã {self._proc.returncode}):\n{tail}')
                    if time.perf_counter() - t0 > startup_timeout:
                        tail = self._log_tail()
                        self._cleanup_proc_locked()
                        raise RuntimeError(f'llama-server không sẵn sàng sau {startup_timeout}s:\n{tail}')
                    if self._is_healthy(self._url, timeout=5.0):
                        break
                    time.sleep(0.4)

                self._state = 'ready'
                self._server_info_str = self._server_info()
                print(
                    f'    [SharedVLM] {model_id} | {self._url} | GPU {gpus or "cpu"} | '
                    f'-np {n_parallel} ctx={resolved_ctx} | {self._server_info_str}',
                    flush=True,
                )
                return self._url
            except Exception as e:
                self._cleanup_proc_locked()
                self._url = None
                self._state = 'error'
                self._error = f'{type(e).__name__}: {e}'
                raise

    def status(self) -> dict:
        acquired = self._lock.acquire(blocking=False)
        try:
            state = self._state
            if acquired and not self._external and self._proc is not None and self._proc.poll() is not None and state == 'ready':
                state = 'stopped'
                self._state = 'stopped'
                self._url = None
            return {
                'state': state,
                'url': self._url,
                'model': self._model_id,
                'shared': True,
                'n_parallel': self._n_parallel,
                'error': self._error,
            }
        finally:
            if acquired:
                self._lock.release()

    def close(self):
        with self._lock:
            self._cleanup_proc_locked()
            self._url = None
            self._state = 'stopped'
            self._external = False
