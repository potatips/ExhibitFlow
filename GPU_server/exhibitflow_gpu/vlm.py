"""VLM: llama.cpp llama-server (GGUF, đa phương thức) + worker bất đồng bộ + xử lý đầu vào / đọc kết quả."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import shlex
import urllib.parse

from .common import *  # noqa: F401,F403

LABELS = ('normal', 'touching', 'holding', 'stealing', 'uncertain')
_DECODE_MODES = ('default', 'stop_brace', 'early_stop_label', 'assistant_prefill')
_GPU_MEM_MODES = ('once', 'always', 'never')
_RETRYABLE_HTTP_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.CannotSendRequest,
    http.client.BadStatusLine,
    http.client.ResponseNotReady,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
)


def load_image(path, max_pixels):
    from PIL import Image
    img = Image.open(path).convert('RGB')
    w, h = img.size
    if w * h > max_pixels:
        s = (max_pixels / (w * h)) ** 0.5
        img = img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
    return img


def _encode_image_b64(path, max_pixels, raw_jpeg_passthrough=True):
    """Base64-encode a JPEG image; skips PIL decode + re-encode when already a JPEG within max_pixels."""
    import io as _io
    if raw_jpeg_passthrough:
        try:
            from PIL import Image
            with Image.open(path) as im:
                fmt = im.format
                w, h = im.size
                try:
                    orient = im.getexif().get(274, 1)
                except Exception:
                    orient = 1
            if fmt == 'JPEG' and (w * h <= max_pixels) and orient == 1:
                return base64.b64encode(Path(path).read_bytes()).decode()
        except Exception:
            pass
    buf = _io.BytesIO()
    load_image(path, max_pixels).save(buf, 'JPEG', quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def _hoist_static_prompt(system_text, user_prompt):
    """Hoist static rubric lines (after line 1 dynamic metadata) into system message for KV prefix caching."""
    if not user_prompt or '\n' not in user_prompt:
        return system_text, user_prompt
    first_line, _, rest = user_prompt.partition('\n')
    rest = rest.strip()
    if not rest:
        return system_text, user_prompt
    sys_base = (system_text or '').rstrip()
    hoisted_sys = f'{sys_base}\n\n{rest}' if sys_base else rest
    return hoisted_sys, first_line.strip()


def _confidence_from_logprobs(choice, label):
    """Compute calibrated label probability exp(sum(logprob)) from llama-server choice.logprobs."""
    if not label or not isinstance(choice, dict):
        return None
    lp_obj = choice.get('logprobs')
    items = (lp_obj.get('content') if isinstance(lp_obj, dict) else None) or []
    if not items:
        return None
    spans = []
    pos = 0
    parts = []
    for item in items:
        if not isinstance(item, dict):
            continue
        tok = str(item.get('token') or '')
        lp = item.get('logprob')
        if lp is None:
            continue
        try:
            lp_val = float(lp)
        except (TypeError, ValueError):
            continue
        end = pos + len(tok)
        spans.append((pos, end, lp_val))
        parts.append(tok)
        pos = end
    if not spans:
        return None
    full_lower = ''.join(parts).lower()
    target = str(label).strip().lower()
    if not target:
        return None
    anchor = full_lower.find('"label"')
    search_from = anchor + 7 if anchor >= 0 else 0
    idx = full_lower.find(target, search_from)
    if idx < 0:
        idx = full_lower.find(target)
    if idx < 0:
        return None
    idx_end = idx + len(target)
    total_lp = 0.0
    matched = False
    for s, e, lp_val in spans:
        if e > idx and s < idx_end:
            total_lp += lp_val
            matched = True
    if not matched:
        return None
    prob = math.exp(min(0.0, total_lp))
    return round(min(1.0, max(0.0, prob)), 4)


class _KeepAliveHTTPClient:
    """Thread-safe persistent HTTP/1.1 keep-alive client with 1-shot auto-reconnect."""

    def __init__(self, base_url):
        parsed = urllib.parse.urlsplit(str(base_url).rstrip('/'))
        self.scheme = parsed.scheme or 'http'
        self.host = parsed.hostname or '127.0.0.1'
        self.port = parsed.port or (443 if self.scheme == 'https' else 80)
        self.base_path = parsed.path.rstrip('/')
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns = set()

    def _get_conn(self, timeout):
        conn = getattr(self._local, 'conn', None)
        if conn is not None:
            conn.timeout = timeout
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(timeout)
                except OSError:
                    pass
            return conn
        cls = http.client.HTTPSConnection if self.scheme == 'https' else http.client.HTTPConnection
        conn = cls(self.host, self.port, timeout=timeout)
        self._local.conn = conn
        with self._lock:
            self._conns.add(conn)
        return conn

    def _drop_conn(self):
        conn = getattr(self._local, 'conn', None)
        self._local.conn = None
        if conn is not None:
            with self._lock:
                self._conns.discard(conn)
            try:
                conn.close()
            except Exception:
                pass

    def _full_path(self, path):
        if not path.startswith('/'):
            path = '/' + path
        return self.base_path + path

    def get_status(self, path, timeout=5):
        full = self._full_path(path)
        for attempt in range(2):
            conn = self._get_conn(timeout)
            try:
                conn.request('GET', full, headers={'Connection': 'keep-alive'})
                resp = conn.getresponse()
                resp.read()
                status = resp.status
                if resp.will_close:
                    self._drop_conn()
                return status
            except _RETRYABLE_HTTP_ERRORS:
                self._drop_conn()
                if attempt == 1:
                    raise
            except Exception:
                self._drop_conn()
                raise

    def post_json(self, path, body_bytes, timeout=900):
        full = self._full_path(path)
        headers = {
            'Content-Type': 'application/json',
            'Content-Length': str(len(body_bytes)),
            'Connection': 'keep-alive',
        }
        for attempt in range(2):
            conn = self._get_conn(timeout)
            try:
                conn.request('POST', full, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                if resp.will_close:
                    self._drop_conn()
                if status >= 400:
                    raise RuntimeError(f'llama-server HTTP {status}: {raw[:500]!r}')
                return json.loads(raw)
            except _RETRYABLE_HTTP_ERRORS:
                self._drop_conn()
                if attempt == 1:
                    raise
            except RuntimeError:
                raise
            except Exception:
                self._drop_conn()
                raise

    def close(self):
        self._local.conn = None
        with self._lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass


def parse_response(text):
    cleaned = re.sub(r'```(?:json)?', '', text)
    m = re.search(r'\{.*\}', cleaned, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    label = str(obj.get('label', '')).strip().lower()
    try:
        conf = float(obj.get('confidence'))
    except (TypeError, ValueError):
        conf = None
    return dict(label=label if label in LABELS else f'invalid:{label}', confidence=conf,
                contact_frames=obj.get('contact_frames'), evidence=obj.get('evidence'))


LLAMA_RELEASE = None
LLAMA_RELEASE_FALLBACK = 'b12125'
_LLAMA = {}


def _driver_cuda_version():
    try:
        out = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r'CUDA Version:\s*(\d+)\.(\d+)', out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    try:
        import ctypes
        v = ctypes.c_int(0)
        if ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(v)) == 0 and v.value:
            return v.value // 1000, (v.value % 1000) // 10
    except Exception:
        pass
    return None


def _download(url, dest):
    tmp = Path(str(dest) + '.part')
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 22)
    tmp.replace(dest)


def _llama_release_assets():
    def pick(assets):
        names = {a['name']: a['browser_download_url'] for a in assets}
        main = [n for n in names if n.startswith('llama-') and n.endswith('-bin-ubuntu-cuda-12.8-x64.tar.gz')]
        rt = [n for n in names if n.startswith('cudart-llama-') and n.endswith('-bin-ubuntu-cuda-12.8-x64.tar.gz')]
        return [names[main[0]], names[rt[0]]] if main and rt else None

    api = 'https://api.github.com/repos/ggml-org/llama.cpp/releases'
    try:
        url = f'{api}/tags/{LLAMA_RELEASE}' if LLAMA_RELEASE else f'{api}?per_page=20'
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'exhibitflow_gpu'}), timeout=60) as r:
            rels = json.loads(r.read())
        for rel in ([rels] if isinstance(rels, dict) else rels):
            urls = pick(rel.get('assets', []))
            if urls:
                return rel['tag_name'], urls
        print(f'  release {LLAMA_RELEASE or "(20 bản mới nhất)"} không có file Ubuntu CUDA 12.8 -> dùng tag dự phòng {LLAMA_RELEASE_FALLBACK}')
    except Exception as e:
        print(f'  GitHub API lỗi ({type(e).__name__}: {e}) -> dùng tag dự phòng')
    t = LLAMA_RELEASE_FALLBACK
    base = f'https://github.com/ggml-org/llama.cpp/releases/download/{t}'
    return t, [f'{base}/llama-{t}-bin-ubuntu-cuda-12.8-x64.tar.gz', f'{base}/cudart-llama-{t}-bin-ubuntu-cuda-12.8-x64.tar.gz']


def _llama_installed():
    root, suf = settings.WORK / 'llama_bin', '-bin-ubuntu-cuda-12.8-x64'
    found = []
    for d in root.glob('llama-*' + suf):
        tag = d.name[len('llama-'):-len(suf)]
        c = root / f'cudart-llama-{tag}{suf}'
        if (d / '.done').exists() and (c / '.done').exists():
            found.append((int(tag[1:]) if tag[1:].isdigit() else -1, tag, [d, c]))
    return max(found)[1:] if found else None


def _llama_prune(keep):
    root = settings.WORK / 'llama_bin'
    keep = {Path(k).resolve() for k in keep}
    freed = 0
    for p in root.iterdir():
        if p.resolve() in keep:
            continue
        try:
            if p.is_dir():
                freed += sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
                shutil.rmtree(p)
            else:
                freed += p.stat().st_size
                p.unlink()
        except OSError:
            pass
    if freed:
        print(f'  đã xoá bản llama.cpp cũ / file tải dở: giải phóng {freed / 1e6:.0f} MB')


def _llama_prebuilt():
    import tarfile
    drv = _driver_cuda_version()
    if drv is None or drv < (12, 8):
        print(f'  driver CUDA {drv}: bản prebuilt (CUDA 12.8) cần driver >= 12.8 -> build từ source')
        return None
    have = None if LLAMA_RELEASE else _llama_installed()
    dirs = []
    if have:
        tag, dirs = have
        print(f'  dùng lại llama.cpp {tag} đã cài (không tải lại; đặt LLAMA_RELEASE hoặc xoá work/llama_bin để đổi bản)')
    else:
        tag, urls = _llama_release_assets()
    for url in ([] if have else urls):
        name = url.rsplit('/', 1)[1][:-len('.tar.gz')]
        out = (settings.WORK / 'llama_bin') / name
        if not (out / '.done').exists():
            out.mkdir(parents=True, exist_ok=True)
            tgz = (settings.WORK / 'llama_bin') / f'{name}.tar.gz'
            print(f'  tải {name}.tar.gz ...')
            _download(url, tgz)
            with tarfile.open(tgz) as tf:
                try:
                    tf.extractall(out, filter='data')
                except TypeError:
                    tf.extractall(out)
            tgz.unlink()
            (out / '.done').touch()
        dirs.append(out)
    exe = next(dirs[0].rglob('llama-server'))
    exe.chmod(0o755)
    libs = sorted({str(p.parent) for d in dirs for p in d.rglob('*.so*')})
    env = {'LD_LIBRARY_PATH': ':'.join(libs + [os.environ.get('LD_LIBRARY_PATH', '')]),
           'CUDA_CACHE_MAXSIZE': str(4 << 30), 'CUDA_CACHE_PATH': str(settings.WORK / '.nv_cache')}
    test = subprocess.run([str(exe), '--list-devices'], env={**os.environ, **env}, capture_output=True, text=True, timeout=300)
    log = (test.stdout or '') + (test.stderr or '')
    if 'CUDA' not in log:
        print(f'  prebuilt {tag} không thấy GPU CUDA (mã {test.returncode}):\n{log[-2000:]}')
        return None
    print(f'  llama.cpp prebuilt {tag}: {exe}')
    _llama_prune(dirs)
    return str(exe), env


def _llama_build():
    exe = (settings.WORK / 'llama.cpp') / 'build' / 'bin' / 'llama-server'
    if exe.exists():
        return str(exe), {}
    env = dict(os.environ)
    nvcc = shutil.which('nvcc') or next((p for p in ('/usr/local/cuda/bin/nvcc',) if Path(p).exists()), None)
    if settings.N_GPU and not nvcc:
        raise RuntimeError('Không dùng được bản prebuilt (xem log ở trên) và máy không có nvcc (CUDA toolkit) để build llama.cpp.')
    if nvcc:
        env['PATH'] = str(Path(nvcc).parent) + ':' + env.get('PATH', '')
    if not ((settings.WORK / 'llama.cpp') / 'CMakeLists.txt').exists():
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp', str((settings.WORK / 'llama.cpp'))], check=True)
    cfg = ['cmake', '-S', str((settings.WORK / 'llama.cpp')), '-B', str((settings.WORK / 'llama.cpp') / 'build'), '-DCMAKE_BUILD_TYPE=Release',
           '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF']
    if settings.N_GPU:
        arch = ';'.join(sorted({''.join(map(str, torch.cuda.get_device_capability(i))) for i in range(settings.N_GPU)}))
        ggml_native = os.environ.get('GGML_NATIVE', 'ON')
        cfg += ['-DGGML_CUDA=ON', f'-DGGML_NATIVE={ggml_native}', f'-DCMAKE_CUDA_ARCHITECTURES={arch}', f'-DCMAKE_CUDA_COMPILER={nvcc}']
    build = ['cmake', '--build', str((settings.WORK / 'llama.cpp') / 'build'), '--config', 'Release', '--target', 'llama-server',
             '-j', str(os.cpu_count() or 4)]
    log = settings.WORK / 'llama_build.log'
    log.write_text('')
    print(f'  build llama.cpp từ source — lần đầu ~10-20 phút (log: {log})')
    t0 = time.perf_counter()
    for cmd in (cfg, build):
        with open(log, 'a') as f:
            f.write('\n$ ' + ' '.join(cmd) + '\n')
            f.flush()
            r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            raise RuntimeError(f'build llama.cpp lỗi ở bước {cmd[1]} (mã {r.returncode}). Đuôi log {log}:\n'
                               + log.read_text(errors='replace')[-4000:])
    print(f'  build xong sau {time.perf_counter() - t0:.0f}s: {exe}')
    return str(exe), {}


def ensure_llama_server():
    """(đường dẫn llama-server, env bổ sung). Thứ tự: có sẵn trong PATH -> prebuilt -> build từ source."""
    if 'err' in _LLAMA:
        raise RuntimeError(_LLAMA['err'])
    if 'exe' not in _LLAMA:
        try:
            exe = shutil.which('llama-server')
            found = (exe, {}) if exe else None
            if not found and settings.N_GPU:
                try:
                    found = _llama_prebuilt()
                except Exception as e:
                    print(f'  prebuilt lỗi: {type(e).__name__}: {e} -> build từ source')
            _LLAMA['exe'] = found or _llama_build()
        except Exception as e:
            _LLAMA['err'] = f'{type(e).__name__}: {e}'
            raise
    return _LLAMA['exe']


def fetch_gguf(repo_id, quant_file, mmproj):
    """Tải file GGUF có tên chứa quant_file (vd 'Q4_K_M') + file mmproj (ưu tiên tên chứa `mmproj`, vd 'F16')."""
    from huggingface_hub import list_repo_files, hf_hub_download
    files = [f for f in list_repo_files(repo_id) if f.lower().endswith('.gguf')]
    norm = lambda x: x.lower().replace('-', '_')
    main = [f for f in files if 'mmproj' not in f.lower() and norm(quant_file) in norm(Path(f).name)]
    proj = [f for f in files if 'mmproj' in f.lower()]
    if not main:
        raise RuntimeError(f'{repo_id}: không có file GGUF chứa "{quant_file}". Có: {[f for f in files if "mmproj" not in f.lower()]}')
    if not proj:
        raise RuntimeError(f'{repo_id}: không có file mmproj (cần cho ảnh)')
    first = min(main, key=len)
    m = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', first)
    parts = [f for f in main if m and f.startswith(first[:m.start()])] if m else [first]
    paths = [hf_hub_download(repo_id, f) for f in sorted(parts)]
    tok = lambda f: re.split(r'[_.]', norm(Path(f).name))
    proj_f = next((f for f in proj if norm(mmproj) in tok(f)), None) if mmproj else None
    proj_f = proj_f or next((f for f in proj if norm(mmproj or '') in norm(Path(f).name)), proj[0])
    return paths[0], hf_hub_download(repo_id, proj_f), first, proj_f


def _close_truncated_json(raw_text):
    """Attempt to close JSON truncated by a llama-server stop sequence and parse it."""
    base = (raw_text or '').rstrip()
    for suffix in ('', '}', '"}'):
        cand = base + suffix
        parsed = parse_response(cand)
        if parsed is not None:
            return cand, parsed
    return None, None


def _parse_extra_args(raw_extra):
    if not raw_extra:
        return []
    if isinstance(raw_extra, str):
        return shlex.split(raw_extra) if raw_extra.strip() else []
    return [str(x) for x in raw_extra]


def _normalize_flash_attn(val):
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() not in ('', '0', 'false', 'off', 'no', 'none')


@register('vlm', 'llama_cpp')
class LlamaCppVLM:
    """GGUF qua llama.cpp llama-server (dùng chung qua `server_url` hoặc tự khởi chạy cục bộ).

    Khi `server_url` (hoặc biến môi trường `EF_VLM_URL`) được đặt: không spawn/kill `llama-server`,
    chỉ kiểm tra `{server_url}/health`, gửi completion tới `{server_url}/v1/chat/completions`, và `close()` là no-op.
    """

    def __init__(self, repo_id=None, quant_file='Q4_K_M', mmproj='F16', model_path=None, mmproj_path=None, device=GPU_B,
                 n_gpu_layers=99, ctx=None, ctx_size=None, max_new_tokens=256, max_pixels=768 * 768, max_side=None,
                 port=8089, startup_timeout=900, extra_args=None, cache_prompt=None, flash_attn='on', server_url=None,
                 decode_mode=None, hoist_static_prompt=None, raw_jpeg_passthrough=None, measure_gpu_mem=None,
                 batch_size=None, ubatch_size=None, threads=None, mtmd_batch_max_tokens=None, n_parallel=1,
                 short_json=False, **_):
        vcfg = getattr(settings, 'VLM_CFG', None) or {}
        self.cache_prompt = bool(vcfg.get('cache_prompt', True) if cache_prompt is None else cache_prompt)
        resolved_decode = str(vcfg.get('decode_mode', 'assistant_prefill') if decode_mode is None else decode_mode).strip().lower()
        self.decode_mode = resolved_decode if resolved_decode in _DECODE_MODES else 'assistant_prefill'
        self.hoist_static_prompt = bool(
            vcfg.get('hoist_static_prompt', False) if hoist_static_prompt is None else hoist_static_prompt
        )
        self.raw_jpeg_passthrough = bool(
            vcfg.get('raw_jpeg_passthrough', True) if raw_jpeg_passthrough is None else raw_jpeg_passthrough
        )
        resolved_mem = str(vcfg.get('measure_gpu_mem', 'once') if measure_gpu_mem is None else measure_gpu_mem).strip().lower()
        self.measure_gpu_mem = resolved_mem if resolved_mem in _GPU_MEM_MODES else 'once'
        self.short_json = bool(short_json)
        self.max_new_tokens, self.max_pixels, self.port = max_new_tokens, max_pixels, port
        self.devices = []
        self.proc = None
        self.log = None
        self.log_path = None
        self.gpus = []
        self._cached_gpu_mem_gb = None
        self._gpu_mem_measured = False

        resolved_url = server_url or os.environ.get('EF_VLM_URL') or None
        if resolved_url:
            self.shared_server = True
            self.server_url = str(resolved_url).rstrip('/')
            self._http = _KeepAliveHTTPClient(self.server_url)
            if model_path:
                mname = Path(model_path).name
                pname = Path(str(mmproj_path)).name if mmproj_path else ''
                self.model_id = f'{Path(model_path).parent}/{mname}' + (f' + {pname}' if pname else '')
            else:
                self.model_id = f'{repo_id or "shared"}/{quant_file} + {mmproj}'
            t0 = time.perf_counter()
            while True:
                if time.perf_counter() - t0 > startup_timeout:
                    raise RuntimeError(f'Shared llama-server tại {self.server_url} không sẵn sàng sau {startup_timeout}s')
                try:
                    if self._http.get_status('/health', timeout=5) == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.3)
            self.server_info = f'shared={self.server_url}'
            print(f'    GGUF (shared) {self.model_id} | {self.server_url}')
            return

        from .vlm_server import build_llama_server_cmd

        self.shared_server = False
        self.server_url = f'http://127.0.0.1:{port}'
        self._http = _KeepAliveHTTPClient(self.server_url)
        exe, xenv = ensure_llama_server()
        if model_path:
            model, proj, mname, pname = str(model_path), str(mmproj_path), Path(model_path).name, Path(str(mmproj_path)).name
        else:
            model, proj, mname, pname = fetch_gguf(repo_id, quant_file, mmproj)
        self.model_id = f'{repo_id or Path(model).parent}/{mname} + {pname}'
        env = {**os.environ, **xenv}
        vis = (settings.CUDA_VISIBLE_DEVICES_0 or ','.join(map(str, range(settings.N_GPU)))).split(',')
        dev = str(device)
        if dev.startswith('cuda:'):
            self.gpus = [vis[int(dev.split(':')[1])]]
        elif dev == 'auto' and settings.N_GPU:
            self.gpus = vis[:settings.N_GPU]
        else:
            self.gpus, n_gpu_layers = [], 0
        env['CUDA_VISIBLE_DEVICES'] = ','.join(self.gpus)
        settings.WORK.mkdir(parents=True, exist_ok=True)
        self.log_path = settings.WORK / f'llama_server_{port}.log'

        ctx_resolved = ctx_size if ctx_size is not None else (ctx if ctx is not None else vcfg.get('ctx_size'))
        batch_resolved = vcfg.get('batch_size', 2048) if batch_size is None else batch_size
        ubatch_resolved = vcfg.get('ubatch_size', 1024) if ubatch_size is None else ubatch_size
        threads_resolved = vcfg.get('threads') if threads is None else threads
        mtmd_batch_resolved = vcfg.get('mtmd_batch_max_tokens') if mtmd_batch_max_tokens is None else mtmd_batch_max_tokens
        extra_list = _parse_extra_args(vcfg.get('extra_args', '') if extra_args is None else extra_args)
        resolved_max_side = int(max_side) if max_side is not None else 512
        cmd = build_llama_server_cmd(
            exe,
            model,
            proj,
            host='127.0.0.1',
            port=port,
            ctx_size=ctx_resolved,
            n_parallel=n_parallel,
            n_gpu_layers=n_gpu_layers,
            batch_size=batch_resolved,
            ubatch_size=ubatch_resolved,
            threads=threads_resolved,
            flash_attn=_normalize_flash_attn(flash_attn),
            max_side=resolved_max_side,
            mtmd_batch_max_tokens=mtmd_batch_resolved,
            extra_args=extra_list or None,
            server_env=xenv,
        )
        self.log = open(self.log_path, 'w')
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.perf_counter()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f'llama-server dừng (mã {self.proc.returncode}):\n{self._log_tail()}')
            if time.perf_counter() - t0 > startup_timeout:
                self.close()
                raise RuntimeError(f'llama-server không sẵn sàng sau {startup_timeout}s:\n{self._log_tail()}')
            try:
                if self._http.get_status('/health', timeout=5) == 200:
                    break
            except Exception:
                pass
            time.sleep(0.4)
        self.server_info = self._server_info()
        ctx_disp = cmd[cmd.index('-c') + 1] if '-c' in cmd else ctx_resolved
        args_tail = ' '.join(cmd[cmd.index('-np'):]) if '-np' in cmd else ' '.join(cmd[1:])
        print(f'    GGUF {mname} + {pname} | llama-server GPU {self.gpus or "cpu"} | ngl={n_gpu_layers} ctx={ctx_disp} | '
              f'{self.server_info} | args: {args_tail}')

    def warmup(self):
        try:
            body = json.dumps(dict(messages=[{'role': 'user', 'content': 'Reply OK.'}], max_tokens=2, temperature=0.0,
                                   cache_prompt=False)).encode()
            self._http.post_json('/v1/chat/completions', body, timeout=600)
        except Exception as e:
            print(f'    warmup VLM bỏ qua: {type(e).__name__}: {e}')

    def _server_info(self):
        log = self._log_tail(10 ** 7)
        last = lambda pat: (re.findall(pat, log) or ['?'])[-1]
        llm_fa = last(r'flash_attn\s*=\s*(\w+)')
        if re.search(r'Flash Attention not supported', log):
            llm_fa = 'disabled (không hỗ trợ)'
        elif re.search(r': Flash Attention enabled', log):
            llm_fa = 'enabled'
        img_fa = last(r'flash attention is (enabled|disabled)')
        nb_, nub = last(r'n_batch\s*=\s*(\d+)'), last(r'n_ubatch\s*=\s*(\d+)')
        return f'FA LLM={llm_fa} ảnh={img_fa} | n_batch={nb_} n_ubatch={nub}'

    def _log_tail(self, n=3000):
        try:
            if self.log is not None:
                self.log.flush()
            if self.log_path is not None:
                return self.log_path.read_text(errors='replace')[-n:]
        except Exception:
            pass
        return ''

    def _gpu_mem_gb(self):
        if not self.gpus:
            return None
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits',
                                  '-i', ','.join(self.gpus)], capture_output=True, text=True, timeout=10).stdout
            return round(sum(float(x) for x in out.split()) / 1024, 2)
        except Exception:
            return None

    def _sample_gpu_mem_gb(self):
        if self.measure_gpu_mem == 'never' or not self.gpus:
            return None
        if self.measure_gpu_mem == 'once':
            if not self._gpu_mem_measured:
                self._cached_gpu_mem_gb = self._gpu_mem_gb()
                self._gpu_mem_measured = True
            return self._cached_gpu_mem_gb
        return self._gpu_mem_gb()

    def _is_short_json_task(self, task):
        if 'short_json' in task:
            return bool(task['short_json'])
        if self.short_json:
            return True
        prompt = str(task.get('prompt') or '')
        return ('"label"' in prompt) and ('"evidence"' not in prompt) and ('"contact_frames"' not in prompt)

    def _resolve_decode_mode(self, task):
        mode = str(task.get('decode_mode') or self.decode_mode or 'assistant_prefill').strip().lower()
        if mode not in _DECODE_MODES:
            mode = 'assistant_prefill'
        if not self._is_short_json_task(task):
            return 'default'
        if mode == 'early_stop_label':
            min_conf = float(getattr(settings, 'VLM_MIN_CONF', 0.0) or 0.0)
            if min_conf > 0.0 and not task.get('force_early_stop'):
                return 'stop_brace'
        return mode

    def infer(self, task):
        t_prep = time.perf_counter()
        content = []
        for i, (path, t) in enumerate(zip(task['images'], task['times'])):
            b64 = _encode_image_b64(path, self.max_pixels, raw_jpeg_passthrough=self.raw_jpeg_passthrough)
            if (task.get('has_before') and i == 0) or t is None:
                ref_f = task.get('before_frame')
                hdr = f'Image 1 (BEFORE, ref frame {ref_f}):' if ref_f is not None else 'Image 1 (BEFORE):'
            else:
                hdr = f'Frame {i + 1} (t={float(t):.2f}s):'
            content.append({'type': 'text', 'text': hdr})
            content.append({'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}})

        sys_text = task.get('system') or ''
        user_prompt = task['prompt']
        hoist = bool(task.get('hoist_static_prompt')) if 'hoist_static_prompt' in task else self.hoist_static_prompt
        if hoist:
            sys_text, user_prompt = _hoist_static_prompt(sys_text, user_prompt)
        content.append({'type': 'text', 'text': user_prompt})
        msgs = ([{'role': 'system', 'content': sys_text}] if sys_text else []) + [{'role': 'user', 'content': content}]

        eff_mode = self._resolve_decode_mode(task)
        payload = dict(
            messages=msgs,
            max_tokens=self.max_new_tokens,
            temperature=0.0,
            seed=0,
            cache_prompt=self.cache_prompt,
        )
        if eff_mode == 'stop_brace':
            payload['stop'] = ['}']
        elif eff_mode == 'early_stop_label':
            payload['stop'] = ['",', '"}', '}']
            payload['logprobs'] = True
        elif eff_mode == 'assistant_prefill':
            payload['messages'] = msgs + [{'role': 'assistant', 'content': '{"label": "'}]
            payload['max_tokens'] = min(self.max_new_tokens, 4) if self.max_new_tokens and self.max_new_tokens > 0 else 4
            payload['stop'] = ['"', '}', '\n']
            payload['logprobs'] = True

        body = json.dumps(payload).encode()
        t0 = time.perf_counter()
        resp = self._http.post_json('/v1/chat/completions', body, timeout=900)
        gen_s = time.perf_counter() - t0

        choice = (resp.get('choices') or [{}])[0]
        raw_text = (choice.get('message') or {}).get('content') or ''
        text = raw_text
        decode_fallbacks = 0

        if eff_mode == 'stop_brace':
            if '{' in raw_text and not raw_text.rstrip().endswith('}'):
                text = raw_text.rstrip() + '}'
        elif eff_mode == 'early_stop_label':
            has_label_key = bool(re.search(r'"label"\s*:', raw_text))
            cand, parsed = _close_truncated_json(raw_text) if has_label_key else (None, None)
            if parsed is not None:
                raw_lbl = parsed['label']
                if isinstance(raw_lbl, str) and raw_lbl.startswith('invalid:'):
                    raw_lbl = raw_lbl[len('invalid:'):]
                conf = parsed.get('confidence')
                if conf is None:
                    conf = _confidence_from_logprobs(choice, raw_lbl)
                if raw_text.rstrip().endswith('}') and parsed.get('confidence') is not None:
                    text = raw_text
                else:
                    text = json.dumps({'label': raw_lbl, 'confidence': conf})
            else:
                # Rare fallback (e.g. model emitted "confidence" before "label" and hit ",): retry once with stop=["}"]
                decode_fallbacks = 1
                fb_payload = dict(
                    messages=msgs,
                    max_tokens=self.max_new_tokens,
                    temperature=0.0,
                    seed=0,
                    cache_prompt=self.cache_prompt,
                    stop=['}'],
                )
                fb_body = json.dumps(fb_payload).encode()
                t_fb = time.perf_counter()
                resp_fb = self._http.post_json('/v1/chat/completions', fb_body, timeout=900)
                gen_s += time.perf_counter() - t_fb
                resp = resp_fb
                choice = (resp.get('choices') or [{}])[0]
                fb_text = (choice.get('message') or {}).get('content') or ''
                text = (fb_text.rstrip() + '}') if ('{' in fb_text and not fb_text.rstrip().endswith('}')) else fb_text
        elif eff_mode == 'assistant_prefill':
            if raw_text.lstrip().startswith('{'):
                cand, parsed = _close_truncated_json(raw_text)
                if parsed is not None:
                    raw_lbl = parsed['label']
                    if isinstance(raw_lbl, str) and raw_lbl.startswith('invalid:'):
                        raw_lbl = raw_lbl[len('invalid:'):]
                    conf = parsed.get('confidence')
                    if conf is None:
                        conf = _confidence_from_logprobs(choice, raw_lbl)
                    text = json.dumps({'label': raw_lbl, 'confidence': conf})
                else:
                    text = raw_text
            else:
                lbl = raw_text.strip().strip('"').strip().lower()
                conf = _confidence_from_logprobs(choice, lbl)
                text = json.dumps({'label': lbl, 'confidence': conf})

        usage, tm = resp.get('usage') or {}, resp.get('timings') or {}
        n_out = int(usage.get('completion_tokens') or tm.get('predicted_n') or 0)
        prompt_ms = round(float(tm['prompt_ms']), 2) if tm.get('prompt_ms') is not None else None
        predicted_ms = round(float(tm['predicted_ms']), 2) if tm.get('predicted_ms') is not None else None
        extra = dict(
            n_output_tokens=n_out,
            prep_s=round(t0 - t_prep, 3),
            generate_s=round(gen_s, 3),
            prefill_s=round(float(tm['prompt_ms']) / 1000.0, 3) if tm.get('prompt_ms') is not None else None,
            prompt_ms=prompt_ms,
            predicted_ms=predicted_ms,
            cache_n=int(tm['cache_n']) if tm.get('cache_n') is not None else None,
            prompt_n=int(tm['prompt_n']) if tm.get('prompt_n') is not None else None,
            predicted_n=int(tm['predicted_n']) if tm.get('predicted_n') is not None else None,
            prompt_tok_per_s=round(float(tm['prompt_per_second']), 2) if tm.get('prompt_per_second') is not None else None,
            output_tok_per_s=round(float(tm['predicted_per_second']), 2) if tm.get('predicted_per_second') is not None else None,
            decode_mode=eff_mode,
            decode_fallbacks=decode_fallbacks,
            max_pixels_used=self.max_pixels,
            oom_retries=0,
            peak_mem_gb=self._sample_gpu_mem_gb(),
        )
        return text, int(usage.get('prompt_tokens') or 0), extra

    def close(self):
        http_client = getattr(self, '_http', None)
        if http_client is not None:
            http_client.close()
        if getattr(self, 'shared_server', False):
            return
        p = getattr(self, 'proc', None)
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
        self.proc = None
        if getattr(self, 'log', None) is not None and not self.log.closed:
            self.log.close()

    def __del__(self):
        if not getattr(self, 'shared_server', False):
            self.close()


@register('vlm', 'dry_run')
class DryRunVLM:
    def __init__(self, delay_s=0.0, label='touching', **_):
        self.delay_s, self.label, self.model_id, self.devices = delay_s, label, 'dry_run', []

    def infer(self, task):
        missing = [p for p in task['images'] if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(missing[0])
        time.sleep(self.delay_s)
        return (json.dumps(dict(label=self.label, confidence=0.5, contact_frames=[3], evidence='dry run')), 0,
                dict(n_output_tokens=0, generate_s=self.delay_s))


def _call_export_fn(exp_fn, n_images=None):
    """Invoke task['_export'] with defer_io=True (and n_images when supported); fallback cleanly for 0-arg callables."""
    try:
        params = inspect.signature(exp_fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs = {}
        if 'defer_io' in params or has_var_kw:
            kwargs['defer_io'] = True
        if 'n_images' in params or has_var_kw:
            kwargs['n_images'] = n_images
    except (TypeError, ValueError):
        kwargs = {}
    return exp_fn(**kwargs) if kwargs else exp_fn()


class VLMWorker(threading.Thread):
    """Thread riêng: nạp VLM (trong lúc các model khác đang nạp), rồi xử lý task theo hàng đợi."""

    def __init__(self, spec):
        super().__init__(daemon=True, name='vlm-worker')
        self.spec = spec
        self.q = queue.Queue()
        self.loaded = threading.Event()
        self.gate = threading.Event()
        self.gate.set()
        self.model = self.load_error = None
        self.load_s = None
        self.records = []
        self.results = {}
        self._io_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix='vlm-io')
        self._idle_cond = threading.Condition()
        self._active_tasks = 0

    async_export = True

    def _finish_active_tasks(self, count=1):
        with self._idle_cond:
            self._active_tasks = max(0, self._active_tasks - count)
            if self._active_tasks == 0:
                self._idle_cond.notify_all()

    def run(self):
        t0 = time.perf_counter()
        try:
            if settings.CUDA_VISIBLE_DEVICES_0 is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = settings.CUDA_VISIBLE_DEVICES_0
            dev = str(self.spec.get('device', ''))
            if dev.startswith('cuda:') and torch is not None and torch.cuda.is_available():
                torch.cuda.set_device(dev)
            build_spec = dict(self.spec)
            use_shared = bool(build_spec.pop('shared', False))
            if build_spec.get('backend') == 'llama_cpp' and use_shared and not (build_spec.get('server_url') or os.environ.get('EF_VLM_URL')):
                from .vlm_server import SharedVLMServer
                build_spec['server_url'] = SharedVLMServer.instance().ensure_started(build_spec)
            self.model = build('vlm', build_spec)
        except Exception:
            self.load_error = traceback.format_exc()
            print('!!! VLM nạp lỗi:\n', self.load_error)
        finally:
            self.load_s = round(time.perf_counter() - t0, 2)
            self.loaded.set()
        dev_idx = sorted({int(str(d).split(':')[-1]) for d in getattr(self.model, 'devices', [])
                          if str(d).split(':')[-1].isdigit()})
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                break
            self.gate.wait()
            task, callback = item
            t_start = time.perf_counter()
            rec = dict(task_id=task['task_id'], video_key=task['video_key'], segment=task['segment'],
                       n_images=len(task['images']), t_emit=task['t_emit'], t_start=t_start,
                       queue_wait_s=round(t_start - task['t_emit'], 3))
            io_fut = None
            try:
                if self.load_error:
                    raise RuntimeError('VLM không nạp được')
                exp_fn = task.pop('_export', None)
                if callable(exp_fn):
                    exported = _call_export_fn(exp_fn, n_images=self.spec.get('n_images'))
                    if isinstance(exported, dict):
                        task = {**task, **exported}
                deferred_io = task.pop('_deferred_io', None)
                adapted = adapt_task(task, self.spec)
                rec['n_images'] = len(adapted['images'])
                if callable(deferred_io):
                    io_fut = self._io_exec.submit(deferred_io)
                for i in dev_idx:
                    reset_peak_mem(i)
                text, n_in, extra = self.model.infer(adapted)
                parsed = parse_response(text)
                rec.update(status='ok', raw=text, n_input_tokens=n_in, parsed=parsed,
                           label=(parsed or {}).get('label', 'parse_error'), **extra)
                if dev_idx:
                    rec['peak_mem_gb'] = [peak_mem_gb(i) for i in dev_idx]
            except Exception as e:
                rec.update(status='error', error=f'{type(e).__name__}: {e}', label='error')
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            finally:
                if io_fut is not None:
                    try:
                        io_fut.result()
                    except Exception:
                        traceback.print_exc()
            rec['t_done'] = time.perf_counter()
            rec['infer_s'] = round(rec['t_done'] - t_start, 3)
            rec['latency_s'] = round(rec['t_done'] - task['t_emit'], 3)
            self.records.append(rec)
            self.results[task['task_id']] = rec
            try:
                callback(task, rec)
            except Exception:
                traceback.print_exc()
            self.q.task_done()
            self._finish_active_tasks(1)

    def submit(self, task, callback):
        with self._idle_cond:
            self._active_tasks += 1
            self.q.put((task, callback))

    def pending(self):
        return self.q.unfinished_tasks

    def wait_until_idle(self, timeout=None):
        """Block until all submitted VLM tasks (including deferred IO and callbacks) have completed."""
        with self._idle_cond:
            if self._active_tasks == 0:
                return True
            return bool(self._idle_cond.wait_for(lambda: self._active_tasks == 0, timeout=timeout))

    def cancel_pending(self):
        n = 0
        while True:
            try:
                item = self.q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self.q.put(None)
                self.q.task_done()
                break
            self.q.task_done()
            n += 1
        if n:
            self._finish_active_tasks(n)
        return n

    def drain(self):
        self.q.join()

    def stop(self):
        self.q.put(None)
        self.join(timeout=60)
        try:
            self._io_exec.shutdown(wait=True)
        except Exception:
            pass
        with self._idle_cond:
            self._active_tasks = 0
            self._idle_cond.notify_all()
        if hasattr(self.model, 'close'):
            self.model.close()
        self.model = None
        free_gpu()


# ---------------- Xử lý đầu vào theo cấu hình VLM: n_images / max_side / short_json ----------------
def _short_template():
    return settings.PROMPT_TEMPLATE.split('Answer JSON only:')[0] + 'Answer JSON only:\n{{"label": "...", "confidence": 0.0}}'


def _resized(path, side, *, align=0, jpeg_quality=92):
    p = Path(path)
    align = int(align or 0)
    jq = max(50, min(100, int(jpeg_quality or 92)))
    side_tag = str(side) if side else 'orig'
    suffix = f'_{side_tag}' + (f'_a{align}' if align > 1 else '') + (f'_q{jq}' if jq != 92 else '')
    dst = p.parent.with_name(f'{p.parent.name}{suffix}') / p.name
    if not dst.exists():
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        nw, nh = w, h
        if side and max(h, w) > side:
            r = side / max(h, w)
            nw, nh = max(1, round(w * r)), max(1, round(h * r))
        if align > 1:
            max_aligned = max(align, (int(side) // align) * align) if side and int(side) >= align else None

            def _snap(dim):
                snapped = max(align, int(round(dim / align) * align))
                return min(snapped, max_aligned) if max_aligned is not None else snapped

            nw, nh = _snap(nw), _snap(nh)
        if (nw, nh) != (w, h):
            interp = cv2.INTER_AREA if (nw < w or nh < h) else cv2.INTER_LINEAR
            img = cv2.resize(img, (nw, nh), interpolation=interp)
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, jq])
    return str(dst)


def adapt_task(task, spec):
    """n_images: lấy đều N ảnh | max_side: thu nhỏ cạnh dài | short_json: prompt chỉ hỏi label + confidence."""
    n, side, short = spec.get('n_images'), spec.get('max_side'), spec.get('short_json')
    before_side = spec.get('before_max_side')
    align = int(spec.get('align_side') or 0)
    jq = int(spec.get('jpeg_quality') or 92)
    if not (n or side or short or before_side or align > 1 or jq != 92):
        return task
    has_before = bool(task.get('has_before')) and len(task.get('images', [])) >= 1
    if has_before:
        before_img, before_time = task['images'][0], task['times'][0]
        seq_imgs, seq_times = list(task['images'][1:]), list(task['times'][1:])
    else:
        seq_imgs, seq_times = list(task['images']), list(task['times'])
    idx = list(range(len(seq_imgs)))
    if n and len(seq_imgs) > n:
        idx = sorted(set(np.linspace(0, len(seq_imgs) - 1, n).round().astype(int).tolist()))
        seq_imgs = [seq_imgs[i] for i in idx]
        seq_times = [seq_times[i] for i in idx]
    imgs = ([before_img] + seq_imgs) if has_before else seq_imgs
    times = ([before_time] + seq_times) if has_before else seq_times
    need_resize = bool(side or align > 1 or jq != 92)
    if has_before and before_side:
        b_img = _resized(imgs[0], int(before_side), align=align, jpeg_quality=jq)
        rest = [_resized(p, side, align=align, jpeg_quality=jq) for p in imgs[1:]] if need_resize else imgs[1:]
        imgs = [b_img] + rest
    elif need_resize:
        imgs = [_resized(p, side, align=align, jpeg_quality=jq) for p in imgs]
    prompt = task['prompt']
    if n or short:
        m = re.search(r'about ([\d.]+)s apart', prompt)
        step = float(np.mean(np.diff(idx))) if len(idx) > 1 else 1.0
        dt = float(m.group(1)) * step if m else (float(np.mean(np.diff(seq_times))) if len(seq_times) > 1 else 0.0)
        tmpl = _short_template() if short else settings.PROMPT_TEMPLATE
        before_note = getattr(settings, 'BEFORE_NOTE', '') if has_before else ''
        prompt = tmpl.format(n=len(imgs), dt=dt, tid=task['tid'], before_note=before_note)
    return {**task, 'images': imgs, 'times': times, 'prompt': prompt, 'short_json': bool(short)}
