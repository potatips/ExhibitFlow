"""VLM: llama.cpp llama-server (GGUF, đa phương thức) + worker bất đồng bộ + xử lý đầu vào / đọc kết quả."""
import http.client
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

from .common import *  # noqa: F401,F403

LABELS = ('normal', 'touching', 'holding', 'stealing', 'uncertain')
_FLAG_CACHE = {}


def _llama_supports_flag(exe, flag):
    key = (str(exe), str(flag))
    if key not in _FLAG_CACHE:
        try:
            out = subprocess.run([str(exe), '--help'], capture_output=True, text=True, timeout=15)
            _FLAG_CACHE[key] = (flag in ((out.stdout or '') + (out.stderr or '')))
        except Exception:
            _FLAG_CACHE[key] = False
    return _FLAG_CACHE[key]


def _jpeg_size(data):
    """Đọc (width, height) từ header JPEG mà không giải mã pixel."""
    if not data or len(data) < 4 or data[:2] != b'\xff\xd8':
        return None
    i, n = 2, len(data)
    while i + 3 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seg_len = int.from_bytes(data[i:i + 2], 'big')
        if seg_len < 2 or i + seg_len > n:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 7 <= n:
                h = int.from_bytes(data[i + 3:i + 5], 'big')
                w = int.from_bytes(data[i + 5:i + 7], 'big')
                return (w, h)
            break
        i += seg_len
    return None


def _encode_image_b64(path, max_pixels, raw_passthrough=True):
    """Đọc thẳng JPEG raw bytes nếu đã đạt kích thước; ngược lại mới resize bằng PIL."""
    if raw_passthrough:
        try:
            raw = Path(path).read_bytes()
            sz = _jpeg_size(raw)
            if sz is not None and sz[0] * sz[1] <= max_pixels:
                return base64.b64encode(raw).decode()
        except OSError:
            pass
    import io as _io
    buf = _io.BytesIO()
    load_image(path, max_pixels).save(buf, 'JPEG', quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def load_image(path, max_pixels):
    from PIL import Image
    img = Image.open(path).convert('RGB')
    w, h = img.size
    if w * h > max_pixels:
        s = (max_pixels / (w * h)) ** 0.5
        img = img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
    return img


def parse_response(text):
    cleaned = re.sub(r'```(?:json)?', '', str(text or ''))
    obj = None
    m = re.search(r'\{.*\}', cleaned, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if obj is None and '{' in cleaned:
        frag = cleaned[cleaned.find('{'):].rstrip().rstrip(',')
        for suffix in ('}', '"}'):
            try:
                obj = json.loads(frag + suffix)
                break
            except json.JSONDecodeError:
                pass
    if obj is None:
        lm = re.search(r'"label"\s*:\s*"([a-zA-Z_]+)', cleaned)
        if not lm:
            return None
        rm = re.search(r'"(?:evidence|reason)"\s*:\s*"([^"]*)', cleaned)
        cm = re.search(r'"confidence"\s*:\s*([0-9.]+)', cleaned)
        obj = {
            'label': lm.group(1),
            'evidence': rm.group(1) if rm else None,
            'confidence': float(cm.group(1)) if cm else None,
        }
    label = str(obj.get('label', '')).strip().lower()
    try:
        conf = float(obj.get('confidence'))
    except (TypeError, ValueError):
        conf = None
    return dict(label=label if label in LABELS else f'invalid:{label}', confidence=conf,
                contact_frames=obj.get('contact_frames'), evidence=obj.get('evidence') or obj.get('reason'))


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
        cfg += ['-DGGML_CUDA=ON', '-DGGML_NATIVE=ON', f'-DCMAKE_CUDA_ARCHITECTURES={arch}', f'-DCMAKE_CUDA_COMPILER={nvcc}']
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


@register('vlm', 'llama_cpp')
class LlamaCppVLM:
    """GGUF qua llama.cpp llama-server (dùng chung qua `server_url` hoặc tự khởi chạy cục bộ).

    Khi `server_url` (hoặc biến môi trường `EF_VLM_URL`) được đặt: không spawn/kill `llama-server`,
    chỉ kiểm tra `{server_url}/health`, gửi completion tới `{server_url}/v1/chat/completions`, và `close()` là no-op.
    """

    def __init__(self, repo_id=None, quant_file='Q4_K_M', mmproj='F16', model_path=None, mmproj_path=None, device=GPU_B,
                 n_gpu_layers=99, ctx='auto', slot_ctx=3072, max_new_tokens=96, max_pixels=768 * 768, port=8089,
                 startup_timeout=900, extra_args=(), cache_prompt=True, flash_attn='on', server_url=None,
                 raw_jpeg_passthrough=True, measure_gpu_mem='once', early_stop_label=True, stop_brace=True,
                 assistant_prefill='missing_only', hoist_static_prompt=True, **_):
        self.cache_prompt = bool(cache_prompt)
        self.raw_jpeg_passthrough = bool(raw_jpeg_passthrough)
        self.measure_gpu_mem = str(measure_gpu_mem or 'once')
        self.early_stop_label = bool(early_stop_label)
        self.stop_brace = bool(stop_brace)
        self.assistant_prefill = assistant_prefill
        self.hoist_static_prompt = bool(hoist_static_prompt)
        self._prefill_supported = True
        self._cached_gpu_mem_gb = None
        self._gpu_mem_measured = False
        self._http_conn = None
        self._http_lock = threading.Lock()
        self.max_new_tokens, self.max_pixels, self.port = max_new_tokens, max_pixels, port
        self.devices = []
        self.proc = None
        self.log = None
        self.log_path = None
        self.gpus = []

        resolved_url = server_url or os.environ.get('EF_VLM_URL') or None
        if resolved_url:
            self.shared_server = True
            self.server_url = str(resolved_url).rstrip('/')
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
                    with urllib.request.urlopen(f'{self.server_url}/health', timeout=5) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                time.sleep(0.3)
            self.server_info = f'shared={self.server_url}'
            print(f'    GGUF (shared) {self.model_id} | {self.server_url}')
            return

        self.shared_server = False
        self.server_url = f'http://127.0.0.1:{port}'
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
        eff_ctx = max(2048, int(slot_ctx)) if ctx in (None, 'auto') else int(ctx)
        cmd = [exe, '-m', model, '--mmproj', proj, '-ngl', str(n_gpu_layers), '-c', str(eff_ctx), '-np', '1',
               '--host', '127.0.0.1', '--port', str(port), *map(str, extra_args)]
        extra_set = set(map(str, extra_args))
        if flash_attn and not {'-fa', '--flash-attn'} & extra_set:
            cmd += ['-fa', str(flash_attn)]
        if not {'-ub', '--ubatch-size'} & extra_set:
            cmd += ['-ub', '1024']
        if not {'-t', '--threads'} & extra_set:
            cmd += ['-t', str(min(8, os.cpu_count() or 4))]
        if self.assistant_prefill and '--prefill-assistant' not in extra_set:
            if _llama_supports_flag(exe, '--prefill-assistant'):
                cmd.append('--prefill-assistant')
            else:
                self._prefill_supported = False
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
                with urllib.request.urlopen(f'{self.server_url}/health', timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.4)
        self.server_info = self._server_info()
        print(f'    GGUF {mname} + {pname} | llama-server GPU {self.gpus or "cpu"} | ngl={n_gpu_layers} ctx={ctx} | '
              f'{self.server_info} | args: {" ".join(cmd[cmd.index("-np"):])}')

    def warmup(self):
        try:
            body = json.dumps(dict(messages=[{'role': 'user', 'content': 'Reply OK.'}], max_tokens=2, temperature=0.0,
                                   cache_prompt=False)).encode()
            req = urllib.request.Request(f'{self.server_url}/v1/chat/completions', data=body,
                                         headers={'Content-Type': 'application/json'})
            urllib.request.urlopen(req, timeout=600).read()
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
        if not self.gpus or self.measure_gpu_mem == 'never':
            return None
        if self.measure_gpu_mem == 'once' and self._gpu_mem_measured:
            return self._cached_gpu_mem_gb
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits',
                                  '-i', ','.join(self.gpus)], capture_output=True, text=True, timeout=10).stdout
            val = round(sum(float(x) for x in out.split()) / 1024, 2)
        except Exception:
            val = None
        self._cached_gpu_mem_gb = val
        self._gpu_mem_measured = True
        return val

    def _close_http(self):
        conn = getattr(self, '_http_conn', None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._http_conn = None

    def _post_json(self, path, body_bytes, timeout=900):
        parsed = urllib.parse.urlparse(self.server_url)
        host = parsed.hostname or '127.0.0.1'
        port = parsed.port or (443 if parsed.scheme == 'https' else 80)
        cls = http.client.HTTPSConnection if parsed.scheme == 'https' else http.client.HTTPConnection
        full_path = (parsed.path.rstrip('/') + path) if parsed.path else path
        headers = {'Content-Type': 'application/json', 'Connection': 'keep-alive'}
        with self._http_lock:
            for attempt in range(2):
                if self._http_conn is None:
                    self._http_conn = cls(host, port, timeout=timeout)
                try:
                    self._http_conn.request('POST', full_path, body=body_bytes, headers=headers)
                    resp = self._http_conn.getresponse()
                    raw = resp.read()
                    if resp.will_close:
                        self._close_http()
                    if resp.status >= 400:
                        raise RuntimeError(f'llama-server HTTP {resp.status}: {raw[:500]!r}')
                    return json.loads(raw)
                except (http.client.RemoteDisconnected, http.client.BadStatusLine, ConnectionResetError, BrokenPipeError):
                    self._close_http()
                    if attempt == 1:
                        raise

    def infer(self, task):
        t_prep = time.perf_counter()
        content = []
        for i, (path, t) in enumerate(zip(task['images'], task['times'])):
            b64 = _encode_image_b64(path, self.max_pixels, raw_passthrough=self.raw_jpeg_passthrough)
            if (task.get('has_before') and i == 0) or t is None:
                ref_f = task.get('before_frame')
                hdr = f'Image 1 (BEFORE, ref frame {ref_f}):' if ref_f is not None else 'Image 1 (BEFORE):'
            else:
                hdr = f'Frame {i + 1} (t={float(t):.2f}s):'
            content.append({'type': 'text', 'text': hdr})
            content.append({'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}})
        content.append({'type': 'text', 'text': task['prompt']})
        base_msgs = ([{'role': 'system', 'content': task['system']}] if task.get('system') else []) + [{'role': 'user', 'content': content}]

        use_prefill = self._prefill_supported and (
            self.assistant_prefill is True
            or (self.assistant_prefill == 'missing_only' and bool(task.get('missing')))
        )

        def _call(prefill_on):
            msgs = list(base_msgs)
            req_kw = dict(
                messages=msgs,
                max_tokens=self.max_new_tokens,
                temperature=0.0,
                seed=0,
                cache_prompt=self.cache_prompt,
            )
            if prefill_on:
                msgs.append({'role': 'assistant', 'content': '{"label": "'})
                req_kw['max_tokens'] = 6
                req_kw['stop'] = ['"', '\n', '}']
            elif self.early_stop_label and not task.get('missing'):
                req_kw['stop'] = ['", "confidence"', ',"confidence"', '}']
            elif self.stop_brace:
                req_kw['stop'] = ['}']
            body = json.dumps(req_kw).encode()
            return self._post_json('/v1/chat/completions', body, timeout=900)

        t0 = time.perf_counter()
        try:
            resp = _call(use_prefill)
        except RuntimeError:
            if not use_prefill:
                raise
            self._prefill_supported = False
            use_prefill = False
            resp = _call(False)
        gen_s = time.perf_counter() - t0
        usage, tm = resp.get('usage') or {}, resp.get('timings') or {}
        text = resp['choices'][0]['message'].get('content') or ''
        if use_prefill and text and not text.lstrip().startswith('{'):
            text = '{"label": "' + text.strip().strip('"') + '"}'
        elif (self.early_stop_label or self.stop_brace) and '{' in text and '}' not in text:
            tail = text.rstrip().rstrip(',')
            text = tail + ('}' if tail.endswith('"') else '"}')
        return text, int(usage.get('prompt_tokens') or 0), dict(
            n_output_tokens=int(usage.get('completion_tokens') or 0), prep_s=round(t0 - t_prep, 3), generate_s=round(gen_s, 3),
            prefill_s=round(tm['prompt_ms'] / 1000, 3) if 'prompt_ms' in tm else None,
            output_tok_per_s=round(tm['predicted_per_second'], 2) if tm.get('predicted_per_second') else None,
            max_pixels_used=self.max_pixels, oom_retries=0, peak_mem_gb=self._gpu_mem_gb())

    def close(self):
        self._close_http()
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
        self._io_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix='vlm-io')
        self._io_futures = []
        self._io_lock = threading.Lock()

    async_export = True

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
            try:
                if self.load_error:
                    raise RuntimeError('VLM không nạp được')
                exp_fn = task.pop('_export', None)
                if callable(exp_fn):
                    try:
                        exported = exp_fn(io_exec=self._io_exec)
                    except TypeError:
                        exported = exp_fn()
                    io_fut = exported.pop('io_future', None) if isinstance(exported, dict) else None
                    if io_fut is not None:
                        with self._io_lock:
                            self._io_futures = [f for f in self._io_futures if not f.done()]
                            self._io_futures.append(io_fut)
                    task = {**task, **exported}
                adapted = adapt_task(task, self.spec)
                rec['n_images'] = len(adapted['images'])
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

    def submit(self, task, callback):
        self.q.put((task, callback))

    def pending(self):
        return self.q.unfinished_tasks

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
        return n

    def drain(self):
        self.q.join()
        with self._io_lock:
            futs = list(self._io_futures)
            self._io_futures.clear()
        for f in futs:
            f.result()

    def stop(self):
        self.q.put(None)
        self.join(timeout=60)
        self._io_exec.shutdown(wait=True)
        if hasattr(self.model, 'close'):
            self.model.close()
        self.model = None
        free_gpu()


# ---------------- Xử lý đầu vào theo cấu hình VLM: n_images / max_side / short_json ----------------
def _short_template(missing=False, early_stop_label=True):
    tmpl = getattr(settings, 'MISSING_PROMPT_TEMPLATE', settings.PROMPT_TEMPLATE) if missing else settings.PROMPT_TEMPLATE
    prefix = tmpl.split('Answer JSON only:')[0]
    if early_stop_label and not missing:
        return (prefix
                + 'Answer JSON only (reason <= 15 words describing hand position vs blue-outlined exhibit surface):\n'
                + '{{"reason": "...", "label": "..."}}')
    return (prefix
            + 'Answer JSON only (reason <= 15 words describing hand position vs blue-outlined exhibit surface):\n'
            + '{{"reason": "...", "label": "...", "confidence": 0.0}}')


def _split_hoisted_prompt(prompt, system, missing=False):
    """Đưa phần định nghĩa nhãn & luật tĩnh lên SYSTEM_PROMPT trước ảnh để KV cache tái sử dụng."""
    marker = 'Classify ONLY' if missing else ('Important rules:' if 'Important rules:' in prompt else 'Classify ONLY')
    idx = prompt.find(marker)
    ans_idx = prompt.find('Answer JSON only')
    if idx == -1 or ans_idx == -1 or ans_idx <= idx:
        return prompt, system
    head = prompt[:idx].rstrip()
    static_block = prompt[idx:ans_idx].strip()
    tail = prompt[ans_idx:]
    new_prompt = f'{head}\n{tail}'
    new_system = f'{system}\n\n{static_block}'.strip() if system else static_block
    return new_prompt, new_system


def _resized(path, side):
    p = Path(path)
    dst = p.parent.with_name(f'{p.parent.name}_{side}') / p.name
    if not dst.exists():
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        if max(h, w) > side:
            r = side / max(h, w)
            img = cv2.resize(img, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA)
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return str(dst)


def adapt_task(task, spec):
    """n_images: lấy đều N ảnh | max_side: thu nhỏ cạnh dài | short_json: prompt ngắn | hoist_static_prompt: đưa luật tĩnh lên system."""
    n, side, short = spec.get('n_images'), spec.get('max_side'), spec.get('short_json')
    hoist = bool(spec.get('hoist_static_prompt', True))
    if not (n or side or short or hoist):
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
    if side:
        imgs = [_resized(p, side) for p in imgs]
    prompt = task['prompt']
    system = task.get('system') or ''
    is_missing = bool(task.get('missing'))
    if n or short:
        m = re.search(r'about ([\d.]+)s apart', prompt)
        step = float(np.mean(np.diff(idx))) if len(idx) > 1 else 1.0
        dt = float(m.group(1)) * step if m else (float(np.mean(np.diff(seq_times))) if len(seq_times) > 1 else 0.0)
        if short:
            tmpl = _short_template(missing=is_missing, early_stop_label=bool(spec.get('early_stop_label', True)))
        else:
            tmpl = getattr(settings, 'MISSING_PROMPT_TEMPLATE', settings.PROMPT_TEMPLATE) if is_missing else settings.PROMPT_TEMPLATE
        before_note = getattr(settings, 'BEFORE_NOTE', '') if has_before else ''
        prompt = tmpl.format(n=len(imgs), dt=dt, tid=task['tid'], before_note=before_note)
    if hoist:
        prompt, system = _split_hoisted_prompt(prompt, system, missing=is_missing)
    return {**task, 'images': imgs, 'times': times, 'prompt': prompt, 'system': system}
