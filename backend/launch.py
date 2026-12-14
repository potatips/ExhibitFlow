"""Production-ready local launcher for ExhibitFlow CPU Backend + Cloudflare Tunnel.

Usage:
    python backend/launch.py --port 8000 --tunnel quick
    python backend/launch.py --tunnel named --tunnel-token <TOKEN> --public-url https://api.example.com
    python backend/launch.py --no-tunnel
"""

from __future__ import annotations

import argparse
import atexit
import http.client
import io
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _stop_proc_tree(proc: subprocess.Popen[Any] | None, wait_s: float = 1.5) -> None:
    """Terminate a spawned process and its process group cleanly, killing if still alive."""
    if proc is None or proc.poll() is not None:
        return
    used_pg = False
    if os.name != "nt":
        try:
            pgid = os.getpgid(proc.pid)
            if pgid == proc.pid:
                os.killpg(pgid, signal.SIGTERM)
                used_pg = True
        except OSError:
            pass
    if not used_pg:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        if used_pg and os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass


def cleanup_stale_backend(port: int) -> list[int]:
    """Kill stale/suspended ExhibitFlow backend & tunnel processes holding `port` on Linux."""
    proc_root = Path("/proc")
    if os.name == "nt" or not proc_root.is_dir():
        return []

    me = os.getpid()
    parent = os.getppid()
    port_str = str(port)
    target_url = f"http://127.0.0.1:{port_str}"
    targets: dict[int, int] = {}  # pid -> ppid

    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in (me, parent):
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            args = [a for a in raw.decode("utf-8", errors="replace").split("\x00") if a]
            if not args:
                continue
            stat_parts = (entry / "stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[-1].split()
            ppid = int(stat_parts[1]) if len(stat_parts) > 1 else 0
        except OSError:
            continue

        is_uvicorn = (
            "uvicorn" in args
            and "app.main:app" in args
            and any(args[i] == "--port" and i + 1 < len(args) and args[i + 1] == port_str for i in range(len(args)))
        )
        is_tunnel = any("cloudflared" in a for a in args) and target_url in args
        if is_uvicorn or is_tunnel:
            targets[pid] = ppid

    # Also clean up stopped/stale parent backend/launch.py processes (e.g. left from Ctrl+Z)
    for pid, ppid in list(targets.items()):
        if ppid > 1 and ppid not in (me, parent):
            try:
                pargs = [
                    a
                    for a in (proc_root / str(ppid) / "cmdline")
                    .read_bytes()
                    .decode("utf-8", errors="replace")
                    .split("\x00")
                    if a
                ]
                if any("backend/launch.py" in a or a.endswith("launch.py") for a in pargs):
                    targets[ppid] = 0
            except OSError:
                pass

    if not targets:
        return []

    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and any((proc_root / str(pid)).exists() for pid in targets):
        if not port_in_use(port, "127.0.0.1"):
            break
        time.sleep(0.1)
    for pid in targets:
        if (proc_root / str(pid)).exists():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    time.sleep(0.15)
    return sorted(targets)


def resolve_tunnel_mode(tunnel: str, no_tunnel: bool) -> str:
    if no_tunnel:
        return "none"
    mode = (tunnel or "quick").strip().lower()
    if mode not in ("quick", "named", "none"):
        raise ValueError(f"Unsupported tunnel mode: {mode!r}")
    return mode


def resolve_api_key(
    cli_key: str | None,
    no_auth: bool,
    env: dict[str, str] | None = None,
) -> tuple[str, bool]:
    """Return (api_key, was_auto_generated). Empty string when --no-auth is set."""
    if no_auth:
        return "", False
    if cli_key is not None and cli_key.strip():
        return cli_key.strip(), False
    source_env = env if env is not None else os.environ
    env_key = (source_env.get("BACKEND_API_KEY") or "").strip()
    if env_key:
        return env_key, False
    return secrets.token_urlsafe(24), True


def build_tunnel_command(
    mode: str,
    port: int,
    exe: str,
    tunnel_token: str = "",
    public_url: str = "",
) -> list[str]:
    """Construct the cloudflared CLI command for quick or named tunnels."""
    proto = (os.environ.get("CLOUDFLARED_PROTOCOL") or "").strip()
    proto_args = ["--protocol", proto] if proto else []
    if mode == "quick":
        return [
            exe,
            "tunnel",
            "--no-autoupdate",
            *proto_args,
            "--url",
            f"http://127.0.0.1:{port}",
        ]
    if mode == "named":
        tok = (tunnel_token or "").strip()
        pub = (public_url or "").strip().rstrip("/")
        if not tok:
            raise ValueError(
                "Named tunnel requires --tunnel-token or CLOUDFLARE_TUNNEL_TOKEN."
            )
        if not pub.startswith(("https://", "http://")):
            raise ValueError(
                "Named tunnel requires --public-url or PUBLIC_BACKEND_URL (https://...)."
            )
        return [
            exe,
            "tunnel",
            "--no-autoupdate",
            *proto_args,
            "run",
            "--token",
            tok,
        ]
    raise ValueError(f"Cannot build tunnel command for mode={mode!r}")


def _download_bytes(urls: list[str], tries: int = 3) -> bytes | None:
    last_err: Exception | None = None
    for url in urls:
        for attempt in range(tries):
            try:
                print(
                    f"Downloading cloudflared ({attempt + 1}/{tries}): {url}",
                    flush=True,
                )
                req = urllib.request.Request(
                    url, headers={"User-Agent": "ExhibitFlow-Backend-Launcher"}
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.read()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"  download error: {exc}", flush=True)
                time.sleep(min(4, 1 + attempt))
    print(f"Failed to download cloudflared: {last_err}", flush=True)
    return None


def _extract_tgz_binary(tgz_bytes: bytes, dst_exe: Path) -> bool:
    with tarfile.open(fileobj=io.BytesIO(tgz_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            if Path(member.name).name == "cloudflared":
                src = tf.extractfile(member)
                if src is None:
                    continue
                dst_exe.parent.mkdir(parents=True, exist_ok=True)
                with dst_exe.open("wb") as out:
                    shutil.copyfileobj(src, out)
                dst_exe.chmod(dst_exe.stat().st_mode | stat.S_IEXEC)
                return True
    return False


def get_cloudflared(
    dst_dir: Path,
    system_name: str | None = None,
    machine_name: str | None = None,
) -> str | None:
    """Locate cloudflared on PATH or download it for Linux, macOS (.tgz), or Windows."""
    found = shutil.which("cloudflared")
    if found:
        return found

    sys_name = (system_name or platform.system()).lower()
    mach = (machine_name or platform.machine()).lower()
    arch = "arm64" if mach in ("aarch64", "arm64") else "amd64"
    is_win = sys_name == "windows" or os.name == "nt"
    exe = dst_dir / ("cloudflared.exe" if is_win else "cloudflared")
    if exe.is_file() and exe.stat().st_size > 1_000_000:
        return str(exe)

    base = "https://github.com/cloudflare/cloudflared/releases"
    if is_win:
        artifact = f"cloudflared-windows-{arch}.exe"
        is_tgz = False
    elif sys_name == "darwin":
        artifact = f"cloudflared-darwin-{arch}.tgz"
        is_tgz = True
    else:
        artifact = f"cloudflared-linux-{arch}"
        is_tgz = False

    urls = [
        f"{base}/latest/download/{artifact}",
        f"{base}/download/2024.12.2/{artifact}",
    ]
    payload = _download_bytes(urls)
    if not payload:
        return None

    dst_dir.mkdir(parents=True, exist_ok=True)
    if is_tgz:
        if not _extract_tgz_binary(payload, exe):
            print("Failed to locate cloudflared binary inside .tgz archive.", flush=True)
            return None
        return str(exe)

    exe.write_bytes(payload)
    if not is_win:
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


def wait_quick_tunnel_url(
    proc: subprocess.Popen[str],
    timeout: float = 45.0,
    error_out: list[str] | None = None,
) -> str | None:
    found = threading.Event()
    done = threading.Event()
    box: dict[str, str] = {}

    def _pump() -> None:
        try:
            if proc.stdout is None:
                return
            for line in proc.stdout:
                txt = line.strip()
                if txt and error_out is not None:
                    error_out.append(txt)
                    if len(error_out) > 12:
                        del error_out[:-12]
                m = URL_RE.search(line)
                if m and "url" not in box:
                    box["url"] = m.group(0)
                    found.set()
        finally:
            done.set()

    threading.Thread(target=_pump, daemon=True).start()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if found.is_set() or done.is_set():
            break
        time.sleep(0.1)
    return box.get("url")


def _drain_stream(proc: subprocess.Popen[str]) -> None:
    if proc.stdout is None:
        return
    for _ in proc.stdout:
        pass


def wait_dns_propagation(
    hostname: str,
    timeout_s: float = 20.0,
    interval_s: float = 1.0,
    fallback_sleep_s: float = 3.5,
) -> bool:
    """Wait for Cloudflare DoH (1.1.1.1) to resolve hostname before querying OS DNS.

    Prevents poisoning the local OS negative DNS cache with NXDOMAIN while a
    freshly created *.trycloudflare.com subdomain is still propagating.
    """
    if not hostname:
        return False
    doh_url = f"https://1.1.1.1/dns-query?name={urllib.parse.quote(hostname)}&type=A"
    deadline = time.monotonic() + timeout_s
    doh_succeeded_once = False
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(
                doh_url,
                headers={"Accept": "application/dns-json", "User-Agent": "ExhibitFlow"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            doh_succeeded_once = True
            if data.get("Status") == 0 and data.get("Answer"):
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(interval_s)
    if not doh_succeeded_once and fallback_sleep_s > 0:
        time.sleep(fallback_sleep_s)
    return False


def _doh_lookup_ipv4(
    hostname: str,
    timeout: float = 3.0,
    allow_trycloudflare_apex: bool = True,
) -> str | None:
    """Resolve hostname to an IPv4 address via 1.1.1.1 / dns.google DoH (with apex fallback for trycloudflare.com)."""
    if not hostname:
        return None
    endpoints = (
        f"https://1.1.1.1/dns-query?name={urllib.parse.quote(hostname)}&type=A",
        f"https://dns.google/resolve?name={urllib.parse.quote(hostname)}&type=A",
    )
    for doh_url in endpoints:
        try:
            req = urllib.request.Request(
                doh_url,
                headers={"Accept": "application/dns-json", "User-Agent": "ExhibitFlow"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("Status") == 0:
                for ans in data.get("Answer") or []:
                    ip = str(ans.get("data") or "").strip()
                    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", ip):
                        return ip
        except Exception:  # noqa: BLE001
            pass
    if allow_trycloudflare_apex and hostname.endswith(".trycloudflare.com") and hostname != "trycloudflare.com":
        apex_ip = _doh_lookup_ipv4("trycloudflare.com", timeout=timeout, allow_trycloudflare_apex=False)
        if apex_ip:
            return apex_ip
        try:
            return socket.gethostbyname("trycloudflare.com")
        except Exception:  # noqa: BLE001
            pass
    return None


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned to a DoH-resolved IP while validating TLS SNI for the real hostname."""

    def __init__(self, connect_ip: str, sni_host: str, port: int = 443, timeout: float = 4.0) -> None:
        super().__init__(sni_host, port=port, timeout=timeout, context=ssl.create_default_context())
        self._connect_ip = connect_ip

    def connect(self) -> None:
        sock = socket.create_connection((self._connect_ip, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _probe_health_via_doh(
    url: str,
    headers: dict[str, str],
    timeout: float,
) -> tuple[int, dict[str, Any] | None, str | None] | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return None
    ip = _doh_lookup_ipv4(parsed.hostname, timeout=min(3.0, timeout))
    if not ip:
        return None
    path = f"{parsed.path.rstrip('/')}/api/health"
    conn = _PinnedHTTPSConnection(ip, parsed.hostname, port=parsed.port or 443, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Host": parsed.netloc, **headers})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        data = json.loads(body) if resp.status == 200 else None
        err = None if resp.status == 200 else f"HTTP Error {resp.status}: {resp.reason}"
        return resp.status, data, err
    except Exception as exc:  # noqa: BLE001
        return 0, None, str(exc)
    finally:
        conn.close()


def probe_health(
    url: str, api_key: str = "", timeout: float = 4.0
) -> tuple[int, dict[str, Any] | None, str | None]:
    headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "ExhibitFlow-Backend-Launcher",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{url.rstrip('/')}/api/health", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data, None
    except urllib.error.HTTPError as exc:
        return exc.code, None, str(exc)
    except Exception as exc:  # noqa: BLE001
        reason = getattr(exc, "reason", None)
        is_dns_err = isinstance(reason, socket.gaierror) or any(
            tok in str(exc).lower()
            for tok in ("name or service not known", "temporary failure in name resolution", "nodename nor servname")
        )
        if is_dns_err:
            doh_res = _probe_health_via_doh(url, headers, timeout)
            if doh_res is not None:
                return doh_res
        return 0, None, str(exc)


def verify_health_contract(
    base_url: str, api_key: str, timeout: float = 4.0
) -> tuple[bool, str]:
    """Verify /api/health returns ok:true and enforces auth when api_key is set."""
    code, data, err = probe_health(base_url, api_key="", timeout=timeout)
    if code != 200 or not isinstance(data, dict) or data.get("ok") is not True:
        return False, f"HTTP {code} ({err or 'invalid /api/health response'})"

    if api_key:
        if not data.get("auth_required") or data.get("authenticated") is not False:
            return False, "Auth enabled but unauthenticated /api/health did not report auth_required=true, authenticated=false"
        if "gpu" in data:
            return False, "Unauthenticated /api/health leaked gpu metadata"

        acode, adata, aerr = probe_health(base_url, api_key=api_key, timeout=timeout)
        if acode != 200 or not isinstance(adata, dict) or adata.get("authenticated") is not True:
            return False, f"Authenticated /api/health failed (HTTP {acode}: {aerr})"
    return True, "ok"


def wait_for_readiness(
    base_url: str,
    api_key: str,
    timeout_s: float = 30.0,
    interval_s: float = 1.0,
    proc: subprocess.Popen[Any] | None = None,
) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    last_reason = "Timed out"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False, f"Process exited prematurely with code {proc.returncode}"
        ok, reason = verify_health_contract(base_url, api_key, timeout=3.0)
        if ok:
            return True, "ok"
        last_reason = reason
        time.sleep(interval_s)
    return False, last_reason


def print_banner(
    *,
    local_url: str,
    public_url: str | None,
    api_key: str,
    auto_key: bool,
    data_dir: Path,
    tunnel_mode: str,
    log_file: Path,
    ready: bool,
    fail_reason: str = "",
) -> None:
    print(flush=True)
    print("=" * 72, flush=True)
    print("  ExhibitFlow CPU Backend", flush=True)
    print(f"  Local URL          : {local_url}", flush=True)
    if public_url:
        print(f"  Public HTTPS URL   : {public_url}", flush=True)
    print(f"  Tunnel Mode        : {tunnel_mode}", flush=True)
    if api_key:
        tag = " (auto-generated)" if auto_key else " (configured)"
        print(f"  Backend Access Key : {api_key}{tag}", flush=True)
        print(
            "  Note               : Nhập URL + Backend Access Key vào Settings trên Web (tách biệt với X-GPU-Token).",
            flush=True,
        )
    else:
        print("  Backend Access Key : DISABLED (--no-auth)", flush=True)
    print(f"  DATA_DIR           : {data_dir}", flush=True)
    print(f"  Log File           : {log_file}", flush=True)
    if ready:
        print("  STATUS: READY (SẴN SÀNG)", flush=True)
    else:
        print(f"  STATUS: NOT READY ({fail_reason})", flush=True)
    print("=" * 72, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Launch ExhibitFlow CPU Backend with optional Cloudflare Tunnel"
    )
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or "8000"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR") or "./backend_data")
    ap.add_argument("--api-key", default=None, help="Backend Access Key (BACKEND_API_KEY)")
    ap.add_argument("--no-auth", action="store_true", help="Disable Backend Access Key auth")
    ap.add_argument(
        "--tunnel",
        choices=("quick", "named", "none"),
        default="quick",
        help="Cloudflare Tunnel mode (default: quick)",
    )
    ap.add_argument("--no-tunnel", action="store_true", help="Alias for --tunnel none")
    ap.add_argument(
        "--tunnel-token",
        default=os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", ""),
        help="Cloudflare Zero Trust tunnel token (for --tunnel named)",
    )
    ap.add_argument(
        "--public-url",
        default=os.environ.get("PUBLIC_BACKEND_URL", ""),
        help="Public HTTPS URL of named tunnel (for --tunnel named)",
    )
    ap.add_argument(
        "--cors-origins",
        default=os.environ.get("CORS_ORIGINS", "*"),
        help="Comma-separated CORS origins (default: *)",
    )
    ap.add_argument("--log-file", default=None, help="Uvicorn log file path")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        tunnel_mode = resolve_tunnel_mode(args.tunnel, args.no_tunnel)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr, flush=True)
        return 2

    data_dir = Path(args.data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    log_file = (
        Path(args.log_file).expanduser().resolve()
        if args.log_file
        else (data_dir / "backend.log")
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)

    api_key, auto_key = resolve_api_key(args.api_key, args.no_auth)

    port = args.port
    if port_in_use(port, "127.0.0.1"):
        killed = cleanup_stale_backend(port)
        if killed:
            print(
                f"Cleaned up {len(killed)} stale ExhibitFlow process(es) holding port {port}.",
                flush=True,
            )
    if port_in_use(port, "127.0.0.1"):
        new_port = free_port("127.0.0.1")
        print(
            f"Port {port} is already in use -> switching to port {new_port}",
            flush=True,
        )
        port = new_port

    if tunnel_mode == "named":
        try:
            # Validate named tunnel parameters upfront before starting processes
            build_tunnel_command(
                "named",
                port,
                "cloudflared",
                tunnel_token=args.tunnel_token,
                public_url=args.public_url,
            )
        except ValueError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr, flush=True)
            return 2

    env = dict(os.environ)
    env["DATA_DIR"] = str(data_dir)
    env["BACKEND_API_KEY"] = api_key
    env["CORS_ORIGINS"] = args.cors_origins
    env["PORT"] = str(port)
    if not env.get("WEB_DIR") and (REPO_ROOT / "web").is_dir():
        env["WEB_DIR"] = str(REPO_ROOT / "web")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{BACKEND_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(BACKEND_DIR)
    )

    log_fh = log_file.open("a", encoding="utf-8")
    srv = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            args.host,
            "--port",
            str(port),
            "--log-level",
            "warning",
            "--no-access-log",
        ],
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=(os.name != "nt"),
    )

    tun: subprocess.Popen[str] | None = None
    shutting_down = threading.Event()
    cleaned_up = threading.Event()

    def _cleanup() -> None:
        if cleaned_up.is_set():
            return
        cleaned_up.set()
        shutting_down.set()
        for proc in (tun, srv):
            _stop_proc_tree(proc, wait_s=1.5)
        try:
            log_fh.close()
        except Exception:  # noqa: BLE001
            pass

    atexit.register(_cleanup)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        _cleanup()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)

    local_url = f"http://127.0.0.1:{port}"
    try:
        local_ok, local_reason = wait_for_readiness(
            local_url, api_key, timeout_s=45.0, interval_s=0.3, proc=srv
        )
        if not local_ok:
            print_banner(
                local_url=local_url,
                public_url=None,
                api_key=api_key,
                auto_key=auto_key,
                data_dir=data_dir,
                tunnel_mode=tunnel_mode,
                log_file=log_file,
                ready=False,
                fail_reason=f"Local backend check failed: {local_reason}",
            )
            return 1

        public_url: str | None = None
        if tunnel_mode != "none":
            exe = get_cloudflared(data_dir / "bin")
            if not exe:
                print_banner(
                    local_url=local_url,
                    public_url=None,
                    api_key=api_key,
                    auto_key=auto_key,
                    data_dir=data_dir,
                    tunnel_mode=tunnel_mode,
                    log_file=log_file,
                    ready=False,
                    fail_reason="Could not find or download cloudflared",
                )
                return 1

            tcmd = build_tunnel_command(
                tunnel_mode,
                port,
                exe,
                tunnel_token=args.tunnel_token,
                public_url=args.public_url,
            )
            tun = subprocess.Popen(
                tcmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=(os.name != "nt"),
            )

            if tunnel_mode == "quick":
                tun_logs: list[str] = []
                public_url = wait_quick_tunnel_url(tun, timeout=45.0, error_out=tun_logs)
                if not public_url:
                    tail = tun_logs[-1] if tun_logs else ""
                    if "429" in tail or "Tunnelstore" in tail:
                        reason = (
                            f"Cloudflare Quick Tunnel rate-limited ({tail}). "
                            "Wait a few minutes for IP cooldown, use --tunnel named, or run locally with --tunnel none."
                        )
                    elif tail:
                        reason = f"Cloudflare Quick Tunnel did not return a public HTTPS URL ({tail})"
                    else:
                        reason = "Cloudflare Quick Tunnel did not return a public HTTPS URL"
                    print_banner(
                        local_url=local_url,
                        public_url=None,
                        api_key=api_key,
                        auto_key=auto_key,
                        data_dir=data_dir,
                        tunnel_mode=tunnel_mode,
                        log_file=log_file,
                        ready=False,
                        fail_reason=reason,
                    )
                    return 1
                host = urllib.parse.urlparse(public_url).hostname or ""
                if host:
                    wait_dns_propagation(host, timeout_s=20.0)
            else:
                public_url = args.public_url.strip().rstrip("/")
                threading.Thread(target=_drain_stream, args=(tun,), daemon=True).start()

            ext_ok, ext_reason = wait_for_readiness(
                public_url, api_key, timeout_s=75.0, interval_s=1.5, proc=tun
            )
            if not ext_ok:
                print_banner(
                    local_url=local_url,
                    public_url=public_url,
                    api_key=api_key,
                    auto_key=auto_key,
                    data_dir=data_dir,
                    tunnel_mode=tunnel_mode,
                    log_file=log_file,
                    ready=False,
                    fail_reason=f"External HTTPS probe failed: {ext_reason}",
                )
                return 1

            def _watch_tunnel() -> None:
                assert tun is not None
                rc = tun.wait()
                if not shutting_down.is_set() and srv.poll() is None:
                    print(
                        f"\nCẢNH BÁO: Cloudflare Tunnel đã ngắt kết nối! (exit code {rc})",
                        flush=True,
                    )

            threading.Thread(target=_watch_tunnel, daemon=True).start()

        print_banner(
            local_url=local_url,
            public_url=public_url,
            api_key=api_key,
            auto_key=auto_key,
            data_dir=data_dir,
            tunnel_mode=tunnel_mode,
            log_file=log_file,
            ready=True,
        )

        try:
            return srv.wait()
        except KeyboardInterrupt:
            return 0
    finally:
        _cleanup()
        try:
            signal.signal(signal.SIGTERM, prev_sigterm)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
