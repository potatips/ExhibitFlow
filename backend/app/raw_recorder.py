"""CPU-only continuous raw RTSP/RTMP fragmented MP4 recorder for GPU-enabled jobs."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import signal
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

from .artifacts.base import ArtifactStore
from .preview_recorder import drain_stderr_bg, mask_stream_url, terminate_subprocess

RAW_STREAM_SCHEMES = {"rtsp", "rtsps", "rtmp", "rtmps"}


def is_recordable_stream(source: str | None) -> bool:
    """Return True when source is an RTSP/RTMP stream URL suitable for raw recording."""
    src = (source or "").strip()
    if not src:
        return False
    return (urlparse(src).scheme or "").lower() in RAW_STREAM_SCHEMES


def build_raw_ffmpeg_cmd(
    ffmpeg_exe: str,
    src: str,
    out_frag_path: Path,
    *,
    transport: str | None = "tcp",
    transcode: bool = False,
) -> list[str]:
    """Build an ffmpeg command that writes a continuous fragmented MP4 to disk."""
    cmd = [ffmpeg_exe, "-hide_banner", "-loglevel", "error"]
    if transport:
        cmd += ["-rtsp_transport", transport]
    cmd += [
        "-probesize",
        "131072",
        "-analyzeduration",
        "300000",
        "-i",
        src,
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
    ]
    if transcode:
        cmd += [
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ]
    else:
        cmd += ["-c:v", "copy"]
    cmd += [
        "-f",
        "mp4",
        "-movflags",
        "frag_keyframe+empty_moov+default_base_moof",
        "-y",
        str(out_frag_path),
    ]
    return cmd


class RawRecordingSession:
    """Active background raw RTSP recording bound to a job_id."""

    def __init__(
        self,
        job_id: str,
        source: str,
        work_dir: Path,
        tmp_dir: tempfile.TemporaryDirectory[str] | None,
        ffmpeg_exe: str,
    ) -> None:
        self.job_id = job_id
        self.source = source
        self.work_dir = work_dir
        self.tmp_dir = tmp_dir
        self.frag_path = work_dir / "raw_live.mp4"
        self.final_path = work_dir / "raw_final.mp4"
        self.ffmpeg_exe = ffmpeg_exe
        self.proc: asyncio.subprocess.Process | None = None
        self.stderr_task: asyncio.Task[None] | None = None
        self.finalized = False
        self.lock = asyncio.Lock()


class RawRecordingManager:
    """Manages continuous raw RTSP fragmented-MP4 recording alongside GPU jobs."""

    def __init__(self, *, artifacts: ArtifactStore) -> None:
        self.artifacts = artifacts
        self.sessions: dict[str, RawRecordingSession] = {}

    def has_session(self, job_id: str) -> bool:
        return job_id in self.sessions

    async def _try_launch(
        self,
        ffmpeg_exe: str,
        source: str,
        frag_path: Path,
        *,
        transport: str | None,
        transcode: bool,
        probe_s: float = 4.0,
    ) -> asyncio.subprocess.Process | None:
        with contextlib.suppress(OSError):
            if frag_path.exists():
                frag_path.unlink()
        cmd = build_raw_ffmpeg_cmd(
            ffmpeg_exe, source, frag_path, transport=transport, transcode=transcode
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        deadline = time.monotonic() + probe_s
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                break
            if frag_path.is_file() and frag_path.stat().st_size > 0:
                return proc
            await asyncio.sleep(0.2)
        if proc.returncode is None and frag_path.is_file() and frag_path.stat().st_size > 0:
            return proc
        await terminate_subprocess(proc)
        return None

    async def start(self, job_id: str, source: str) -> bool:
        """Start continuous raw recording for an RTSP/RTMP job; never raises on camera errors."""
        if job_id in self.sessions or not is_recordable_stream(source):
            return False
        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe:
            return False

        src = source.strip()
        scheme = (urlparse(src).scheme or "").lower()
        local_root = getattr(self.artifacts, "root", None)
        tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if local_root is not None:
            work_dir = Path(local_root) / "jobs" / job_id
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            tmp_dir = tempfile.TemporaryDirectory(prefix=f"ef_raw_{job_id}_")
            work_dir = Path(tmp_dir.name)

        session = RawRecordingSession(
            job_id=job_id,
            source=src,
            work_dir=work_dir,
            tmp_dir=tmp_dir,
            ffmpeg_exe=ffmpeg_exe,
        )
        attempts: list[tuple[str | None, bool]] = (
            [("tcp", False), ("udp", False), ("tcp", True)]
            if scheme in ("rtsp", "rtsps")
            else [(None, False), (None, True)]
        )
        try:
            proc: asyncio.subprocess.Process | None = None
            for tr, transcode in attempts:
                proc = await self._try_launch(
                    ffmpeg_exe,
                    src,
                    session.frag_path,
                    transport=tr,
                    transcode=transcode,
                )
                if proc is not None:
                    break
            if proc is None:
                if tmp_dir is not None:
                    tmp_dir.cleanup()
                return False
            session.proc = proc
            session.stderr_task = drain_stderr_bg(proc)
            self.sessions[job_id] = session
            return True
        except Exception:  # noqa: BLE001
            if tmp_dir is not None:
                with contextlib.suppress(Exception):
                    tmp_dir.cleanup()
            return False

    async def _stop_ffmpeg(self, proc: asyncio.subprocess.Process | None) -> None:
        if proc is None:
            return
        if proc.returncode is None and proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.write(b"q\n")
                await proc.stdin.drain()
                proc.stdin.close()
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=4.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.send_signal(signal.SIGINT)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    await terminate_subprocess(proc)

    async def stop_and_finalize(self, job_id: str) -> str | None:
        """Stop ffmpeg cleanly and store jobs/<job_id>/raw.mp4; always preserves recorded video."""
        session = self.sessions.get(job_id)
        if session is None:
            raw_key = f"jobs/{job_id}/raw.mp4"
            return raw_key if self.artifacts.exists(raw_key) else None

        async with session.lock:
            if session.finalized:
                raw_key = f"jobs/{job_id}/raw.mp4"
                return raw_key if self.artifacts.exists(raw_key) else None
            session.finalized = True
            try:
                await self._stop_ffmpeg(session.proc)
                if session.stderr_task is not None and not session.stderr_task.done():
                    session.stderr_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await session.stderr_task

                if not session.frag_path.is_file() or session.frag_path.stat().st_size == 0:
                    return None

                out_src = session.frag_path
                remux = await asyncio.create_subprocess_exec(
                    session.ffmpeg_exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(session.frag_path),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(session.final_path),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    await asyncio.wait_for(remux.communicate(), timeout=20.0)
                except asyncio.TimeoutError:
                    await terminate_subprocess(remux)
                if session.final_path.is_file() and session.final_path.stat().st_size > 0:
                    out_src = session.final_path

                raw_key = f"jobs/{job_id}/raw.mp4"
                self.artifacts.put_file(raw_key, out_src, content_type="video/mp4")
                with contextlib.suppress(OSError):
                    if session.frag_path.is_file():
                        session.frag_path.unlink()
                with contextlib.suppress(OSError):
                    if session.final_path.is_file():
                        session.final_path.unlink()
                return raw_key
            finally:
                self.sessions.pop(job_id, None)
                if session.tmp_dir is not None:
                    with contextlib.suppress(Exception):
                        session.tmp_dir.cleanup()

    async def close_all(self) -> None:
        for jid in list(self.sessions):
            with contextlib.suppress(Exception):
                await self.stop_and_finalize(jid)
