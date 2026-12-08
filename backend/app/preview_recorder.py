"""CPU-only camera preview streaming and MP4 recording without GPU Worker."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shutil
import signal
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import HTTPException

from .artifacts.base import ArtifactStore
from .gpu_client import GPUClient
from .sse import EventBroker
from .store.base import StateStore

ALLOWED_PREVIEW_SCHEMES = {"rtsp", "rtsps", "rtmp", "rtmps", "http", "https"}


def mask_stream_url(url: str) -> str:
    """Mask embedded credentials in stream URLs before logging or returning errors."""
    return re.sub(r"://([^:@/\s]+):([^@/\s]+)@", r"://\1:***@", url or "")


def mjpeg_part(jpg: bytes) -> bytes:
    """Format a single JPEG frame as an MJPEG multipart chunk."""
    return (
        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        + str(len(jpg)).encode("ascii")
        + b"\r\n\r\n"
        + jpg
        + b"\r\n"
    )


def extract_latest_jpeg(buf: bytearray) -> bytes | None:
    """Consume all complete JPEGs currently in buf and return only the newest one."""
    latest: bytes | None = None
    while True:
        soi = buf.find(b"\xff\xd8")
        if soi < 0:
            buf.clear()
            break
        if soi > 0:
            del buf[:soi]
        eoi = buf.find(b"\xff\xd9", 2)
        if eoi < 0:
            break
        latest = bytes(buf[: eoi + 2])
        del buf[: eoi + 2]
    return latest


def extract_all_jpegs(buf: bytearray) -> list[bytes]:
    """Consume and return all complete JPEG frames currently buffered in buf."""
    frames: list[bytes] = []
    while True:
        soi = buf.find(b"\xff\xd8")
        if soi < 0:
            buf.clear()
            break
        if soi > 0:
            del buf[:soi]
        eoi = buf.find(b"\xff\xd9", 2)
        if eoi < 0:
            break
        frames.append(bytes(buf[: eoi + 2]))
        del buf[: eoi + 2]
    return frames


async def terminate_subprocess(proc: asyncio.subprocess.Process) -> None:
    """Terminate a subprocess gracefully, falling back to kill if unresponsive."""
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()


def drain_stderr_bg(proc: asyncio.subprocess.Process) -> asyncio.Task[None]:
    """Continuously drain subprocess stderr in the background to prevent pipe stalls."""

    async def _drain() -> None:
        if proc.stderr is None:
            return
        with contextlib.suppress(asyncio.CancelledError, Exception):
            while True:
                chunk = await proc.stderr.read(4096)
                if not chunk:
                    break

    return asyncio.create_task(_drain())


async def read_first_jpeg(
    proc: asyncio.subprocess.Process,
    buf: bytearray,
    timeout_s: float = 8.0,
) -> bytes | None:
    """Read stdout from an ffmpeg MJPEG pipe until the first complete JPEG frame."""
    assert proc.stdout is not None
    deadline = time.monotonic() + timeout_s
    while True:
        soi = buf.find(b"\xff\xd8")
        if soi >= 0:
            if soi > 0:
                del buf[:soi]
            eoi = buf.find(b"\xff\xd9", 2)
            if eoi >= 0:
                jpg = bytes(buf[: eoi + 2])
                del buf[: eoi + 2]
                return jpg
        else:
            buf.clear()
        rem = deadline - time.monotonic()
        if rem <= 0:
            return None
        try:
            chunk = await asyncio.wait_for(proc.stdout.read(8192), timeout=rem)
        except asyncio.TimeoutError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)


class LatestFrameSlot:
    """Single-slot latest-frame handoff so slow transports drop stale frames."""

    def __init__(self) -> None:
        self.latest: bytes | None = None
        self.seq: int = 0
        self.done: bool = False
        self.error: str = ""
        self.ev: asyncio.Event = asyncio.Event()

    def put(self, jpg: bytes) -> None:
        self.latest = jpg
        self.seq += 1
        self.ev.set()

    def finish(self, error: str = "") -> None:
        self.done = True
        if error:
            self.error = error
        self.ev.set()

    async def wait_next(
        self, last_seq: int, timeout: float = 15.0
    ) -> tuple[bytes | None, int, bool]:
        deadline = time.monotonic() + timeout
        while self.seq == last_seq and not self.done:
            self.ev.clear()
            if self.seq != last_seq or self.done:
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None, last_seq, self.done
            try:
                await asyncio.wait_for(self.ev.wait(), timeout=rem)
            except asyncio.TimeoutError:
                return None, last_seq, self.done
        return self.latest, self.seq, self.done


def _build_dual_preview_ffmpeg_cmd(
    ffmpeg_exe: str,
    src: str,
    transport: str | None,
    rec_frag_path: Path,
) -> list[str]:
    """Build an ffmpeg command that outputs both MJPEG preview (stdout) and frag MP4."""
    cmd = [ffmpeg_exe, "-hide_banner", "-loglevel", "error"]
    if transport:
        cmd += ["-rtsp_transport", transport]
    cmd += [
        "-probesize",
        "131072",
        "-analyzeduration",
        "300000",
        "-flags",
        "low_delay",
        "-flush_packets",
        "1",
        "-i",
        src,
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        "scale='min(720,iw)':-2",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-q:v",
        "8",
        "pipe:1",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2,setpts=PTS-STARTPTS",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "mp4",
        "-movflags",
        "frag_keyframe+empty_moov+default_base_moof",
        "-y",
        str(rec_frag_path),
    ]
    return cmd


def _build_mjpeg_encoder_cmd(ffmpeg_exe: str, rec_frag_path: Path) -> list[str]:
    """Build an ffmpeg command that encodes piped MJPEG frames into a fragmented MP4."""
    return [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-use_wallclock_as_timestamps",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-i",
        "pipe:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2,setpts=PTS-STARTPTS",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-vsync",
        "vfr",
        "-f",
        "mp4",
        "-movflags",
        "frag_keyframe+empty_moov+default_base_moof",
        "-y",
        str(rec_frag_path),
    ]


class PreviewRecordingSession:
    """Active GPU-off preview stream and MP4 recorder bound to a job_id."""

    def __init__(
        self,
        job_id: str,
        source: str,
        name: str,
        tmp_dir: tempfile.TemporaryDirectory[str],
        ffmpeg_exe: str | None,
    ) -> None:
        self.job_id = job_id
        self.source = source
        self.name = name
        self.tmp_dir = tmp_dir
        self.tmp_path = Path(tmp_dir.name)
        self.frag_path = self.tmp_path / "recording_frag.mp4"
        self.final_path = self.tmp_path / "live.mp4"
        self.ffmpeg_exe = ffmpeg_exe
        self.slot = LatestFrameSlot()
        self.proc: asyncio.subprocess.Process | None = None
        self.encoder_proc: asyncio.subprocess.Process | None = None
        self.reader_task: asyncio.Task[None] | None = None
        self.stderr_task: asyncio.Task[None] | None = None
        self.encoder_stderr_task: asyncio.Task[None] | None = None
        self.watchdog_task: asyncio.Task[None] | None = None
        self.subscribers = 0
        self.had_subscriber = False
        self.last_detached_at: float | None = None
        self.created_at = time.monotonic()
        self.started_at = time.monotonic()
        self.frames_seen = 0
        self.stop_requested = False
        self.finalized = False
        self.lock = asyncio.Lock()

    def attach(self) -> None:
        self.subscribers += 1
        self.had_subscriber = True
        self.last_detached_at = None

    def detach(self) -> None:
        self.subscribers = max(0, self.subscribers - 1)
        if self.subscribers == 0:
            self.last_detached_at = time.monotonic()


class PreviewRecordingManager:
    """Manages active GPU-off preview+recording sessions and finalizes MP4 artifacts."""

    def __init__(
        self,
        *,
        store: StateStore,
        artifacts: ArtifactStore,
        gpu: GPUClient,
        broker: EventBroker,
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.gpu = gpu
        self.broker = broker
        self.sessions: dict[str, PreviewRecordingSession] = {}

    def has_session(self, job_id: str) -> bool:
        return job_id in self.sessions

    def get_session(self, job_id: str) -> PreviewRecordingSession | None:
        return self.sessions.get(job_id)

    def _publish_job(self, job_id: str, record: dict[str, Any], *, terminal: bool = False) -> None:
        payload = dict(record)
        payload.setdefault("queue_position", None)
        self.broker.publish("global", "job_update", payload)
        self.broker.publish(f"job:{job_id}", "status", payload)
        if terminal:
            self.broker.publish(f"job:{job_id}", "done", payload)

    async def _probe_video(self, video_path: Path, elapsed_s: float, frames_seen: int) -> dict[str, Any]:
        width, height = 1280, 720
        fps = 25.0
        duration_s = max(0.1, round(elapsed_s, 3))
        n_frames = max(1, int(frames_seen))
        ffprobe_exe = shutil.which("ffprobe")
        if ffprobe_exe and video_path.is_file():
            proc = await asyncio.create_subprocess_exec(
                ffprobe_exe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_packets,duration",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=8.0)
                if proc.returncode == 0 and out:
                    info = json.loads(out.decode("utf-8", "replace"))
                    streams = info.get("streams") or []
                    fmt = info.get("format") or {}
                    if streams:
                        s0 = streams[0]
                        if s0.get("width"):
                            width = int(s0["width"])
                        if s0.get("height"):
                            height = int(s0["height"])
                        rate_raw = s0.get("avg_frame_rate") or s0.get("r_frame_rate") or ""
                        if "/" in str(rate_raw):
                            num, den = str(rate_raw).split("/", 1)
                            if float(den) > 0 and float(num) > 0:
                                parsed_fps = float(num) / float(den)
                                if 1.0 <= parsed_fps <= 120.0:
                                    fps = round(parsed_fps, 3)
                        dur_raw = s0.get("duration") or fmt.get("duration")
                        if dur_raw is not None:
                            parsed_dur = float(dur_raw)
                            if parsed_dur > 0:
                                duration_s = round(parsed_dur, 3)
                        pkt_raw = s0.get("nb_read_packets")
                        if pkt_raw is not None and int(pkt_raw) > 0:
                            n_frames = int(pkt_raw)
                        else:
                            n_frames = max(1, round(duration_s * fps))
            except Exception:  # noqa: BLE001
                pass
        if n_frames > 0 and duration_s > 0:
            # Ensure fromResult's n_frames / fps matches actual duration cleanly
            fps = round(max(1.0, min(120.0, n_frames / duration_s)), 3)
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "n_frames": n_frames,
            "duration_s": duration_s,
        }

    async def start_session(self, source: str, name: str = "") -> PreviewRecordingSession:
        src = (source or "").strip()
        if not src:
            raise HTTPException(400, "Missing camera source URL for preview")

        parsed = urlparse(src)
        scheme = (parsed.scheme or "").lower()
        if scheme not in ALLOWED_PREVIEW_SCHEMES and not self.gpu.base_url:
            raise HTTPException(400, "Preview URL must use rtsp://, rtmp://, or http(s)://")

        ffmpeg_exe = shutil.which("ffmpeg")
        if not ffmpeg_exe and not self.gpu.base_url:
            raise HTTPException(
                503,
                "ffmpeg is not installed on backend and GPU Worker is not configured",
            )

        job_id = uuid.uuid4().hex[:12]
        job_name = (name or "").strip() or (Path(parsed.path or src).name or src[:60])
        tmp_dir = tempfile.TemporaryDirectory(prefix=f"ef_rec_{job_id}_")
        session = PreviewRecordingSession(
            job_id=job_id,
            source=src,
            name=job_name,
            tmp_dir=tmp_dir,
            ffmpeg_exe=ffmpeg_exe,
        )

        last_err = ""
        try:
            proc: asyncio.subprocess.Process | None = None
            first_jpg: bytes | None = None
            buf = bytearray()

            if ffmpeg_exe and scheme in ALLOWED_PREVIEW_SCHEMES:
                transports: list[str | None] = (
                    ["udp", "tcp"] if scheme in ("rtsp", "rtsps") else [None]
                )
                for tr in transports:
                    cmd = _build_dual_preview_ffmpeg_cmd(ffmpeg_exe, src, tr, session.frag_path)
                    cand = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    buf = bytearray()
                    first_jpg = await read_first_jpeg(cand, buf, timeout_s=6.0)
                    if first_jpg:
                        proc = cand
                        break
                    await terminate_subprocess(cand)
                    stderr_txt = ""
                    if cand.stderr is not None:
                        with contextlib.suppress(Exception):
                            raw_err = await asyncio.wait_for(cand.stderr.read(4096), timeout=1.0)
                            stderr_txt = mask_stream_url(raw_err.decode("utf-8", "replace").strip())
                    last_err = (
                        " ".join(stderr_txt.splitlines())[:280]
                        if stderr_txt
                        else f"Timed out or no frames received from {mask_stream_url(src)}"
                    )
                    low = last_err.lower()
                    if any(
                        tok in low
                        for tok in (
                            "401",
                            "unauthorized",
                            "connection refused",
                            "name or service not known",
                            "no route to host",
                        )
                    ):
                        break

            if proc is not None and first_jpg is not None:
                session.proc = proc
                session.started_at = time.monotonic()
                session.frames_seen = 1
                session.slot.put(first_jpg)
                session.stderr_task = drain_stderr_bg(proc)
                session.reader_task = asyncio.create_task(
                    self._pump_ffmpeg_stdout(session, proc, buf)
                )
            elif self.gpu.base_url:
                try:
                    it = self.gpu.stream_preview_mjpeg(src).__aiter__()
                    first_chunk = await asyncio.wait_for(it.__anext__(), timeout=12.0)
                except StopAsyncIteration as exc:
                    raise HTTPException(
                        502,
                        f"Cannot open camera preview ({mask_stream_url(src)}): {last_err or 'GPU Worker returned empty preview stream'}",
                    ) from exc
                except Exception as exc:  # noqa: BLE001
                    raise HTTPException(
                        502,
                        f"Cannot open camera preview ({mask_stream_url(src)}): {last_err or exc}",
                    ) from exc

                gbuf = bytearray(first_chunk)
                init_frames = extract_all_jpegs(gbuf)
                if init_frames:
                    session.frames_seen = len(init_frames)
                    session.slot.put(init_frames[-1])
                if ffmpeg_exe:
                    enc = await asyncio.create_subprocess_exec(
                        *_build_mjpeg_encoder_cmd(ffmpeg_exe, session.frag_path),
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    session.encoder_proc = enc
                    session.encoder_stderr_task = drain_stderr_bg(enc)
                    if enc.stdin is not None and init_frames:
                        for jf in init_frames:
                            enc.stdin.write(jf)
                        await enc.stdin.drain()
                session.started_at = time.monotonic()
                session.reader_task = asyncio.create_task(
                    self._pump_gpu_mjpeg(session, it, gbuf)
                )
            else:
                raise HTTPException(
                    502,
                    f"Cannot open camera preview ({mask_stream_url(src)}): {last_err or 'connection failed'}",
                )
        except Exception:
            await self._cleanup_session_procs(session)
            with contextlib.suppress(Exception):
                tmp_dir.cleanup()
            raise

        now = time.time()
        record = {
            "job_id": job_id,
            "job_type": "single",
            "status": "running",
            "stage": 1,
            "stages": ["Connect camera", "Record stream (GPU Off)", "Save video"],
            "progress": 0.0,
            "key": job_id,
            "error": None,
            "name": job_name,
            "source": src,
            "upload_key": None,
            "options": {"realtime": True, "camera": True, "gpu": False, "record_only": True},
            "realtime": True,
            "artifacts_synced": False,
            "n_alerts": 0,
            "summary": {
                "n_people_tracks": 0,
                "n_events": 0,
                "n_alerts": 0,
                "alerts_by_behavior": {},
            },
            "site_id": None,
            "cameras": None,
            "log": ["Recording camera stream (GPU Off)…"],
            "created_at": now,
            "finished_at": None,
        }
        self.store.create_job(record)
        self.sessions[job_id] = session
        session.watchdog_task = asyncio.create_task(self._watchdog(session))
        self._publish_job(job_id, record)
        return session

    async def _pump_ffmpeg_stdout(
        self,
        session: PreviewRecordingSession,
        proc: asyncio.subprocess.Process,
        buf: bytearray,
    ) -> None:
        assert proc.stdout is not None
        try:
            while True:
                if session.stop_requested:
                    # Keep draining stdout until EOF so ffmpeg never stalls on a full pipe while flushing MP4.
                    chunk = await proc.stdout.read(8192)
                    if not chunk:
                        break
                    continue
                try:
                    chunk = await asyncio.wait_for(proc.stdout.read(8192), timeout=15.0)
                except asyncio.TimeoutError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                jpg = extract_latest_jpeg(buf)
                if jpg is not None:
                    session.frames_seen += 1
                    session.slot.put(jpg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            session.slot.finish(str(exc))
            return
        finally:
            session.slot.finish()
            if not session.stop_requested and not session.finalized:
                asyncio.create_task(self.finish_session(session.job_id, cancel=False))

    async def _pump_gpu_mjpeg(
        self,
        session: PreviewRecordingSession,
        gpu_iter: Any,
        gbuf: bytearray,
    ) -> None:
        try:
            async for chunk in gpu_iter:
                if session.stop_requested:
                    break
                gbuf.extend(chunk)
                frames = extract_all_jpegs(gbuf)
                if frames:
                    session.frames_seen += len(frames)
                    session.slot.put(frames[-1])
                    if session.encoder_proc is not None and session.encoder_proc.stdin is not None:
                        try:
                            for jf in frames:
                                session.encoder_proc.stdin.write(jf)
                            await session.encoder_proc.stdin.drain()
                        except (BrokenPipeError, ConnectionResetError):
                            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            session.slot.finish(str(exc))
            return
        finally:
            session.slot.finish()
            if not session.stop_requested and not session.finalized:
                asyncio.create_task(self.finish_session(session.job_id, cancel=False))

    async def _watchdog(self, session: PreviewRecordingSession) -> None:
        """Auto-finalize if all viewers disconnect and do not reconnect within grace window."""
        with contextlib.suppress(asyncio.CancelledError):
            while not session.finalized and not session.stop_requested:
                await asyncio.sleep(1.0)
                now = time.monotonic()
                if not session.had_subscriber and (now - session.created_at) > 20.0:
                    await self.finish_session(session.job_id, cancel=False)
                    return
                if (
                    session.had_subscriber
                    and session.subscribers == 0
                    and session.last_detached_at is not None
                    and (now - session.last_detached_at) > 8.0
                ):
                    await self.finish_session(session.job_id, cancel=False)
                    return

    async def _stop_dual_ffmpeg(self, session: PreviewRecordingSession) -> None:
        proc = session.proc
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

    async def _stop_mjpeg_encoder(self, session: PreviewRecordingSession) -> None:
        enc = session.encoder_proc
        if enc is None:
            return
        if enc.stdin is not None:
            with contextlib.suppress(Exception):
                enc.stdin.close()
        if enc.returncode is None:
            try:
                await asyncio.wait_for(enc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                await terminate_subprocess(enc)

    async def _cleanup_session_procs(self, session: PreviewRecordingSession) -> None:
        session.stop_requested = True
        session.slot.finish()
        if session.reader_task is not None and not session.reader_task.done():
            session.reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await session.reader_task
        if session.proc is not None:
            await terminate_subprocess(session.proc)
        if session.encoder_proc is not None:
            await terminate_subprocess(session.encoder_proc)
        for task in (session.stderr_task, session.encoder_stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def finish_session(self, job_id: str, *, cancel: bool = False) -> dict[str, Any] | None:
        session = self.sessions.get(job_id)
        if session is None:
            return self.store.get_job(job_id)

        async with session.lock:
            if session.finalized:
                return self.store.get_job(job_id)
            session.finalized = True
            session.stop_requested = True
            session.slot.finish()

            cur_task = asyncio.current_task()
            if (
                session.watchdog_task is not None
                and session.watchdog_task is not cur_task
                and not session.watchdog_task.done()
            ):
                session.watchdog_task.cancel()

            try:
                if cancel:
                    await self._cleanup_session_procs(session)
                    updated = self.store.update_job(
                        job_id,
                        status="cancelled",
                        finished_at=time.time(),
                        log=["Recording cancelled."],
                    )
                    if updated:
                        self._publish_job(job_id, updated, terminal=True)
                    return updated

                syncing = self.store.update_job(
                    job_id,
                    status="syncing",
                    stage=2,
                    progress=90.0,
                    log=["Stopping camera stream and finalizing MP4…"],
                )
                if syncing:
                    self._publish_job(job_id, syncing)

                if session.proc is not None:
                    await self._stop_dual_ffmpeg(session)
                    if session.reader_task is not None and not session.reader_task.done():
                        try:
                            await asyncio.wait_for(session.reader_task, timeout=2.0)
                        except asyncio.TimeoutError:
                            session.reader_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                await session.reader_task
                elif session.encoder_proc is not None:
                    if session.reader_task is not None and not session.reader_task.done():
                        session.reader_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await session.reader_task
                    await self._stop_mjpeg_encoder(session)
                else:
                    if session.reader_task is not None and not session.reader_task.done():
                        session.reader_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await session.reader_task

                for task in (session.stderr_task, session.encoder_stderr_task):
                    if task is not None and not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task

                elapsed_s = max(0.1, time.monotonic() - session.started_at)
                out_mp4: Path | None = None
                if session.frag_path.is_file() and session.frag_path.stat().st_size > 0:
                    if session.ffmpeg_exe:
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
                            await asyncio.wait_for(remux.communicate(), timeout=15.0)
                        except asyncio.TimeoutError:
                            await terminate_subprocess(remux)
                        if (
                            session.final_path.is_file()
                            and session.final_path.stat().st_size > 0
                        ):
                            out_mp4 = session.final_path
                    if out_mp4 is None:
                        out_mp4 = session.frag_path

                if out_mp4 is None:
                    msg = (
                        "ffmpeg is not installed on backend; cannot save recorded video"
                        if not session.ffmpeg_exe
                        else "No video frames were recorded from camera"
                    )
                    updated = self.store.update_job(
                        job_id,
                        status="error",
                        error=msg,
                        finished_at=time.time(),
                        log=[msg],
                    )
                    if updated:
                        self._publish_job(job_id, updated, terminal=True)
                    return updated

                meta = await self._probe_video(out_mp4, elapsed_s, session.frames_seen)
                self.artifacts.put_file(
                    f"jobs/{job_id}/live.mp4",
                    out_mp4,
                    content_type="video/mp4",
                )
                summary = {
                    "n_people_tracks": 0,
                    "n_events": 0,
                    "n_alerts": 0,
                    "alerts_by_behavior": {},
                }
                result_obj = {
                    "schema_version": "1.0",
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "gpu_enabled": False,
                    "record_only": True,
                    "video": {
                        "key": job_id,
                        "name": session.name,
                        "fps": meta["fps"],
                        "n_frames": meta["n_frames"],
                        "width": meta["width"],
                        "height": meta["height"],
                        "duration_s": meta["duration_s"],
                    },
                    "artifacts": [],
                    "events": [],
                    "alerts": [],
                    "summary": summary,
                }
                self.artifacts.put_bytes(
                    f"jobs/{job_id}/result.json",
                    json.dumps(result_obj, ensure_ascii=False).encode("utf-8"),
                    content_type="application/json",
                )
                updated = self.store.update_job(
                    job_id,
                    status="done",
                    stage=3,
                    progress=100.0,
                    artifacts_synced=True,
                    n_alerts=0,
                    summary=summary,
                    finished_at=time.time(),
                    log=[f"Recording saved ({meta['duration_s']:.1f}s, GPU Off)."],
                )
                if updated:
                    self._publish_job(job_id, updated, terminal=True)
                return updated
            finally:
                self.sessions.pop(job_id, None)
                with contextlib.suppress(Exception):
                    session.tmp_dir.cleanup()

    async def close_all(self) -> None:
        for job_id in list(self.sessions):
            with contextlib.suppress(Exception):
                await self.finish_session(job_id, cancel=True)
