"""Map-aware Pose Gate: chiếu footprint hiện vật lên mặt bằng phòng chữ nhật và đo khoảng cách sàn (mét)."""
import math
from typing import Any, Optional

import numpy as np

from .art_match import room_point
from .calibration import fit_to_video, floor_mapper


def _valid_room_bounds(room_bounds: Any) -> Optional[tuple[float, float, float, float]]:
    if not isinstance(room_bounds, (list, tuple)) or len(room_bounds) < 4:
        return None
    try:
        vals = [float(v) for v in room_bounds[:4]]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    x0, y0, x1, y1 = min(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[0], vals[2]), max(vals[1], vals[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


class FloorPoseGate:
    """Chiếu footprint hiện vật (tranh tường hoặc bệ sàn) và chân người xuống mặt bằng phòng (mét)."""

    def __init__(
        self,
        spec: dict[str, Any],
        room_bounds: Any,
        work_wh: tuple[int, int],
        floor_elevation: Any = None,
        margin_m: float = 1.5,
        bottom_edge_frac: float = 0.96,
    ):
        if not isinstance(spec, dict):
            raise ValueError('spec hiệu chuẩn phải là dict')
        for k in ('K', 'R_world_to_camera', 't_world_to_camera'):
            if k not in spec or spec[k] is None:
                raise ValueError(f'spec hiệu chuẩn thiếu {k}')
        rb = _valid_room_bounds(room_bounds)
        if rb is None:
            raise ValueError('room_bounds không hợp lệ')
        w, h = int(work_wh[0]), int(work_wh[1])
        if w <= 0 or h <= 0:
            raise ValueError('work_wh phải dương')
        self.work_w = w
        self.work_h = h
        self.room_bounds = rb
        self.margin_m = float(margin_m)
        self.bottom_edge_frac = float(bottom_edge_frac)
        self.spec_work = fit_to_video(spec, self.work_w, self.work_h)
        self.to_floor = floor_mapper(self.spec_work, floor_elevation=floor_elevation)

    def _in_expanded_room(self, x: float, y: float) -> bool:
        rx0, ry0, rx1, ry1 = self.room_bounds
        m = self.margin_m
        return (rx0 - m) <= x <= (rx1 + m) and (ry0 - m) <= y <= (ry1 + m)

    @staticmethod
    def _artifact_box(artifact: dict[str, Any], mask: Optional[np.ndarray]) -> Optional[tuple[float, float, float, float]]:
        bx = artifact.get('box') if isinstance(artifact, dict) else None
        if bx is not None and len(bx) >= 4:
            x1, y1, x2, y2 = [float(v) for v in bx[:4]]
            if all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if mask is not None:
            mk = np.asarray(mask, dtype=bool)
            if mk.any():
                ys, xs = np.nonzero(mk)
                return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        return None

    def artifact_footprint(self, artifact: dict[str, Any], mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Tính các điểm footprint (N, 2) trên mặt bằng sàn (mét) cho 1 hiện vật."""
        box = self._artifact_box(artifact, mask)
        if box is None:
            return None
        x1, y1, x2, y2 = box
        bw = max(x2 - x1, 1.0)
        xs = (x1 + 0.1 * bw, 0.5 * (x1 + x2), x2 - 0.1 * bw)
        pts: list[list[float]] = []

        if bool(artifact.get('pedestal')):
            mk = np.asarray(mask, dtype=bool) if mask is not None else None
            mh, mw = mk.shape[:2] if mk is not None else (0, 0)
            half_col = max(2, int(round(0.08 * bw)))
            sample_uv = []
            for ux in xs:
                uy = y2
                if mk is not None and mh > 0 and mw > 0:
                    cx = int(round(ux))
                    c0 = max(0, cx - half_col)
                    c1 = min(mw, cx + half_col + 1)
                    if c1 > c0:
                        ys_col = np.nonzero(mk[:, c0:c1])[0]
                        if len(ys_col):
                            uy = float(ys_col.max())
                sample_uv.append([float(ux), float(uy)])
            projected = self.to_floor(sample_uv)
            for xy in projected:
                if np.isfinite(xy).all():
                    px, py = float(xy[0]), float(xy[1])
                    if self._in_expanded_room(px, py):
                        pts.append([px, py])
            if not pts:
                p = room_point(self.spec_work, 0.5 * (x1 + x2), 0.5 * (y1 + y2), self.room_bounds)
                if p is not None and np.isfinite(p[:2]).all():
                    pts.append([float(p[0]), float(p[1])])
        else:
            cy = 0.5 * (y1 + y2)
            for ux in xs:
                p = room_point(self.spec_work, ux, cy, self.room_bounds)
                if p is not None and np.isfinite(p[:2]).all():
                    pts.append([float(p[0]), float(p[1])])

        if not pts:
            return None
        return np.asarray(pts, dtype=np.float64)

    def build_footprints(
        self,
        artifacts: Optional[list[dict[str, Any]]],
        masks: Optional[dict[int, np.ndarray]] = None,
    ) -> dict[int, Optional[np.ndarray]]:
        """Tính trước footprint sàn cho toàn bộ hiện vật trong cảnh."""
        mk_map = masks or {}
        out: dict[int, Optional[np.ndarray]] = {}
        for a in artifacts or []:
            if 'id' not in a:
                continue
            aid = int(a['id'])
            out[aid] = self.artifact_footprint(a, mk_map.get(aid))
        return out

    def project_foot(self, box: Any) -> Optional[tuple[float, float]]:
        """Chiếu điểm chân người ((x1+x2)/2, y2) xuống mặt sàn (mét). Trả None để fail-open nếu không an toàn."""
        if box is None or len(box) < 4:
            return None
        x1, _, x2, y2 = [float(v) for v in box[:4]]
        if not (math.isfinite(x1) and math.isfinite(x2) and math.isfinite(y2)):
            return None
        if y2 >= self.bottom_edge_frac * self.work_h:
            return None
        xy = self.to_floor([[0.5 * (x1 + x2), y2]])[0]
        if not np.isfinite(xy).all():
            return None
        px, py = float(xy[0]), float(xy[1])
        if not self._in_expanded_room(px, py):
            return None
        return (px, py)

    @staticmethod
    def point_to_footprint_dist_m(px: float, py: float, footprint: Optional[np.ndarray]) -> Optional[float]:
        """Khoảng cách Euclid ngắn nhất (mét) từ (px, py) tới polyline footprint. Trả None nếu thiếu footprint."""
        if footprint is None:
            return None
        pts = np.asarray(footprint, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return None
        if len(pts) == 1:
            return float(math.hypot(px - float(pts[0, 0]), py - float(pts[0, 1])))
        best = float('inf')
        for i in range(len(pts) - 1):
            ax, ay = float(pts[i, 0]), float(pts[i, 1])
            bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            if l2 <= 1e-12:
                d = math.hypot(px - ax, py - ay)
            else:
                t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
                d = math.hypot(px - (ax + t * vx), py - (ay + t * vy))
            if d < best:
                best = d
        return float(best)


def build_floor_pose_gate(calibration: Any, work_wh: tuple[int, int]) -> Optional[FloorPoseGate]:
    """Khởi tạo FloorPoseGate từ bundle calibration; trả None nếu thiếu dữ liệu hoặc lỗi cấu hình."""
    if not isinstance(calibration, dict):
        return None
    spec = calibration.get('spec')
    rb = calibration.get('room_bounds')
    if not spec or not rb:
        return None
    fe = calibration.get('floor_elevation') or (spec.get('floor_elevation') if isinstance(spec, dict) else None)
    try:
        return FloorPoseGate(spec, rb, work_wh, floor_elevation=fe)
    except Exception as exc:  # noqa: BLE001
        print(f'  [pose-gate] bỏ qua Map Pose Gate ({type(exc).__name__}: {exc})', flush=True)
        return None
