"""Vá backend Depth-Anything / SegFormer của repo multicam-2d-floorplan-tracker để mô hình và tensor luôn cùng thiết bị.

Repo gốc luôn đưa ảnh lên `cuda` (trong DepthAnythingV2.image2tensor) nhưng chỉ đưa model lên `mps`/`cpu`
=> RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same.
Vá nằm ở đây vì external/ được clone mới trên máy GPU, không sửa trực tiếp được.
"""
import sys


def resolve_floorplan_device(preferred=None):
    import torch
    if preferred and str(preferred).strip().lower() == 'cpu':
        return 'cpu'
    if torch.cuda.is_available():
        return str(preferred) if preferred and str(preferred).startswith('cuda') else 'cuda'
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        return 'mps'
    return 'cpu'


def _to_device(model, device):
    import torch
    try:
        return model.to(device)
    except RuntimeError as e:                      # hết VRAM -> chạy CPU
        if 'out of memory' not in str(e).lower() or device == 'cpu':
            raise
        torch.cuda.empty_cache()
        return model.to('cpu')


def patch_structural_backends(preferred_device=None):
    import torch
    dev = resolve_floorplan_device(preferred_device)
    import src.semantics as _sem
    import src.structure as _st

    _st.MetricDepthBackend._ef_device = dev
    _sem.SemanticBackend._ef_device = dev

    if not getattr(_st.MetricDepthBackend.infer, '_ef_patched', False):
        orig_depth = _st.MetricDepthBackend.infer

        def depth_infer(self, image, name):
            if self.model is None:
                sys.path.insert(0, str(self.vendor))
                from depth_anything_v2.dpt import DepthAnythingV2
                if not getattr(DepthAnythingV2.image2tensor, '_ef_patched', False):
                    orig_i2t = DepthAnythingV2.image2tensor

                    def image2tensor(net, raw_image, input_size=518):
                        img, hw = orig_i2t(net, raw_image, input_size)
                        return img.to(next(net.parameters()).device), hw
                    image2tensor._ef_patched = True
                    DepthAnythingV2.image2tensor = image2tensor
                m = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=20)
                m.load_state_dict(torch.load(self.checkpoint, map_location='cpu', weights_only=True))
                self.model = _to_device(m, type(self)._ef_device).eval()
            try:
                return orig_depth(self, image, name)
            except RuntimeError as e:
                if 'out of memory' in str(e).lower() and type(self)._ef_device != 'cpu':
                    torch.cuda.empty_cache()
                    self.model.to('cpu')
                    return orig_depth(self, image, name)
                raise
        depth_infer._ef_patched = True
        _st.MetricDepthBackend.infer = depth_infer

    if not getattr(_sem.SemanticBackend.infer, '_ef_patched', False):
        orig_sem = _sem.SemanticBackend.infer

        def sem_infer(self, image, name):
            if self.model is None:
                from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
                self.processor = SegformerImageProcessor.from_pretrained(self.model_path, local_files_only=True)
                m = SegformerForSemanticSegmentation.from_pretrained(self.model_path, local_files_only=True).eval()
                self.model = _to_device(m, type(self)._ef_device)
                self.device = next(self.model.parameters()).device.type
            return orig_sem(self, image, name)
        sem_infer._ef_patched = True
        _sem.SemanticBackend.infer = sem_infer
    return dev


def _project_pts(matrix, pts):
    import numpy as np

    arr = np.asarray(pts, dtype=float).reshape(-1, 2)
    if not len(arr):
        return np.zeros((0, 2), dtype=float)
    mat = np.asarray(matrix, dtype=float)
    hom = np.c_[arr, np.ones(len(arr))] @ mat.T
    return hom[:, :2] / hom[:, 2:3]


def render_clean_floorplan(cfg):
    """Vẽ lại mặt bằng 2D chỉ giữ sàn, tường và cửa, bỏ toàn bộ chữ chú thích/thước đo."""
    import cv2
    import numpy as np
    try:
        from src.geometry import project
    except ImportError:
        project = _project_pts

    width, height = cfg['canvas_size']
    matrix = cfg['T_map_to_canvas']
    image = np.full((height, width, 3), (249, 248, 244), np.uint8)
    ink = (58, 57, 45)
    for i, room in enumerate(cfg.get('rooms', [])):
        polygon = np.rint(project(matrix, room['polygon'])).astype('int32')
        cv2.fillPoly(image, [polygon], [(237, 231, 216), (225, 237, 229), (238, 226, 235)][i % 3])
    for room in cfg.get('rooms', []):
        doors = {d['id']: d for d in room.get('doors', [])}
        for wall in room.get('walls', []):
            a, b = np.asarray(wall['start']), np.asarray(wall['end'])
            vec = (b - a) / max(wall['length_m'], 1e-8)
            if wall.get('kind') == 'open_scene_limit':
                for dist in np.arange(0, wall['length_m'], 0.25):
                    pts = np.int32(project(matrix, [a + vec * dist, a + vec * min(dist + 0.13, wall['length_m'])]))
                    cv2.line(image, tuple(pts[0]), tuple(pts[1]), (150, 140, 120), 2, cv2.LINE_AA)
                continue
            intervals = sorted([(doors[d]['offset_m'], doors[d]['offset_m'] + doors[d]['width_m']) for d in wall.get('openings', [])])
            cursor = 0.0
            for start, end in intervals + [(wall['length_m'], wall['length_m'])]:
                if start > cursor:
                    pts = np.rint(project(matrix, [a + vec * cursor, a + vec * start])).astype(int)
                    cv2.line(image, tuple(pts[0]), tuple(pts[1]), ink, 8, cv2.LINE_AA)
                cursor = max(cursor, end)
            for door_id in wall.get('openings', []):
                door = doors[door_id]
                if door.get('connected_room') and room['id'] > door['connected_room']:
                    continue
                hinge = np.array(door['start'])
                normal = -np.array(wall['outward_normal'])
                closed = np.array(door['end']) - hinge
                swing = normal * door['width_m']
                pts = np.rint(project(matrix, [hinge, hinge + swing])).astype(int)
                cv2.line(image, tuple(pts[0]), tuple(pts[1]), ink, 2, cv2.LINE_AA)
                arc = [hinge + closed * np.cos(ang) + swing * np.sin(ang) for ang in np.linspace(0, np.pi / 2, 25)]
                cv2.polylines(image, [np.int32(project(matrix, arc))], False, (135, 128, 110), 1, cv2.LINE_AA)
    return image
