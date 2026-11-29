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
