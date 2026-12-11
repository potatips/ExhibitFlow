"""Segment hiện vật (Grounding-DINO + SAM) 1 lần / cảnh trước pipeline, cache theo video."""
from .common import *  # noqa: F401,F403


def _fix_mmgdino_decoder_heads(model, model_id):
    """Khôi phục decoder heads không share của MM-Grounding-DINO."""
    import glob
    from safetensors import safe_open
    from huggingface_hub import snapshot_download
    cfg = model.config
    if cfg.model_type != 'mm-grounding-dino' or (cfg.decoder_bbox_embed_share and cfg.decoder_cls_embed_share):
        return
    model.bbox_embed = torch.nn.ModuleList(copy.deepcopy(m) for m in model.bbox_embed)
    model.class_embed = torch.nn.ModuleList(copy.deepcopy(m) for m in model.class_embed)
    model.model.decoder.bbox_embed = model.bbox_embed
    model.model.decoder.class_embed = model.class_embed
    ckpt_dir = model_id if Path(model_id).is_dir() else snapshot_download(model_id, allow_patterns=['*.safetensors'])
    pattern = re.compile(r'^(?:model\.decoder\.)?(bbox_embed|class_embed)\.(\d+)\.(.+)$')
    weights = {}
    for path in glob.glob(str(Path(ckpt_dir) / '*.safetensors')):
        with safe_open(path, framework='pt') as f:
            for k in f.keys():
                m = pattern.match(k)
                if m:
                    name, idx, rest = m.groups()
                    weights[f'{name}.{idx}.{rest}'] = f.get_tensor(k)
    if not weights:
        raise RuntimeError('MM-Grounding-DINO checkpoint không có decoder head weights để khôi phục.')
    result = model.load_state_dict(weights, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f'Unexpected MM-Grounding-DINO head keys: {result.unexpected_keys[:5]}')


def _overlapping_masks(mask, kept, thr):
    area = mask.sum()
    return [kid for kid, km in kept if (mask & km).sum() / max(min(area, km.sum()), 1) >= thr]


def duplicate_mask_of(mask, kept, thr):
    hits = _overlapping_masks(mask, kept, thr)
    return hits[0] if hits else None


def artifact_is_person(mask, box, person_boxes, sample_frames, tracks, ref_idx):
    area = max(int(mask.sum()), 1)
    for pb in person_boxes:
        x1, y1, x2, y2 = int(max(0, pb[0])), int(max(0, pb[1])), int(math.ceil(pb[2])), int(math.ceil(pb[3]))
        inside = mask[y1:y2, x1:x2].sum() / area
        if inside >= CFG['artifact_max_person_overlap'] and box_iou(box, pb) >= CFG['artifact_min_person_iou']:
            return f'trung_bbox_nguoi(inside={inside:.2f})'
    if CFG.get('artifact_max_motion') is None or len(sample_frames) < 2:
        return None
    ref = cv2.cvtColor(sample_frames[ref_idx], cv2.COLOR_BGR2GRAY).astype(np.float32)
    changes = []
    for f, img in sample_frames.items():
        if f == ref_idx:
            continue
        m = mask.copy()
        for rec in tracks.get(f, []):
            bx = rec['box']
            if box_iou(bx, box) >= CFG['artifact_min_person_iou']:
                continue
            m[max(0, int(bx[1])):int(math.ceil(bx[3])), max(0, int(bx[0])):int(math.ceil(bx[2]))] = False
        if m.sum() < 0.3 * area:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        changes.append(float((np.abs(g - ref)[m] > 25).mean()))
    if changes and float(np.median(changes)) > CFG['artifact_max_motion']:
        return f'di_chuyen(median_change={np.median(changes):.2f})'
    return None


def _pedestal_words():
    return set(SEGMENTATION_CFG['pedestal_phrases']) | set(SEGMENTATION_CFG.get('fallback_pedestal_phrases', []))


def _is_pedestal(label):
    return any(w in str(label) for w in _pedestal_words())


def _is_sculpture(label):
    return any(w in str(label) for w in SEGMENTATION_CFG['sculpture_phrases'])


def _is_background_label(label):
    """True nếu nhãn chỉ gồm các từ nền (wall, floor, ceiling...) chứ không phải hiện vật."""
    tokens = re.findall(r'[a-z]+', str(label or '').strip().lower())
    if not tokens:
        return True
    bg = set(SEGMENTATION_CFG.get('background_labels') or ())
    return all(tok in bg for tok in tokens)


def _is_border_sliver(box, W, H, cfg=None):
    """True nếu box chạm sát mép ảnh và quá mảnh hoặc tỷ lệ cạnh quá dài (ví dụ mép rèm/khung cửa ở biên)."""
    if box is None or W <= 0 or H <= 0:
        return False
    c = cfg or SEGMENTATION_CFG
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(x2 - x1, 1e-3)
    bh = max(y2 - y1, 1e-3)
    margin = float(c.get('border_margin_px', 2.0))
    touches_lr = (x1 <= margin) or (x2 >= W - margin)
    touches_tb = (y1 <= margin) or (y2 >= H - margin)
    if not (touches_lr or touches_tb):
        return False
    min_side_frac = float(c.get('border_min_side_frac', 0.025))
    max_aspect = float(c.get('border_max_aspect', 4.5))
    aspect = max(bw / bh, bh / bw)
    return (
        (touches_lr and bw < min_side_frac * W)
        or (touches_tb and bh < min_side_frac * H)
        or (aspect > max_aspect)
    )


def _is_painting(label):
    phrases = list(SEGMENTATION_CFG['painting_phrases']) + ['wall art', 'artwork on wall', 'poster']
    return any(w in str(label) for w in phrases)


def _box_contains(outer, inner, tol_frac=0.05):
    ox1, oy1, ox2, oy2 = outer
    ix1, iy1, ix2, iy2 = inner
    pad_x = max(2.0, tol_frac * (ox2 - ox1))
    pad_y = max(2.0, tol_frac * (oy2 - oy1))
    return ix1 >= ox1 - pad_x and iy1 >= oy1 - pad_y and ix2 <= ox2 + pad_x and iy2 <= oy2 + pad_y


def _should_replace_nested_3d(mask, box, label, overlaps, art_by_id, mask_by_id, thr):
    """Chỉ thay thế khi mask tranh lớn hơn bao trùm hoàn toàn các mask 3D giả (statue/sculpture/bust) nằm lọt bên trong nó."""
    if not overlaps or not _is_painting(label):
        return False
    m_area = int(mask.sum())
    for kid in overlaps:
        ka = art_by_id.get(kid)
        km = mask_by_id.get(kid)
        if ka is None or km is None or not _is_sculpture(ka['label']):
            return False
        k_area = int(km.sum())
        if m_area <= k_area or (mask & km).sum() / max(k_area, 1) < thr or not _box_contains(box, ka['box']):
            return False
    return True


def _is_3d(label):
    words = set(SEGMENTATION_CFG['sculpture_phrases']) | _pedestal_words() | set(SEGMENTATION_CFG.get('fallback_object_phrases', []))
    return any(w in str(label) for w in words)


def merge_standalone_pedestals(artifacts, masks):
    for p in [a for a in artifacts if _is_pedestal(a['label'])]:
        pm = masks[p['id']]
        px1, py1, px2, py2 = p['box']
        ph = py2 - py1
        best = None
        for a in artifacts:
            if a is p or _is_pedestal(a['label']) or a['id'] not in masks:
                continue
            cover = (pm & masks[a['id']]).sum() / max(pm.sum(), 1)
            ax1, ay1, ax2, ay2 = a['box']
            sits_on = (px1 <= (ax1 + ax2) / 2 <= px2 and py1 - 0.15 * ph <= ay2 <= py1 + 0.25 * ph
                       and (ax2 - ax1) <= (px2 - px1))
            if cover >= SEGMENTATION_CFG['pedestal_cover_merge'] or sits_on:
                if best is None or cover > best[0]:
                    best = (cover, a)
        if best is None:
            continue
        a = best[1]
        mk = masks[a['id']] | pm
        ys, xs = np.nonzero(mk)
        masks[a['id']] = mk
        a.update(box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], pedestal=True)
        artifacts.remove(p)
        masks.pop(p['id'])


@register('segmenter', 'gdino_sam')
class GroundingDinoSAM:
    def __init__(self, dino='openmmlab-community/mm_grounding_dino_large_all', sam='sam2.1_b.pt', device=GPU_B,
                 fp16=True, dino_size='auto', staged='auto', **_):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from ultralytics import SAM
        self.device, self.fp16 = device, bool(fp16 and 'cuda' in str(device))
        self.staged = self._resolve_staged(staged, device)
        self.dino_size = self._resolve_size(dino_size, device)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(dino)
        _fix_mmgdino_decoder_heads(model, dino)
        model = model.half() if self.fp16 else model
        self.dino = (model if self.staged else model.to(device)).eval()
        self.processor = AutoProcessor.from_pretrained(dino)
        self.sam_path = str(resolve_weight(sam))
        self.sam = None if self.staged else SAM(self.sam_path)
        self.lock = threading.Lock()

    @staticmethod
    def _resolve_staged(staged, device):
        if staged != 'auto':
            return bool(staged)
        try:
            if 'cuda' in str(device) and torch.cuda.get_device_properties(torch.device(device)).total_memory < 8 * 2**30:
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def _resolve_size(size, device):
        """Kích thước ảnh vào Grounding-DINO. None = mặc định của model (800x1333, cần > 5.6 GB VRAM).
        'auto' = mặc định, trừ khi GPU < 8 GB thì thu nhỏ (cạnh ngắn 512) để không hết VRAM. Hoặc dict(shortest_edge=, longest_edge=)."""
        if size != 'auto':
            return size or None
        try:
            if 'cuda' in str(device) and torch.cuda.get_device_properties(torch.device(device)).total_memory < 8 * 2**30:
                print('  [segmenter] GPU < 8 GB: thu nhỏ ảnh vào Grounding-DINO (cạnh ngắn 512) để không hết VRAM '
                      "(đặt segmenter dino_size=None để dùng kích thước gốc)")
                return dict(shortest_edge=512, longest_edge=853)
        except Exception:
            pass
        return None

    def _offload_sam(self):
        if self.sam is not None:
            if getattr(self.sam, 'model', None) is not None:
                try:
                    self.sam.model.to('cpu')
                except Exception:
                    pass
            if self.staged:
                self.sam = None
                free_gpu()

    def _offload_dino(self):
        if self.dino is not None:
            try:
                self.dino.to('cpu')
            except Exception:
                pass
            free_gpu()

    def warmup(self):
        if self.staged:
            return
        img = np.zeros((540, 960, 3), np.uint8)
        self.detect(img, ['statue'], 0.3, 0.25)
        self.sam_box(img, [100, 100, 300, 300])

    def _detect_once(self, rgb, phrases, thr, text_thr, size):
        inputs = self.processor(images=rgb, text=' '.join(f'{p}.' for p in phrases), return_tensors='pt',
                                **(dict(size=size) if size else {})).to(self.device)
        with torch.inference_mode():
            if self.fp16:
                inputs['pixel_values'] = inputs['pixel_values'].half()
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = self.dino(**inputs)
            else:
                outputs = self.dino(**inputs)
        post = self.processor.post_process_grounded_object_detection
        box_kw = 'box_threshold' if 'box_threshold' in inspect.signature(post).parameters else 'threshold'
        res = post(outputs, inputs.input_ids, **{box_kw: thr}, text_threshold=text_thr, target_sizes=[rgb.shape[:2]])[0]
        labels = [str(x) for x in res.get('text_labels', res['labels'])]
        boxes = res['boxes'].cpu().numpy().tolist()
        scores = res['scores'].float().cpu().numpy()
        del outputs, inputs
        return boxes, labels, scores

    def detect(self, rgb, phrases, thr, text_thr):
        if self.staged:
            self._offload_sam()
            self.dino.to(self.device)
        try:
            try:
                return self._detect_once(rgb, phrases, thr, text_thr, self.dino_size)
            except torch.OutOfMemoryError:
                free_gpu()
                fallback_size = dict(shortest_edge=448, longest_edge=768)
                if self.dino_size == fallback_size:
                    raise
                print('  [segmenter] DINO OOM -> thử lại với kích thước nhỏ hơn (448x768)', flush=True)
                self.dino_size = fallback_size
                return self._detect_once(rgb, phrases, thr, text_thr, fallback_size)
        finally:
            if self.staged:
                self._offload_dino()

    def _sam(self, rgb, **kw):
        if self.staged:
            self._offload_dino()
            if self.sam is None:
                from ultralytics import SAM
                self.sam = SAM(self.sam_path)
        res = self.sam.predict(rgb, verbose=False, device=self.device, **kw)[0]
        if res.masks is None or len(res.masks.data) == 0:
            return None
        return res.masks.data[0].cpu().numpy().astype(bool)

    def sam_box(self, rgb, box):
        return self._sam(rgb, bboxes=[box])

    @staticmethod
    def _resize_crop_mask(crop_mask, crop_box, out_wh):
        cx1, cy1, cx2, cy2, src_w, src_h = crop_box
        out_w, out_h = int(out_wh[0]), int(out_wh[1])
        sx = out_w / float(max(1, src_w))
        sy = out_h / float(max(1, src_h))
        dx1 = max(0, int(round(cx1 * sx)))
        dy1 = max(0, int(round(cy1 * sy)))
        dx2 = min(out_w, int(round(cx2 * sx)))
        dy2 = min(out_h, int(round(cy2 * sy)))
        full = np.zeros((out_h, out_w), dtype=bool)
        dw, dh = dx2 - dx1, dy2 - dy1
        if dw <= 0 or dh <= 0:
            return full
        m_u8 = (crop_mask.astype(np.uint8) * 255)
        if m_u8.shape[1] != dw or m_u8.shape[0] != dh:
            m_u8 = cv2.resize(m_u8, (dw, dh), interpolation=cv2.INTER_AREA)
        full[dy1:dy2, dx1:dx2] = m_u8 > 127
        return full

    def sam_box_hires(self, rgb_work, box_work, native_rgb=None):
        """Run SAM on a padded native-res crop when the box is small in work-space."""
        H, W = rgb_work.shape[:2]
        bw = float(box_work[2]) - float(box_work[0])
        bh = float(box_work[3]) - float(box_work[1])
        if native_rgb is None or (bw >= 140.0 and bh >= 140.0):
            return self.sam_box(rgb_work, box_work)
        NH, NW = native_rgb.shape[:2]
        if NW <= W and NH <= H:
            return self.sam_box(rgb_work, box_work)
        sx, sy = NW / float(W), NH / float(H)
        nx1, ny1, nx2, ny2 = box_work[0] * sx, box_work[1] * sy, box_work[2] * sx, box_work[3] * sy
        pad = max(1.0 * max(nx2 - nx1, ny2 - ny1), 120.0)
        cx1 = max(0, int(math.floor(nx1 - pad)))
        cy1 = max(0, int(math.floor(ny1 - pad)))
        cx2 = min(NW, int(math.ceil(nx2 + pad)))
        cy2 = min(NH, int(math.ceil(ny2 + pad)))
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            return self.sam_box(rgb_work, box_work)
        crop = native_rgb[cy1:cy2, cx1:cx2]
        local_box = [nx1 - cx1, ny1 - cy1, nx2 - cx1, ny2 - cy1]
        cm = self._sam(crop, bboxes=[local_box])
        if cm is None:
            return self.sam_box(rgb_work, box_work)
        return self._resize_crop_mask(cm, (cx1, cy1, cx2, cy2, NW, NH), (W, H))

    def sam_point_hires(self, rgb_work, point_xy_work, native_rgb=None):
        """Run SAM from a point click using a hi-res crop, falling back to full-frame or tighter crop."""
        H, W = rgb_work.shape[:2]
        px, py = float(point_xy_work[0]), float(point_xy_work[1])
        src = native_rgb if (native_rgb is not None and native_rgb.shape[1] > 0 and native_rgb.shape[0] > 0) else rgb_work
        SH, SW = src.shape[:2]
        sx, sy = SW / float(W), SH / float(H)
        npx, npy = px * sx, py * sy

        def _run_crop(win_w, win_h):
            hw, hh = win_w * 0.5, win_h * 0.5
            cx1 = max(0, int(math.floor(npx - hw)))
            cy1 = max(0, int(math.floor(npy - hh)))
            cx2 = min(SW, int(math.ceil(npx + hw)))
            cy2 = min(SH, int(math.ceil(npy + hh)))
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                return None, None
            crop = src[cy1:cy2, cx1:cx2]
            cm = self._sam(crop, points=[[npx - cx1, npy - cy1]], labels=[1])
            if cm is None:
                return None, None
            return cm, (cx1, cy1, cx2, cy2, SW, SH)

        cm, cbox = _run_crop(min(SW, 640), min(SH, 480))
        if cm is not None and cbox is not None:
            cx1, cy1, cx2, cy2, _, _ = cbox
            touches = (
                (cx1 > 0 and cm[:, 0].any())
                + (cx2 < SW and cm[:, -1].any())
                + (cy1 > 0 and cm[0, :].any())
                + (cy2 < SH and cm[-1, :].any())
            )
            mk = self._resize_crop_mask(cm, cbox, (W, H))
            if touches >= 2:
                full_mk = self._sam(rgb_work, points=[[px, py]], labels=[1])
                if full_mk is not None and 0 < int(full_mk.sum()) <= 0.35 * W * H:
                    return full_mk
            if int(mk.sum()) > 0.35 * W * H:
                cm2, cbox2 = _run_crop(min(SW, 320), min(SH, 240))
                if cm2 is not None and cbox2 is not None:
                    mk2 = self._resize_crop_mask(cm2, cbox2, (W, H))
                    if 0 < int(mk2.sum()) <= 0.35 * W * H:
                        return mk2
            if mk.any():
                return mk
        return self._sam(rgb_work, points=[[px, py]], labels=[1])

    def _detect_tiled(self, native_rgb, work_wh, C):
        """Run Grounding-DINO on overlapping native-res tiles to catch small/distant wall paintings."""
        NH, NW = native_rgb.shape[:2]
        W, H = int(work_wh[0]), int(work_wh[1])
        grid = C.get('tile_grid', (2, 2))
        cols, rows = max(1, int(grid[0])), max(1, int(grid[1]))
        overlap = float(C.get('tile_overlap', 0.20))
        phrases = list(C.get('tile_phrases') or C['painting_phrases'])
        thr = float(C.get('tile_thr', 0.22))
        text_thr = float(C.get('tile_text_thr', 0.20))
        max_frac = float(C.get('tile_max_box_area_frac', 0.12))

        tile_w = int(math.ceil(NW / (cols - overlap * (cols - 1)))) if cols > 1 else NW
        tile_h = int(math.ceil(NH / (rows - overlap * (rows - 1)))) if rows > 1 else NH
        step_x = max(1, int(round((NW - tile_w) / max(1, cols - 1)))) if cols > 1 else 0
        step_y = max(1, int(round((NH - tile_h) / max(1, rows - 1)))) if rows > 1 else 0

        sx_to_work, sy_to_work = W / float(NW), H / float(NH)
        cands = []
        for r in range(rows):
            y1 = min(NH - tile_h, r * step_y) if rows > 1 else 0
            y2 = min(NH, y1 + tile_h)
            for c in range(cols):
                x1 = min(NW - tile_w, c * step_x) if cols > 1 else 0
                x2 = min(NW, x1 + tile_w)
                tile = native_rgb[y1:y2, x1:x2]
                t_boxes, t_labels, t_scores = self.detect(tile, phrases, thr, text_thr)
                tw, th = x2 - x1, y2 - y1
                for bx, lb, sc in zip(t_boxes, t_labels, t_scores):
                    label = lb or 'painting'
                    if _is_background_label(label):
                        continue
                    gx1, gy1, gx2, gy2 = bx[0] + x1, bx[1] + y1, bx[2] + x1, bx[3] + y1
                    if (gx2 - gx1) * (gy2 - gy1) > max_frac * NW * NH:
                        continue
                    wb = [gx1 * sx_to_work, gy1 * sy_to_work, gx2 * sx_to_work, gy2 * sy_to_work]
                    if _is_border_sliver(wb, W, H, C):
                        continue
                    clipped = (
                        (x1 > 0 and bx[0] <= 4.0)
                        or (x2 < NW and bx[2] >= tw - 4.0)
                        or (y1 > 0 and bx[1] <= 4.0)
                        or (y2 < NH and bx[3] >= th - 4.0)
                    )
                    cands.append((wb, label, float(sc), clipped))
        if not cands:
            return [], [], np.array([], dtype=np.float32)
        cands.sort(key=lambda item: (not item[3], item[2]), reverse=True)
        kept_b, kept_l, kept_s = [], [], []
        for wb, lb, sc, _clipped in cands:
            if any(box_iou(wb, kb) >= 0.55 for kb in kept_b):
                continue
            kept_b.append(wb)
            kept_l.append(lb)
            kept_s.append(sc)
        return kept_b, kept_l, np.array(kept_s, dtype=np.float32)

    def segment_pedestal(self, rgb, box, mask, person_mask):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        py = y2 + SEGMENTATION_CFG['pedestal_point_frac'] * h
        if py >= rgb.shape[0]:
            return None
        ped = self._sam(rgb, points=[[(x1 + x2) / 2, py]], labels=[1])
        if ped is None:
            return None
        ped = ped & ~mask
        ys, xs = np.nonzero(ped)
        if len(ys) == 0:
            return None
        ok = (ped.sum() <= SEGMENTATION_CFG['pedestal_max_area_ratio'] * max(mask.sum(), 1)
              and ys.min() - y2 <= 0.15 * h and ys.max() > y2 + 0.10 * h and xs.max() - xs.min() <= 2.5 * w
              and (ped & person_mask).sum() / ped.sum() < SEGMENTATION_CFG['pedestal_max_person_frac'])
        return ped if ok else None

    def segment(self, frame, ref_idx, person_boxes, sample_frames, tracks, native_frame=None):
        with self.lock:
            return self._segment(frame, ref_idx, person_boxes, sample_frames, tracks, native_frame=native_frame)

    def _segment(self, frame, ref_idx, person_boxes, sample_frames, tracks, native_frame=None):
        C = SEGMENTATION_CFG
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        native_rgb = None
        if native_frame is not None and native_frame.shape[:2] != (H, W):
            native_rgb = cv2.cvtColor(native_frame, cv2.COLOR_BGR2RGB)
        elif native_frame is not None:
            native_rgb = rgb

        det_rgb = native_rgb if native_rgb is not None else rgb
        boxes, labels, scores = self.detect(det_rgb, C['sculpture_phrases'] + C['painting_phrases'] + C['pedestal_phrases'],
                                            C['full_thr'], C['text_thr'])
        if native_rgb is not None and det_rgb.shape[:2] != (H, W):
            sx, sy = W / float(det_rgb.shape[1]), H / float(det_rgb.shape[0])
            boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]

        if native_rgb is not None and C.get('tile_enabled', False):
            tb, tl, ts = self._detect_tiled(native_rgb, (W, H), C)
            if tb:
                boxes = list(boxes) + tb
                labels = list(labels) + tl
                scores = np.concatenate([np.asarray(scores, dtype=np.float32), ts]) if len(scores) else ts

        person_mask = np.zeros(rgb.shape[:2], bool)
        for x1, y1, x2, y2 in person_boxes:
            person_mask[max(0, int(y1)):int(math.ceil(y2)), max(0, int(x1)):int(math.ceil(x2))] = True
        artifacts, masks, kept, person_like = [], {}, [], []

        min_area_px = int(C.get('min_mask_area_px', 120))

        def add_candidates(boxes, labels, scores, id_offset, max_keep=None, max_area=None, fallback=False):
            added = 0
            H, W = rgb.shape[:2]
            for i in np.argsort(-scores).tolist():
                if max_keep is not None and added >= max_keep:
                    break
                box, label = boxes[i], labels[i] or 'object'
                if _is_background_label(label) or _is_border_sliver(box, W, H, C):
                    continue
                if max_area is not None and (box[2] - box[0]) * (box[3] - box[1]) > max_area * W * H:
                    continue
                mask = self.sam_box_hires(rgb, box, native_rgb=native_rgb) if native_rgb is not None else self.sam_box(rgb, box)
                if mask is None or int(mask.sum()) < min_area_px:
                    continue
                if mask.sum() / max(1.0, (box[2] - box[0]) * (box[3] - box[1])) < C['min_mask_fill']:
                    continue
                if max_area is not None and int(mask.sum()) > max_area * W * H:
                    continue
                mys, mxs = np.nonzero(mask)
                if len(mys) == 0 or _is_border_sliver([mxs.min(), mys.min(), mxs.max() + 1, mys.max() + 1], W, H, C):
                    continue
                aid = id_offset + i
                why = artifact_is_person(mask, box, person_boxes, sample_frames, tracks, ref_idx)
                if why is not None:
                    person_like.append(dict(id=aid, label=label, box=box, reason=why))
                    continue
                overlaps = _overlapping_masks(mask, kept, C['mask_overlap'])
                if overlaps:
                    art_by_id = {a['id']: a for a in artifacts}
                    if not _should_replace_nested_3d(mask, box, label, overlaps, art_by_id, masks, C['mask_overlap']):
                        continue
                    drop_ids = set(overlaps)
                    kept[:] = [(kid, km) for kid, km in kept if kid not in drop_ids]
                    artifacts[:] = [a for a in artifacts if a['id'] not in drop_ids]
                    for kid in drop_ids:
                        masks.pop(kid, None)
                    added = max(0, added - len(drop_ids))
                ped = None
                if not fallback and C['pedestal_merge'] and label in set(C['sculpture_phrases']):
                    ped = self.segment_pedestal(rgb, box, mask, person_mask)
                    if ped is not None:
                        mask = mask | ped
                        ys, xs = np.nonzero(mask)
                        box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                kept.append((aid, mask))
                artifacts.append(dict(id=aid, box=box, label=label, score=float(scores[i]), pedestal=ped is not None,
                                      fallback=fallback))
                masks[aid] = mask
                added += 1

        if boxes:
            add_candidates(boxes, labels, scores, 0, max_area=C.get('max_area_frac', 0.25))
        run_fallback = (C.get('fallback_when_empty', True) and not artifacts) or (
            C.get('fallback_when_no_3d', False) and not any(_is_3d(a['label']) for a in artifacts)
        )
        if run_fallback:
            fb_thr = (C.get('fallback_empty_thr', 0.15)
                      if (C.get('fallback_lower_when_empty', True) and not artifacts)
                      else C['fallback_thr'])
            fb = self.detect(rgb, C['fallback_object_phrases'] + C['fallback_pedestal_phrases'],
                             fb_thr, C['fallback_text_thr'])
            if fb[0]:
                add_candidates(*fb, 500, max_keep=C['fallback_max_keep'], max_area=C['fallback_max_area_frac'], fallback=True)
        if C.get('merge_standalone_pedestal'):
            merge_standalone_pedestals(artifacts, masks)
        return artifacts, masks, person_like

    def manual(self, frame, box, aid):
        mask = self.sam_box(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), box)
        if mask is None:
            mask = np.zeros(frame.shape[:2], bool)
            mask[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = True
        return dict(id=aid, box=[float(v) for v in box], label='manual', score=1.0, pedestal=False), mask

    def release(self):
        self.dino = self.sam = self.processor = None


class InteractiveSAM:
    """Lightweight on-demand SAM wrapper for live click/box segmentation (offloads on local 6GB GPUs)."""

    def __init__(self, sam='sam2.1_b.pt', device=GPU_A, offload=False):
        self.sam_path = str(resolve_weight(sam))
        self.device = device
        self.offload = bool(offload)
        self.sam = None
        self.lock = threading.Lock()

    def _ensure_sam(self):
        if self.sam is None:
            from ultralytics import SAM
            self.sam = SAM(self.sam_path)
        return self.sam

    def _run(self, fn):
        with self.lock:
            sam = self._ensure_sam()
            try:
                return fn(sam)
            finally:
                if self.offload and getattr(sam, 'model', None) is not None:
                    try:
                        sam.model.to('cpu')
                    except Exception:
                        pass
                    free_gpu()

    def _sam_predict(self, sam, rgb, **kw):
        res = sam.predict(rgb, verbose=False, device=self.device, **kw)[0]
        if res.masks is None or len(res.masks.data) == 0:
            return None
        return res.masks.data[0].cpu().numpy().astype(bool)

    def segment_point(self, work_bgr, x_norm, y_norm, aid, native_bgr=None):
        h, w = work_bgr.shape[:2]
        px = max(0.0, min(float(w - 1), float(x_norm) * w))
        py = max(0.0, min(float(h - 1), float(y_norm) * h))
        rgb_work = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
        native_rgb = cv2.cvtColor(native_bgr, cv2.COLOR_BGR2RGB) if (native_bgr is not None and native_bgr.shape[:2] != (h, w)) else None

        def _do(sam):
            src = native_rgb if native_rgb is not None else rgb_work
            sh, sw = src.shape[:2]
            sx, sy = sw / float(w), sh / float(h)
            npx, npy = px * sx, py * sy

            def _crop_run(win_w, win_h):
                cx1 = max(0, int(math.floor(npx - win_w * 0.5)))
                cy1 = max(0, int(math.floor(npy - win_h * 0.5)))
                cx2 = min(sw, int(math.ceil(npx + win_w * 0.5)))
                cy2 = min(sh, int(math.ceil(npy + win_h * 0.5)))
                if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                    return None, None
                cm = self._sam_predict(sam, src[cy1:cy2, cx1:cx2], points=[[npx - cx1, npy - cy1]], labels=[1])
                if cm is None:
                    return None, None
                return cm, (cx1, cy1, cx2, cy2, sw, sh)

            cm, cbox = _crop_run(min(sw, 640), min(sh, 480))
            if cm is not None and cbox is not None:
                cx1, cy1, cx2, cy2, _, _ = cbox
                touches = (
                    (cx1 > 0 and cm[:, 0].any())
                    + (cx2 < sw and cm[:, -1].any())
                    + (cy1 > 0 and cm[0, :].any())
                    + (cy2 < sh and cm[-1, :].any())
                )
                mk = GroundingDinoSAM._resize_crop_mask(cm, cbox, (w, h))
                if touches >= 2:
                    full_mk = self._sam_predict(sam, rgb_work, points=[[px, py]], labels=[1])
                    if full_mk is not None and 0 < int(full_mk.sum()) <= 0.35 * w * h:
                        return full_mk
                if int(mk.sum()) > 0.35 * w * h:
                    cm2, cbox2 = _crop_run(min(sw, 320), min(sh, 240))
                    if cm2 is not None and cbox2 is not None:
                        mk2 = GroundingDinoSAM._resize_crop_mask(cm2, cbox2, (w, h))
                        if 0 < int(mk2.sum()) <= 0.35 * w * h:
                            return mk2
                if mk.any():
                    return mk
            return self._sam_predict(sam, rgb_work, points=[[px, py]], labels=[1])

        mask = self._run(_do)
        if mask is None or not mask.any():
            raise RuntimeError('SAM không tách được vùng hiện vật tại điểm vừa bấm.')
        ys, xs = np.nonzero(mask)
        box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        return dict(id=int(aid), box=box, label='manual', score=1.0, pedestal=False, fallback=False), mask

    def segment_box(self, work_bgr, box_norm, aid, native_bgr=None):
        h, w = work_bgr.shape[:2]
        x1 = max(0.0, min(float(w - 1), float(min(box_norm[0], box_norm[2])) * w))
        y1 = max(0.0, min(float(h - 1), float(min(box_norm[1], box_norm[3])) * h))
        x2 = max(x1 + 2.0, min(float(w), float(max(box_norm[0], box_norm[2])) * w))
        y2 = max(y1 + 2.0, min(float(h), float(max(box_norm[1], box_norm[3])) * h))
        rgb_work = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
        native_rgb = cv2.cvtColor(native_bgr, cv2.COLOR_BGR2RGB) if (native_bgr is not None and native_bgr.shape[:2] != (h, w)) else None

        def _do(sam):
            if native_rgb is not None and (x2 - x1 < 140.0 or y2 - y1 < 140.0):
                nh, nw = native_rgb.shape[:2]
                sx, sy = nw / float(w), nh / float(h)
                nx1, ny1, nx2, ny2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
                pad = max(1.0 * max(nx2 - nx1, ny2 - ny1), 120.0)
                cx1, cy1 = max(0, int(math.floor(nx1 - pad))), max(0, int(math.floor(ny1 - pad)))
                cx2, cy2 = min(nw, int(math.ceil(nx2 + pad))), min(nh, int(math.ceil(ny2 + pad)))
                if cx2 - cx1 >= 16 and cy2 - cy1 >= 16:
                    cm = self._sam_predict(sam, native_rgb[cy1:cy2, cx1:cx2], bboxes=[[nx1 - cx1, ny1 - cy1, nx2 - cx1, ny2 - cy1]])
                    if cm is not None and cm.any():
                        return GroundingDinoSAM._resize_crop_mask(cm, (cx1, cy1, cx2, cy2, nw, nh), (w, h))
            return self._sam_predict(sam, rgb_work, bboxes=[[x1, y1, x2, y2]])

        mask = self._run(_do)
        if mask is None or not mask.any():
            mask = np.zeros((h, w), dtype=bool)
            mask[int(y1):int(math.ceil(y2)), int(x1):int(math.ceil(x2))] = True
        ys, xs = np.nonzero(mask)
        box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        return dict(id=int(aid), box=box, label='manual', score=1.0, pedestal=False, fallback=False), mask

    def release(self):
        self.sam = None
        free_gpu()


def draw_artifacts(img, artifacts, masks, alpha=0.30, color=(255, 120, 0)):
    vis = img.copy()
    over = vis.copy()
    for a in artifacts:
        over[masks[a['id']]] = color
    vis = cv2.addWeighted(over, alpha, vis, 1 - alpha, 0)
    for a in artifacts:
        for c in mask_contours(masks[a['id']]):
            cv2.polylines(vis, [c.astype(np.int32)], True, (255, 90, 0), 1)
        put_label(vis, f"{a['id']}:{a['label'][:10]}{'+ped' if a.get('pedestal') else ''}",
                  (int(a['box'][0]), int(a['box'][1])), (200, 70, 0), 0.45)
    return vis


class ArtifactResult:
    """Mask hiện vật của 1 video: tính 1 lần trước pipeline, dùng chung cho mọi lần chạy video đó."""

    def __init__(self, key):
        self.key = key
        self.error = self.review = self.ref_idx = None
        self.artifacts, self.masks, self.contours = [], {}, {}     # gộp mọi cảnh (id duy nhất trong video)
        self.scenes = []                                               # [dict(start, ref_idx, artifacts, masks)]
        self.timing = dict(source=None, seconds=None)


class SegmenterSession:
    """Nạp segmenter lười (chỉ khi có video chưa có cache), dùng cho mọi video, rồi close() để trả VRAM cho VLM."""

    def __init__(self, spec, staged='auto'):
        self.spec, self.staged, self.model = spec, staged, None
        self.load_times = dict(load_s=None, warmup_s=None)

    def get(self):
        if self.model is None:
            spec = dict(self.spec)
            if self.staged != 'auto':
                spec['staged'] = self.staged
            self.model = build('segmenter', spec)
            self.load_times = dict(load_s=self.model.load_s, warmup_s=self.model.warmup_s)
        return self.model

    def close(self):
        if self.model is None:
            return
        if hasattr(self.model, 'release'):
            self.model.release()
        self.model = None
        free_gpu()
        if settings.N_GPU:
            used = ', '.join(f'cuda:{i} {torch.cuda.memory_allocated(i) / 2**30:.2f}GB' for i in range(settings.N_GPU))
            print(f'  [segmenter] đã giải phóng | VRAM còn dùng: {used}')


def cuda_check(where):
    """Lỗi CUDA được báo bất đồng bộ: đồng bộ để lỗi (nếu có) hiện ra đúng chỗ thay vì ở lệnh CUDA kế tiếp."""
    for i in range(settings.N_GPU):
        try:
            torch.cuda.synchronize(i)
        except Exception as e:
            raise RuntimeError(f'Lỗi CUDA trên cuda:{i} sinh ra trong {where}: {e}. CUDA context đã hỏng -> '
                               'phải Restart kernel.') from e


SCENE_ID_STEP = 10000    # id hiện vật của cảnh k = id gốc + k * 10000


def artifact_cache_dir(key, seg_spec, ref_idx, sample_idxs=None):
    refs = [int(i) for i in (sample_idxs if sample_idxs is not None else [ref_idx])]
    tag = spec_tag(dict(
        v=6,
        seg=seg_spec,
        cfg=SEGMENTATION_CFG,
        ref=int(ref_idx),
        refs=refs,
        w=CFG['width'],
        mf=RT.get('seg_multi_frame'),
        cw=RT.get('seg_clean_window_sec', 2.0),
        cm=RT.get('seg_clean_max_candidates', 5),
        iou=RT.get('seg_merge_iou', 0.5),
        mv=RT.get('seg_merge_min_votes', 1),
        kr=RT.get('seg_merge_keep_ref', True),
        mve=RT.get('seg_merge_min_votes_extra', 2),
    ))
    return settings.CACHE / f'{key}_artifacts_{tag}'


def mask_iou(a, b):
    """Tính IoU giữa 2 mask boolean 2D."""
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return inter / union if union > 0 else 0.0


def merge_masks(frame_results, iou_thr=0.5, min_votes=1, keep_ref=True, min_votes_extra=1, ref_frame=None):
    """Hợp nhất (union) mask qua nhiều frame trong 1 cảnh theo IoU >= iou_thr.
    frame_results: list [(frame_idx, artifacts, masks)] hoặc [(artifacts, masks)].
    Khi keep_ref=True: mọi mask ở frame tham chiếu (frame đầu cảnh / ref_frame) luôn được giữ nguyên,
    các frame khác chỉ bổ sung mask mới (IoU < iou_thr với mọi mask đã có) đạt >= min_votes_extra phiếu."""
    if not frame_results:
        return [], {}
    first_item = frame_results[0]
    ref_fidx = int(ref_frame) if ref_frame is not None else (int(first_item[0]) if len(first_item) == 3 else 0)

    candidates = []
    for idx, item in enumerate(frame_results):
        if len(item) == 3:
            fidx, arts, masks = item
        else:
            fidx, (arts, masks) = idx, item
        for a in arts:
            mk = masks.get(a['id'])
            if mk is None or not np.any(mk):
                continue
            candidates.append((int(fidx), dict(a), np.asarray(mk, dtype=bool)))
    if not candidates:
        return [], {}

    clusters = []

    def _add_to_clusters(items, from_ref_flag):
        for fidx, art, mk in items:
            best_cl, best_iou = None, -1.0
            for cl in clusters:
                iou = mask_iou(mk, cl['rep_mask'])
                if iou >= iou_thr and iou > best_iou:
                    best_cl, best_iou = cl, iou
            if best_cl is not None:
                if fidx not in best_cl['frames']:
                    best_cl['members'].append((fidx, art, mk))
                    best_cl['frames'].add(fidx)
            else:
                clusters.append(dict(rep_mask=mk, members=[(fidx, art, mk)], frames={fidx}, from_ref=from_ref_flag))

    if keep_ref:
        ref_cands = sorted(
            [c for c in candidates if c[0] == ref_fidx],
            key=lambda x: (-float(x[1].get('score', 0.0)), int(x[1].get('id', 0))),
        )
        other_cands = sorted(
            [c for c in candidates if c[0] != ref_fidx],
            key=lambda x: (-float(x[1].get('score', 0.0)), x[0], int(x[1].get('id', 0))),
        )
        _add_to_clusters(ref_cands, True)
        _add_to_clusters(other_cands, False)
    else:
        all_cands = sorted(
            candidates,
            key=lambda x: (-float(x[1].get('score', 0.0)), x[0], int(x[1].get('id', 0))),
        )
        _add_to_clusters(all_cands, False)

    min_votes = max(1, int(min_votes))
    min_votes_extra = max(1, int(min_votes_extra))
    kept_clusters = []
    for cl in clusters:
        votes = len(cl['frames'])
        if keep_ref and cl['from_ref']:
            kept_clusters.append(cl)
        else:
            req = min_votes if cl['from_ref'] else max(min_votes, min_votes_extra)
            if votes >= req:
                kept_clusters.append(cl)

    merged_arts, merged_masks = [], {}
    for new_id, cl in enumerate(kept_clusters):
        members = cl['members']
        n = len(members)
        if keep_ref and cl['from_ref']:
            mk = members[0][2].copy()
        elif n >= 3:
            votes_px = np.sum([m.astype(np.int32) for _, _, m in members], axis=0)
            mk = votes_px >= ((n + 1) // 2)
            if not mk.any():
                mk = members[0][2].copy()
        else:
            mk = members[0][2].copy()
        ys, xs = np.nonzero(mk)
        if len(ys) == 0:
            continue
        top = max(members, key=lambda m: float(m[1].get('score', 0.0)))
        best = dict(top[1])
        best.update(
            id=new_id,
            box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
            pedestal=any(bool(a.get('pedestal')) for _, a, _ in members),
            fallback=all(bool(a.get('fallback')) for _, a, _ in members),
            votes=len(cl['frames']),
        )
        merged_arts.append(best)
        merged_masks[new_id] = mk
    return merged_arts, merged_masks


def scene_sample_frames(start, ref, end, fps, is_live=False, explicit_ref=False):
    """Chọn các frame lấy mẫu để segment trong 1 cảnh [start, end] theo RT['seg_multi_frame']."""
    mf = RT.get('seg_multi_frame') or {}
    if is_live or explicit_ref or not mf.get('enabled', False):
        return [int(ref)]
    step_sec = float(mf.get('step_sec', 2.0) or 2.0)
    max_f = max(1, int(mf.get('max_frames_per_scene', 4) or 1))
    step = max(1, int(round(step_sec * (fps or 25.0))))
    idxs = list(range(int(ref), int(end) + 1, step))[:max_f]
    return idxs or [int(ref)]


def clean_ref_candidates(ref, end, fps, is_live=False, explicit_ref=False):
    """Chọn danh sách frame ứng viên đầu cảnh để tìm frame ít người nhất (khi tắt seg_multi_frame)."""
    mf = RT.get('seg_multi_frame') or {}
    win_sec = float(RT.get('seg_clean_window_sec', 2.0) or 0.0)
    max_cands = max(1, int(RT.get('seg_clean_max_candidates', 5) or 1))
    if is_live or explicit_ref or mf.get('enabled', False) or win_sec <= 0.0 or max_cands <= 1:
        return [int(ref)]
    hi = min(int(end), int(ref) + int(round(win_sec * (fps or 25.0))))
    if hi <= int(ref):
        return [int(ref)]
    idxs = sorted(set(np.linspace(int(ref), hi, min(max_cands, hi - int(ref) + 1)).round().astype(int).tolist()))
    return idxs or [int(ref)]


def pick_clean_ref_frame(cands, frames, detector=None, person_boxes_by_frame=None):
    """Chọn frame đầu tiên có 0 người; nếu frame nào cũng có người thì chọn frame ít người nhất."""
    if not cands:
        return 0
    if len(cands) == 1:
        return int(cands[0])
    min_score = float(RT.get('artifact_person_min_score', 0.45))
    best_fi, best_cnt = int(cands[0]), None
    for fi in cands:
        fi = int(fi)
        if fi not in frames:
            continue
        if person_boxes_by_frame is not None and fi in person_boxes_by_frame:
            pboxes = person_boxes_by_frame[fi]
        elif RT.get('artifact_person_filter', True) and detector is not None:
            pboxes = [list(b[:4]) for b in detector.detect(frames[fi]) if b[4] >= min_score]
            if person_boxes_by_frame is not None:
                person_boxes_by_frame[fi] = pboxes
        else:
            pboxes = []
        cnt = len(pboxes)
        if cnt == 0:
            return fi
        if best_cnt is None or cnt < best_cnt:
            best_cnt, best_fi = cnt, fi
    return best_fi


def read_frames(d, idxs):
    """Đọc đúng các frame idxs (đọc tuần tự, không seek -> chính xác với mọi codec), resize về ảnh làm việc."""
    work, _ = read_frames_with_native(d, idxs, keep_native=False)
    return work


def read_frames_with_native(d, idxs, keep_native=True):
    """Đọc các frame idxs -> (work_frames, native_frames)."""
    from .source import open_capture
    want, out_w, out_n = {int(i) for i in idxs}, {}, {}
    cap = open_capture(d['path'])
    try:
        i = 0
        while len(out_w) < len(want) and i <= max(want):
            if not cap.grab():
                break
            if i in want:
                ok, native = cap.retrieve()
                if ok and native is not None:
                    out_w[i] = cv2.resize(native, (d['W'], d['H']))
                    if keep_native:
                        out_n[i] = native
            i += 1
    finally:
        cap.release()
    if len(out_w) < len(want):
        raise RuntimeError(f"không đọc được frame {sorted(want - out_w.keys())} của {d['path']}")
    return out_w, out_n


def read_live_frames_with_native(d, n_samples=3, gap_sec=0.35):
    """Đọc nhanh một vài khung tươi từ luồng RTSP/camera để chọn khung ít người nhất."""
    from .source import open_capture
    n_samples = max(1, int(n_samples or 1))
    gap_sec = max(0.0, float(gap_sec or 0.0))
    out_w, out_n = {}, {}
    cap = open_capture(d['path'])
    try:
        for i in range(n_samples):
            if i > 0 and gap_sec > 0:
                time.sleep(gap_sec)
            ok, native = cap.read()
            if not ok or native is None:
                if i == 0:
                    raise RuntimeError(f"không đọc được khung hình trực tiếp từ {d['path']}")
                break
            out_w[i] = cv2.resize(native, (d['W'], d['H']))
            out_n[i] = native
    finally:
        cap.release()
    if not out_w:
        raise RuntimeError(f"không đọc được khung hình trực tiếp từ {d['path']}")
    return out_w, out_n


def _color_hist_hsv(bgr_small):
    """Histogram màu (H, S) chuẩn hoá L1 trên ảnh nhỏ; gán H=0 khi S < 12 để tránh nhiễu xám."""
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    h[s < 12] = 0
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).astype(np.float32)
    tot = float(hist.sum())
    return hist / tot if tot > 0 else hist


def detect_scenes(path, diff_thr=25.0, min_scene_sec=1.0, ref_offset_sec=0.5, max_frames=None, step_sec=0.0,
                  color_hist_thr=None):
    """Tách video thành các cảnh (cắt cảnh / đổi camera) -> [(start_frame, ref_frame)].
    Cắt cảnh = chênh lệch xám trung bình (ảnh 64x36) >= diff_thr hoặc khoảng cách L1/2 histogram màu (H, S) >= color_hist_thr.
    Cảnh ngắn hơn min_scene_sec được gộp vào cảnh sau; ref = đầu cảnh + ref_offset_sec.
    step_sec > 0: vẫn giải mã mọi frame (grab) nhưng chỉ chuyển màu + resize + so sánh mỗi step_sec giây -> nhanh hơn nhiều
    trên video dài. An toàn vì cảnh ngắn hơn min_scene_sec bị gộp; mốc cắt lệch tối đa step_sec."""
    if color_hist_thr is None:
        color_hist_thr = float(RT.get('scene_color_hist_thr', 0.35)) if RT.get('scene_color_cut', True) else 0.0
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    min_len = max(1, int(min_scene_sec * fps))
    step = max(1, int(round(step_sec * fps))) if step_sec and step_sec > 0 else 1
    segs, prev_g, prev_h, idx = [[0, 0]], None, None, 0          # [frame bắt đầu, mốc đặt ref]
    try:
        while max_frames is None or idx < max_frames:
            if step > 1 and idx % step:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, f = cap.read()
            if not ok:
                break
            small = cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            h = _color_hist_hsv(small) if color_hist_thr and color_hist_thr > 0 else None
            gray_cut = prev_g is not None and float(np.abs(g - prev_g).mean()) >= diff_thr
            color_cut = (prev_h is not None and h is not None
                         and 0.5 * float(np.abs(h - prev_h).sum()) >= color_hist_thr)
            if gray_cut or color_cut:
                if idx - segs[-1][1] < min_len:
                    segs[-1][1] = idx                 # cảnh trước quá ngắn -> chỉ dời mốc ref
                else:
                    segs.append([idx, idx])
            prev_g, prev_h, idx = g, h, idx + 1
    finally:
        cap.release()
    out = []
    for k, (s, base) in enumerate(segs):
        end = segs[k + 1][0] - 1 if k + 1 < len(segs) else max(idx - 1, 0)
        out.append((s, int(min(base + ref_offset_sec * fps, end))))
    return out


def _seg_ref_spec(key, d):
    p = Path(str(d['path']))
    return next((SEG_REF_FRAMES[k] for k in (key, p.name, p.stem) if k in SEG_REF_FRAMES), RT.get('seg_ref_default', 'first'))


def video_scenes(key, d):
    """Các cảnh của video -> [(start_frame, ref_frame)] theo SEG_REF_FRAMES (khoá: key / tên file / stem) hoặc RT['seg_ref_default']."""
    spec = _seg_ref_spec(key, d)
    n = max(1, d['n'])
    from .source import is_stream
    if is_stream(d['path']):
        spec = 'first'                              # camera: không quét được cả video để tách cảnh; segment trên khung đầu
    if spec == 'auto':
        color_thr = float(RT.get('scene_color_hist_thr', 0.35)) if RT.get('scene_color_cut', True) else 0.0
        scenes = detect_scenes(d['path'], RT['scene_cut_diff'], RT['scene_min_sec'], RT['scene_ref_offset_sec'], max_frames=n,
                               step_sec=float(RT.get('scene_step_sec', 0) or 0), color_hist_thr=color_thr)
    elif spec in (None, 'first'):
        scenes = [(0, 0)]
    elif isinstance(spec, (int, np.integer)):
        scenes = [(0, int(spec))]
    else:
        scenes = [(int(s[0]), int(s[1])) if isinstance(s, (list, tuple)) else (int(s), int(s)) for s in spec]
    scenes = sorted(dict(scenes).items())
    scenes[0] = (0, scenes[0][1])                   # cảnh đầu luôn bắt đầu ở frame 0
    return [(s, min(max(r, 0), n - 1)) for s, r in scenes if s < n]


def cached_video_scenes(ckey, key, d):
    """video_scenes() có cache theo nội dung video: chạy lại cùng video không phải quét tách cảnh nữa."""
    tag = spec_tag(dict(cut=RT['scene_cut_diff'], step=RT.get('scene_step_sec'), mn=RT['scene_min_sec'], off=RT['scene_ref_offset_sec'],
                        ref=RT.get('seg_ref_default'), n=d['n'], k=_seg_ref_spec(key, d),
                        color_cut=RT.get('scene_color_cut', True), color_thr=RT.get('scene_color_hist_thr', 0.35)))
    f = settings.CACHE / f'{ckey}_scenes_{tag}.json'
    if RT['artifact_cache'] and f.exists():
        return [tuple(x) for x in json.loads(f.read_text())]
    scenes = video_scenes(key, d)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(scenes))
    return scenes


def segment_scene(key, M, seg, frame, ref_idx, sid, cache_key=None, frames=None, sample_idxs=None,
                  person_boxes_by_frame=None, chosen_ref=None, native_frames=None, use_cache=True):
    """Segment hiện vật trên 1 hoặc nhiều frame của 1 cảnh (cache theo video + frame + segmenter) -> artifacts, masks (id đã cộng sid*SCENE_ID_STEP)."""
    if sample_idxs is not None:
        s_idxs = [int(i) for i in sample_idxs]
    elif frames:
        s_idxs = sorted(int(i) for i in frames)
    else:
        s_idxs = [int(ref_idx)]
    eff_ref = int(chosen_ref if chosen_ref is not None else ref_idx)
    cache_dir = artifact_cache_dir(cache_key or key, seg.spec, ref_idx, sample_idxs=s_idxs) if use_cache else None
    reg = (cache_dir / 'artifacts.json') if cache_dir is not None else None
    if use_cache and RT['artifact_cache'] and reg is not None and reg.exists():
        registry, source = json.loads(reg.read_text()), 'cache'
        arts_raw = None
        masks_raw = None
    else:
        sample_items = ([(eff_ref, frames[eff_ref])] if (chosen_ref is not None and frames and eff_ref in frames)
                        else [(fi, frames[fi]) for fi in s_idxs] if frames
                        else [(eff_ref, frame)])
        per_frame, person_like, n_person_boxes = [], [], 0
        for fidx, img in sample_items:
            # box người trên frame segment (chỉ detector) -> loại các 'hiện vật' thực chất là người
            if person_boxes_by_frame is not None and fidx in person_boxes_by_frame:
                person_boxes = person_boxes_by_frame[fidx]
            elif RT['artifact_person_filter'] and getattr(M, 'detector', None) is not None:
                person_boxes = [list(b[:4]) for b in M.detector.detect(img) if b[4] >= RT['artifact_person_min_score']]
            else:
                person_boxes = []
            n_person_boxes = max(n_person_boxes, len(person_boxes))
            nat = native_frames.get(fidx) if native_frames else None
            seg_model = seg.get()
            if nat is not None:
                arts_f, masks_f, pl_f = seg_model.segment(
                    mask_regions(img), 0, person_boxes, {0: img},
                    {0: [dict(box=b) for b in person_boxes]}, native_frame=mask_regions(nat),
                )
            else:
                arts_f, masks_f, pl_f = seg_model.segment(
                    mask_regions(img), 0, person_boxes, {0: img},
                    {0: [dict(box=b) for b in person_boxes]},
                )
            cuda_check(f'segmentation {key} frame {fidx}')
            per_frame.append((fidx, arts_f, masks_f))
            for pl in pl_f:
                person_like.append(dict(pl, frame_idx=fidx))
        if len(per_frame) == 1:
            arts_raw, masks_raw = per_frame[0][1], per_frame[0][2]
        else:
            arts_raw, masks_raw = merge_masks(
                per_frame,
                iou_thr=float(RT.get('seg_merge_iou', 0.5)),
                min_votes=int(RT.get('seg_merge_min_votes', 1)),
                keep_ref=bool(RT.get('seg_merge_keep_ref', True)),
                min_votes_extra=int(RT.get('seg_merge_min_votes_extra', 2)),
                ref_frame=eff_ref,
            )
        if use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            for aid, mk in masks_raw.items():
                np.save(cache_dir / f'artifact_{aid}_mask.npy', mk.astype(np.uint8))
            registry = dict(reference=dict(frame_idx=eff_ref, sample_frames=s_idxs, n_person_boxes=n_person_boxes),
                            artifacts=arts_raw, person_like_removed=person_like)
            reg.write_text(json.dumps(registry, indent=2, ensure_ascii=False))
        else:
            registry = dict(reference=dict(frame_idx=eff_ref, sample_frames=s_idxs, n_person_boxes=n_person_boxes),
                            artifacts=arts_raw, person_like_removed=person_like)
        source = 'computed'
    off, excl = sid * SCENE_ID_STEP, set(EXCLUDE_ARTIFACTS.get(key, []))
    arts, masks = [], {}
    for a in registry['artifacts']:
        if a['id'] + off in excl:
            continue
        if masks_raw is not None:
            mk = np.asarray(masks_raw[a['id']], dtype=bool)
        else:
            mk = np.load(cache_dir / f"artifact_{a['id']}_mask.npy").astype(bool)
        a = dict(a, id=a['id'] + off)
        arts.append(a)
        masks[a['id']] = mk
    if sid == 0:
        for j, box in enumerate(MANUAL_ARTIFACTS.get(key, [])):
            a, mk = seg.get().manual(frame, box, 1000 + j)
            arts.append(a)
            masks[a['id']] = mk
    return arts, masks, source


def prepare_artifacts(key, d, M, seg, detector_loader=None):
    """Bước chuẩn bị (ngoài pipeline song song): tách cảnh, segment hiện vật theo 1 hoặc nhiều frame mỗi cảnh.
    Cache hit -> không cần nạp segmenter. Luồng camera live luôn segment tươi, không dùng cache cũ."""
    res = ArtifactResult(key)
    t0 = time.perf_counter()
    try:
        from .source import is_stream
        is_live = is_stream(d['path'])
        ckey = f"v{video_fingerprint(d['path'])}"   # cache theo NỘI DUNG video: video khác trùng tên không dùng nhầm, upload lại không sinh bản mới
        scenes = [(0, 0)] if is_live else cached_video_scenes(ckey, key, d)
        spec = _seg_ref_spec(key, d)
        explicit_ref = isinstance(spec, (int, np.integer, list, tuple))
        mf_enabled = bool((RT.get('seg_multi_frame') or {}).get('enabled', False)) and not is_live
        scene_samples, cached_refs = [], {}
        need_idxs = {r for _, r in scenes}
        miss_sids = set()
        if is_live:
            frames, native_frames = read_live_frames_with_native(
                d,
                n_samples=int(RT.get('rtsp_seg_samples', 3) or 3),
                gap_sec=float(RT.get('rtsp_seg_sample_gap_sec', 0.35) or 0.35),
            )
            scene_samples = [sorted(frames.keys())]
            miss_sids = {0}
        else:
            for sid, (start, ref) in enumerate(scenes):
                end = scenes[sid + 1][0] - 1 if sid + 1 < len(scenes) else max(d['n'] - 1, 0)
                s_idxs = (scene_sample_frames(start, ref, end, d['fps'], is_live=is_live, explicit_ref=explicit_ref)
                          if mf_enabled else clean_ref_candidates(ref, end, d['fps'], is_live=is_live, explicit_ref=explicit_ref))
                scene_samples.append(s_idxs)
                reg = artifact_cache_dir(ckey, seg.spec, ref, sample_idxs=s_idxs) / 'artifacts.json'
                if RT['artifact_cache'] and reg.exists():
                    try:
                        cref = int(json.loads(reg.read_text()).get('reference', {}).get('frame_idx', ref))
                    except Exception:
                        cref = int(ref)
                    cached_refs[sid] = cref
                    need_idxs.add(cref)
                else:
                    miss_sids.add(sid)
                    need_idxs.update(s_idxs)
            frames, native_frames = read_frames_with_native(d, sorted(need_idxs), keep_native=bool(miss_sids))
        person_boxes_by_frame = {}
        chosen_refs = dict(cached_refs)
        if miss_sids:
            det = getattr(M, 'detector', None)
            loaded_det = False
            if RT['artifact_person_filter'] and det is None and detector_loader is not None:
                det = detector_loader()
                loaded_det = True
            try:
                for sid in sorted(miss_sids):
                    s_idxs = scene_samples[sid]
                    if mf_enabled:
                        chosen_refs[sid] = int(scenes[sid][1])
                        if RT['artifact_person_filter'] and det is not None:
                            for fi in s_idxs:
                                if fi in frames and fi not in person_boxes_by_frame:
                                    person_boxes_by_frame[fi] = [
                                        list(b[:4]) for b in det.detect(frames[fi]) if b[4] >= RT['artifact_person_min_score']
                                    ]
                    else:
                        chosen_refs[sid] = pick_clean_ref_frame(s_idxs, frames, detector=det, person_boxes_by_frame=person_boxes_by_frame)
            finally:
                if loaded_det:
                    getattr(det, 'close', lambda: None)()
                    M.detector = None
                    free_gpu()
        sources, reviews = [], []
        for sid, (start, ref) in enumerate(scenes):
            s_idxs = scene_samples[sid]
            cref = chosen_refs.get(sid, int(ref))
            sc_frames = {fi: frames[fi] for fi in s_idxs if fi in frames}
            arts, masks, src = segment_scene(key, M, seg, frames[cref], ref, sid, cache_key=ckey,
                                             frames=sc_frames, sample_idxs=s_idxs,
                                             person_boxes_by_frame=person_boxes_by_frame or None,
                                             chosen_ref=None if mf_enabled else cref,
                                             native_frames=native_frames or None,
                                             use_cache=not is_live)
            sources.append(src)
            res.scenes.append(dict(start=start, ref_idx=cref, artifacts=arts, masks=masks, ref_frame=frames[cref]))
            res.artifacts += arts
            res.masks.update(masks)
            rv = draw_artifacts(frames[cref], arts, masks)
            extra = f' ({len(s_idxs)}f)' if (mf_enabled and len(s_idxs) > 1) else ''
            put_label(rv, f'scene {sid}: frame {start}+ | segment frame {cref}{extra} | {len(arts)} hien vat', (8, 24), (0, 0, 0), 0.6)
            reviews.append(rv)
        res.ref_idx = chosen_refs.get(0, scenes[0][1])
        res.contours = {aid: mask_contours(mk) for aid, mk in res.masks.items()}
        res.review = np.vstack(reviews)
        res.timing['source'] = 'cache' if all(s == 'cache' for s in sources) else 'computed'
    except Exception:
        res.error = traceback.format_exc()
        print(f'!!! segmentation {key} lỗi:\n{res.error[-1500:]}')
    finally:
        res.timing['seconds'] = round(time.perf_counter() - t0, 3)
    return res
