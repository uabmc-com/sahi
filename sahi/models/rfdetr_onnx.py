# sahi/models/rfdetr_onnx.py
from __future__ import annotations
import numpy as np
import cv2
import onnxruntime as ort
from typing import List, Optional, Tuple, Sequence
from sahi.prediction import ObjectPrediction

try:
    # SAHI >= 0.11
    from sahi.models.base import DetectionModel
except Exception:
    # older SAHI
    from sahi.model import DetectionModel  # type: ignore


def _sigmoid_stable(x: np.ndarray) -> np.ndarray:
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


class RfDetrOnnxDetectionModel(DetectionModel):
    """
    RF-DETR (Roboflow DETR) ONNXRuntime adapter for SAHI.

    Expects RF-DETR/DETR-style ONNX with two outputs:
      - boxes: shape [B, Q, 4] in (cx, cy, w, h) normalized
      - logits: shape [B, Q, C] with background usually at index 0 (one-indexed classes)

    Key args:
      model_path: path to .onnx
      class_names: list of category names (index 0 unused when is_one_indexed=True & background_class_index=0)
      providers: ORT EPs, e.g. ["CUDAExecutionProvider"] or ["CPUExecutionProvider"]
      input_size: model input (square), e.g. 640
      resize_method: "stretch" (default) or "letterbox"
      is_one_indexed: True if background is at 0 and real classes start at 1
      background_class_index: index of background class (default 0)
      max_detections: top-K over queries×classes before threshold (default 300)
      confidence_threshold: score threshold (DetectionModel.confidence_threshold)

    Returns to SAHI (per image):
      - bboxes: np.ndarray [N, 4] in XYXY (relative to the given image)
      - scores: List[float]
      - category_ids: List[int] (0-indexed into class_names)
    """

    def __init__(
        self,
        model_path: str,
        class_names: List[str],
        providers: Optional[List[str]] = None,
        input_size: int = 640,
        resize_method: str = "stretch",
        is_one_indexed: bool = True,
        background_class_index: int = 0,
        max_detections: int = 300,
        session_options: Optional[ort.SessionOptions] = None,
        **kwargs,
    ):
        self.class_names = class_names
        self.category_mapping = {i: n for i, n in enumerate(class_names)}  # SAHI uses this for names
        self.providers = providers or ["CPUExecutionProvider"]
        self.input_size = int(input_size)
        self.resize_method = resize_method.lower()
        self.is_one_indexed = bool(is_one_indexed)
        self.background_class_index = int(background_class_index)
        self.max_detections = int(max_detections)
        self.session_options = session_options  # will be read inside load_model()

        # normalization
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        # placeholders used later
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: Optional[str] = None
        self._last_meta = None
        self._original_predictions = None

        # Now call base; base will set self.model_path and call self.load_model()
        super().__init__(
            model_path=model_path,
            confidence_threshold=float(kwargs.get("confidence_threshold", 0.25)),
            image_size=self.input_size,
            device=kwargs.get("device", None),
            # some SAHI versions accept category_mapping=..., but setting the attr
            # above keeps this compatible across versions.
        )

    # -------- SAHI required hooks --------
    def load_model(self) -> None:
        if not hasattr(self, "providers"):
            self.providers = ["CPUExecutionProvider"]
        if not hasattr(self, "session_options"):
            self.session_options = None

        so = self.session_options or ort.SessionOptions()
        # enable highest graph optimizations
        try:
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        except Exception:
            pass

        self.session = ort.InferenceSession(self.model_path, providers=self.providers, sess_options=so)
        self.input_name = self.session.get_inputs()[0].name

    def perform_inference(self, image: np.ndarray) -> None:
        """
        SAHI calls this with an image slice (H,W,3) in BGR (uint8).
        Store raw outputs to self._original_predictions for later conversion.
        """
        assert self.session is not None and self.input_name is not None, "Model not loaded. Call load_model()."

        img_in, meta = self._preprocess(image)
        outputs = self.session.run(None, {self.input_name: img_in})
        self._last_meta = meta
        self._original_predictions = outputs  # stash for convert step

    # -------- Utility: preprocess/postprocess --------
    def _preprocess(self, img_bgr: np.ndarray):
        orig_h, orig_w = img_bgr.shape[:2]

        if self.resize_method == "letterbox":
            # keep aspect; pad to square
            scale = min(self.input_size / orig_w, self.input_size / orig_h)
            new_w, new_h = int(orig_w * scale), int(orig_h * scale)
            resized = cv2.resize(img_bgr, (new_w, new_h))
            canvas = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            dw = (self.input_size - new_w) // 2
            dh = (self.input_size - new_h) // 2
            canvas[dh:dh + new_h, dw:dw + new_w] = resized
            work = canvas
            meta = {
                "img_dims": (orig_h, orig_w),
                "letterbox": True,
                "scale": scale,
                "dw": dw,
                "dh": dh,
            }
        else:
            # "stretch": simple resize
            work = cv2.resize(img_bgr, (self.input_size, self.input_size))
            meta = {
                "img_dims": (orig_h, orig_w),
                "letterbox": False,
            }

        img = work.astype(np.float32) / 255.0
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)[None, ...]  # NCHW
        return img, meta

    def _postprocess(
        self,
        outputs: Tuple[np.ndarray, np.ndarray],
        meta: dict,
    ) -> Tuple[np.ndarray, List[float], List[int]]:
        """
        Returns (bboxes_xyxy[N,4], scores[N], labels[N]) in the *input image* (slice) coordinate space.
        """
        boxes = outputs[0].astype(np.float32)   # [B,Q,4] cxcywh normalized (0..1 or 0..W/H after export)
        logits = outputs[1].astype(np.float32)  # [B,Q,C]

        B, Q, C = logits.shape
        assert B == 1, "Batch inference is not supported in SAHI adapter"

        logits_sig = _sigmoid_stable(logits)
        flat = logits_sig[0].reshape(-1)  # Q*C
        k = min(self.max_detections, flat.shape[0])
        part_idx = np.argpartition(-flat, k - 1)[:k]
        sort_idx = part_idx[np.argsort(-flat[part_idx])]
        scores = flat[sort_idx]

        # threshold
        mask = scores >= self.confidence_threshold
        sort_idx = sort_idx[mask]
        scores = scores[mask]

        if sort_idx.size == 0:
            return np.zeros((0, 4), dtype=np.float32), [], []

        top_boxes_idx = sort_idx // C
        labels = sort_idx % C

        # background handling (one-indexed exports)
        if self.is_one_indexed:
            valid = labels != self.background_class_index
            labels = labels[valid]
            scores = scores[valid]
            top_boxes_idx = top_boxes_idx[valid]
            # shift to 0-index
            labels[labels > self.background_class_index] -= 1

        sel = boxes[0, top_boxes_idx]  # cxcywh normalized
        cxcy = sel[:, :2]
        wh = sel[:, 2:]
        xymin = cxcy - 0.5 * wh
        xymax = cxcy + 0.5 * wh
        boxes_xyxy = np.concatenate([xymin, xymax], axis=1)

        # de-normalize to image (slice) pixels
        orig_h, orig_w = meta["img_dims"]
        if meta.get("letterbox", False):
            scale = float(meta["scale"])
            dw, dh = int(meta["dw"]), int(meta["dh"])
            # boxes_xyxy currently relative to input_size square
            boxes_xyxy *= np.array([self.input_size, self.input_size, self.input_size, self.input_size], np.float32)
            # remove padding, unscale
            boxes_xyxy[:, [0, 2]] -= dw
            boxes_xyxy[:, [1, 3]] -= dh
            boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]] / scale
            boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]] / scale
        else:
            scale = np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)
            boxes_xyxy *= scale

        # clip
        boxes_xyxy[:, 0::2] = np.clip(boxes_xyxy[:, 0::2], 0, orig_w)
        boxes_xyxy[:, 1::2] = np.clip(boxes_xyxy[:, 1::2], 0, orig_h)

        # cast to SAHI expected types
        bboxes = boxes_xyxy.astype(np.float32)
        scores = [float(s) for s in scores]
        labels = [int(l) for l in labels if 0 <= int(l) < len(self.class_names)]

        # filter after label correction
        if len(labels) != len(scores):
            # in edge cases where background removal made lengths diverge, truncate
            m = min(len(labels), len(scores), bboxes.shape[0])
            bboxes = bboxes[:m]
            scores = scores[:m]
            labels = labels[:m]

        return bboxes, scores, labels

    def _create_object_prediction_list_from_original_predictions(
            self,
            shift_amount_list: Optional[Sequence[Sequence[float]]] = None,
            full_shape_list: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        """
        Convert self._original_predictions to per-image ObjectPrediction lists.
        Populate self._object_prediction_list_per_image (NOT the read-only property).
        SAHI passes list-of-lists for shifts/shapes when slicing.
        """

        # -- normalize helpers: accept [[a,b], ...] or [a,b] or None --
        def _norm_pairs(v, cast=float):
            if v is None:
                return None
            # single pair [a,b]
            if len(v) == 2 and not isinstance(v[0], (list, tuple)):
                return [[cast(v[0]), cast(v[1])]]
            # list-of-pairs [[a,b], ...]
            if len(v) >= 1 and isinstance(v[0], (list, tuple)) and len(v[0]) == 2:
                return [[cast(p[0]), cast(p[1])] for p in v]
            return None

        shift_pairs = _norm_pairs(shift_amount_list, float) or [[0.0, 0.0]]
        shape_pairs = _norm_pairs(full_shape_list, int)  # may stay None

        # ensure we have names available
        if not hasattr(self, "category_mapping") or not self.category_mapping:
            self.category_mapping = {i: n for i, n in enumerate(getattr(self, "class_names", []))}

        # -- run your postprocess. It should return per-image or single-image outputs --
        # Expected forms:
        #   single image: bboxes [N,4], scores [N], labels [N]
        #   batched     : lists of length B with each element like above
        post = self._postprocess(self._original_predictions, self._last_meta)
        bxs, scs, lbs = post

        # adapt to batched or single-image outputs
        if isinstance(bxs, np.ndarray):  # single image, shape [N,4]
            bxs_list = [bxs]
            scs_list = [np.asarray(scs)]
            lbs_list = [np.asarray(lbs)]
        else:
            # assume iterable per-image
            bxs_list = list(bxs)
            scs_list = [np.asarray(s) for s in scs]
            lbs_list = [np.asarray(l) for l in lbs]

        B = len(bxs_list)
        # extend shifts/shapes to batch length
        if len(shift_pairs) < B:
            shift_pairs = shift_pairs + [shift_pairs[0]] * (B - len(shift_pairs))
        if shape_pairs is not None and len(shape_pairs) < B:
            shape_pairs = shape_pairs + [shape_pairs[0]] * (B - len(shape_pairs))

        object_prediction_list_per_image: List[List[ObjectPrediction]] = []

        for i in range(B):
            b = bxs_list[i]
            s = scs_list[i]
            l = lbs_list[i]
            n = min(len(b), len(s), len(l))
            if n == 0:
                object_prediction_list_per_image.append([])
                continue

            # Ensure XYXY float32
            if not isinstance(b, np.ndarray):
                b = np.asarray(b, dtype=np.float32)
            b = b[:n].astype(np.float32, copy=False)
            s = np.asarray(s[:n], dtype=np.float32)
            l = np.asarray(l[:n], dtype=np.int32)

            # Build ObjectPrediction list for this image (slice space)
            ops: List[ObjectPrediction] = []
            sh = [float(shift_pairs[i][0]), float(shift_pairs[i][1])]
            fs = [int(shape_pairs[i][0]), int(shape_pairs[i][1])] if shape_pairs else None

            for (x1, y1, x2, y2), sc, cid in zip(b, s, l):
                cid = int(cid)
                ops.append(
                    ObjectPrediction(
                        bbox=[float(x1), float(y1), float(x2), float(y2)],  # XYXY
                        score=float(sc),
                        category_id=cid,
                        category_name=self.category_mapping.get(cid, str(cid)),
                        shift_amount=sh,  # SAHI will shift slice -> full image
                        full_shape=fs,  # [H, W] of full image (optional)
                    )
                )

            object_prediction_list_per_image.append(ops)

        # ✅ the important part: fill the per-image container the base class reads/aggregates
        self._object_prediction_list_per_image = object_prediction_list_per_image