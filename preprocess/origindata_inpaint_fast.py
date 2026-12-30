"""Shared SAM2 embedding, part prompts, DINO fallback and local LaMa."""
import logging

import numpy as np

from preprocess.origindata_masks import at_points

LOG = logging.getLogger(__name__)


class HumanEgoInpaint:
    def __init__(self, dinosam_config, lama_config, weights_dir):
        from preprocess.DINOSAM import DINOSAMEngine
        from preprocess.Lama import LamaEngine
        from utils.utils_io import load_cfg

        self.config = load_cfg(str(dinosam_config))
        self.segmenter = DINOSAMEngine(self.config, weights_dir=weights_dir)
        self.lama = LamaEngine(str(lama_config), weights_dir=weights_dir / "lama")

    def masks(self, image, prompts, requested):
        import cv2
        import torch

        masks = [None, None]
        if not requested.any():
            return masks
        predictor = self.segmenter.predictor

        def predict(prompt, positive, box=None, part=False):
            if not len(positive):
                return None
            points = np.vstack((positive, prompt.other))
            labels = np.r_[np.ones(len(positive), dtype=np.int32), np.zeros(len(prompt.other), dtype=np.int32)]
            candidates, scores, _ = predictor.predict(
                point_coords=points, point_labels=labels, box=box, multimask_output=True)
            for i in np.argsort(scores)[::-1]:
                mask = np.asarray(candidates[i], dtype=bool)
                if at_points(mask, prompt.other).any() or mask.mean() >= 0.6:
                    continue
                if part:
                    if (at_points(mask, positive).mean() >= 0.5
                            and mask.sum() < 6 * prompt.palm_width**2):
                        return mask
                elif prompt.accepts(mask):
                    return mask
            return None

        with torch.inference_mode():
            predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            boxes = None
            for side in np.flatnonzero(requested):
                prompt = prompts[side]
                try:
                    hand = np.vstack((prompt.points, prompt.fingers))
                    seeds = np.vstack((hand, prompt.arm[:3]))
                    mask = None if prompt.requires_box else predict(prompt, seeds)
                    if mask is None:
                        if boxes is None:
                            boxes = []
                            candidates, confidence = self.segmenter.detect_boxes(
                                image, self.config.dinosam_prompt.arm + " forearm . wristband . watch .")
                            boxes = candidates[np.argsort(confidence)[::-1]]
                        for box in boxes:
                            inside = ((seeds >= box[:2]) & (seeds <= box[2:])).all(axis=1)
                            if inside.sum() >= min(2, len(seeds)):
                                mask = predict(prompt, seeds[inside], box)
                                if mask is not None:
                                    break
                    if mask is None and not prompt.requires_box:
                        mask = predict(prompt, hand)
                    if mask is None:
                        continue
                    masks[side] = mask
                    # Query the wrist accessory and the forearm separately on the same embedding.
                    for anchors in (prompt.arm[:2], prompt.arm[1:]):
                        if not len(anchors):
                            continue
                        part = predict(prompt, anchors, part=True)
                        if part is None:
                            continue
                        radius = max(1, round(0.14 * prompt.palm_width))
                        near = cv2.dilate(mask.astype(np.uint8), np.ones((radius*2+1,)*2, np.uint8))
                        if (part & (near != 0)).any() and prompt.accepts(mask | part):
                            mask = mask | part
                    masks[side] = mask
                except (RuntimeError, ValueError, cv2.error) as exc:
                    LOG.warning("segmentation failed on side %s: %s", side, exc)
        return masks

    def inpaint(self, image, mask, protect):
        import cv2

        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        size = int(max(w, h) * 1.25) + 2
        height, width = mask.shape
        x0 = min(max(0, x + w//2 - size//2), max(0, width - size))
        y0 = min(max(0, y + h//2 - size//2), max(0, height - size))
        roi = np.s_[y0:y0+size, x0:x0+size]
        rh, rw = mask[roi].shape
        pad = (0, size-rh, 0, size-rw)
        crop = cv2.copyMakeBorder(image[roi], *pad, cv2.BORDER_REPLICATE)
        hole = cv2.copyMakeBorder(mask[roi].astype(np.uint8)*255, *pad, cv2.BORDER_REPLICATE)
        guard = cv2.copyMakeBorder(protect[roi].astype(np.uint8), *pad, cv2.BORDER_CONSTANT)
        result = image.copy()
        result[roi] = self.lama.inpaint(crop, hole, protect_mask=guard, expand_mask=False)[:rh, :rw]
        return result
