"""Bounded SAM3 video sessions and overlapping ProPainter repairs for OriginData."""
from itertools import groupby, islice
import logging
from pathlib import Path
import sys

import numpy as np

from preprocess.origindata_masks import assign_parts

LOG = logging.getLogger(__name__)


def chunks(sequence, size, overlap):
    """Overlap only if there is new input. A final short block is never emitted twice."""
    source = iter(sequence)
    batch = list(islice(source, size))
    while batch:
        extra = next(source, None)
        yield batch, extra is None
        if extra is None:
            break
        batch = batch[-overlap:] + [extra] + list(islice(source, size-overlap-1))


def prompt_order(n):
    return list(dict.fromkeys([n//2, 0, n//4, 3*n//4, n-1]))


class QualityInpaint:
    max_side = 960
    window = 48
    WINDOWS = {640: 100, 960: 48, 1280: 28}
    PROMPTS = ("person", "hand", "wrist", "forearm", "wristband", "wristwatch",
               "wrist sensor", "sleeve cuff")

    def __init__(self, weights, max_side=960):
        import torch
        from sam3.model_builder import build_sam3_video_predictor

        root = Path(__file__).resolve().parents[1] / "third_party" / "ProPainter"
        sys.path.insert(0, str(root))
        try:
            from model.modules.flow_comp_raft import RAFT_bi
            from model.recurrent_flow_completion import RecurrentFlowCompleteNet
            from model.propainter import InpaintGenerator
        finally:
            sys.path.remove(str(root))

        if not torch.cuda.is_available():
            raise RuntimeError("quality mode requires CUDA for SAM3 and ProPainter")
        self.max_side = max_side
        self.window = self.WINDOWS[max_side]
        self.device = torch.device("cuda:0")
        pp = weights / "propainter"
        self.raft = RAFT_bi(str(pp / "raft-things.pth"), self.device)
        self.flow = RecurrentFlowCompleteNet(str(pp / "recurrent_flow_completion.pth")).to(self.device).eval()
        self.model = InpaintGenerator(model_path=str(pp / "ProPainter.pth")).to(self.device).eval()
        self.predictor = build_sam3_video_predictor(
            checkpoint_path=str(weights / "sam3/sam3.pt"), gpus_to_use=[0])

    def close(self):
        if hasattr(self.predictor, "shutdown"):
            self.predictor.shutdown()

    def track_instances(self, images):
        """Keep distinct instances for later assignment in the original pixel coordinates."""
        regions = [[] for _ in images]
        for text in self.PROMPTS:
            session = self.predictor.handle_request(
                dict(type="start_session", resource_path=images))["session_id"]
            try:
                for idx in prompt_order(len(images)):
                    result = self.predictor.handle_request(
                        dict(type="add_prompt", session_id=session, frame_index=idx, text=text))
                    if len(result["outputs"].get("out_obj_ids", [])):
                        break
                else:
                    continue
                for result in self.predictor.handle_stream_request(
                        dict(type="propagate_in_video", session_id=session)):
                    idx = int(result["frame_index"])
                    if not 0 <= idx < len(images):
                        raise ValueError(f"SAM3 frame index outside block: {idx}")
                    masks = result["outputs"].get("out_binary_masks")
                    if masks is None:
                        continue
                    if hasattr(masks, "detach"):
                        masks = masks.detach().cpu().numpy()
                    for candidate in masks:
                        mask = np.asarray(candidate, dtype=bool).squeeze()
                        if mask.ndim == 2 and 0 < mask.mean() < 0.60:
                            regions[idx].append((text, mask.shape, np.packbits(mask)))
            finally:
                self.predictor.handle_request(dict(type="close_session", session_id=session))
        return regions

    def instances(self, episode):
        """Decode a bounded proxy stream. Join back to full resolution by index AND PTS."""
        from preprocess.origindata_geometry import world_segments
        from preprocess.origindata_video import source_frames

        def proxy():
            for idx, (frame, pts) in enumerate(source_frames(episode)):
                image = frame.to_image()
                image.thumbnail((960, 960))
                yield idx, pts, image

        segments = world_segments(episode)
        for _, segment in groupby(proxy(), key=lambda row: segments[row[0]]):
            yield from self._segment_instances(segment)

    def _segment_instances(self, segment):
        pending = {}
        for block, last in chunks(segment, 400, 50):
            masks = self.track_instances([row[2] for row in block])
            for i, (idx, pts, _) in enumerate(block):
                instances = pending.pop(idx, []) + masks[i]
                if last or i < len(block)-50:
                    yield idx, pts, instances
                else:
                    pending[idx] = instances

    assign = staticmethod(assign_parts)

    @staticmethod
    def blend(old, new, alpha):
        import cv2

        if old is None or new is None:
            return new if old is None else old
        if old.shape != new.shape:
            old = cv2.resize(old, new.shape[1::-1])
        return cv2.addWeighted(old, 1-alpha, new, alpha, 0)

    def predict_bounded(self, block):
        """Retry OOM with smaller overlapping windows before reducing spatial detail."""
        if not any(job.mask is not None for job in block):
            return {}
        if len(block) <= self.window:
            try:
                return self.predict(block)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    LOG.warning("ProPainter failed on %d..%d: %s", block[0].index, block[-1].index, exc)
                    return {}
            # Free traceback-held tensors before retrying.
            import torch
            torch.cuda.empty_cache()
            if len(block) > 8:
                self.window = max(8, len(block)//2)
            elif self.max_side > 640:
                self.max_side = 960 if self.max_side == 1280 else 640
            else:
                LOG.warning("ProPainter OOM at minimum size on %d..%d", block[0].index, block[-1].index)
                return {}
            LOG.warning("ProPainter OOM at frame %d, retry max_side=%d window=%d",
                        block[0].index, self.max_side, self.window)
            return self.predict_bounded(block)
        overlap = self.window // 5
        results = {}
        for sub, _ in chunks(block, self.window, overlap):
            offset = sub[0].index - block[0].index
            for i, image in self.predict_bounded(sub).items():
                key = offset + i
                results[key] = self.blend(results.get(key), image, (i+1)/(overlap+1))
        return results

    def repair(self, jobs):
        """Blend context in order, including across a change in repair resolution."""
        import cv2

        pending = {}
        overlap = self.window // 5
        LOG.info("ProPainter max_side=%d window=%d overlap=%d", self.max_side, self.window, overlap)
        for block, last in chunks(jobs, self.window, overlap):
            predictions = self.predict_bounded(block)
            for i, job in enumerate(block):
                image = predictions.get(i)
                old = pending.pop(job.index, None)
                image = self.blend(old, image, (i+1)/(overlap+1))
                if not last and i >= len(block)-overlap:
                    pending[job.index] = image
                    continue
                cleaned = job.image
                if job.mask is not None:
                    if image is None:
                        job.valid[:] = False
                    else:
                        repaired = cv2.resize(image, job.image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
                        cleaned = job.image.copy()
                        inside = job.mask & ~job.protect
                        cleaned[inside] = repaired[inside]
                yield job, cleaned

    def predict(self, block):
        import cv2
        import torch

        # RAFT requires a pair even for a one-frame episode.
        jobs = block if len(block) > 1 else block * 2
        h, w = jobs[0].image.shape[:2]
        scale = min(1., self.max_side / max(h, w))
        size = tuple(max(128, round(s * scale / 8) * 8) for s in (w, h))
        LOG.info("ProPainter frames %d..%d at %dx%d", block[0].index, block[-1].index, *size)
        images = np.stack([cv2.resize(job.image, size, interpolation=cv2.INTER_AREA) for job in jobs])
        mask = np.stack([np.zeros(size[::-1], np.uint8) if job.mask is None else
                         cv2.resize((job.mask & ~job.protect).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                         for job in jobs])
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            rgb = torch.from_numpy(images[..., ::-1].copy()).to(self.device).float().permute(0, 3, 1, 2)
            frames = (rgb[None]/127.5 - 1).contiguous()
            holes = torch.from_numpy(mask).to(self.device).float()[None, :, None]
            return self.refine(frames, holes)

    def refine(self, frames, holes):
        import torch

        count = frames.shape[1]
        pairs = [self.raft(frames[:, i:i+7], iters=20) for i in range(0, count-1, 6)]
        flows = tuple(torch.cat(parts, dim=1) for parts in zip(*pairs))
        flow_masks = torch.nn.functional.max_pool2d(holes[0], 7, stride=1, padding=3)[None]
        # Small recurrent windows with temporal padding bound the peak feature memory.
        completed = []
        for start in range(0, count-1, 20):
            lo, hi = max(0, start-5), min(count-1, start+25)
            sub = tuple(f[:, lo:hi] for f in flows)
            masks = flow_masks[:, lo:hi+1]
            estimate, _ = self.flow.forward_bidirect_flow(sub, masks)
            fixed = self.flow.combine_flow(sub, estimate, masks)
            completed.append(tuple(f[:, start-lo:start-lo+min(20, count-1-start)] for f in fixed))
        flows = tuple(torch.cat(parts, dim=1) for parts in zip(*completed))
        visible = frames * (1-holes)
        propagated, remaining = self.model.img_propagation(visible, flows, holes, "nearest")
        filled = visible + propagated.reshape_as(frames)*holes
        remaining = remaining.reshape_as(holes)
        predictions = {}
        for center in range(0, count, 5):
            local = list(range(max(0, center-5), min(count, center+6)))
            indices = local + [i for i in range(0, count, 10) if i not in local]
            selected = tuple(f[:, local[:-1]] for f in flows)
            output = self.model(filled[:, indices], selected, holes[:, indices], remaining[:, indices], len(local))
            output = output.reshape(-1, *frames.shape[2:])[:len(local)]
            pixels = ((output+1)*127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            for t, rgb in zip(local, pixels):
                bgr = rgb[..., ::-1].copy()
                if t in predictions:
                    bgr = ((predictions[t].astype(np.uint16) + bgr)//2).astype(np.uint8)
                predictions[t] = bgr
        return predictions

