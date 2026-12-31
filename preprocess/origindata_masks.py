"""Per-hand RGB masks and conservatively bounded temporal recovery for OriginData."""
from dataclasses import dataclass

import numpy as np


MAX_GAP = 3
PALM = [0, 5, 9, 17]


def visible_points(points, shape):
    rows, cols = shape
    return np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1) & (points < [cols, rows]).all(axis=1)


def at_points(mask, points):
    x, y = points.astype(int).T
    return mask[y, x]


@dataclass
class HandPrompt:
    points: np.ndarray
    arm: np.ndarray
    other: np.ndarray
    palm_width: float
    wrist_visible: bool
    requires_box: bool
    fingers: np.ndarray | None = None

    @classmethod
    def build(cls, current, opposite, shape, *, supplier=None):
        palm = current[PALM]
        visible = visible_points(palm, shape)
        # Supplier points locate a forearm candidate when the RGB palm is
        # occluded. In that case require a detector box before prompting SAM2.
        requires_box = visible.sum() < 3
        if requires_box:
            if supplier is None or not visible_points(supplier[PALM], shape).all():
                return None
            arm_palm = supplier[PALM]
            positive = np.empty((0, 2))
        else:
            arm_palm = palm
            positive = palm[visible]
        other = opposite[PALM]
        width = (np.linalg.norm(arm_palm[1] - arm_palm[3])
                 if np.isfinite(arm_palm[[1, 3]]).all() else np.linalg.norm(np.ptp(positive, axis=0)))
        if not np.isfinite(width) or width < 2:
            return None
        arm = np.empty((0, 2))
        if visible_points(arm_palm[[0, 2]], shape).all():
            wrist = arm_palm[0]
            direction = wrist - arm_palm[2]
            length = np.linalg.norm(direction)
            if length >= 2:
                probes = wrist + np.arange(0.30, 3.05, 0.45)[:, None] * width * direction / length
                arm = probes[visible_points(probes, shape)]
        if requires_box and len(arm) < 2:
            return None
        fingers = current[[3, 4, 7, 8, 11, 12, 15, 16, 19, 20]]
        fingers = fingers[visible_points(fingers, shape)]
        return cls(positive, arm, other[visible_points(other, shape)], width, bool(visible[0]), requires_box, fingers)

    def accepts(self, mask):
        if not mask.any() or mask.mean() >= 0.60 or at_points(mask, self.other).any():
            return False
        palm = at_points(mask, self.points)
        hand = len(palm) >= 3 and palm.sum() >= 3
        forearm = len(self.arm) >= 2 and at_points(mask, self.arm).sum() >= 2
        return bool(hand or forearm)


def include_wearable(image, mask, points, prompt):
    """Recover a dark strap and the visible arm beyond it, outside the finger contact area."""
    import cv2

    wrist, middle = points[[0, 9]]
    if not visible_points(points[[0, 9]], mask.shape).all():
        return mask
    direction = wrist - middle
    length = np.linalg.norm(direction)
    if length < 5:
        return mask
    direction /= length
    # The palm can be edge-on. Its projected width alone underestimates the distance to a band.
    unit = max(length, prompt.palm_width)
    h, w = mask.shape
    if unit < min(h, w)*0.025 or unit > min(h, w)*0.4:
        return mask
    start = np.maximum(0, np.floor(wrist - 5*unit)).astype(int)
    x, y = start
    end = np.minimum([w, h], np.ceil(wrist + 5*unit)).astype(int)
    roi = np.s_[y:end[1], x:end[0]]
    crop = image[roi]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    k = max(3, round(0.07*unit) | 1)
    dark = cv2.morphologyEx((gray < 48).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    score = np.inf
    for contour in contours:
        if not 0.12 < cv2.contourArea(contour) / unit**2 < 6:
            continue
        center, dims, _ = cv2.minAreaRect(contour)
        offset = np.asarray(center) + start - wrist
        along = (offset @ direction) / unit
        cross = abs(offset[0]*direction[1]-offset[1]*direction[0]) / unit
        if not (0.65 < along < 4.8 and cross < min(1.8, 0.7*along)):
            continue
        if not (0.65 < max(dims)/unit < 4.8 and min(dims) > 0.18*unit):
            continue
        # Check the path back to the wrist against the actual segmentation.
        probes = wrist + np.linspace(0.05, 0.85, 9)[:, None] * offset
        support = at_points(mask, probes[visible_points(probes, mask.shape)])
        if support.sum() < 2:
            continue
        cost = cross + 0.4*abs(along-2.2) - support.mean()
        if cost < score:
            score, best = cost, (contour, offset, max(dims))
    if best is None:
        return mask
    contour, offset, diameter = best
    device = np.zeros_like(gray)
    cv2.fillConvexPoly(device, cv2.convexHull(contour), 1)
    # Sample colour on the visible wrist. Only grow along the arm, only into
    # skin-coloured pixels connected to the band, never the whole search box.
    distance = np.linalg.norm(offset)
    axis = offset / distance
    base = wrist - start
    yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
    longitudinal = (xx-base[0])*axis[0] + (yy-base[1])*axis[1]
    lateral = np.abs((xx-base[0])*axis[1] - (yy-base[1])*axis[0])
    chroma = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)[:, :, 1:].astype(np.int16)
    sample = mask[roi] & (longitudinal > 0) & (longitudinal < 0.65*distance) & (lateral < unit*0.45)
    sample &= (chroma[:, :, 0] > 131) & (chroma[:, :, 1] < 129)
    if sample.sum() > 0.035*unit**2:
        tone = np.median(chroma[sample], axis=0)
        skin = (np.abs(chroma-tone) <= 12).all(axis=-1) & (chroma[:, :, 0] > 130) & (chroma[:, :, 1] < 130)
        corridor = ((longitudinal > -0.1*unit) & (longitudinal < distance + 2.7*unit)
                    & (lateral < 0.68*diameter + 0.18*np.maximum(0, longitudinal-distance)))
        combined = cv2.morphologyEx((device.astype(bool) | (corridor & skin)).astype(np.uint8),
                                    cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        _, labels = cv2.connectedComponents(combined)
        seed = np.argmax(device)
        device = labels == labels.flat[seed]
    extended = mask.copy()
    extended[roi] |= device.astype(bool)
    return extended if prompt.accepts(extended) else mask


def prepare_region(image, mask, points, protect):
    """Grow arm edges more than contacts and retain narrow structured highlights near the hand."""
    import cv2

    h, w = mask.shape
    scale = min(w / 1920, h / 1080)
    def morph(src, operation, radius):
        size = max(1, round(radius * scale)) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        return cv2.morphologyEx(src.astype(np.uint8), operation, kernel).astype(bool)

    contact = np.zeros_like(mask, np.uint8)
    tips = points[:, [4, 8, 12, 16, 20]].reshape(-1, 2)
    for pt in tips[visible_points(tips, mask.shape)]:
        cv2.circle(contact, tuple(pt.astype(int)), max(2, round(48*scale)), 1, -1)
    contact = contact.astype(bool)
    closed = morph(mask, cv2.MORPH_CLOSE, 2)
    grown = np.where(contact, morph(closed, cv2.MORPH_DILATE, 2), morph(closed, cv2.MORPH_DILATE, 8))
    guard = protect.copy()
    if contact.any():
        # Retain lines extending from the background into a contact. Do not protect
        # the entire transparent object or highlights on the middle of the wrist.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rim = contact & grown & ~morph(closed, cv2.MORPH_ERODE, 7)
        edge = cv2.Canny(gray, 70, 160)
        length = max(10, round(35*scale))
        lines = cv2.HoughLinesP(edge, 1, np.pi/180, length, minLineLength=length, maxLineGap=3)
        if lines is not None:
            structures = np.zeros_like(edge)
            # OpenCV may return either (N, 1, 4) or (N, 4).
            for x, y, u, v in lines.reshape(-1, 4):
                if closed[y, x] and closed[v, u]:
                    continue
                cv2.line(structures, (x,y), (u,v), 1, 2)
            guard |= rim & ((structures != 0) | ((gray > 224) & ~closed))
    return grown & ~guard, guard


def read_mask_overrides(directory, episode, resolution):
    """Load sparse masks keyed by episode-local row, source clock and side."""
    if directory is None:
        return {}, {}
    path = directory / f"episode_{episode.id:06d}.npz"
    if not path.is_file():
        return {}, {}
    w, h = resolution
    with np.load(path, allow_pickle=False) as data:
        def rows(prefix, with_side):
            keys = [f"{prefix}frame_index", f"{prefix}source_timestamp_ns", f"{prefix}masks"]
            if with_side:
                keys.append("side")
            if not any(key in data for key in keys):
                return {}
            if not all(key in data for key in keys):
                raise ValueError(f"{path}: incomplete {'arm' if with_side else 'protection'} mask arrays")
            frame, clock, masks = (data[key] for key in keys[:3])
            if (frame.ndim != 1 or frame.dtype.kind not in "iu"
                    or (frame < 0).any() or (frame >= episode.length).any()
                    or clock.dtype.kind not in "iu" or not np.array_equal(clock, episode.timestamps[frame])
                    or masks.shape != (len(frame), h, w) or masks.dtype.kind not in "bui"
                    or not np.isin(masks, [0, 1, 255]).all()):
                raise ValueError(f"{path}: {prefix}mask rows must match frame, source timestamp and resolution")
            index = frame.tolist()
            if with_side:
                side = data["side"]
                if side.shape != frame.shape or side.dtype.kind not in "iu" or not np.isin(side, [0, 1]).all():
                    raise ValueError(f"{path}: side must be 0 (left) or 1 (right)")
                index = list(zip(index, side.tolist()))
            if len(set(index)) != len(index):
                raise ValueError(f"{path}: duplicate {prefix}mask rows")
            return dict(zip(index, masks.astype(bool)))

        return rows("", True), rows("protect_", False)


def protect_hand(points, shape):
    import cv2

    mask = np.zeros(shape, dtype=np.uint8)
    inside = points[visible_points(points, shape)].astype(np.int32)
    if len(inside) >= 3:
        cv2.fillConvexPoly(mask, cv2.convexHull(inside), 1)
    return mask.astype(bool)


def warp_arm_mask(source, target, side, prompt):
    """Warp an adjacent reliable mask using forward/backward image flow on hand anchors."""
    import cv2

    start = source.reference[side]
    end = target.reference[side]
    shape = target.image.shape[:2]
    usable = visible_points(start, shape) & visible_points(end, shape)
    if usable.sum() < 6:
        return None
    prev = cv2.cvtColor(source.image, cv2.COLOR_BGR2GRAY)
    curr = cv2.cvtColor(target.image, cv2.COLOR_BGR2GRAY)
    start = start[usable].astype(np.float32)
    end = end[usable]
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(prev, curr, start, None)
    if moved is None:
        return None
    back, backward, _ = cv2.calcOpticalFlowPyrLK(curr, prev, moved, None)
    if back is None:
        return None
    reliable = (forward.ravel().astype(bool) & backward.ravel().astype(bool)
                & (np.linalg.norm(start - back, axis=1) <= 3)
                & (np.linalg.norm(moved - end, axis=1) <= max(12, prompt.palm_width * 0.20)))
    if reliable.sum() < 6:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(start[reliable], moved[reliable], ransacReprojThreshold=3)
    if affine is None or inliers is None or inliers.sum() < 6:
        return None
    scale = np.linalg.norm(affine[0, :2])
    if not 0.80 <= scale <= 1.25:
        return None
    mask = cv2.warpAffine(source.masks[side].astype(np.uint8), affine,
                          (shape[1], shape[0]), flags=cv2.INTER_NEAREST).astype(bool)
    return mask if prompt.accepts(mask) else None


def recover_arm_mask(previous, current, following, side, prompt):
    """Fill at most three missing masks bracketed by same-side direct detections."""
    if prompt is None:
        return None
    sizes = [(f.index, np.count_nonzero(f.masks[side])) for f in (*previous, current, *following)
             if f.masks[side] is not None]
    if not sizes:
        return None
    minimum = np.median([area for _, area in sizes]) * 0.5
    reliable = {idx for idx, area in sizes if area >= minimum}
    if current.index in reliable:
        return None
    left = next((frame for frame in reversed(previous) if frame.index in reliable), None)
    right = next((frame for frame in following if frame.index in reliable), None)
    if left is None or right is None or right.index - left.index > MAX_GAP + 1:
        return None
    between = [frame for frame in (*previous, current, *following) if left.index < frame.index < right.index]
    if any(not frame.present[side] or frame.manual[side] for frame in between):
        return None
    import cv2

    try:
        a = warp_arm_mask(left, current, side, prompt)
        b = warp_arm_mask(right, current, side, prompt)
    except cv2.error:
        return None
    if a is None or b is None or (a & b).sum() < 0.50 * (a | b).sum():
        return None
    mask = a & b
    return mask if prompt.accepts(mask) else None
