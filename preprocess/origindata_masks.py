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
    wrist: np.ndarray | None = None
    axis: np.ndarray | None = None
    unit: float = 0.

    @classmethod
    def build(cls, current, opposite, shape, *, supplier=None):
        palm = current[PALM]
        visible = visible_points(palm, shape)
        # Supplier points locate a forearm candidate when the RGB palm is
        # occluded. In that case require a detector box before prompting SAM2.
        requires_box = visible.sum() < 3
        if requires_box:
            if supplier is None or visible_points(supplier[PALM], shape).sum() < 3:
                return None
            arm_palm = supplier[PALM]
            positive = arm_palm[visible_points(arm_palm, shape)]
        else:
            arm_palm = palm
            positive = palm[visible]
        other = opposite[PALM]
        width = (np.linalg.norm(arm_palm[1] - arm_palm[3])
                 if np.isfinite(arm_palm[[1, 3]]).all() else np.linalg.norm(np.ptp(positive, axis=0)))
        if not np.isfinite(width) or width < 2:
            return None
        arm = np.empty((0, 2))
        axis = None
        unit = width
        if visible_points(arm_palm[[0, 2]], shape).all():
            wrist = arm_palm[0]
            direction = wrist - arm_palm[2]
            length = np.linalg.norm(direction)
            if length >= 2:
                axis = direction / length
                unit = max(length, width)
                probes = wrist + np.arange(0.30, 4.1, 0.45)[:, None] * unit * axis
                arm = probes[visible_points(probes, shape)]
        fingers = (supplier if requires_box else current)[[3, 4, 7, 8, 11, 12, 15, 16, 19, 20]]
        fingers = fingers[visible_points(fingers, shape)]
        return cls(positive, arm, other[visible_points(other, shape)], width,
                   axis is not None, requires_box, fingers, arm_palm[0], axis, unit)

    def accepts(self, mask):
        if not mask.any() or mask.mean() >= 0.60 or at_points(mask, self.other).any():
            return False
        palm = at_points(mask, self.points)
        hand = len(palm) >= 3 and palm.sum() >= 3
        forearm = len(self.arm) >= 2 and at_points(mask, self.arm).sum() >= 2
        return bool(hand or forearm)


def partition(mask, prompt):
    """Split a combined instance at the wrist for local coverage comparisons."""
    if prompt.axis is None:
        return {"hand": mask}
    y, x = np.nonzero(mask)
    arm = np.zeros_like(mask)
    arm[y, x] = ((x-prompt.wrist[0])*prompt.axis[0] +
                 (y-prompt.wrist[1])*prompt.axis[1]) > 0.15*prompt.unit
    return {"hand": mask & ~arm, "arm": arm}


def _accessory_score(center, area, prompt, old_center, old_prompt):
    if prompt is None or prompt.axis is None or not 0.025 < area / prompt.unit**2 < 5.5:
        return np.inf
    direction = (center - prompt.wrist) / prompt.unit
    along = direction @ prompt.axis
    lateral = abs(direction @ np.array([-prompt.axis[1], prompt.axis[0]]))
    if not 0.05 < along < 4.8 or lateral > min(1.65, 0.55 + 0.38*along):
        return np.inf
    cost = lateral + 0.24 * abs(along-1.6)
    if old_center is not None and old_prompt is not None and old_prompt.axis is not None:
        expected = old_center + prompt.wrist - old_prompt.wrist
        cost += min(1.5, np.linalg.norm(center-expected)/prompt.unit) * 0.55
    return cost


def assign_parts(regions, prompts, wanted, shape, previous=None):
    """Assign anatomical masks first, then attach separate accessories to one arm."""
    import cv2
    from scipy.spatial import cKDTree

    masks = [None, None]
    parts = [{}, {}]
    accessories = []
    old_centers = [None, None]
    if previous is not None:
        for side, part in enumerate(previous.parts):
            if "wearable" in part and not previous.manual[side]:
                moments = cv2.moments(part["wearable"].astype(np.uint8), binaryImage=True)
                if moments["m00"]:
                    old_centers[side] = np.array([moments["m10"], moments["m01"]])/moments["m00"]
    for text, dims, packed in regions:
        small = np.unpackbits(packed, count=int(np.prod(dims))).reshape(dims)
        mask = cv2.resize(small, shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        if text in ("wristband", "wristwatch", "wrist sensor", "sleeve cuff"):
            # One prediction may contain a device on each arm.
            count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            for k in range(1, count):
                scores = [_accessory_score(centers[k], stats[k, 4], p, old_centers[s],
                                           previous.prompts[s] if previous else None)
                          for s, p in enumerate(prompts)]
                side = int(np.argmin(scores))
                if wanted[side] and scores[side] < 2.2 and scores[side] + 0.1 < scores[1-side]:
                    accessories.append((side, text, labels == k))
            continue
        matches = []
        for side, prompt in enumerate(prompts):
            if prompt is None:
                continue
            if text == "forearm":
                anchors = np.vstack((prompt.points[:1], prompt.arm))
            elif text == "wrist":
                anchors = np.vstack((prompt.points[:1], prompt.arm[:2]))
            elif text == "hand":
                anchors = np.vstack((prompt.points, prompt.fingers))
            else:
                anchors = np.vstack((prompt.points, prompt.arm, prompt.fingers))
            if at_points(mask, anchors).any():
                matches.append((side, anchors))
        if len(matches) == 2:
            anchors = np.vstack([pts for _, pts in matches])
            sides = np.concatenate([np.full(len(pts), s) for s, pts in matches])
            y, x = np.nonzero(mask)
            nearest = sides[cKDTree(anchors).query(np.column_stack((x, y)))[1]]
        for side, _ in matches:
            if not wanted[side]:
                continue
            part = mask
            if len(matches) == 2:
                part = mask.copy()
                part[y[nearest != side], x[nearest != side]] = False
            if at_points(part, prompts[side].other).any():
                continue
            masks[side] = part if masks[side] is None else masks[side] | part
    for side, mask in enumerate(masks):
        if mask is None:
            continue
        prompt = prompts[side]
        # The arm must connect to a cuff. Wrist devices may have a small gap.
        arm = partition(mask, prompt).get("arm")
        radius = min(round(min(shape)*.12), max(1, round(0.28*prompt.unit)))
        near = cv2.dilate(mask.astype(np.uint8), np.ones((2*radius+1,)*2, np.uint8)).astype(bool)
        for s, text, candidate in accessories:
            if s != side or at_points(candidate, prompt.other).any() or not (candidate & near).any():
                continue
            if text == "sleeve cuff":
                if arm is None or not (candidate & cv2.dilate(arm.astype(np.uint8), np.ones((5,5), np.uint8))).any():
                    continue
            else:
                if "wearable" in parts[side]:
                    parts[side]["wearable"] |= candidate
                else:
                    parts[side]["wearable"] = candidate
            mask |= candidate
    return masks, parts


def refine_anatomy(image, mask, points, prompt, band=None):
    """Restrict automatic instances to this hand and its forearm, before any growth."""
    import cv2

    h, w = mask.shape
    unit = prompt.unit
    anchors = points[visible_points(points, mask.shape)]
    if len(anchors) < 3 or not 2 <= unit <= min(h, w)*0.55:
        return np.zeros_like(mask)
    hand = np.zeros((h, w), np.uint8)
    hull = cv2.convexHull(anchors.astype(np.int32))
    cv2.fillConvexPoly(hand, hull, 1)
    cv2.polylines(hand, [hull], True, 1, max(3, round(0.75*unit)))
    arm = np.zeros_like(hand)
    if prompt.axis is not None:
        origin, axis = prompt.wrist, prompt.axis
        normal = np.array([-axis[1], axis[0]])
        end = origin + axis * 6 * unit
        corners = [origin + normal * unit * .65, origin - normal * unit * .65,
                   end - normal * unit * 2.5, end + normal * unit * 2.5]
        cv2.fillConvexPoly(arm, np.rint(corners).astype(np.int32), 1)
    zone = (hand | arm).astype(bool)
    if band is not None:
        zone |= band
    # Remove detached pieces of the manipulated object, even if the same
    # prediction contained a legitimate palm on the far side of the object.
    bounded = mask & zone
    _, labels = cv2.connectedComponents(bounded.astype(np.uint8))
    seeds = np.vstack((prompt.points, prompt.arm, prompt.fingers))
    keep = np.unique(at_points(labels, seeds))
    allowed = np.zeros(labels.max()+1, bool)
    allowed[keep] = True
    allowed[0] = False
    bounded = allowed[labels]
    if band is not None:
        bounded |= band
    if prompt.axis is None or not bounded.any():
        return bounded

    # Use colour measured at this wrist, not a global colour mask. Allow
    # skin beyond a strap only when it is connected to the wrist corridor.
    x, y, rw, rh = cv2.boundingRect(zone.astype(np.uint8))
    roi = np.s_[y:y+rh, x:x+rw]
    crop = image[roi]
    crcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)[:, :, 1:].astype(np.int16)
    yy, xx = np.ogrid[y:y+rh, x:x+rw]
    dx, dy = xx-origin[0], yy-origin[1]
    along = dx*axis[0] + dy*axis[1]
    lateral = np.abs(dx*axis[1] - dy*axis[0])
    warm = (crcb[:, :, 0] > 132) & (crcb[:, :, 1] < 128)
    sample = bounded[roi] & warm & (np.abs(along) < .45*unit) & (lateral < .35*unit)
    if sample.sum() < .025*unit**2:
        return bounded
    tone = np.median(crcb[sample], axis=0)
    skin = (warm & (np.abs(crcb-tone) <= 13).all(axis=-1) & zone[roi])
    skin &= (along > 0) | (hand[roi] != 0)
    # Join only the support map. Never directly erase the gap between components.
    size = max(3, round(.40*unit) | 1)
    linked = cv2.dilate((skin | bounded[roi]).astype(np.uint8), np.ones((size, size), np.uint8))
    _, blobs = cv2.connectedComponents(linked)
    supported = np.isin(blobs, np.unique(blobs[sample]))
    bounded[roi] |= skin & supported
    return bounded


def include_wearable(image, mask, points, prompt, parts=None):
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
    band = device.astype(bool)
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
    if not prompt.accepts(extended):
        return mask
    if parts is not None:
        parts["wearable"] = np.zeros_like(mask)
        parts["wearable"][roi] = band
    return extended


def persistent_edges(gray, edge, region, neighbors):
    """Keep nearby texture only where image flow leads to another visible edge."""
    import cv2

    stable = np.zeros_like(region)
    y, x = np.nonzero(region & (edge != 0))
    if not len(x) or not neighbors:
        return stable
    # Bound flow cost on densely patterned fabric.
    step = max(1, int(np.ceil(len(x)/2000)))
    pts = np.column_stack((x[::step], y[::step])).astype(np.float32)
    for image in neighbors:
        other = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray, other, pts, None)
        if moved is None:
            continue
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(other, gray, moved, None)
        if back is None:
            continue
        visible = (visible_points(moved, gray.shape) & (ok.ravel() != 0) & (reverse.ravel() != 0)
                   & (np.linalg.norm(back-pts, axis=1) <= 1.5))
        edges = cv2.dilate(cv2.Canny(other, 70, 160), np.ones((3, 3), np.uint8))
        supported = at_points(edges, moved[visible]) != 0
        u, v = pts[visible][supported].astype(int).T
        stable[v, u] = True
    return cv2.dilate(stable.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def prepare_region(image, mask, points, protect, neighbors=()):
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
    grown = np.where(contact, morph(closed, cv2.MORPH_DILATE, 2), morph(closed, cv2.MORPH_DILATE, 5))
    guard = protect.copy()
    if contact.any():
        # Retain lines extending from the background into a contact. Do not protect
        # the entire transparent object or highlights on the middle of the wrist.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rim = contact & grown & ~morph(closed, cv2.MORPH_ERODE, 7)
        edge = cv2.Canny(gray, 70, 160)
        # Texture outside the original segmentation is never a reason to
        # preserve a whole patch of skin inside a transparent object.
        border = grown & ~closed & morph(contact, cv2.MORPH_DILATE, 36)
        guard |= border & (persistent_edges(gray, edge, border, neighbors) | (gray > 224))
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


def warp_arm_mask(source, target, side, prompt, part=None):
    """Warp an adjacent reliable mask using forward/backward image flow on hand anchors."""
    import cv2

    start = source.points[side]
    end = target.points[side]
    shape = target.image.shape[:2]
    usable = visible_points(start, shape) & visible_points(end, shape)
    prev = cv2.cvtColor(source.image, cv2.COLOR_BGR2GRAY)
    curr = cv2.cvtColor(target.image, cv2.COLOR_BGR2GRAY)
    start = start[usable].astype(np.float32)
    end = end[usable]
    seed = source.masks[side] if part is None else source.parts[side][part]
    if part in ("arm", "wearable"):
        # A rotating wrist moves independently of the fingertips.
        corners = cv2.goodFeaturesToTrack(prev, 60, 0.01, 4, mask=seed.astype(np.uint8))
        if corners is not None and len(corners) >= 6:
            start = corners.reshape(-1, 2)
            end = None
    if len(start) < 6:
        return None
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(prev, curr, start, None)
    if moved is None:
        return None
    back, backward, _ = cv2.calcOpticalFlowPyrLK(curr, prev, moved, None)
    if back is None:
        return None
    reliable = (forward.ravel().astype(bool) & backward.ravel().astype(bool)
                & (np.linalg.norm(start - back, axis=1) <= 3))
    if end is not None:
        reliable &= np.linalg.norm(moved - end, axis=1) <= max(12, prompt.palm_width * 0.20)
    if reliable.sum() < 6:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(start[reliable], moved[reliable], ransacReprojThreshold=3)
    if affine is None or inliers is None or inliers.sum() < 6:
        return None
    scale = np.linalg.norm(affine[0, :2])
    if not 0.80 <= scale <= 1.25:
        return None
    mask = cv2.warpAffine(seed.astype(np.uint8), affine,
                          (shape[1], shape[0]), flags=cv2.INTER_NEAREST).astype(bool)
    if part is not None:
        # Reject newly occluded pixels. Compare only within the warped part.
        loc = np.nonzero(mask)
        inv = cv2.invertAffineTransform(affine)
        xy = np.column_stack((loc[1], loc[0])) @ inv[:, :2].T + inv[:, 2]
        x, y = np.rint(xy).astype(int).T
        old = source.image[y.clip(0, shape[0]-1), x.clip(0, shape[1]-1)]
        mask[loc] = np.abs(old.astype(np.int16)-target.image[loc]).mean(axis=1) < 38
        return mask
    return mask if prompt.accepts(mask) else None


def recover_arm_mask(previous, current, following, side, prompt, part=None):
    """Fill at most three missing masks bracketed by same-side direct detections."""
    if prompt is None:
        return None
    sizes = []
    for f in (*previous, current, *following):
        mask = f.masks[side] if part is None else f.parts[side].get(part)
        if mask is not None and not f.manual[side]:
            area = np.count_nonzero(mask)
            if area:
                sizes.append((f.index, area))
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
        a = warp_arm_mask(left, current, side, prompt, part)
        b = warp_arm_mask(right, current, side, prompt, part)
    except cv2.error:
        return None
    if a is None or b is None or not a.any() or (a & b).sum() < 0.50 * (a | b).sum():
        return None
    mask = a & b
    if part is not None:
        if at_points(mask, prompt.other).any():
            return None
        return mask
    return mask if prompt.accepts(mask) else None
