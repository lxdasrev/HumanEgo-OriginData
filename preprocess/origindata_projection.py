"""Register the supplier hand to head_left independently of the SLAM poses."""
import numpy as np

from preprocess.origindata_geometry import GRIPPER_EDGES, gripper_vertices


SOURCE_NAMES = ("hidden", "rgb", "rgb_crop", "profile", "neighbor", "interpolated",
                "rgb_2d", "supplier_2d", "partial_palm")
FAILURE_NAMES = ("none", "not_detected", "invalid_pose", "missing_reference", "insufficient_points",
                 "tip_not_visible", "registration_failed", "outside_image", "projection_error")


def reference_failure(projector, points, reference, tips):
    visible = projector.visible_pixels(reference) & np.isfinite(points).all(axis=1)
    if not visible.any():
        return "missing_reference"
    if not visible[list(tips)].all():
        return "tip_not_visible"
    return "insufficient_points" if visible.sum() < 6 else "registration_failed"


def associate_hand_landmarks(candidates, supplier_pixels):
    """Match detections to the supplier's left/right tracks by their palm positions."""
    palm_indices = [0, 5, 9, 13, 17]
    palms = supplier_pixels[:, palm_indices]
    palm_size = np.linalg.norm(palms[:, 0] - palms[:, 2], axis=1)
    assigned = np.full((2, 21, 2), np.nan)
    best = np.full(2, np.inf)
    for candidate in candidates:
        distances = np.linalg.norm(palms - candidate[palm_indices], axis=-1)
        scores = np.full(2, np.inf)
        for side, errors in enumerate(distances):
            observed = np.isfinite(errors)
            if observed.sum() >= 3:
                scores[side] = np.median(errors[observed])
        side = int(np.argmin(scores))
        score = scores[side]
        size = palm_size[side]
        if (score <= max(24.0, 0.75 * size) and score < best[side]
                and scores[1 - side] > score + max(12.0, 0.15 * size)):
            assigned[side] = candidate
            best[side] = score
    return assigned


class MediaPipeHandDetector:
    """Read landmarks from the delivered RGB frame in supplier joint order."""

    def __init__(self, weights_dir):
        model_path = weights_dir / "mediapipe" / "hand_landmarker.task"
        if not model_path.is_file():
            raise FileNotFoundError(f"MediaPipe checkpoint missing: {model_path}")

        import mediapipe as mp

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
        )
        self.mp = mp
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _detect(self, frame, supplier_pixels):
        import cv2

        h, w = frame.shape[:2]
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.detector.detect(image)
        candidates = [
            np.asarray([(p.x * w, p.y * h) for p in landmarks])
            for landmarks in result.hand_landmarks if len(landmarks) == 21
        ]
        return associate_hand_landmarks(candidates, supplier_pixels)

    def __call__(self, frame, supplier_pixels):
        """Retry only missed hands at higher local resolution, keeping full-image coordinates."""
        detected = self._detect(frame, supplier_pixels)
        self.cropped = np.zeros(2, dtype=bool)
        h, w = frame.shape[:2]
        for side in np.flatnonzero(~np.isfinite(detected).all(axis=(1, 2))):
            hand = supplier_pixels[side]
            visible = np.isfinite(hand).all(axis=1) & (hand >= 0).all(axis=1) & (hand < [w, h]).all(axis=1)
            if visible.sum() < 5:
                continue
            lower, upper = hand[visible].min(axis=0), hand[visible].max(axis=0)
            span = round(float(np.max(upper-lower)) * 1.9)
            if span < 32 or span > max(h, w):
                continue
            # Keep the palm centred even at an image edge. Padding must not
            # mirror a second hand into the detector's field of view.
            origin = np.floor((lower + upper - span)/2).astype(int)
            x, y = origin
            patch = np.zeros((span, span, 3), dtype=frame.dtype)
            l, t, r, b = max(0, x), max(0, y), min(w, x+span), min(h, y+span)
            patch[t-y:b-y, l-x:r-x] = frame[t:b, l:r]
            local = self._detect(patch, supplier_pixels - origin)
            if np.isfinite(local[side]).all():
                detected[side] = local[side] + origin
                self.cropped[side] = True
        return detected

    def close(self):
        self.detector.close()


class Projector:
    def __init__(self, config, calibration_id, binding, *, resolution=None):
        from preprocess.origindata_geometry import rigid_transform

        self.automatic = config is None
        if self.automatic:
            config = {"resolution": resolution, "distortion": []}
            self.view_from_supplier = np.eye(4)
        else:
            if config.get("verified_on_video") is not True:
                raise ValueError("video export requires a projection profile verified on the delivered head_left video")
            if config["calibration_id"] != calibration_id:
                raise ValueError(f"projection profile does not match episode camera binding {calibration_id}")
            self.view_from_supplier = rigid_transform(config["view_from_supplier"], "view_from_supplier")
        self.intrinsics = np.asarray(config.get("intrinsics", binding["K_left"]), dtype=float)
        self.distortion = np.asarray(config["distortion"], dtype=float)
        self.resolution = tuple(config["resolution"] or ())
        scale = min(self.resolution[0]/1920, self.resolution[1]/1080) if len(self.resolution) == 2 else 1
        self.max_error = float(config.get("max_median_error_px", 12*scale))
        self.max_tip_error = float(config.get("max_tip_error_px", 25*scale))
        if (self.intrinsics.shape != (3, 3) or not np.isfinite(self.intrinsics).all()
                or not np.allclose(self.intrinsics[2], [0, 0, 1])
                or np.any(np.diag(self.intrinsics)[:2] <= 0)
                or self.distortion.shape not in ((0,), (4,), (5,), (8,), (12,), (14,))
                or not np.isfinite(self.distortion).all()
                or len(self.resolution) != 2 or min(self.resolution) <= 0
                or not np.isfinite([self.max_error, self.max_tip_error]).all()
                or min(self.max_error, self.max_tip_error) <= 0):
            raise ValueError("invalid projection profile intrinsics, distortion, resolution or error limits")

    def pixels(self, points):
        import cv2

        output = np.full((len(points), 2), np.nan)
        valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-4)
        if valid.any():
            output[valid] = cv2.projectPoints(
                points[valid], np.zeros(3), np.zeros(3), self.intrinsics, self.distortion
            )[0][:, 0]
        return output

    def visible_pixels(self, reference):
        w, h = self.resolution
        return ((reference[:, 0] >= 0) & (reference[:, 0] < w)
                & (reference[:, 1] >= 0) & (reference[:, 1] < h))

    def quality(self, points, reference, tips, transform=None):
        transform = self.view_from_supplier if transform is None else transform
        view = points @ transform[:3, :3].T + transform[:3, 3]
        uv = self.pixels(view)
        inside = self.visible_pixels(reference)
        errors = np.linalg.norm(uv - reference, axis=1)
        visible = inside & np.isfinite(errors)
        median = float(np.median(errors[visible])) if visible.any() else np.nan
        front = (view[np.isfinite(points).all(axis=1), 2] > 1e-4).all()
        ok = (front and np.count_nonzero(visible) >= 6 and np.all(visible[list(tips)])
              and median <= self.max_error and np.max(errors[list(tips)]) <= self.max_tip_error)
        return ok, median

    def register(self, points, reference, tips):
        ok, error = self.quality(points, reference, tips)
        if ok:
            return self.view_from_supplier, error
        if not self.automatic:
            return None, error

        import cv2

        finite = np.isfinite(points).all(axis=1)
        use = finite & self.visible_pixels(reference)
        if not use[list(tips)].all():
            return None, error
        # The tips must pass the final test without having influenced the fit.
        use[list(tips)] = False
        xyz = np.ascontiguousarray(points[use], dtype=np.float64)
        uv = np.ascontiguousarray(reference[use], dtype=np.float64)
        if len(xyz) < 6:
            return None, error
        origin = xyz.mean(axis=0)
        xyz -= origin
        ok, rv, tv, inliers = cv2.solvePnPRansac(
            xyz, uv, self.intrinsics, self.distortion, iterationsCount=100,
            reprojectionError=self.max_error, confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
        )
        if ok and inliers is not None and len(inliers) >= max(6, (len(xyz) + 1) // 2):
            keep = inliers.ravel()
            rv, tv = cv2.solvePnPRefineLM(xyz[keep], uv[keep], self.intrinsics, self.distortion, rv, tv)
            transform, candidate_error = self._check_fit(points, reference, tips, origin, rv, tv)
            if transform is not None:
                return transform, candidate_error

        # When finger articulation differs between trackers, try a fit that omits
        # the distal joints of the other three fingers. Tips remain held out.
        proximal = np.isin(np.flatnonzero(use), [0, 1, 2, 3, 5, 6, 7, 9, 10, 13, 14, 17, 18])
        for selected in (slice(None), proximal):
            sample = np.ascontiguousarray(xyz[selected])
            pixels = np.ascontiguousarray(uv[selected])
            if len(sample) < 6:
                continue
            for method in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_ITERATIVE):
                try:
                    ok, rv, tv = cv2.solvePnP(sample, pixels, self.intrinsics, self.distortion, flags=method)
                    if ok:
                        transform, candidate_error = self._check_fit(points, reference, tips, origin, rv, tv)
                        if transform is not None:
                            return transform, candidate_error
                except cv2.error:
                    continue
        return None, error

    def _check_fit(self, points, reference, tips, origin, rotation, translation):
        import cv2

        axes, _ = cv2.Rodrigues(rotation)
        offset = translation.ravel() - axes @ origin
        camera_points = points[np.isfinite(points).all(axis=1)] @ axes.T + offset
        if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 1e-4):
            return None, np.nan
        transform = np.eye(4)
        transform[:3, :3] = axes
        transform[:3, 3] = offset
        ok, error = self.quality(points, reference, tips, transform)
        return (transform if ok else None), error

    def segments(self, pose_view, width, finger_length, root_depth):
        local = gripper_vertices(width, finger_length, root_depth)
        return self.clip_segments(self.pixels(local @ pose_view[:3, :3].T + pose_view[:3, 3]))

    def clip_segments(self, uv):
        if not np.isfinite(uv).all() or np.abs(uv).max() > 1_000_000:
            return ()
        w, h = self.resolution
        import cv2

        pixels = np.rint(uv).astype(int)
        segments = []
        for a, b in GRIPPER_EDGES:
            visible, start, stop = cv2.clipLine((0, 0, w, h), tuple(map(int, pixels[a])), tuple(map(int, pixels[b])))
            if visible:
                segments.append((start, stop))
        return segments
