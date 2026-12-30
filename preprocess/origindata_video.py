"""Synchronized OriginData video decode, projection and encoding."""
from collections import deque
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby, islice
import logging
from pathlib import Path
from shutil import copyfile

import numpy as np

from preprocess.origindata_geometry import gripper_vertices, opening_axis
from preprocess.origindata_projection import FAILURE_NAMES, SOURCE_NAMES, reference_failure
from preprocess.origindata_masks import (
    MAX_GAP, HandPrompt, include_wearable, partition, protect_hand, prepare_region, read_mask_overrides,
    recover_arm_mask, refine_anatomy,
)


HIDDEN, RELIABLE, APPROXIMATE_3D, APPROXIMATE_2D = range(4)

LOG = logging.getLogger(__name__)
TIME_BASE = Fraction(1, 1_000_000_000)
# The source manifest serializes shard bounds to microseconds.
BOUNDARY_TOLERANCE = Fraction(1, 1_000_000)


def source_frames(episode):
    import av

    start, stop = episode.start_and_stop
    if stop <= start or start < 0:
        raise ValueError("invalid half-open video interval")
    if episode.meta["video_timestamp_range_semantics"] != "half_open_shard":
        raise ValueError("unsupported video timestamp range semantics")
    delivery = np.asarray(episode.columns["timestamp"], dtype=float)
    if not np.isfinite(delivery).all() or abs(delivery[0]) > 1e-5 or np.any(np.diff(delivery) <= 0):
        raise ValueError("invalid per-row presentation timeline")
    fps = float(episode.meta["delivery_fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("invalid delivery FPS")
    with av.open(str(episode.video)) as source:
        stream = source.streams.video[0]
        if start > 0:
            source.seek(int((start - BOUNDARY_TOLERANCE) // stream.time_base), stream=stream)
        first = previous = None
        count = 0
        for image in source.decode(stream):
            if image.pts is None or image.time_base is None:
                raise ValueError("source video frame without PTS")
            absolute = image.pts * image.time_base
            if absolute < start - BOUNDARY_TOLERANCE:
                continue
            if absolute >= stop - BOUNDARY_TOLERANCE:
                break
            if count >= episode.length:
                raise ValueError(f"source has an extra video frame at row {count}")
            if previous is not None and absolute <= previous:
                raise ValueError(f"non-increasing video PTS at frame {count}")
            if first is None:
                first = absolute
                if abs(first - start) > BOUNDARY_TOLERANCE:
                    raise ValueError(f"first video frame PTS {float(first)} does not match the shard start {float(start)}")
            relative = absolute - first
            if abs(float(relative) - delivery[count]) >= 0.25 / fps:
                raise ValueError(f"video PTS and data timestamp disagree at frame {count}")
            yield image, round(relative / TIME_BASE)
            previous = absolute
            count += 1
        if count != episode.length:
            raise ValueError(f"source has {count} video frames, Parquet has {episode.length}")


@contextmanager
def video_writer(path, width, height, fps):
    import av

    options = {"video_track_timescale": str(TIME_BASE.denominator)}
    with av.open(str(path), "w", format="mp4", options=options) as output:
        rate = Fraction(str(fps)).limit_denominator(1001)
        stream = output.add_stream("libx264", rate=rate)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = TIME_BASE
        stream.codec_context.max_b_frames = 0
        stream.options = {"crf": "18", "preset": "fast", "profile": "high"}

        def write(frame, pts_ns):
            image = frame if isinstance(frame, av.VideoFrame) else av.VideoFrame.from_ndarray(frame, format="bgr24")
            image.pts, image.time_base = int(pts_ns), TIME_BASE
            for packet in stream.encode(image):
                output.mux(packet)

        yield write
        for packet in stream.encode():
            output.mux(packet)


def video_resolution(path):
    import av

    with av.open(str(path)) as video:
        if not video.streams.video:
            raise ValueError(f"{Path(path).name}: no video stream")
        codec = video.streams.video[0].codec_context
        return codec.width, codec.height


def verify_pts(path, expected):
    import av

    label = Path(path).name
    with av.open(str(path)) as video:
        if not video.streams.video:
            raise ValueError(f"{label}: no video stream")
        count = 0
        for frame in video.decode(video=0):
            if count >= len(expected):
                raise ValueError(f"{label}: extra video frame {count}")
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"{label}: missing PTS at frame {count}")
            received = round(frame.pts * frame.time_base / TIME_BASE)
            if received != expected[count]:
                raise ValueError(f"{label}: PTS mismatch at frame {count} "
                                 f"(expected {expected[count]} ns, got {received} ns)")
            count += 1
    if count != len(expected):
        raise ValueError(f"{label}: missing video frame {count} (got {count}, expected {len(expected)})")


def copy_original_video(episode, path, expected=None):
    import av

    try:
        method = _stream_copy(episode, path)
        if expected is not None:
            verify_pts(path, expected)
        return method
    except (ValueError, av.error.FFmpegError) as exc:
        LOG.info("encoding exact original interval for %s: %s", path, exc)
        with video_writer(path, *video_resolution(episode.video), episode.meta["delivery_fps"]) as write:
            for frame, pts in source_frames(episode):
                write(frame, pts)
        if expected is not None:
            verify_pts(path, expected)
        return "reencoded"


def _stream_copy(episode, path):
    """Preserve the compressed source video, trimming at a keyframe when needed."""
    import av

    start, stop = episode.start_and_stop
    with av.open(str(episode.video)) as source:
        stream = source.streams.video[0]
        if stream.codec_context.name != "h264":
            raise ValueError("non-H.264 input")
        complete = (
            abs(start) <= BOUNDARY_TOLERANCE
            and stream.start_time == 0
            and stream.frames == episode.length
            and stream.duration is not None
            and abs(stop - stream.duration * stream.time_base) <= BOUNDARY_TOLERANCE
        )
        if not complete:
            copy_video_interval(source, stream, path, start, stop)

    if complete:
        copyfile(episode.video, path)
    return "copy" if complete else "remux"


def copy_video_interval(source, stream, path, start, stop):
    import av

    timescale = str(stream.time_base.denominator)
    options = {"video_track_timescale": timescale, "movie_timescale": timescale, "avoid_negative_ts": "disabled"}
    with av.open(str(path), "w", format="mp4", options=options) as output:
        target = output.add_stream_from_template(stream)
        target.time_base = stream.time_base
        first_pts = None
        for packet in source.demux(stream):
            if packet.pts is None or packet.dts is None:
                continue
            absolute = packet.pts * packet.time_base
            if absolute < start - BOUNDARY_TOLERANCE or absolute >= stop - BOUNDARY_TOLERANCE:
                continue
            if first_pts is None:
                if not packet.is_keyframe or abs(absolute - start) > BOUNDARY_TOLERANCE:
                    raise ValueError("the original-video interval must begin on a keyframe for stream copy")
                first_pts = absolute
            offset = round(first_pts / packet.time_base)
            packet.pts -= offset
            packet.dts -= offset
            packet.stream = target
            output.mux(packet)
        if first_pts is None:
            raise ValueError("the original-video interval contains no video packets")


def overlay(image, segments_by_side, modes):
    import cv2

    canvas = image.copy()
    for side, color in enumerate(((45, 170, 255), (255, 200, 75))):
        for start, stop in segments_by_side[side]:
            if modes[side] == RELIABLE:
                cv2.line(canvas, start, stop, color, 3, cv2.LINE_AA)
                continue
            a = np.asarray(start, dtype=float)
            delta = np.asarray(stop) - a
            length = np.linalg.norm(delta)
            if length < 1:
                continue
            # Leave a gap even when the visible part of an edge is short.
            count = max(1, int(np.ceil(length / 14)))
            for i in range(count):
                p = np.rint(a + delta * (i / count)).astype(int)
                q = np.rint(a + delta * ((i + 0.64) / count)).astype(int)
                cv2.line(canvas, tuple(p), tuple(q), color, 2, cv2.LINE_AA)
    return canvas


@dataclass
class VideoFrame:
    index: int
    pts: int
    image: np.ndarray
    reference: np.ndarray
    points: np.ndarray
    present: np.ndarray
    view_from_supplier: list
    direct_lines: list
    errors: np.ndarray
    prompts: list
    masks: list
    manual: np.ndarray
    protect: np.ndarray
    supplied: np.ndarray
    sources: np.ndarray
    failures: np.ndarray
    parts: list


def projected_lines(frame, side, transform, track, projector, finger_length, root_depth):
    pose_view = transform @ np.linalg.solve(track.world_from_supplier[frame], track.pose_world[frame, side])
    return projector.segments(pose_view, track.width_m[frame, side], finger_length, root_depth)


def video_frames(episode, track, settings, projector, detector, inpainter, arm_overrides, protected,
                 finger_length, root_depth):
    import cv2

    xyz = episode.hand("joints_3d_camera_m")
    supplied = episode.hand("joints_2d_pixel")
    detected = episode.hand("detected")
    supplied[~detected] = np.nan
    supplied[(supplied == 0).all(axis=-1)] = np.nan
    tips = (settings.joint_indices[2], settings.joint_indices[4])
    instances = inpainter.instances(episode) if hasattr(inpainter, "instances") else None
    previous = None
    for idx, (source, pts) in enumerate(source_frames(episode)):
        if (source.width, source.height) != projector.resolution:
            raise ValueError(f"frame {idx}: resolution differs from the projection profile")
        image = source.to_ndarray(format="bgr24")
        shape = image.shape[:2]
        reference = np.full_like(supplied[idx], np.nan)
        if detector is not None:
            try:
                reference = detector(image, supplied[idx])
            except (ValueError, RuntimeError, cv2.error) as exc:
                LOG.warning("episode %s frame %s hand detection failed: %s", episode.id, idx, exc)
        confirmed = reference if projector.automatic else supplied[idx]
        manual = np.array([(idx, side) in arm_overrides for side in range(2)])
        present = detected[idx] | np.isfinite(reference).all(axis=-1).any(axis=-1) | manual
        points = np.where(np.isfinite(reference).all(axis=-1, keepdims=True), reference, supplied[idx])
        points[~present] = np.nan
        transforms, lines = [None, None], [(), ()]
        sources = np.zeros(2, dtype=np.uint8)
        failures = np.where(detected[idx], FAILURE_NAMES.index("invalid_pose"),
                            FAILURE_NAMES.index("not_detected")).astype(np.uint8)
        errors = np.full(2, np.nan)
        for side in np.flatnonzero(track.pose_valid[idx]):
            try:
                transform, errors[side] = projector.register(xyz[idx, side], confirmed[side], tips)
                if transform is None:
                    failures[side] = FAILURE_NAMES.index(reference_failure(
                        projector, xyz[idx, side], confirmed[side], tips))
                else:
                    lines[side] = projected_lines(idx, side, transform, track, projector, finger_length, root_depth)
                    if lines[side]:
                        transforms[side] = transform
                        cropped = getattr(detector, "cropped", (False, False))[side]
                        name = ("rgb_crop" if cropped else "rgb") if projector.automatic else "profile"
                        sources[side] = SOURCE_NAMES.index(name)
                        failures[side] = 0
                    else:
                        failures[side] = FAILURE_NAMES.index("outside_image")
            except (cv2.error, np.linalg.LinAlgError) as exc:
                failures[side] = FAILURE_NAMES.index("projection_error")
                LOG.warning("episode %s frame %s side %s projection failed: %s", episode.id, idx, side, exc)

        protect = protected[idx] if idx in protected else np.zeros(shape, dtype=bool)
        prompts = [
            HandPrompt.build(confirmed[side], points[1 - side], shape, supplier=points[side])
            if present[side] else None for side in range(2)
        ]
        wanted = present & ~manual & np.array([prompt is not None for prompt in prompts])
        masks = [None, None]
        parts = [{}, {}]
        if instances is not None:
            number, stamp, regions = next(instances)
            if number != idx or stamp != pts:
                raise ValueError(f"segmentation timing mismatch at {idx}")
            if previous is not None and track.segment[idx] != track.segment[previous.index]:
                previous = None
            masks, parts = inpainter.assign(regions, prompts, wanted, shape, previous)
        elif wanted.any():
            try:
                masks = inpainter.masks(image, prompts, wanted)
            except Exception as exc:
                LOG.warning("episode %s frame %s hand segmentation failed: %s", episode.id, idx, exc)
        for side in np.flatnonzero(present):
            candidate = arm_overrides[idx, side] if manual[side] else masks[side]
            masks[side] = None
            direct = parts[side]
            parts[side] = {}
            if candidate is None or candidate.shape != shape:
                continue
            candidate = np.asarray(candidate, dtype=bool) & ~protect
            if not manual[side] and prompts[side] is not None:
                candidate = refine_anatomy(image, candidate, points[side], prompts[side],
                                           direct.get("wearable")) & ~protect
            if accepts_mask(candidate, prompts[side], manual[side]):
                if not manual[side]:
                    prompt = prompts[side]
                    if "wearable" not in direct:
                        candidate = include_wearable(image, candidate, points[side], prompt, direct) & ~protect
                    band = direct.get("wearable")
                    parts[side] = partition(candidate, prompt)
                    if band is not None:
                        parts[side]["wearable"] = band & candidate
                masks[side] = candidate
        previous = VideoFrame(idx, pts, image, confirmed, points, present, transforms, lines, errors,
                              prompts, masks, manual, protect, supplied[idx], sources, failures, parts)
        yield previous


def temporal_transform(current, previous, following, side):
    """Use only direct, verified same-side observations from the bounded window."""
    from scipy.spatial.transform import Rotation, Slerp

    left = None
    for frame in reversed(previous):
        if not frame.present[side]:
            break
        if frame.view_from_supplier[side] is not None:
            left = frame
            break
    right = None
    for frame in following:
        if not frame.present[side]:
            break
        if frame.view_from_supplier[side] is not None:
            right = frame
            break
    if left is not None and right is not None and right.index - left.index <= MAX_GAP + 1:
        start, end = left.view_from_supplier[side], right.view_from_supplier[side]
        fraction = (current.pts - left.pts) / (right.pts - left.pts)
        axes = Slerp([0, 1], Rotation.from_matrix([start[:3, :3], end[:3, :3]]))
        transform = np.eye(4)
        transform[:3, :3] = axes(fraction).as_matrix()
        transform[:3, 3] = (1 - fraction) * start[:3, 3] + fraction * end[:3, 3]
        return transform, True
    neighbors = [frame for frame in (left, right)
                 if frame is not None and abs(frame.index - current.index) <= MAX_GAP]
    if neighbors:
        nearest = min(neighbors, key=lambda frame: abs(frame.pts - current.pts))
        return nearest.view_from_supplier[side], False
    return None, False


def image_space_gripper(reference, xyz, settings, projector, width, mode, finger_length, root_depth,
                        *, partial=False):
    """Estimate pixels per metre on the palm, never derive jaw opening from RGB."""
    ids = list(settings.joint_indices)
    wrist, thumb_root, thumb, index_root, index = reference[ids]
    visible = projector.visible_pixels(reference)
    if not np.isfinite(width) or (not visible[ids].all() and not partial):
        return ()
    if partial:
        if not visible[ids[2:5]].all():
            return ()
        # For a cropped wrist, use visible MCP -> PIP directions. Never move
        # the jaw centre to the image boundary or fabricate a missing tip.
        pairs = [(i, i+1) for i in (5, 9, 13, 17) if visible[[i, i+1]].all()]
        if len(pairs) < 2:
            return ()
        forward = np.median([reference[j]-reference[i] for i, j in pairs], axis=0)
        if not visible[ids[1]]:
            if not visible[3]:
                return ()
            thumb_root = reference[3]
        wrist = (thumb_root + index_root)/2 - forward
    a, b = ids[1], ids[3]
    ratios = []
    anchors = [(a, b), (ids[0], b), (5, 17), (0, 9)]
    if partial:
        anchors.extend([(5, 13), (9, 17), *pairs])
    for i, j in anchors:
        px = np.linalg.norm(reference[i] - reference[j])
        metres = np.linalg.norm(xyz[i] - xyz[j])
        if 0.005 < metres < 0.25 and px > 2 and projector.visible_pixels(reference[[i, j]]).all():
            ratios.append(px / metres)
    if not ratios:
        return ()
    low, high = settings.jaw_width_m
    across = opening_axis(index_root - thumb_root, index - thumb, (width-low)/(high-low), mode)
    if across is None:
        return ()
    approach = (thumb_root + index_root)/2 - wrist
    approach -= across * (approach @ across)
    length = np.linalg.norm(approach)
    if length < 2:
        return ()
    jaws = gripper_vertices(width, finger_length, root_depth) * np.median(ratios)
    center = (thumb + index)/2
    return projector.clip_segments(center + jaws[:, :1]*across + jaws[:, 1:2]*(approach/length))


def supplier_gripper(frame, side, xyz, settings, projector, width, mode, finger_length, root_depth):
    """Use only the detected side's own track. No synthetic 3D pose or opening."""
    if getattr(frame, "supplied", None) is None:
        return (), "hidden"
    points = frame.supplied[side]
    inside = projector.visible_pixels(points)
    ids = list(settings.joint_indices)
    if not inside[[ids[2], ids[4]]].all() or inside.sum() < 5:
        return (), "hidden"
    palm = [i for i in (0, 2, 5, 9, 13, 17) if inside[i]]
    if len(palm) < 3:
        return (), "hidden"
    span = np.linalg.norm(np.ptp(points[palm], axis=0))
    if not 4 <= span <= max(projector.resolution) * 0.8:
        return (), "hidden"
    center = points[[ids[2], ids[4]]].mean(axis=0)
    if np.linalg.norm(center - points[palm].mean(axis=0)) > 6 * span:
        return (), "hidden"
    partial = not inside[ids].all()
    lines = image_space_gripper(points, xyz, settings, projector, width, mode, finger_length,
                                root_depth, partial=partial)
    return lines, "partial_palm" if partial else "supplier_2d"


def draw_frame(current, previous, following, xyz, track, settings, projector, finger_length, root_depth):
    import cv2

    lines = current.direct_lines.copy()
    mode = np.array([RELIABLE if segments else HIDDEN for segments in lines], dtype=np.uint8)
    interpolated = np.zeros(2, dtype=bool)
    errors = current.errors.copy()
    sources = getattr(current, "sources", np.zeros(2, dtype=np.uint8))
    idx = current.index
    tips = (settings.joint_indices[2], settings.joint_indices[4])
    for side in np.flatnonzero(current.present & (mode == HIDDEN)):
        try:
            if track.pose_valid[idx, side]:
                transform, filled = temporal_transform(current, previous, following, side)
                if transform is not None:
                    lines[side] = projected_lines(idx, side, transform, track, projector, finger_length, root_depth)
                    if lines[side]:
                        ok, errors[side] = projector.quality(xyz[idx, side], current.reference[side], tips, transform)
                        mode[side] = RELIABLE if ok else APPROXIMATE_3D
                        interpolated[side] = filled
                        sources[side] = SOURCE_NAMES.index("interpolated" if filled else "neighbor")
                        continue
            args = (xyz[idx, side], settings, projector, track.width_m[idx, side],
                    track.mode, finger_length, root_depth)
            source = "rgb_2d"
            if projector.automatic:
                lines[side] = image_space_gripper(current.reference[side], *args)
            if not lines[side]:
                lines[side], source = supplier_gripper(current, side, *args)
            if lines[side]:
                mode[side] = APPROXIMATE_2D
                sources[side] = SOURCE_NAMES.index(source)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            LOG.debug("frame %s side %s fallback projection failed: %s", idx, side, exc)
    return lines, mode, interpolated, errors


def accepts_mask(mask, prompt, manual):
    if manual:
        return bool(mask.any() and mask.mean() < 0.60)
    return prompt is not None and prompt.accepts(mask)


def preview_image(image, final, protect, masks, valid, recovered, bands):
    """BGR display on the original pixels. Later layers take precedence."""
    import cv2

    layer = image.copy()
    if final is not None:
        for side, color in enumerate(((0, 0, 255), (255, 0, 0))):
            if valid[side]:
                grown = cv2.dilate(masks[side].astype(np.uint8), np.ones((15, 15), np.uint8))
                layer[final & (grown != 0)] = color
        for side, color in enumerate(((0, 0, 255), (255, 0, 0))):
            if valid[side]:
                layer[final & masks[side]] = color
        for regions, color in ((bands, (0, 255, 255)), (recovered, (190, 0, 205))):
            for side in np.flatnonzero(valid):
                if regions[side] is not None:
                    layer[regions[side] & final] = color
    layer[protect] = (0, 255, 0)
    return cv2.addWeighted(image, 0.46, layer, 0.54, 0)


def prepare_mask(current, previous, following, preview=None):
    masks = current.masks.copy()
    recovered = [None, None]
    bands = [p.get("wearable") for p in current.parts]
    for side in np.flatnonzero(current.present & ~current.manual):
        prompt = current.prompts[side]
        additions = {}
        for part in ("hand", "arm", "wearable"):
            recovered_part = recover_arm_mask(previous, current, following, side, prompt, part)
            if recovered_part is not None:
                additions[part] = recovered_part
        if not additions:
            continue
        extra = np.logical_or.reduce(list(additions.values())) & ~current.protect
        if masks[side] is not None:
            extra &= ~masks[side]
        candidate = extra if masks[side] is None else masks[side] | extra
        if extra.any() and accepts_mask(candidate, prompt, False):
            recovered[side] = extra
            masks[side] = candidate
            if "wearable" in additions:
                band = additions["wearable"]
                bands[side] = band if bands[side] is None else bands[side] | band

    valid = np.array([mask is not None for mask in masks])
    while valid.any():
        protect = current.protect.copy()
        for side in np.flatnonzero(current.present & ~valid):
            protect |= protect_hand(current.points[side], protect.shape)
        confirmed = valid.copy()
        for side in np.flatnonzero(valid):
            confirmed[side] = accepts_mask(masks[side] & ~protect, current.prompts[side], current.manual[side])
        if np.array_equal(valid, confirmed):
            break
        valid = confirmed
    mask = None
    if valid.any():
        mask = np.logical_or.reduce([masks[side] for side in np.flatnonzero(valid)]) & ~protect
        neighbors = [f.image for f in (*previous[-1:], *following[:1])]
        mask, protect = prepare_region(current.image, mask, current.points, protect, neighbors)
        for side in np.flatnonzero(valid):
            valid[side] = (mask & masks[side]).any()
        if not valid.any():
            mask = None
    else:
        protect = current.protect
    if preview is not None:
        preview(preview_image(current.image, mask, protect, masks, valid, recovered, bands), current.pts)

    def included(regions):
        return [bool(valid[s] and regions[s] is not None and (regions[s] & mask).any()) for s in range(2)]

    return mask, protect, valid, included(recovered), included(bands)


@dataclass
class RenderJob:
    index: int
    pts: int
    image: np.ndarray
    lines: list
    mask: np.ndarray | None
    protect: np.ndarray
    valid: np.ndarray
    present: np.ndarray
    manual: np.ndarray


def repair_frames(inpainter, jobs):
    for job in jobs:
        cleaned = job.image
        if job.mask is not None:
            try:
                cleaned = inpainter.inpaint(job.image, job.mask, job.protect)
                if (not isinstance(cleaned, np.ndarray) or cleaned.shape != job.image.shape
                        or cleaned.dtype != job.image.dtype):
                    raise ValueError("inpainting returned an invalid image")
            except Exception as exc:
                LOG.warning("frame %s repair failed: %s", job.index, exc)
                cleaned = job.image
                job.valid[:] = False
        yield job, cleaned


def export_videos(episode, folder, track, settings, projector, inpainter, finger_length, root_depth, *,
                  detector=None, mask_overrides=None, mask_preview=False):
    if projector.automatic and detector is None:
        raise ValueError("automatic projection requires a hand detector")
    arm, protected = read_mask_overrides(mask_overrides, episode, projector.resolution)
    original_path = folder / "original.mp4"
    overlay_paths = [folder / name for name in ("original_overlay.mp4", "inpainted_overlay.mp4")]
    modes = np.zeros((episode.length, 2), dtype=np.uint8)
    sources = np.zeros_like(modes)
    failures = np.zeros_like(modes)
    interpolated = np.zeros_like(modes, dtype=bool)
    recovered = np.zeros_like(interpolated)
    wearable = np.zeros_like(interpolated)
    side_valid = np.zeros_like(interpolated)
    full_valid = np.zeros(episode.length, dtype=bool)
    override_valid = np.zeros_like(interpolated)
    errors = np.full(modes.shape, np.nan)
    timestamps = []
    fps = episode.meta["delivery_fps"]
    xyz = episode.hand("joints_3d_camera_m")
    frames = video_frames(episode, track, settings, projector, detector, inpainter, arm, protected,
                          finger_length, root_depth)

    def jobs(preview):
        previous = deque(maxlen=5)
        pending = deque(islice(frames, 6))
        while pending:
            current = pending.popleft()
            idx = current.index
            before = [f for f in previous if track.segment[f.index] == track.segment[idx]]
            after = [f for f in pending if track.segment[f.index] == track.segment[idx]]
            lines, modes[idx], interpolated[idx], errors[idx] = draw_frame(
                current, before, after, xyz, track, settings, projector, finger_length, root_depth)
            sources[idx], failures[idx] = current.sources, current.failures
            mask, guard, valid, recovered[idx], wearable[idx] = prepare_mask(current, before, after, preview)
            yield RenderJob(idx, current.pts, current.image, lines, mask, guard, valid,
                            current.present, current.manual)
            previous.append(current)
            following = next(frames, None)
            if following is not None:
                pending.append(following)

    with closing(frames), ExitStack() as stack:
        w, h = projector.resolution
        original_overlay, inpainted_overlay = [stack.enter_context(video_writer(path, w, h, fps)) for path in overlay_paths]
        preview = None
        if mask_preview:
            overlay_paths.append(folder / "mask_preview.mp4")
            preview = stack.enter_context(video_writer(overlay_paths[-1], w, h, fps))
        stream = jobs(preview)
        if hasattr(inpainter, "repair"):
            groups = groupby(stream, key=lambda job: track.segment[job.index])
            repaired = (item for _, group in groups for item in inpainter.repair(group))
        else:
            repaired = repair_frames(inpainter, stream)
        for job, cleaned in repaired:
            idx = job.index
            if idx != len(timestamps):
                raise ValueError(f"unexpected render frame {idx}, expected {len(timestamps)}")
            side_valid[idx] = job.valid
            override_valid[idx] = job.manual & job.valid
            full_valid[idx] = bool(job.valid.any() and (~job.present | job.valid).all())
            original_overlay(overlay(job.image, job.lines, modes[idx]), job.pts)
            inpainted_overlay(overlay(cleaned, job.lines, modes[idx]), job.pts)
            timestamps.append(job.pts)
            if len(timestamps) % 100 == 0:
                LOG.info("episode %s: rendered %d/%d", episode.id, len(timestamps), episode.length)
    if len(timestamps) != episode.length:
        raise ValueError("incomplete rendered sequence")
    method = copy_original_video(episode, original_path, timestamps)
    for path in overlay_paths:
        verify_pts(path, timestamps)
    return np.asarray(timestamps, dtype=np.int64), {
        "original_video_method": method,
        "projection_valid": modes == RELIABLE,
        "projection_mode": modes,
        "projection_source": sources,
        "projection_failure_reason": failures,
        "mask_recovered_by_side": recovered,
        "wearable_mask_by_side": wearable,
        "projection_interpolated": interpolated,
        "inpaint_valid": full_valid,
        "inpaint_valid_by_side": side_valid,
        "inpaint_override_by_side": override_valid,
        "reprojection_error_px": errors,
    }
