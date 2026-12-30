"""Generate a self-contained OriginData video and dual-gripper comparison."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from preprocess.origindata_geometry import (
    GRIPPER_EDGES, camera_track, gripper_vertices, rigid_transform, world_segments,
)
from preprocess.origindata_input import find_root, load_episode, load_episodes
from preprocess.origindata_video import verify_pts


ASSETS = Path(__file__).resolve().parent
VISUAL_CONFIG = ASSETS.parent / "cfg" / "preprocess" / "base" / "VisualKpts.yaml"
MEDIA = (
    ("original.mp4", "原始双手操作"),
    ("original_overlay.mp4", "原画面叠加双夹爪"),
    ("inpainted_overlay.mp4", "去手画面叠加双夹爪"),
)
FINGERS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
THUMB, INDEX = "#c45b26", "#207a9b"
SIDE_COLORS = ("#376282", "#704a83")
POSE_TOLERANCE = 1e-5


def require_rows(label, actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"{label}: expected shape {expected.shape}, got {actual.shape}")
    rows = np.flatnonzero(actual != expected)
    if len(rows):
        frame = rows[0]
        raise ValueError(f"{label} differs at frame {frame}: expected {expected[frame]}, got {actual[frame]}")


def array(h5, name, shape):
    data = h5[name][:]
    if data.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {data.shape}")
    return data


def replay_actions(state, quaternion, pose_valid, actions, action_valid, world_segment):
    """Replay the exported world-axis command, restarting each side independently."""
    size = len(state)
    rotations = np.full((size, 2, 3, 3), np.nan)
    origins = np.full((size, 2, 3), np.nan)
    opening = np.full((size, 2), np.nan)
    restarts = np.zeros((size, 2), dtype=bool)
    max_position_error = max_angle_error = 0.0
    across_reset = world_segment[:-1] != world_segment[1:]
    crossed = np.argwhere(action_valid & across_reset[:, None])
    if len(crossed):
        frame, side = crossed[0]
        raise ValueError(f"action {frame} crosses a SLAM segment boundary (side {side})")
    if (action_valid & ~(pose_valid[:-1] & pose_valid[1:])).any():
        frame, side = np.argwhere(action_valid & ~(pose_valid[:-1] & pose_valid[1:]))[0]
        raise ValueError(f"valid action at {frame} has invalid pose endpoints (side {side})")

    for side in range(2):
        seeded = False
        rows = np.flatnonzero(pose_valid[:, side])
        if not len(rows):
            continue
        targets = state[rows, side]
        quats = quaternion[rows, side]
        finite = np.isfinite(targets).all(axis=1) & np.isfinite(quats).all(axis=1)
        valid = (finite & (targets[:, 6] >= 0) & (targets[:, 6] <= 1)
                 & np.isclose(np.linalg.norm(quats, axis=1), 1, atol=1e-6))
        if not valid.all():
            raise ValueError(f"invalid state or quaternion at frame {rows[np.flatnonzero(~valid)[0]]}, side {side}")
        state_rotation = Rotation.from_rotvec(targets[:, 3:6])
        saved_rotation = Rotation.from_quat(quats)
        angles = (state_rotation.inv() * saved_rotation).magnitude()
        if (angles > POSE_TOLERANCE).any():
            frame = rows[np.flatnonzero(angles > POSE_TOLERANCE)[0]]
            raise ValueError(f"state rotation and quaternion differ at frame {frame}, side {side}")

        for frame, target, target_rotation in zip(rows, targets, state_rotation):
            if frame and action_valid[frame - 1, side]:
                action = actions[frame - 1, side]
                if not np.isfinite(action).all() or not np.isclose(action[6], target[6], atol=1e-6, rtol=0):
                    raise ValueError(f"invalid action or wrong end-frame opening at frame {frame}, side {side}")
                rotation = Rotation.from_rotvec(action[3:6]) * Rotation.from_matrix(rotations[frame - 1, side])
                position = origins[frame - 1, side] + action[:3]
                opened = action[6]
            else:
                rotation, position, opened = target_rotation, target[:3], target[6]
                restarts[frame, side] = seeded
                seeded = True
            position_error = float(np.linalg.norm(position - target[:3]))
            angle_error = float((rotation.inv() * target_rotation).magnitude())
            if max(position_error, angle_error) > POSE_TOLERANCE:
                raise ValueError(f"action replay differs from state at frame {frame}, side {side} "
                                 f"({position_error:.6g} m, {angle_error:.6g} rad)")
            max_position_error = max(max_position_error, position_error)
            max_angle_error = max(max_angle_error, angle_error)
            rotations[frame, side] = rotation.as_matrix()
            origins[frame, side] = position
            opening[frame, side] = opened

    return origins, rotations, opening, restarts, (max_position_error, max_angle_error)


def polyline(points, chains):
    """Represent disjoint 3D paths as one Plotly trace."""
    gap = np.full((len(points), 1, 3), np.nan)
    return np.concatenate([part for chain in chains for part in (points[:, chain], gap)], axis=1)


def scene_bounds(points):
    valid = points.reshape(-1, 3)
    valid = valid[np.isfinite(valid).all(axis=1)]
    if not len(valid):
        return [[-0.1, 0.1]] * 3
    low, high = valid.min(axis=0), valid.max(axis=0)
    center = (low + high) / 2
    half = max((high - low).max() * 0.55, 0.05)
    return np.column_stack((center - half, center + half)).tolist()


def nullable(values):
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values), values, None).tolist()


def make_series(hands, jaws):
    traces, series = [], []
    for side, label in enumerate(("左", "右")):
        paths = (
            (1, hands[:, side], FINGERS[2:], SIDE_COLORS[side], label + "手"),
            (1, hands[:, side], FINGERS[:1], THUMB, label + "手拇指"),
            (1, hands[:, side], FINGERS[1:2], INDEX, label + "手食指"),
            (2, jaws[:, side], GRIPPER_EDGES[:2], SIDE_COLORS[side], label + "夹爪"),
            (2, jaws[:, side], GRIPPER_EDGES[2:3], THUMB, label + "夹爪拇指侧"),
            (2, jaws[:, side], GRIPPER_EDGES[3:], INDEX, label + "夹爪食指侧"),
        )
        for scene, points, chains, color, name in paths:
            traces.append({"scene": "scene" if scene == 1 else "scene2", "name": name, "color": color,
                           "dash": "dash" if side else "solid"})
            series.append(nullable(polyline(points, chains)))
    return traces, series


def load_view(source_path, gripper):
    root = find_root(source_path)
    with h5py.File(gripper, "r") as h5:
        episode_id = int(h5.attrs["episode_index"])
        episodes = load_episodes(root)
        if episode_id not in episodes:
            raise ValueError(f"episode {episode_id} from {gripper.name} is missing in {root}")
        episode = load_episode(root, episodes[episode_id])
        n = episode.length
        expected_fields = {
            "frame_index": episode.columns["frame_index"],
            "source_row_index": episode.columns["index"],
            "source_frame_index": episode.columns["observation.source_frame_index"],
            "source_timestamp_ns": episode.timestamps,
            "action_start_frame": np.arange(n - 1),
            "action_end_frame": np.arange(1, n),
            "dt_ns": np.diff(episode.timestamps),
        }
        for name, expected in expected_fields.items():
            require_rows(name, h5[name][:], np.asarray(expected, dtype=np.int64))
        pts = array(h5, "video_pts_ns", (n,))
        if pts.dtype.kind not in "iu" or pts[0] != 0 or (np.diff(pts) <= 0).any():
            raise ValueError("video_pts_ns must be strictly increasing and start at zero")
        world_segment = array(h5, "world_segment_id", (n,))
        # Check the reset rules against the same source rows used for the skeletons.
        require_rows("world_segment_id", world_segment, world_segments(episode))
        config = json.loads(h5.attrs["calibration_json"])
        pose_valid = array(h5, "pose_valid", (n, 2)).astype(bool)
        action_valid = array(h5, "action_valid", (n - 1, 2)).astype(bool)
        origins, rotations, opening, restarts, errors = replay_actions(
            array(h5, "state", (n, 14)).reshape(n, 2, 7),
            array(h5, "gripper_pose_world", (n, 8)).reshape(n, 2, 4),
            pose_valid, array(h5, "action", (n - 1, 14)).reshape(n - 1, 2, 7), action_valid, world_segment,
        )
        head_from_supplier = rigid_transform(h5.attrs["head_from_supplier"], "head_from_supplier")
        camera, camera_valid = camera_track(episode.columns, head_from_supplier)
        hands = np.einsum("tij,tskj->tski", camera[:, :3, :3], episode.hand("joints_3d_camera_m"))
        hands += camera[:, None, None, :3, 3]
        hands[~episode.hand("detected") | ~camera_valid[:, None]] = np.nan
        hands[~np.isfinite(hands).all(axis=-1)] = np.nan
        width = array(h5, "jaw_width_m", (n, 2))
        low, high = config["jaw_width_m"]
        expected_width = low + (high - low) * opening
        if not np.allclose(width[pose_valid], expected_width[pose_valid], atol=1e-6, rtol=0):
            raise ValueError("jaw_width_m differs from replayed opening and calibration")
        visual = yaml.safe_load(VISUAL_CONFIG.read_text(encoding="utf-8"))
        length = float(h5.attrs.get("visualkpts_gripper_finger_len", visual["visualkpts_gripper_finger_len"]))
        depth = float(h5.attrs.get("visualkpts_gripper_root_depth", visual["visualkpts_gripper_root_depth"]))
        jaws = np.einsum("tsij,tskj->tski", rotations, gripper_vertices(width, length, depth))
        jaws += origins[:, :, None, :]
        traces, series = make_series(hands, jaws)
        force_valid = array(h5, "fingertip_force_valid", (n, 4)).astype(bool)
        force = nullable(array(h5, "fingertip_force_mN", (n, 4)))
        language = [json.loads(row) for row in h5["language_persistent"].asstr()[:]]
        if len(language) != n:
            raise ValueError(f"language_persistent: expected {n} frames, got {len(language)}")
        segment_starts = np.r_[0, np.flatnonzero(np.diff(world_segment)) + 1]
        combined = np.concatenate((hands, jaws), axis=2)
        bounds = {
            int(world_segment[first]): scene_bounds(combined[first:stop])
            for first, stop in zip(segment_starts, np.r_[segment_starts[1:], n])
        }
        summary = {
            "episode": episode_id, "time": (pts / 1_000_000_000).tolist(),
            "sourceFrame": h5["source_frame_index"][:].tolist(),
            "worldSegment": world_segment.tolist(),
            "gripperMode": h5.attrs["gripper_mode"],
            "traces": traces, "series": series, "bounds": bounds,
            "opening": nullable(opening), "force": force, "poseValid": pose_valid.tolist(),
            "actionValid": np.vstack((np.zeros((1, 2), dtype=bool), action_valid)).tolist(),
            "forceValid": force_valid.tolist(), "restarts": restarts.tolist(), "language": language,
            "tasks": episode.meta.get("tasks", []),
            "projectionValid": array(h5, "projection_valid", (n, 2)).astype(bool).tolist() if "projection_valid" in h5 else None,
            "inpaintValid": array(h5, "inpaint_valid", (n,)).astype(bool).tolist() if "inpaint_valid" in h5 else None,
            "inpaintValidBySide": (
                array(h5, "inpaint_valid_by_side", (n, 2)).astype(bool).tolist()
                if "inpaint_valid_by_side" in h5 else None
            ),
            "projectionMode": array(h5, "projection_mode", (n, 2)).tolist() if "projection_mode" in h5 else None,
            "projectionSource": array(h5, "projection_source", (n, 2)).tolist() if "projection_source" in h5 else None,
            "projectionFailure": (array(h5, "projection_failure_reason", (n, 2)).tolist()
                                  if "projection_failure_reason" in h5 else None),
        }
    return pts, summary, errors


def find_media(gripper, override, pts, *, media_entries=MEDIA):
    paths = [gripper.parent / name for name, _ in media_entries]
    if override is not None:
        if not override.is_file():
            raise ValueError(f"original video does not exist: {override}")
        paths[0] = override
    available = []
    for path in paths:
        if path.is_file():
            verify_pts(path, pts)
            available.append(path)
        else:
            available.append(None)
    return available


def write_html(output, summary, media, *, media_entries=MEDIA):
    try:
        from plotly.offline import get_plotlyjs
    except ImportError as exc:
        raise ImportError("the viewer requires Plotly (python -m pip install plotly)") from exc

    summary["media"] = [
        {"name": name, "title": title, "available": path is not None} for (name, title), path in zip(media_entries, media)
    ]
    data = json.dumps(summary, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    style = (ASSETS / "origindata_viewer.css").read_text(encoding="utf-8")
    script = (ASSETS / "origindata_viewer.js").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as out:
            temporary = Path(out.name)
            out.write('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
                      '<meta name="viewport" content="width=device-width,initial-scale=1">'
                      '<title>OriginData 双夹爪对比</title><style>')
            out.write(style)
            out.write("</style></head><body><main id=\"app\"></main>\n")
            out.write(f'<script type="application/json" id="viewer-data">{data}</script>\n')
            for index, path in enumerate(media):
                if path is None:
                    continue
                out.write(f'<script type="application/octet-stream" id="media-{index}">')
                with path.open("rb") as mp4:
                    for block in iter(lambda: mp4.read(3 * 65536), b""):
                        out.write(b64encode(block).decode("ascii"))
                out.write("</script>\n")
            # Escape inline script end tags carried in the bundled library.
            out.write("<script>" + get_plotlyjs().replace("</script", "<\\/script") + "</script>\n<script>")
            out.write(script)
            out.write("</script></body></html>\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(*, original_only=False):
    media_entries = MEDIA[:1] if original_only else MEDIA
    filename = "hand_gripper_3d_original_only.html" if original_only else "hand_gripper_3d_with_video.html"
    description = "Compare the original OriginData video, hands and dual grippers." if original_only else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, required=True, help="OriginData or its lerobot directory")
    parser.add_argument("--gripper", type=Path, required=True, help="exported gripper_data.h5")
    parser.add_argument("--output", type=Path, help=f"HTML path; defaults to {filename} beside the HDF5")
    parser.add_argument("--original-video", type=Path, help="use another frame-aligned MP4 for the original video panel")
    args = parser.parse_args()
    output = args.output or args.gripper.with_name(filename)
    if output.suffix.lower() != ".html":
        parser.error("--output must be an HTML file")
    try:
        pts, summary, errors = load_view(args.source, args.gripper)
        media = find_media(args.gripper, args.original_video, pts, media_entries=media_entries)
        write_html(output, summary, media, media_entries=media_entries)
    except (ImportError, ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(f"Episode {summary['episode']}: {len(pts)} frames, {sum(p is not None for p in media)}/{len(media_entries)} videos, "
          f"replay error {errors[0]:.3g} m / {errors[1]:.3g} rad; {output}")


if __name__ == "__main__":
    main()

