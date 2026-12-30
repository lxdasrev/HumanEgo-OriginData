"""Write and check a complete episode before publishing its directory."""
import json

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from preprocess.origindata_geometry import fingertip_force, make_actions
from preprocess.origindata_input import VIDEO_KEY
from preprocess.origindata_projection import SOURCE_NAMES, FAILURE_NAMES


def write_results(folder, episode, settings, track, pts, video, calibration_id, visual_config=None, *,
                  inpaint_mode="fast", original_method="none"):
    supplied = episode.columns
    action, action_valid, dt = make_actions(track, episode.timestamps, episode.meta.get("source_timestamp_gap_threshold_s"))
    force, force_valid = fingertip_force(episode)
    utf8 = h5py.string_dtype("utf-8")
    frame = np.asarray(supplied["frame_index"], dtype=np.int64)
    numeric = {
        "frame_index": frame,
        "slam_frame_id": np.asarray(supplied["observation.slam.frame_id"], dtype=np.int64),
        "world_segment_id": track.segment,
        "source_frame_index": np.asarray(supplied["observation.source_frame_index"], dtype=np.int64),
        "source_row_index": np.asarray(supplied["index"], dtype=np.int64),
        "source_timestamp_ns": episode.timestamps,
        "video_pts_ns": pts,
        "action_start_frame": frame[:-1],
        "action_end_frame": frame[1:],
        "dt_ns": dt,
        "action": action,
        "action_valid": action_valid,
        "state": track.state,
        "gripper_pose_world": track.quaternion,
        "pose_valid": track.pose_valid,
        "head_pose_valid": np.asarray(supplied["observation.head.pose_valid"], dtype=bool),
        "slam_pose_valid": track.slam_valid,
        "hand_detected": episode.hand("detected"),
        "fingertip_distance_m": track.distance_m,
        "jaw_width_m": track.width_m,
        "fingertip_force_mN": force,
        "fingertip_force_valid": force_valid,
        "source_force_valid": np.column_stack([supplied["left.force_valid"], supplied["right.force_valid"]]).astype(bool),
        "task_index": np.asarray(supplied["task_index"], dtype=np.int64),
    }
    if video is not None:
        numeric.update(video)
    with h5py.File(folder / "gripper_data.h5", "w") as h5:
        h5.attrs.update(
            schema_version=2,
            gripper_mode=track.mode,
            inpaint_mode=inpaint_mode if video is not None else "none",
            original_video_method=original_method,
            projection_mode_legend="0=hidden,1=reliable,2=approximate_3d,3=approximate_2d",
            head_from_supplier=settings.head_from_supplier,
            identity_head_from_supplier=bool(np.array_equal(settings.head_from_supplier, np.eye(4))),
            force_unit="mN",
            episode_index=episode.id,
            world_frame="episode supplier SLAM world",
            video_key=VIDEO_KEY,
            video_exported=video is not None,
            source_video=episode.video.relative_to(episode.root).as_posix(),
            camera_calibration_id=calibration_id or "",
            side_order="left,right",
            state_per_side="x,y,z,rx,ry,rz,opening",
            action_per_side="dx,dy,dz,drx,dry,drz,end_frame_opening",
            action_frame="supplier SLAM world axes",
            opening_convention="0=closed,1=open",
            fingertip_force_order="left_thumb,left_index,right_thumb,right_index",
            position_unit="m",
            rotation_unit="rad",
            time_unit="ns",
            gripper_quaternion_order="qx,qy,qz,qw",
            calibration_json=json.dumps(settings.raw, ensure_ascii=False),
        )
        if video is not None:
            h5.attrs["projection_source_legend"] = json.dumps(SOURCE_NAMES)
            h5.attrs["projection_failure_reason_legend"] = json.dumps(FAILURE_NAMES)
        if visual_config is not None:
            for name in ("visualkpts_gripper_finger_len", "visualkpts_gripper_root_depth"):
                h5.attrs[name] = float(visual_config[name])
        for name, values in numeric.items():
            h5.create_dataset(name, data=values, compression="gzip")
        for name in ("pose_validation", "assembly_pose_validation", "force_validation"):
            h5.create_dataset(name, data=["" if v is None else v for v in supplied[name]], dtype=utf8)
        h5.create_dataset("language_persistent", dtype=utf8, data=[
            json.dumps(entry, ensure_ascii=False, allow_nan=False) for entry in supplied["language_persistent"]
        ])
    (folder / "language.json").write_text(
        json.dumps(episode.language(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    check_results(folder, episode, numeric)


def check_results(folder, episode, numeric):
    n = episode.length
    with h5py.File(folder / "gripper_data.h5", "r") as data:
        pts = data["video_pts_ns"][:]
        if pts.shape != (n,) or pts[0] != 0 or np.any(np.diff(pts) <= 0):
            raise ValueError("invalid video PTS")
        for name, original in numeric.items():
            if not np.array_equal(data[name][:], original, equal_nan=True):
                raise ValueError(f"{name}: HDF5 round-trip mismatch")
        if not np.array_equal(data["action_start_frame"][:], np.arange(n-1)) or not np.array_equal(
                data["action_end_frame"][:], np.arange(1, n)):
            raise ValueError("action frame pair mismatch")
        if "projection_mode" in data:
            modes = data["projection_mode"][:]
            if modes.shape != (n, 2) or not np.isin(modes, [0, 1, 2, 3]).all() or not np.array_equal(
                    modes == 1, data["projection_valid"][:]):
                raise ValueError("projection validity mismatch")
            if "projection_source" in data:
                source = data["projection_source"][:]
                failure = data["projection_failure_reason"][:]
                if (source.shape != modes.shape or failure.shape != modes.shape
                        or np.any(source >= len(SOURCE_NAMES)) or np.any(failure >= len(FAILURE_NAMES))
                        or np.any((source == 0) != (modes == 0))
                        or np.any((source >= SOURCE_NAMES.index("rgb_2d")) != (modes == 3))):
                    raise ValueError("projection diagnostics mismatch")
        labels = data["language_persistent"].asstr()[:]
        if [json.loads(row) for row in labels] != episode.columns["language_persistent"]:
            raise ValueError("language alignment mismatch")
        state = data["state"][:].reshape(n, 2, 7)
        action = data["action"][:].reshape(n-1, 2, 7)
        valid = data["action_valid"][:]
        poses = data["pose_valid"][:]
        if not np.isnan(action[~valid]).all() or not np.isnan(state[~poses]).all():
            raise ValueError("invalid side must be fully masked")
        if not np.isfinite(state[poses]).all() or np.any((state[poses, 6] < 0) | (state[poses, 6] > 1)):
            raise ValueError("invalid pose or opening")
        if poses.any():
            q = data["gripper_pose_world"][:].reshape(n, 2, 4)[poses]
            angles = Rotation.from_rotvec(state[poses, 3:6])
            if not (np.max((angles * Rotation.from_quat(q).inv()).magnitude()) < 1e-6):
                raise ValueError("quaternion and state rotation disagree")
        if not np.array_equal(action[valid, 6], state[1:][valid, 6]):
            raise ValueError("action opening differs from end frame")
        if valid.any():
            start, end = state[:-1][valid], state[1:][valid]
            delta = action[valid]
            xyz = start[:, :3] + delta[:, :3] - end[:, :3]
            rot = Rotation.from_rotvec(delta[:, 3:6]) * Rotation.from_rotvec(start[:, 3:6])
            error = (rot * Rotation.from_rotvec(end[:, 3:6]).inv()).magnitude()
            if not (np.max(np.linalg.norm(xyz, axis=1)) < 1e-6 and np.max(error) < 1e-6):
                raise ValueError("world-axis action replay mismatch")
