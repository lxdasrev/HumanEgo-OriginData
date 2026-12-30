"""Metric dual-gripper geometry for the OriginData adapter."""
from dataclasses import dataclass
import yaml

import numpy as np
from scipy.spatial.transform import Rotation

from preprocess.AriaHandsTypes import MidpointFrameBuilder
from preprocess.origindata_input import SIDES, points_or_nan


JOINT_NAMES = ("wrist", "thumb_mcp", "thumb_tip", "index_mcp", "index_tip")
SEVEN = 7
OPENING_INDEX = 6
GRIPPER_EDGES = ((0, 1), (0, 2), (1, 3), (2, 4))


def gripper_vertices(width, finger_length, root_depth):
    """Local tips, bases and root for video and 3D rendering."""
    half = np.asarray(width, dtype=float) / 2
    vertices = np.zeros(half.shape + (5, 3))
    vertices[..., 0, 1] = -(finger_length + root_depth)
    vertices[..., 1:3, 1] = -finger_length
    vertices[..., [1, 3], 0] = -half[..., None]
    vertices[..., [2, 4], 0] = half[..., None]
    return vertices


def rigid_transform(matrix, label):
    transform = np.asarray(matrix, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{label}: expected finite 4x4 transform")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
        raise ValueError(f"{label}: expected a proper rigid transform")
    return transform


def meter_range(values, label):
    limits = np.asarray(values, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or not 0 <= limits[0] < limits[1]:
        raise ValueError(f"{label}: expected two increasing non-negative distances in metres")
    return limits


@dataclass(frozen=True)
class Settings:
    joint_indices: tuple
    head_from_supplier: np.ndarray
    opening_distance_m: np.ndarray
    jaw_width_m: np.ndarray
    projection: dict | None
    raw: dict

    @classmethod
    def load(cls, path):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        indices = tuple(config["joint_indices"][name] for name in JOINT_NAMES)
        if any(type(i) is not int or not 0 <= i < 21 for i in indices) or len(set(indices)) != len(indices):
            raise ValueError("joint_indices: expected distinct supplier indices in [0, 20]")
        opening = np.stack([meter_range(config["opening_distance_m"][side], f"{side} opening")
                            for side in SIDES])
        return cls(
            indices,
            rigid_transform(config["head_from_supplier"], "head_from_supplier"),
            opening,
            meter_range(config["jaw_width_m"], "jaw_width_m"),
            config.get("projection"),
            config,
        )


def camera_track(columns, head_from_supplier):
    xyz = points_or_nan(columns["observation.head.position_in_slam_world"], (3,))
    quat = points_or_nan(columns["observation.head.orientation_in_slam_world_xyzw"], (4,))
    valid = (np.asarray(columns["observation.head.pose_valid"], dtype=bool)
             & np.isfinite(xyz).all(axis=1) & np.isfinite(quat).all(axis=1)
             & np.isclose(np.linalg.norm(quat, axis=1), 1, atol=1e-3))
    world_from_supplier = np.full((len(valid), 4, 4), np.nan)
    camera = np.repeat(np.eye(4)[None, ...], np.count_nonzero(valid), axis=0)
    camera[:, :3, 3] = xyz[valid]
    if len(camera):
        camera[:, :3, :3] = Rotation.from_quat(quat[valid]).as_matrix()
    world_from_supplier[valid] = camera @ head_from_supplier
    return world_from_supplier, valid


def world_segments(episode):
    dt = np.diff(episode.timestamps)
    slam = np.asarray(episode.columns["observation.slam.frame_id"], dtype=np.int64)
    reset = (np.diff(slam) <= 0) | (dt <= 0)
    gap = episode.meta.get("source_timestamp_gap_threshold_s")
    if gap is not None:
        reset |= dt > float(gap) * 1e9
    return np.r_[0, np.cumsum(reset, dtype=np.int64)]


def continuous_rotation(matrices, frames, segment):
    """Choose equivalent quaternion signs and nearest 2pi branches within a valid run."""
    rotations = Rotation.from_matrix(matrices)
    quat, vec = rotations.as_quat(), rotations.as_rotvec()
    for i in range(1, len(frames)):
        if frames[i] != frames[i-1] + 1 or segment[frames[i]] != segment[frames[i-1]]:
            continue
        if np.dot(quat[i], quat[i-1]) < 0:
            quat[i] *= -1
        angle = np.linalg.norm(vec[i])
        if angle > 0:
            axis = vec[i] / angle
        else:
            axis = vec[i-1] / max(np.linalg.norm(vec[i-1]), 1e-12)
        turns = np.rint((vec[i-1] @ axis - angle) / (2*np.pi))
        vec[i] += axis * (2*np.pi * turns)
    return quat, vec


def smoothstep(x):
    x = min(max(x, 0.), 1.)
    return x*x*(3 - 2*x)


def opening_axis(roots, tips, opening, mode):
    """Signed thumb-to-index axis for either metric or image coordinates."""
    length = np.linalg.norm(roots)
    if not np.isfinite(length) or length < 1e-8:
        return None
    u = roots / length
    span = np.linalg.norm(tips)
    if mode == "original" or not np.isfinite(span) or span < 1e-8:
        return u
    v = tips / span
    w = 0.75 * smoothstep(opening) * smoothstep((u @ v) / 0.5)
    x = (1-w)*u + w*v
    return x / np.linalg.norm(x)


@dataclass
class Track:
    state: np.ndarray
    quaternion: np.ndarray
    pose_world: np.ndarray
    pose_valid: np.ndarray
    world_from_supplier: np.ndarray
    slam_valid: np.ndarray
    distance_m: np.ndarray
    width_m: np.ndarray
    segment: np.ndarray
    mode: str


def build_track(episode, settings, mode="fusion"):
    if mode not in ("fusion", "original"):
        raise ValueError(f"unknown gripper mode {mode}")
    segment = world_segments(episode)
    points = episode.hand("joints_3d_camera_m")[:, :, settings.joint_indices]
    detected = episode.hand("detected")
    poses, slam_valid = camera_track(episode.columns, settings.head_from_supplier)
    count = episode.length
    valid = np.zeros((count, 2), dtype=bool)
    state = np.full((count, 2, 7), np.nan)
    quat = np.full((count, 2, 4), np.nan)
    gripper = np.full((count, 2, 4, 4), np.nan)
    distance = np.linalg.norm(points[:, :, 2] - points[:, :, 4], axis=-1)
    distance[~detected | ~np.isfinite(distance)] = np.nan
    low, high = settings.opening_distance_m.T
    opening = np.clip((distance - low) / (high - low), 0, 1)
    width_min, width_max = settings.jaw_width_m
    width = width_min + (width_max - width_min) * opening
    available = detected & slam_valid[:, None] & np.isfinite(points).all(axis=(2, 3))
    # Disable the Aria sign flip so the thumb never switches to the index jaw.
    builder = MidpointFrameBuilder(use_sign_consistency=False)
    for side in range(2):
        for frame in np.flatnonzero(available[:, side]):
            wrist, thumb_mcp, thumb, index_mcp, index = points[frame, side]
            centre = (thumb + index) / 2
            if mode == "fusion":
                roots = index_mcp - thumb_mcp
                x = opening_axis(roots, index - thumb, opening[frame, side], mode)
                if x is None:
                    continue
                # Keep the MCP midpoint fixed so Aria's wrist-based auxiliary direction is unchanged.
                mid = (thumb_mcp + index_mcp) / 2
                offset = x * (np.linalg.norm(roots) / 2)
                thumb_mcp, index_mcp = mid - offset, mid + offset
            axes = builder.build(thumb, index, thumb_mcp, index_mcp, wrist, centre)
            if axes is None:
                continue
            pose = np.eye(4)
            pose[:3, :3] = axes
            pose[:3, 3] = centre
            gripper[frame, side] = poses[frame] @ pose
            valid[frame, side] = True
        frames = np.flatnonzero(valid[:, side])
        if len(frames):
            transforms = gripper[frames, side]
            axes = transforms[:, :3, :3]
            state[frames, side, :3] = transforms[:, :3, 3]
            state[frames, side, OPENING_INDEX] = opening[frames, side]
            quat[frames, side], state[frames, side, 3:6] = continuous_rotation(axes, frames, segment)
    return Track(state.reshape(count, 2 * SEVEN), quat.reshape(count, 8), gripper, valid,
                 poses, slam_valid, distance, width, segment, mode)


def make_actions(track, timestamps, max_gap_s):
    intervals = np.diff(timestamps)
    interval_valid = (intervals > 0) & (np.diff(track.segment) == 0)
    if max_gap_s is not None:
        interval_valid &= intervals <= float(max_gap_s) * 1_000_000_000
    valid = track.pose_valid[:-1] & track.pose_valid[1:] & interval_valid[:, None]
    action = np.full((len(intervals), 2, SEVEN), np.nan)
    for side in range(2):
        start = np.flatnonzero(valid[:, side])
        if len(start):
            action[start, side, OPENING_INDEX] = track.state[start + 1, SEVEN * side + OPENING_INDEX]
            old = track.pose_world[start, side]
            new = track.pose_world[start + 1, side]
            action[start, side, :3] = new[:, :3, 3] - old[:, :3, 3]
            world_delta = new[:, :3, :3] @ old[:, :3, :3].transpose(0, 2, 1)
            action[start, side, 3:6] = Rotation.from_matrix(world_delta).as_rotvec()
    return action.reshape(len(intervals), 2 * SEVEN), valid, intervals


def fingertip_force(episode):
    columns = episode.columns
    values = [points_or_nan(columns[f"{side}.force_values"], (5,))[:, :2] for side in SIDES]
    force = np.concatenate(values, axis=1).astype(np.float32)
    side_valid = np.column_stack([np.asarray(columns[f"{side}.force_valid"], dtype=bool) for side in SIDES])
    qc_valid = np.asarray(columns["force_validation"]) == "valid"
    valid = np.repeat(side_valid, 2, axis=1) & qc_valid[:, None] & np.isfinite(force) & (force >= 0)
    return force, valid

