"""OriginData reader for the preview and compatible LeRobot shards."""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


SIDES = ("left", "right")
VIDEO_KEY = "observation.images.head_left"
HAND_FIELDS = ("detected", "joints_3d_camera_m", "joints_2d_pixel")
COLUMNS = (
    "episode_index", "index", "frame_index", "timestamp", "task_index", "language_persistent",
    "observation.source_frame_index", "observation.source_timestamp_ns",
    "observation.slam.frame_id", "observation.head.pose_valid", "observation.head.position_in_slam_world",
    "observation.head.orientation_in_slam_world_xyzw", "pose_validation", "assembly_pose_validation",
    "force_validation",
    *(f"observation.hand.{side}.{field}" for side in SIDES for field in HAND_FIELDS),
    *(f"{side}.{field}" for side in SIDES for field in ("force_values", "force_valid")),
)


@dataclass(frozen=True)
class Episode:
    root: Path
    meta: dict
    columns: dict

    @property
    def id(self):
        return int(self.meta["episode_index"])

    @property
    def length(self):
        return len(self.columns["frame_index"])

    @property
    def video(self):
        chunk = int(self.meta[f"videos/{VIDEO_KEY}/chunk_index"])
        file = int(self.meta[f"videos/{VIDEO_KEY}/file_index"])
        return self.root / "videos" / VIDEO_KEY / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"

    @property
    def start_and_stop(self):
        fields = ("from_timestamp", "to_timestamp")
        return tuple(Fraction(str(self.meta[f"videos/{VIDEO_KEY}/{field}"])) for field in fields)

    @property
    def timestamps(self):
        return np.asarray(self.columns["observation.source_timestamp_ns"], dtype=np.int64)

    def hand(self, field):
        values = (self.columns[f"observation.hand.{side}.{field}"] for side in SIDES)
        if field == "detected":
            return np.column_stack([np.asarray(side, dtype=bool) for side in values])
        dims = (21, 3 if field == "joints_3d_camera_m" else 2)
        return np.stack([points_or_nan(side, dims) for side in values], axis=1)

    def language(self):
        events = self.meta.get("semantic_events_json")
        return {
            "episode_index": self.id,
            "annotation_id": self.meta.get("annotation_id"),
            "annotation_level": self.meta.get("annotation_level"),
            "tasks": self.meta.get("tasks", []),
            "task_indices": sorted(set(self.columns["task_index"])),
            "semantic_events": json.loads(events) if isinstance(events, str) else events,
        }


def points_or_nan(rows, shape):
    return np.stack([np.full(shape, np.nan) if row is None else np.asarray(row, dtype=float)
                     for row in rows]).reshape(len(rows), *shape)


def find_root(path):
    path = Path(path)
    root = path / "lerobot" if (path / "lerobot").is_dir() else path
    if not (root / "meta" / "episodes.jsonl").is_file():
        raise ValueError(f"{root}: missing meta/episodes.jsonl")
    return root


def load_episodes(root):
    lines = (root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines if line.strip()]
    result = {int(entry["episode_index"]): entry for entry in entries}
    if not result or len(result) != len(entries):
        raise ValueError("episodes.jsonl must contain unique episode indices")
    return result


def load_episode(root, meta):
    chunk = int(meta["data/chunk_index"])
    file = int(meta["data/file_index"])
    path = root / "data" / f"chunk-{chunk:03d}" / f"file-{file:03d}.parquet"
    episode_id = int(meta["episode_index"])
    first, stop = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
    expected_length = int(meta["length"])
    if stop - first != expected_length or expected_length <= 0:
        raise ValueError("invalid episode row range")
    table = pq.read_table(path, columns=list(COLUMNS), filters=[("index", ">=", first), ("index", "<", stop)])
    columns = table.to_pydict()
    if table.num_rows != expected_length:
        raise ValueError(f"expected {expected_length} rows in {path}, found {table.num_rows}")
    checks = (
        ("index", np.arange(first, stop)),
        ("frame_index", np.arange(expected_length)),
        ("episode_index", np.full(expected_length, episode_id)),
    )
    for field, expected in checks:
        mismatch = np.flatnonzero(np.asarray(columns[field]) != expected)
        if len(mismatch):
            raise ValueError(f"{field} is misaligned at output frame {mismatch[0]}")
    return Episode(root, meta, columns)


def camera_binding(episode):
    """Use the dedicated bindings, even when episodes.jsonl has a null calibration_id."""
    path = episode.root / "meta" / "camera_calibration_bindings.parquet"
    matches = pq.read_table(path, filters=[("episode_index", "=", episode.id)]).to_pylist()
    first = episode.meta["dataset_from_index"]
    stop = episode.meta["dataset_to_index"]
    if not matches or not matches[0]["calibration_id"]:
        raise ValueError("episode has no camera calibration binding")
    calibration_id = matches[0]["calibration_id"]
    cursor = first
    for binding in sorted(matches, key=lambda row: row["dataset_from_index"]):
        end = binding["dataset_to_index"]
        if binding["dataset_from_index"] != cursor or not cursor < end <= stop:
            raise ValueError("camera calibration bindings do not cover the episode contiguously")
        if binding["calibration_id"] != calibration_id:
            raise ValueError("camera calibration changes within the episode")
        cursor = end
    if cursor != stop:
        raise ValueError("camera calibration bindings do not cover the episode contiguously")
    cameras = json.loads((episode.root / "meta" / "camera_calibration.json").read_text(encoding="utf-8"))
    return calibration_id, cameras["calibrations"][calibration_id]

