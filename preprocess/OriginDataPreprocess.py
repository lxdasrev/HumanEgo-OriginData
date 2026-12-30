"""Convert OriginData episodes to synchronized dual-gripper data and videos."""
import argparse
from contextlib import ExitStack, closing
import logging
from pathlib import Path
import tempfile

import numpy as np

from preprocess.origindata_geometry import Settings, build_track
from preprocess.origindata_export import write_results
from preprocess.origindata_input import camera_binding, find_root, load_episode, load_episodes
from preprocess.origindata_projection import MediaPipeHandDetector, Projector
from preprocess.origindata_video import (
    export_videos, source_frames, video_resolution,
)


LOG = logging.getLogger(__name__)
BASE_CONFIG = Path(__file__).resolve().parents[1] / "cfg" / "preprocess" / "base"


def convert_episode(episode, output_dir, settings, inpaint, visual_config, get_detector=None, *, mask_overrides=None,
                    gripper_mode="fusion", inpaint_mode="fast", mask_preview=False):
    target = output_dir / f"episode_{episode.id:06d}"
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    track = build_track(episode, settings, gripper_mode)
    original_method = "none"
    calibration_id = None
    with tempfile.TemporaryDirectory(prefix=".origin-", dir=output_dir) as temporary:
        staging = Path(temporary) / "episode"
        staging.mkdir()
        if inpaint is None:
            pts = np.asarray([stamp for _, stamp in source_frames(episode)], dtype=np.int64)
            video = None
        else:
            calibration_id, binding = camera_binding(episode)
            profiles = settings.raw.get("projection_profiles", {})
            profile = next((
                option for option in (profiles.get(calibration_id), settings.projection)
                if option and option.get("calibration_id") == calibration_id
                and option.get("verified_on_video") is True
            ), None)
            detector = get_detector() if profile is None else None
            projector = Projector(profile, calibration_id, binding, resolution=video_resolution(episode.video))
            pts, video = export_videos(
                episode, staging, track, settings, projector, inpaint,
                visual_config["visualkpts_gripper_finger_len"], visual_config["visualkpts_gripper_root_depth"],
                detector=detector, mask_overrides=mask_overrides, mask_preview=mask_preview,
            )
            original_method = video.pop("original_video_method", "copy")
        write_results(staging, episode, settings, track, pts, video, calibration_id, visual_config,
                      inpaint_mode=inpaint_mode, original_method=original_method)
        staging.rename(target)
    LOG.info("episode %s: %s frames, %s actions → %s", episode.id, episode.length, episode.length - 1, target)
    if video is not None:
        LOG.info("episode %s: reliable projection %s, approximate %s, inpainted per side %s",
                 episode.id, video["projection_valid"].sum(axis=0).tolist(),
                 (video["projection_mode"] >= 2).sum(axis=0).tolist(),
                 video["inpaint_valid_by_side"].sum(axis=0).tolist())
        if not video["projection_valid"].any():
            LOG.warning("episode %s: none of the gripper projections passed the per-frame validation", episode.id)
    return target


def load_inpainter(args):
    from importlib.util import find_spec
    import yaml

    weights = args.weights_dir.resolve()
    required = [weights / "mediapipe/hand_landmarker.task"]
    packages = ["torch", "cv2", "mediapipe"]
    if args.inpaint_mode == "fast":
        packages.extend(["transformers", "sam2", "onnxruntime"])
        dino = weights / "grounding-dino-tiny"
        required.extend([weights / "sam2" / yaml.safe_load(args.dinosam_config.read_text(encoding="utf-8"))["sam2_checkpoint_name"],
                         weights / "lama" / yaml.safe_load(args.lama_config.read_text(encoding="utf-8"))["lama_filename"],
                         dino / "config.json"])
        if not (dino / "pytorch_model.bin").is_file():
            required.append(dino / "model.safetensors")
    else:
        packages.extend(["sam3", "torchvision"])
        required.append(weights / "sam3/sam3.pt")
        required.extend(weights / "propainter" / name for name in
                        ("raft-things.pth", "recurrent_flow_completion.pth", "ProPainter.pth"))
        required.append(BASE_CONFIG.parents[2] / "third_party/ProPainter/model/propainter.py")
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    missing.extend(package for package in packages if find_spec(package) is None)
    if missing:
        raise FileNotFoundError(f"{args.inpaint_mode} prerequisites missing: " + ", ".join(missing))
    if args.inpaint_mode == "fast":
        from preprocess.origindata_inpaint_fast import HumanEgoInpaint
        return HumanEgoInpaint(args.dinosam_config, args.lama_config, weights)
    from preprocess.origindata_inpaint_quality import QualityInpaint
    return QualityInpaint(weights, max_side=args.propainter_max_side)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="OriginData or its lerobot directory")
    parser.add_argument("--output-dir", type=Path, help="defaults to <dataset>_humanego beside the dataset")
    parser.add_argument("--calibration", type=Path, default=BASE_CONFIG / "OriginData.yaml",
                        help="override the built-in OriginData hand settings and, optionally, video calibration")
    parser.add_argument("--episode", type=int, action="append", help="repeat to export multiple episodes; default is all")
    parser.add_argument("--data-only", action="store_true", help="export HDF5 and language without rendering")
    parser.add_argument("--mask-overrides", type=Path,
                        help="directory with optional per-episode NPZ arm and protection masks")
    parser.add_argument("--dinosam-config", type=Path, default=BASE_CONFIG / "DINOSAM.yaml")
    parser.add_argument("--lama-config", type=Path, default=BASE_CONFIG / "Lama.yaml")
    parser.add_argument("--gripper-mode", choices=("fusion", "original"), default="fusion")
    parser.add_argument("--inpaint-mode", choices=("fast", "quality"), default="fast")
    parser.add_argument("--propainter-max-side", type=int, choices=(640, 960, 1280), default=960,
                        help="quality only: maximum ProPainter input dimension (default 960)")
    parser.add_argument("--mask-preview", action="store_true", help="also export synchronized mask_preview.mp4")
    parser.add_argument("--weights-dir", type=Path, default=BASE_CONFIG.parents[2] / "weights")
    args = parser.parse_args()
    if args.mask_preview and args.data_only:
        parser.error("--mask-preview requires video export")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("sam2").setLevel(logging.WARNING)

    try:
        import av

        root = find_root(args.input.resolve())
        metadata = load_episodes(root)
        dataset_root = root.parent if root.name == "lerobot" else root
        output_dir = args.output_dir or dataset_root.with_name(dataset_root.name + "_humanego")
        settings = Settings.load(args.calibration)
        selected = list(dict.fromkeys(args.episode)) if args.episode else sorted(metadata)
        if not any(idx in metadata for idx in selected):
            raise ValueError(f"unknown episode IDs: {selected}")
        inpaint = None
        visual_config = None
        if not args.data_only:
            if args.mask_overrides is not None and not args.mask_overrides.is_dir():
                raise ValueError(f"mask override directory is missing: {args.mask_overrides}")
            import yaml

            visual_config = yaml.safe_load((BASE_CONFIG / "VisualKpts.yaml").read_text(encoding="utf-8"))

            inpaint = load_inpainter(args)

        output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, KeyError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))

    completed = 0
    with ExitStack() as resources:
        if hasattr(inpaint, "close"):
            resources.callback(inpaint.close)
        detector = None

        def get_detector():
            nonlocal detector
            if detector is None:
                detector = resources.enter_context(closing(MediaPipeHandDetector(args.weights_dir)))
            return detector

        for episode_id in selected:
            try:
                if episode_id not in metadata:
                    raise ValueError(f"unknown episode ID: {episode_id}")
                episode = load_episode(root, metadata[episode_id])
                convert_episode(episode, output_dir, settings, inpaint, visual_config, get_detector,
                                mask_overrides=args.mask_overrides, gripper_mode=args.gripper_mode,
                                inpaint_mode=args.inpaint_mode, mask_preview=args.mask_preview)
            except Exception as exc:
                LOG.exception("episode %s: %s", episode_id, exc)
            else:
                completed += 1
    LOG.info("export complete: %s/%s episodes written to %s", completed, len(selected), output_dir)
    return int(completed != len(selected))


if __name__ == "__main__":
    raise SystemExit(main())

