import json
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from preprocess.origindata_export import write_results
from preprocess.origindata_geometry import Settings, build_track, make_actions
from preprocess.origindata_input import Episode, camera_binding


class OriginDataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        angles = Rotation.from_euler("z", [0, 35, 50], degrees=True)
        positions = np.array([[0, 0, 0], [0.1, 0.02, 0], [0.15, 0.03, 0]])
        world_anchors = np.array([
            [0.0, -0.11, 0.4], [-0.02, -0.05, 0.4], [-0.03, 0, 0.4],
            [0.02, -0.05, 0.4], [0.03, 0, 0.4],
        ])
        right_axes = Rotation.from_euler("x", [0, 30, 45], degrees=True)
        right = np.einsum("tij,kj->tki", right_axes.as_matrix(), world_anchors)
        right[:, :, 0] += np.array([0, 0.02, 0.04])[:, None]
        world = (np.broadcast_to(world_anchors, (3, 5, 3)), right)
        columns = {
            "observation.slam.frame_id": [1, 2, 3],
            "frame_index": [0, 1, 2], "index": [200, 201, 202], "task_index": [9, 9, 9],
            "language_persistent": [[], [{"content": "拇指", "style": "atomic_action"}], None],
            "observation.source_frame_index": [3598, 3599, 0],
            "observation.source_timestamp_ns": [10_000_000_000, 10_033_333_333, 10_068_000_000],
            "observation.head.pose_valid": [True, True, True],
            "observation.head.position_in_slam_world": positions.tolist(),
            "observation.head.orientation_in_slam_world_xyzw": angles.as_quat().tolist(),
            "pose_validation": ["valid", "valid", "invalid"],
            "assembly_pose_validation": ["valid", "valid", "valid"],
            "force_validation": ["valid", "valid", "invalid"],
        }
        for side, anchors, force in zip(("left", "right"), world, ([10, 20, 99, 99, 99], [30, 40, 99, 99, 99])):
            hand = np.zeros((3, 21, 3))
            for frame in range(3):
                hand[frame, :5] = angles[frame].inv().apply(anchors[frame] - positions[frame])
            columns[f"observation.hand.{side}.joints_3d_camera_m"] = hand.tolist()
            columns[f"observation.hand.{side}.detected"] = [True, True, side == "right"]
            columns[f"{side}.force_values"] = [force] * 3
            columns[f"{side}.force_valid"] = [True, True, side == "right"]
        meta = {
            "episode_index": 42, "length": 3, "tasks": ["test"],
            "videos/observation.images.head_left/chunk_index": 0,
            "videos/observation.images.head_left/file_index": 0,
        }
        config = {
            "joint_indices": dict(wrist=0, thumb_mcp=1, thumb_tip=2, index_mcp=3, index_tip=4),
            "head_from_supplier": np.eye(4).tolist(),
            "opening_distance_m": {"left": [0.02, 0.1], "right": [0.02, 0.1]}, "jaw_width_m": [0, 0.085],
        }
        profile = self.root / "settings.json"
        profile.write_text(json.dumps(config), encoding="utf-8")
        self.episode = Episode(self.root, meta, columns)
        self.settings = Settings.load(profile)

    def test_camera_binding_requires_full_coverage_with_one_id(self):
        meta_dir = self.root / "meta"
        meta_dir.mkdir()
        episode = Episode(self.root, dict(self.episode.meta, dataset_from_index=200, dataset_to_index=203), {})
        (meta_dir / "camera_calibration.json").write_text(
            json.dumps({"calibrations": {"cam-a": {"K_left": []}}}), encoding="utf-8"
        )
        binding_path = meta_dir / "camera_calibration_bindings.parquet"

        def record(start, stop, identifier):
            return {"episode_index": episode.id, "dataset_from_index": start,
                    "dataset_to_index": stop, "calibration_id": identifier}

        # The bindings may arrive out of order when an episode spans recordings.
        pq.write_table(pa.Table.from_pylist([record(201, 203, "cam-a"), record(200, 201, "cam-a")]), binding_path)
        self.assertEqual(camera_binding(episode), ("cam-a", {"K_left": []}))

        for rows, message in (
            ([record(200, 201, "cam-a"), record(202, 203, "cam-a")], "contiguously"),
            ([record(200, 201, "cam-a"), record(201, 203, "cam-b")], "changes within"),
        ):
            with self.subTest(message=message):
                pq.write_table(pa.Table.from_pylist(rows), binding_path)
                with self.assertRaisesRegex(ValueError, message):
                    camera_binding(episode)

    def test_world_delta_and_frame_aligned_export(self):
        track = build_track(self.episode, self.settings)
        action, valid, dt = make_actions(track, self.episode.timestamps, max_gap_s=2)
        np.testing.assert_array_equal(valid, [[True, True], [False, True]])
        np.testing.assert_allclose(action[0, :6], 0, atol=1e-12)
        np.testing.assert_allclose(action[0, 10:13], [np.pi / 6, 0, 0], atol=1e-12)
        np.testing.assert_allclose(action[:, [6, 13]], track.state[1:, [6, 13]], equal_nan=True)
        np.testing.assert_array_equal(dt, [33_333_333, 34_666_667])

        write_results(self.root, self.episode, self.settings, track, np.array([0, 33_333_333, 66_666_667]), None, None)
        with h5py.File(self.root / "gripper_data.h5") as data:
            np.testing.assert_array_equal(data["source_frame_index"][:], [3598, 3599, 0])
            np.testing.assert_array_equal(data["source_row_index"][:], [200, 201, 202])
            np.testing.assert_array_equal(data["fingertip_force_mN"][:], [[10, 20, 30, 40]] * 3)
            np.testing.assert_array_equal(data["fingertip_force_valid"][:], [[True] * 4, [True] * 4, [False] * 4])
            self.assertEqual(data["state"].shape, (3, 14))
            self.assertEqual(data["gripper_pose_world"].shape, (3, 8))
            language = [json.loads(row) for row in data["language_persistent"].asstr()[:]]
            self.assertEqual(language, self.episode.columns["language_persistent"])

    def test_viewer_restarts_at_slam_boundary_and_preserves_valid_side(self):
        from preprocess.OriginDataVisualize import replay_actions

        self.episode.columns["observation.slam.frame_id"] = [2, 3, 1]
        for mode in ("fusion", "original"):
            with self.subTest(mode=mode):
                track = build_track(self.episode, self.settings, mode)
                action, valid, _ = make_actions(track, self.episode.timestamps, max_gap_s=2)
                state = track.state.reshape(-1, 2, 7)
                quaternion = track.quaternion.reshape(-1, 2, 4)
                origins, rotations, opening, restarts, _ = replay_actions(
                    state, quaternion, track.pose_valid, action.reshape(-1, 2, 7), valid, track.segment,
                )
                np.testing.assert_allclose(origins, state[..., :3], atol=1e-8, equal_nan=True)
                np.testing.assert_allclose(rotations, track.pose_world[..., :3, :3], atol=1e-8, equal_nan=True)
                np.testing.assert_allclose(opening, state[..., 6], atol=1e-8, equal_nan=True)
                np.testing.assert_array_equal(restarts, [[False, False], [False, False], [False, True]])
                valid[1, 1] = True
                with self.assertRaisesRegex(ValueError, "action 1 crosses a SLAM segment boundary"):
                    replay_actions(state, quaternion, track.pose_valid, action.reshape(-1, 2, 7), valid, track.segment)

    @unittest.skipUnless(find_spec("av"), "PyAV unavailable")
    def test_variable_pts_video_segment(self):
        import av

        from preprocess.origindata_video import copy_original_video, source_frames, verify_pts, video_writer

        path = self.root / "source.mp4"
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        stamps = (0, 30_000_000, 68_000_000, 101_000_000)
        with video_writer(path, 48, 32, 30) as writer:
            for pts in stamps:
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pict_type = av.video.frame.PictureType.I
                writer(frame, pts)
        verify_pts(path, stamps)
        with self.assertRaisesRegex(ValueError, r"source[.]mp4: PTS mismatch at frame 1"):
            verify_pts(path, (0, 30_000_001, *stamps[2:]))
        with self.assertRaisesRegex(ValueError, r"source[.]mp4: extra video frame 3"):
            verify_pts(path, stamps[:3])
        ep = SimpleNamespace(
            video=path,
            length=2,
            meta={"video_timestamp_range_semantics": "half_open_shard", "delivery_fps": 30},
            columns={"timestamp": [0, 0.038]},
            start_and_stop=(Fraction("0.030"), Fraction("0.101")),
        )
        expected = [pts for _, pts in source_frames(ep)]
        self.assertEqual(expected, [0, 38_000_000])
        clipped = self.root / "clipped.mp4"
        copy_original_video(ep, clipped)
        verify_pts(clipped, expected)
        with av.open(str(path)) as src, av.open(str(clipped)) as out:
            self.assertEqual(src.streams.video[0].codec_context.profile, out.streams.video[0].codec_context.profile)
            source_payloads = [bytes(p) for p in src.demux(video=0) if p.pts is not None]
            self.assertEqual(source_payloads[1:3], [bytes(p) for p in out.demux(video=0) if p.pts is not None])

    @unittest.skipUnless(find_spec("av"), "PyAV unavailable")
    def test_non_keyframe_shard(self):
        from preprocess.origindata_video import copy_original_video, video_writer
        path = self.root / "original-shard.mp4"
        with video_writer(path, 64, 48, 25) as write:
            for i in range(6):
                write(np.full((48, 64, 3), 80 + i, np.uint8), i*40000000)
        ep = SimpleNamespace(
            video=path, length=3, meta={"video_timestamp_range_semantics": "half_open_shard", "delivery_fps": 25},
            columns={"timestamp": [0, 0.04, 0.08]}, start_and_stop=(Fraction(1, 25), Fraction(4, 25)))
        method = copy_original_video(ep, self.root/"reencoded.mp4", [0, 40000000, 80000000])
        self.assertEqual(method, "reencoded")

    def test_roi_retry_preserves_detected_side_and_pixel_origin(self):
        from preprocess.origindata_projection import MediaPipeHandDetector

        hand = np.column_stack((np.linspace(200, 300, 21), np.linspace(400, 280, 21)))
        supplied = np.stack([hand, hand+[420, 0]])
        detector = MediaPipeHandDetector.__new__(MediaPipeHandDetector)
        sizes = []

        def detect(frame, points):
            sizes.append(frame.shape[:2])
            if len(sizes) == 1:
                return np.stack([points[0]+1, np.full_like(points[1], np.nan)])
            return points + 3

        detector._detect = detect
        found = detector(np.zeros((480, 800, 3), np.uint8), supplied)
        np.testing.assert_allclose(found, [supplied[0]+1, supplied[1]+3])
        self.assertEqual(sizes, [(480, 800), (228, 228)])

    def test_hand_association_preserves_supplier_sides(self):
        from preprocess.origindata_projection import associate_hand_landmarks

        left = np.column_stack((np.linspace(200, 250, 21), np.linspace(400, 280, 21)))
        right = left + [170, 30]
        supplier = np.stack((left, right))
        np.testing.assert_array_equal(associate_hand_landmarks([right + 2, left + 3], supplier),
                                      [left + 3, right + 2])

        between = (left + right) / 2
        matches = associate_hand_landmarks([right + 12, between, right + 4], supplier)
        self.assertTrue(np.isnan(matches[0]).all())
        np.testing.assert_array_equal(matches[1], right + 4)

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_automatic_projection_fits_but_does_not_train_on_tips(self):
        from preprocess.origindata_projection import Projector

        projector = Projector(
            None, "fixture", {"K_left": [[800, 0, 320], [0, 800, 240], [0, 0, 1]]},
            resolution=(640, 480),
        )
        rng = np.random.default_rng(4)
        points = rng.normal(0, 0.025, (21, 3)) + [0, 0, 0.5]
        rotation = Rotation.from_euler("xyz", [8, 14, 4], degrees=True).as_matrix()
        position = np.array([-0.03, 0.04, 0.12])
        reference = projector.pixels(points @ rotation.T + position)
        tips = (4, 8)
        self.assertFalse(projector.quality(points, reference, tips)[0])
        transform, error = projector.register(points, reference, tips)
        self.assertIsNotNone(transform)
        self.assertLess(error, 1e-4)
        np.testing.assert_allclose(transform[:3, :3], rotation, atol=1e-5)
        np.testing.assert_allclose(transform[:3, 3], position, atol=1e-5)

        # A bad observation at a tip cannot be absorbed into the fit.
        reference[4] += [65, 0]
        self.assertIsNone(projector.register(points, reference, tips)[0])

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_temporal_projection_matches_scope_and_rgb_fallback(self):
        from preprocess.origindata_video import (
            APPROXIMATE_2D, APPROXIMATE_3D, HIDDEN, RELIABLE,
            draw_frame, temporal_transform,
        )

        from preprocess.origindata_projection import Projector
        projector = Projector(None, "fixture", {"K_left": [[80, 0, 64], [0, 80, 48], [0, 0, 1]]},
                              resolution=(128, 96))
        track = build_track(self.episode, self.settings)
        xyz = self.episode.hand("joints_3d_camera_m")

        def frame(idx, time, transform=None):
            return SimpleNamespace(index=idx, pts=time, present=np.ones(2, dtype=bool),
                                   reference=np.full((2, 21, 2), np.nan),
                                   errors=np.full(2, np.nan), direct_lines=[(), ()],
                                   view_from_supplier=[transform, None])

        first, current, last = frame(0, 0, np.eye(4)), frame(1, 20), frame(2, 80, np.eye(4))
        last.view_from_supplier[0][:3, 3] = [0.2, 0, 0]
        current.reference[1, list(self.settings.joint_indices)] = [[95, 70], [89, 59], [87, 48], [103, 57], [107, 48]]

        with patch.object(projector, "quality", return_value=(False, 40.0)) as check:
            lines, mode, filled, _ = draw_frame(
                current, [first], [last], xyz, track, self.settings, projector, 0.06, 0.03,
            )
        np.testing.assert_array_equal(mode, [APPROXIMATE_3D, APPROXIMATE_2D])
        np.testing.assert_array_equal(filled, [True, False])
        np.testing.assert_allclose(check.call_args.args[-1][:3, 3], [0.05, 0, 0])
        self.assertTrue(all(lines))

        with patch.object(projector, "quality", return_value=(True, 5.0)):
            _, mode, filled, _ = draw_frame(
                current, [first], [last], xyz, track, self.settings, projector, 0.06, 0.03,
            )
        self.assertEqual(mode[0], RELIABLE)
        self.assertTrue(filled[0])

        current = frame(10, 500)
        # A bracket wider than three missing frames cannot be used for interpolation.
        _, filled = temporal_transform(current, [frame(8, 400, np.eye(4))], [frame(13, 650, np.eye(4))], 0)
        self.assertFalse(filled)
        empty = frame(1, 20)
        _, mode, _, _ = draw_frame(empty, [], [], xyz, track, self.settings, projector, 0.06, 0.03)
        np.testing.assert_array_equal(mode, [HIDDEN, HIDDEN])

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_mask_gap_and_override_timestamp(self):
        from preprocess.origindata_masks import read_mask_overrides, recover_arm_mask

        mask = np.ones((8, 10), dtype=bool)
        episode = self.episode
        path = self.root / "episode_000042.npz"
        np.savez(path, frame_index=[1], source_timestamp_ns=episode.timestamps[[1]] + 1, side=[0], masks=mask[None])
        with self.assertRaisesRegex(ValueError, "source timestamp"):
            read_mask_overrides(self.root, episode, (10, 8))

        prompt = SimpleNamespace(accepts=lambda candidate: candidate.any())

        def frame(index, found=None, present=True):
            return SimpleNamespace(index=index, masks=[found, None], present=[present, False], manual=[False, False])

        with patch("preprocess.origindata_masks.warp_arm_mask", return_value=mask):
            np.testing.assert_array_equal(
                recover_arm_mask([frame(0, mask)], frame(1), [frame(2, mask)], 0, prompt), mask,
            )
            tiny = np.zeros_like(mask)
            tiny[0,0] = True
            np.testing.assert_array_equal(
                recover_arm_mask([frame(0, mask)], frame(1, tiny), [frame(2, mask)], 0, prompt), mask)
            self.assertIsNone(recover_arm_mask([frame(0, mask)], frame(1), [frame(5, mask)], 0, prompt))
            self.assertIsNone(recover_arm_mask([frame(0, mask)], frame(1, present=False), [frame(2, mask)], 0, prompt))

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_prepare_region_protects_edges_with_flat_or_nested_hough_lines(self):
        from preprocess.origindata_masks import prepare_region

        image = np.zeros((90, 160, 3), dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[30:60, 30:60] = True
        protect = np.zeros_like(mask)
        points = np.full((2, 21, 2), np.nan)
        points[0, 4] = [30, 45]
        segments = np.array([[15, 45, 38, 45], [20, 10, 60, 10]], dtype=np.int32)

        for shape in ((2, 4), (2, 1, 4), (1, 2, 4)):
            with self.subTest(shape=shape):
                with patch("cv2.HoughLinesP", return_value=segments.reshape(shape)):
                    hole, guard = prepare_region(image, mask, points, protect)
                self.assertTrue(guard[45, 30])
                self.assertFalse(hole[45, 30])
                self.assertTrue(hole[50, 35])

        with patch("cv2.HoughLinesP", return_value=None):
            hole, guard = prepare_region(image, mask, points, protect)
        self.assertFalse(guard.any())
        self.assertTrue(hole[45, 30])

    @unittest.skipUnless(find_spec("cv2") and find_spec("onnxruntime"), "inpainting dependencies unavailable")
    def test_lama_keeps_protected_pixels_after_feathering(self):
        from preprocess.Lama import LamaEngine

        engine = LamaEngine.__new__(LamaEngine)
        engine.cfg = SimpleNamespace(lama_input_size=16, lama_mask_dilation=5)
        image = np.full((16, 16, 3), 200, dtype=np.uint8)
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:12, 3:9] = 255
        protect = np.zeros_like(mask, dtype=bool)
        protect[:, 7:10] = True

        def infer(_output, inputs):
            self.assertFalse(inputs["mask"][0, 0][protect].any())
            return [np.zeros_like(inputs["image"])]

        engine.session = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="image"), SimpleNamespace(name="mask")], run=infer,
        )
        result = engine.inpaint(image, mask, protect_mask=protect)
        np.testing.assert_array_equal(result[protect], image[protect])
        self.assertLess(result[7, 6, 0], image[7, 6, 0])

    @unittest.skipUnless(find_spec("av") and find_spec("cv2"), "video dependencies unavailable")
    def test_three_videos_share_original_pts(self):
        import av

        from preprocess.origindata_projection import Projector
        from preprocess.origindata_video import export_videos, source_frames, verify_pts, video_writer

        episode = self.episode
        episode.video.parent.mkdir(parents=True)
        pts = [0, 33_000_000, 70_000_000]
        pixels = np.indices((48, 64)).sum(axis=0).astype(np.uint8)
        with video_writer(episode.video, 64, 48, 30) as writer:
            for index, stamp in enumerate(pts):
                writer(np.dstack([pixels, pixels + 30 * index, pixels + 70]), stamp)
        with av.open(str(episode.video)) as source:
            stream = source.streams.video[0]
            end = float(stream.duration * stream.time_base)
        episode.meta.update(
            video_timestamp_range_semantics="half_open_shard", delivery_fps=30,
            **{"videos/observation.images.head_left/from_timestamp": 0,
               "videos/observation.images.head_left/to_timestamp": end},
        )
        episode.columns["timestamp"] = [0, 0.033, 0.07]
        projector = Projector(
            {"verified_on_video": True, "calibration_id": "fixture", "view_from_supplier": np.eye(4).tolist(),
             "distortion": [], "resolution": [64, 48]},
            "fixture", {"K_left": [[8, 0, 32], [0, 8, 24], [0, 0, 1]]},
        )
        for side in ("left", "right"):
            name = f"observation.hand.{side}.joints_3d_camera_m"
            points = np.array(episode.columns[name])
            points[:, 5:] = points[:, :1]
            episode.columns[name] = points.tolist()
            episode.columns[f"observation.hand.{side}.joints_2d_pixel"] = [
                projector.pixels(row).tolist() for row in points
            ]

        reference = episode.hand("joints_2d_pixel")
        reference[1, 0] = np.nan
        reference[2, 0] = np.nan
        frames = iter(reference)
        automatic = Projector(None, "fixture", {"K_left": projector.intrinsics}, resolution=(64, 48))
        calls = []

        class Painter:
            def masks(self, image, prompts, requested):
                return [None, None]

            def inpaint(self, image, mask, protection):
                calls.append(mask.copy())
                result = image.copy()
                result[mask & ~protection] = 0
                return result

        inpaint = Painter()
        mask = np.zeros((1, 48, 64), dtype=bool)
        mask[0, 8:14, 11:20] = True
        guard = np.zeros_like(mask)
        guard[0, 9, 12] = True
        np.savez(
            self.root / "episode_000042.npz", frame_index=[1],
            source_timestamp_ns=episode.timestamps[[1]], side=[0], masks=mask,
            protect_frame_index=[1], protect_source_timestamp_ns=episode.timestamps[[1]], protect_masks=guard,
        )
        track = build_track(episode, self.settings)
        track.pose_valid[1, 0] = False
        with patch("preprocess.origindata_video.source_frames", wraps=source_frames) as decode:
            actual, validity = export_videos(
                episode, self.root, track, self.settings, automatic, inpaint, 0.06, 0.03,
                detector=lambda image, supplier_pixels: next(frames), mask_overrides=self.root, mask_preview=True,
            )
        self.assertEqual(decode.call_count, 1)
        np.testing.assert_array_equal(actual, pts)
        np.testing.assert_array_equal(validity["projection_valid"], [[True, True], [False, True], [False, True]])
        np.testing.assert_array_equal(validity["projection_mode"], [[1, 1], [0, 1], [0, 1]])
        np.testing.assert_array_equal(validity["inpaint_valid_by_side"], [[False, False], [True, False], [False, False]])
        np.testing.assert_array_equal(validity["inpaint_valid"], [False, False, False])
        np.testing.assert_array_equal(validity["inpaint_override_by_side"], validity["inpaint_valid_by_side"])
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][guard[0]].any())
        for name in ("original.mp4", "original_overlay.mp4", "inpainted_overlay.mp4", "mask_preview.mp4"):
            verify_pts(self.root / name, pts)
        self.assertEqual(episode.video.read_bytes(), (self.root / "original.mp4").read_bytes())
        with av.open(str(episode.video)) as source, av.open(str(self.root / "original.mp4")) as original:
            for before, after in zip(source.decode(video=0), original.decode(video=0)):
                np.testing.assert_array_equal(before.to_ndarray(), after.to_ndarray())


        all_invalid = self.root / "all_invalid"
        all_invalid.mkdir()
        _, flags = export_videos(
            episode, all_invalid, track, self.settings, automatic, inpaint, 0.06, 0.03,
            detector=lambda image, supplier_pixels: np.full((2, 21, 2), np.nan),
        )
        self.assertFalse(flags["projection_valid"].any())
        self.assertFalse(flags["inpaint_valid"].any())
        # RGB is absent, but supplied observations still permit dashed 2D jaws.
        self.assertTrue((flags["projection_mode"] == 3).any())
        self.assertTrue(np.isin(flags["projection_mode"], [0, 3]).all())
        self.assertEqual(flags["projection_mode"][2, 0], 0)  # detected=False
        self.assertTrue((flags["projection_source"][flags["projection_mode"] == 3] == 7).all())
        self.assertEqual(len(calls), 1)
        for name in ("original.mp4", "original_overlay.mp4", "inpainted_overlay.mp4"):
            verify_pts(all_invalid / name, pts)


    @unittest.skipUnless(find_spec("cv2") and find_spec("av"), "video dependencies unavailable")
    def test_mode_matrix_and_atomic_directory(self):
        """Run both orchestrators with deterministic substitute networks and a real H.264 codec."""
        from preprocess.OriginDataPreprocess import convert_episode
        from preprocess.origindata_video import video_writer
        from preprocess.origindata_inpaint_quality import QualityInpaint

        episode = self.episode
        episode.video.parent.mkdir(parents=True)
        pts = [0, 40000000, 80000000]
        with video_writer(episode.video, 128, 96, 25) as writer:
            for i, stamp in enumerate(pts):
                writer(np.full((96, 128, 3), i*10, np.uint8), stamp)
        episode.meta.update(
            video_timestamp_range_semantics="half_open_shard", delivery_fps=25,
            **{"videos/observation.images.head_left/from_timestamp": 0,
               "videos/observation.images.head_left/to_timestamp": 0.12})
        episode.columns["timestamp"] = [0, .04, .08]
        for name in ("left", "right"):
            episode.columns[f"observation.hand.{name}.joints_2d_pixel"] = [None]*3
        k = {"K_left": [[80, 0, 64], [0, 80, 48], [0, 0, 1]]}
        cfg = {"visualkpts_gripper_finger_len": 0.06, "visualkpts_gripper_root_depth": 0.03}
        manual = np.zeros((1, 96, 128), bool)
        manual[0, 15:25, 15:25] = True
        np.savez(self.root / "episode_000042.npz", frame_index=[1], side=[1],
                 source_timestamp_ns=episode.timestamps[[1]], masks=manual)
        fast = SimpleNamespace(inpaint=lambda image, mask, guard: image.copy())
        quality = QualityInpaint.__new__(QualityInpaint)
        quality.track_instances = lambda images: [[] for _ in images]
        quality.predict = lambda jobs: {i: row.image for i, row in enumerate(jobs)}
        outputs = {}
        with patch("preprocess.OriginDataPreprocess.camera_binding", return_value=("camera", k)):
            for gm in ("fusion", "original"):
                for im, painter in (("fast", fast), ("quality", quality), ("none", None)):
                    out = self.root / f"{gm}_{im}"
                    out.mkdir()
                    target = convert_episode(
                        episode, out, self.settings, painter, cfg, lambda: lambda image, uv: uv,
                        gripper_mode=gm, inpaint_mode=im, mask_overrides=self.root)
                    self.assertEqual(len(list(target.iterdir())), 2 if painter is None else 5)
                    with self.assertRaises(FileExistsError):
                        convert_episode(episode, out, self.settings, None, None)
                    with h5py.File(target / "gripper_data.h5") as f:
                        self.assertEqual(f.attrs["inpaint_mode"], im)
                        self.assertEqual(f.attrs["gripper_mode"], gm)
                        outputs[gm, im] = {key: f[key][:] for key in f}
                        if painter is not None:
                            self.assertTrue(f["inpaint_valid_by_side"][1, 1])
                            self.assertFalse(f["projection_mode"][:].any())
                            np.testing.assert_array_equal(f["video_pts_ns"][:], pts)
                for key, value in outputs[gm, "none"].items():
                    for im in ("fast", "quality"):
                        np.testing.assert_array_equal(value, outputs[gm, im][key])
                np.testing.assert_array_equal(outputs[gm, "fast"]["projection_mode"],
                                              outputs[gm, "quality"]["projection_mode"])
        bad = self.root / "misaligned"
        bad.mkdir()
        episode.columns["timestamp"][1] = 0.06
        with self.assertRaisesRegex(ValueError, "timestamp disagree"):
            convert_episode(episode, bad, self.settings, None, None)
        self.assertFalse(list(bad.iterdir()))

    def test_slam_reset_and_clock_gap(self):
        for key, values in (("observation.slam.frame_id", [3600, 1, 2]),
                            ("observation.source_timestamp_ns", [0, 100000001, 110000000]),
                            ("observation.source_timestamp_ns", [0, 0, 10000000])):
            self.episode.columns["observation.slam.frame_id"] = [1, 2, 3]
            self.episode.columns[key] = values
            self.episode.meta["source_timestamp_gap_threshold_s"] = 0.10
            track = build_track(self.episode, self.settings)
            action, valid, _ = make_actions(track, self.episode.timestamps, 0.10)
            np.testing.assert_array_equal(track.segment, [0, 1, 1])
            self.assertTrue(np.isnan(action[0]).all())
            np.testing.assert_array_equal(valid, [[False, False], [False, True]])
            self.assertTrue(np.isnan(action[1, :7]).all())
            self.assertTrue(np.isfinite(action[1, 7:]).all())

    def test_continuous_rotation_resets(self):
        from preprocess.origindata_geometry import continuous_rotation
        r = Rotation.from_euler("z", [179, 181, 183], degrees=True)
        q, vec = continuous_rotation(r.as_matrix(), np.arange(3), np.array([0, 0, 1]))
        np.testing.assert_allclose(np.rad2deg(vec[:, 2]), [179, 181, -177])
        self.assertGreater(q[0] @ q[1], 0)
        np.testing.assert_allclose(Rotation.from_rotvec(vec).as_matrix(), r.as_matrix(), atol=1e-12)

    def test_fusion_and_original(self):
        from preprocess.origindata_geometry import opening_axis
        root = np.array([1., 0, 0])
        tip = np.array([0.6, 0.8, 0])
        expected = np.array([0.7, 0.6, 0])
        np.testing.assert_allclose(opening_axis(root, tip, 1, "fusion"), expected/np.linalg.norm(expected))
        for direction, opening in [(tip, 0), (-tip, 1), (tip*0, 1)]:
            np.testing.assert_allclose(opening_axis(root, direction, opening, "fusion"), root)
        self.episode.columns["observation.hand.left.joints_3d_camera_m"][0][4][2] += 0.06
        f, o = (build_track(self.episode, self.settings, mode) for mode in ("fusion", "original"))
        self.assertFalse(np.allclose(f.state[0, 3:6], o.state[0, 3:6]))
        np.testing.assert_array_equal(f.width_m, o.width_m)
        np.testing.assert_array_equal(f.state[:, [0,1,2,6,7,8,9,13]], o.state[:, [0,1,2,6,7,8,9,13]])

    def test_force_retains_invalid_and_missing(self):
        from preprocess.origindata_geometry import fingertip_force
        self.episode.columns["left.force_values"][0] = [0, -5, 0, 0, 0]
        self.episode.columns["right.force_values"][0] = None
        force, valid = fingertip_force(self.episode)
        np.testing.assert_array_equal(force[0], [0, -5, np.nan, np.nan])
        np.testing.assert_array_equal(valid[0], [True, False, False, False])

    def test_metric_2d_fallback(self):
        from preprocess.origindata_video import image_space_gripper
        proj = SimpleNamespace(visible_pixels=lambda pts: np.ones(len(pts), bool), clip_segments=lambda uv: uv)
        xyz = self.episode.hand("joints_3d_camera_m")[0, 0]
        ref = 1000 * xyz[:, :2] + 500
        ref[2, 0] -= 40
        ref[4, 0] += 40
        for width in (0., 0.03):
            points = image_space_gripper(ref, xyz, self.settings, proj, width, "fusion", 0.06, 0.03)
            self.assertAlmostEqual(np.linalg.norm(points[4]-points[3]), 1000 * width)
        self.assertFalse(image_space_gripper(ref, xyz*0, self.settings, proj, 0.03, "original", 0.06, 0.03))

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_quality_chunk_alignment_and_guard(self):
        from preprocess.origindata_inpaint_quality import QualityInpaint, chunks, prompt_order
        self.assertEqual(prompt_order(100), [50, 0, 25, 75, 99])
        batches = list(chunks(range(752), 400, 50))
        self.assertEqual([(x[0], x[-1], end) for x, end in batches],
                         [(0, 399, False), (350, 749, False), (700, 751, True)])
        painter = QualityInpaint.__new__(QualityInpaint)
        painter.predict = lambda jobs: {i: job.image+1 for i, job in enumerate(jobs)}
        def sample(i):
            return SimpleNamespace(index=i, image=np.full((2, 2, 3), i, np.uint8),
                                   mask=np.ones((2, 2), bool), protect=np.eye(2, dtype=bool),
                                   valid=np.ones(2, bool))
        for count in (1, 80, 100, 101, 180, 213):
            result = list(painter.repair(sample(j) for j in range(count)))
            self.assertEqual([job.index for job, _ in result], list(range(count)))
            for job, image in result:
                self.assertEqual(image[0, 0, 0], job.index)
                self.assertEqual(image[1, 0, 0], job.index+1)

    @unittest.skipUnless(find_spec("torch"), "torch unavailable")
    def test_propainter_tensor_windows(self):
        import torch
        from preprocess.origindata_inpaint_quality import QualityInpaint

        class Model:
            def img_propagation(inner, image, flows, holes, method):
                self.assertEqual(flows[0].shape[1], image.shape[1]-1)
                return image, holes

            def __call__(inner, images, flows, holes, remaining, local):
                self.assertEqual(flows[1].shape[1], local-1)
                self.assertEqual(holes.shape, remaining.shape)
                return images[:, :local]

        painter = QualityInpaint.__new__(QualityInpaint)
        painter.model = Model()
        painter.raft = lambda video, iters: (video[:, :-1, :2], video[:, 1:, :2])
        painter.flow = SimpleNamespace(
            forward_bidirect_flow=lambda pair, masks: (pair, None),
            combine_flow=lambda flow, filled, masks: filled)
        for n in (2, 21, 100):
            pixels = torch.zeros(1, n, 3, 8, 8)
            holes = torch.zeros(1, n, 1, 8, 8)
            result = painter.refine(pixels, holes)
            self.assertEqual(sorted(result), list(range(n)))
            self.assertEqual(result[n-1].shape, (8, 8, 3))

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_separate_wristband_and_unrelated_dark_object(self):
        from preprocess.origindata_masks import HandPrompt, include_wearable

        points = np.full((21, 2), np.nan)
        points[[0, 9, 5, 17]] = [(150, 90), (150, 50), (140, 55), (160, 55)]
        prompt = HandPrompt.build(points, np.full_like(points, np.nan), (240, 320))
        image = np.full((240, 320, 3), 180, np.uint8)
        image[50:, 128:172] = [80, 100, 140]
        image[172:192, 120:180] = 15
        image[180:187, 142:151] = [0, 80, 255]
        image[50:80, 30:80] = 0
        mask = np.zeros((240, 320), bool)
        mask[45:170, 130:170] = True
        extended = include_wearable(image, mask, points, prompt)
        self.assertTrue(extended[175, 165])
        self.assertTrue(extended[182, 146])
        self.assertTrue(extended[230, 150])
        self.assertFalse(extended[63, 50])
        self.assertFalse(extended[225, 95])

    def test_padded_crop_preserves_pixels_and_side(self):
        from preprocess.origindata_projection import MediaPipeHandDetector
        detector = MediaPipeHandDetector.__new__(MediaPipeHandDetector)
        points = np.column_stack((np.arange(21), np.arange(21)*2.))
        supplied = np.stack((points, points+150))
        def detect(frame, hand):
            if frame.shape[:2] == (240, 320):
                return np.stack([np.full_like(points, np.nan), hand[1]])
            self.assertTrue(np.all(frame[0, 0] == 0))
            self.assertTrue(np.all(frame[38, 38] == 255))
            return hand + 1
        detector._detect = detect
        found = detector(np.full((240, 320, 3), 255, np.uint8), supplied)
        np.testing.assert_array_equal(found, [points+1, points+150])
        np.testing.assert_array_equal(detector.cropped, [True, False])

    def test_supplier_partial_palm_requires_both_tips(self):
        from preprocess.origindata_video import supplier_gripper
        from preprocess.origindata_projection import Projector
        cfg = SimpleNamespace(joint_indices=(0, 2, 4, 5, 8), jaw_width_m=(0., .085))
        proj = Projector(None, "cam", {"K_left": np.eye(3)}, resolution=(320, 240))
        proj.clip_segments = lambda p: p
        p = np.full((21, 2), np.nan)
        p[[0, 2, 4, 5, 6, 8, 9, 10, 17, 18]] = [
            [120, 260], [80, 202], [90, 160], [150, 202], [150, 171], [140, 160],
            [170, 202], [170, 171], [200, 202], [200, 171]]
        xyz = np.column_stack((p/1000, np.ones(21)))
        frame = SimpleNamespace(supplied=[p, None])
        args = (frame, 0, xyz, cfg, proj, .025, "fusion", .06, .03)
        jaws, source = supplier_gripper(*args)
        self.assertEqual(source, "partial_palm")
        self.assertAlmostEqual(np.linalg.norm(jaws[4]-jaws[3]), 25)
        np.testing.assert_allclose((jaws[4]+jaws[3])/2, (p[4]+p[8])/2)
        p[4] = np.nan
        self.assertFalse(supplier_gripper(*args)[0])
        p[:] = 0
        self.assertFalse(supplier_gripper(*args)[0])

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_accessory_assignment_and_part_recovery(self):
        from preprocess.origindata_masks import HandPrompt, assign_parts
        from preprocess.origindata_video import prepare_mask
        shape = (240, 320)
        p = np.full((21, 2), np.nan)
        p[[0, 9, 5, 17]] = [(115, 90), (115, 50), (105, 55), (125, 55)]
        prompts = [HandPrompt.build(p, p+110, shape), None]
        hand = np.zeros(shape, bool)
        hand[45:147, 95:135] = True
        band = np.zeros(shape, bool)
        band[150:164, 90:140] = True
        band[190:210, 10:45] = True
        def frame(i, include):
            regions = [("hand", shape, np.packbits(hand))]
            if include:
                regions.append(("wristband", shape, np.packbits(band)))
            masks, parts = assign_parts(regions, prompts, [True, False], shape)
            return SimpleNamespace(index=i, pts=i, image=np.zeros((*shape, 3), np.uint8), prompts=prompts,
                                   points=np.stack([p, p+110]), masks=masks, parts=parts,
                                   present=np.array([True, False]), manual=np.zeros(2, bool),
                                   protect=np.zeros(shape, bool))
        left, mid, right = frame(0, True), frame(1, False), frame(2, True)
        self.assertTrue(left.masks[0][154, 110])
        self.assertFalse(left.masks[0][200, 20])
        self.assertIsNone(left.masks[1])
        mid.protect[154, 110] = True
        previews = []
        with patch("preprocess.origindata_masks.warp_arm_mask",
                   side_effect=lambda src, dst, side, prompt, part: src.parts[side][part]):
            mask, _, valid, recovered, wearable = prepare_mask(mid, [left], [right],
                lambda image, pts: previews.append(image))
            self.assertTrue(valid[0] and recovered[0] and wearable[0])
            self.assertFalse(mask[154, 110])
            self.assertTrue(mask[154, 120])
            self.assertGreater(previews[0][154, 110, 1], 0)
            self.assertGreater(previews[0][154, 120, 0], 0)
            right.index = 5
            self.assertFalse(any(prepare_mask(mid, [left], [right])[3]))

    @unittest.skipUnless(find_spec("torch") and find_spec("cv2"), "repair dependencies unavailable")
    def test_oom_shrinks_window_before_resolution(self):
        from preprocess.origindata_inpaint_quality import QualityInpaint
        painter = QualityInpaint.__new__(QualityInpaint)
        calls = []
        def predict(jobs):
            calls.append((len(jobs), painter.max_side))
            if painter.max_side > 640:
                raise RuntimeError("CUDA out of memory")
            return {i: j.image+1 for i,j in enumerate(jobs)}
        painter.predict = predict
        def job(i):
            return SimpleNamespace(index=i, image=np.full((4, 4, 3), i, np.uint8),
                                   mask=np.ones((4, 4), bool), protect=np.eye(4, dtype=bool),
                                   valid=np.ones(2, bool))
        results = list(painter.repair(job(i) for i in range(107)))
        self.assertEqual(calls[:5], [(48,960), (24,960), (12,960), (8,960), (8,640)])
        self.assertEqual([int(im[0,1,0]) for _,im in results], list(range(1,108)))
        self.assertEqual([int(im[1,1,0]) for _,im in results], list(range(107)))

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_automatic_mask_discards_detached_garment_and_other_hand(self):
        from preprocess.origindata_masks import HandPrompt, refine_anatomy
        shape = (240,320)
        points = np.full((21,2), np.nan)
        points[[0, 5, 9, 17, 4, 8]] = [(125,90), (110,55), (125,50), (140,55), (102,40), (115,25)]
        prompt = HandPrompt.build(points, points+[140,0], shape)
        mixed = np.zeros(shape, bool)
        mixed[22:150,95:160] = True
        mixed[40:160,225:300] = True
        mixed[10:22,160:220] = True
        image = np.full((*shape,3), 155, np.uint8)
        image[55:,112:140] = (76,112,152)
        result = refine_anatomy(image, mixed, points, prompt)
        self.assertTrue(result[40,110] and result[180,125])
        self.assertFalse(result[:,205:].any())
        self.assertFalse(result[15,175])

    @unittest.skipUnless(find_spec("cv2"), "OpenCV unavailable")
    def test_motion_warp_rejects_occluded_band_pixels(self):
        from preprocess.origindata_masks import HandPrompt, warp_arm_mask
        shape = (240,320)
        image = np.full((*shape,3), 80, np.uint8)
        seed = np.zeros(shape, bool)
        seed[135:175,90:145] = True
        image[seed] = np.random.default_rng(5).integers(0,95,(seed.sum(),3), np.uint8)
        p = np.full((21,2), np.nan)
        p[[0, 9, 5, 17]] = [(115, 90), (115, 50), (105, 55), (125, 55)]
        prompt = HandPrompt.build(p, np.full_like(p,np.nan), shape)
        past = SimpleNamespace(points=[p], image=image, parts=[{"wearable": seed}])
        now = SimpleNamespace(points=[p], image=image.copy())
        now.image[140:144,95:99] = 255
        mask = warp_arm_mask(past, now, 0, prompt, "wearable")
        self.assertIsNotNone(mask)
        self.assertTrue(mask[165,115])
        self.assertFalse(mask[140:144,95:99].any())

    def test_sam3_never_tracks_through_clock_or_slam_reset(self):
        from preprocess.origindata_inpaint_quality import QualityInpaint
        episode = self.episode
        episode.columns["observation.slam.frame_id"] = [7, 0, 1]
        episode.meta["source_timestamp_gap_threshold_s"] = .034
        calls = []
        def mock_segment(images):
            calls.append(len(images))
            return [[] for _ in images]
        painter = QualityInpaint.__new__(QualityInpaint)
        painter.track_instances = mock_segment
        proxy = SimpleNamespace(to_image=lambda: SimpleNamespace(thumbnail=lambda dims: None))
        with patch("preprocess.origindata_video.source_frames",
                   return_value=[(proxy, i*33) for i in range(3)]):
            result = list(painter.instances(episode))
        self.assertEqual(calls,[1,1,1])
        self.assertEqual(result,[(0,0,[]),(1,33,[]),(2,66,[])])

    def test_quality_prompt_fallback_and_session_close(self):
        from preprocess.origindata_inpaint_quality import QualityInpaint
        calls = []
        def request(req):
            calls.append(req)
            if req["type"] == "start_session":
                return {"session_id": 1}
            if req["type"] == "add_prompt":
                return {"outputs": {"out_obj_ids": [1] if req["frame_index"] == 0 else []}}
        painter = QualityInpaint.__new__(QualityInpaint)
        painter.predictor = SimpleNamespace(handle_request=request, handle_stream_request=lambda req: [
            {"frame_index": 1, "outputs": {"out_binary_masks": np.eye(6, dtype=bool)[None]}}])
        result = painter.track_instances([None]*10)
        self.assertEqual(tuple(row[0] for row in result[1]), painter.PROMPTS)
        self.assertEqual([r["frame_index"] for r in calls if r["type"] == "add_prompt"],
                         [5, 0]*len(painter.PROMPTS))
        self.assertEqual(sum(r["type"] == "close_session" for r in calls), len(painter.PROMPTS))


if __name__ == "__main__":
    unittest.main()
