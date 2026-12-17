"""Unit tests for O-13 (dora-lift-2d-to-3d): accuracy, pointcloud mode, and missing-depth low_confidence."""

from __future__ import annotations

import numpy as np

from dora_lift_2d_to_3d._common.schema import BBox2D
from dora_lift_2d_to_3d.core import Lift2DTo3DConfig, Lift2DTo3DEstimator


def _make_scene_depth(w: int = 640, h: int = 480) -> np.ndarray:
    # Background wall at 6.0m
    depth = np.full((h, w), 6.0, dtype=np.float32)
    # Object 1 at pixel region [260:380, 180:300] (centered at cx=320, cy=240), Z = 2.0m
    depth[180:300, 260:380] = 2.0
    # Inject some background edge bleed along border
    depth[180:185, 260:380] = 6.0
    # Object 2 at [40:120, 40:120] has missing depth (all 0.0)
    depth[40:120, 40:120] = 0.0
    return depth


def test_o13_lift_from_depth_and_missing_depth_low_confidence() -> None:
    cfg = Lift2DTo3DConfig(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    est = Lift2DTo3DEstimator(cfg)
    depth = _make_scene_depth()

    boxes = [
        BBox2D(260, 180, 380, 300, 0.95, "chair"),
        BBox2D(40, 40, 120, 120, 0.80, "bottle"),
    ]
    dets, validity, reason = est.lift_from_depth(boxes, depth)

    assert len(dets) == 2
    # Object 1: accurately lifted to (0.0, 0.0, 2.0) despite border bleed
    assert dets[0].label == "chair"
    assert dets[0].item_validity == "ok"
    assert np.allclose([dets[0].x, dets[0].y, dets[0].z], [0.0, 0.0, 2.0], atol=0.02)

    # Object 2: NOT dropped; explicitly flagged low_confidence
    assert dets[1].label == "bottle"
    assert dets[1].item_validity == "low_confidence"
    assert dets[1].item_reason == "depth_missing_in_bbox"
    assert np.isnan(dets[1].z)

    # Frame-level validity reflects low_confidence
    assert validity == "low_confidence"
    assert "1/2" in reason


def test_o13_lift_from_o04_pointcloud() -> None:
    depth = _make_scene_depth()
    h, w = depth.shape
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    valid = np.isfinite(depth) & (depth >= 0.1) & (depth <= 10.0)
    z_v = depth[valid]
    pts_xyz = np.stack(
        [(uu[valid] - 320.0) * z_v / 600.0, (vv[valid] - 240.0) * z_v / 600.0, z_v],
        axis=-1,
    ).astype(np.float32)

    lcfg = Lift2DTo3DConfig(
        width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0, input_mode="pointcloud"
    )
    est = Lift2DTo3DEstimator(lcfg)

    boxes = [BBox2D(260, 180, 380, 300, 0.91, "chair")]
    dets, validity, _ = est.lift_from_pointcloud(boxes, pts_xyz)
    assert validity == "ok"
    assert len(dets) == 1
    assert np.allclose([dets[0].x, dets[0].y, dets[0].z], [0.0, 0.0, 2.0], atol=0.02)


def test_o13_lift_from_masks_xywh_and_smoke() -> None:
    import pyarrow as pa
    import pytest

    from dora_lift_2d_to_3d._common import decode_bboxes2d, encode_bboxes2d
    from dora_lift_2d_to_3d.main import main as node_main

    cfg = Lift2DTo3DConfig(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    est = Lift2DTo3DEstimator(cfg)
    depth = _make_scene_depth()

    # Mask lifting (O-12 SAM 2): mask 0 covers object 1, mask 1 covers missing-depth object 2
    masks = np.zeros((2, 480, 640), dtype=bool)
    masks[0, 200:280, 280:360] = True
    masks[1, 50:110, 50:110] = True
    dets, val, _ = est.lift_from_masks(
        masks, depth, labels=["chair", "bottle"], confidences=[0.95, 0.8]
    )
    assert val == "low_confidence"
    assert dets[0].item_validity == "ok" and np.allclose(dets[0].z, 2.0, atol=0.02)
    assert (
        dets[1].item_validity == "low_confidence" and dets[1].item_reason == "depth_missing_in_bbox"
    )

    # xywh & flat int64 bbox compatibility
    b_xywh = decode_bboxes2d(
        encode_bboxes2d([[320, 240, 120, 120]], [0.9], ["chair"]), {"format": "xywh"}
    )
    assert np.allclose(
        [b_xywh[0].x1, b_xywh[0].y1, b_xywh[0].x2, b_xywh[0].y2], [260, 180, 380, 300]
    )
    b_flat = decode_bboxes2d(pa.array([260, 180, 380, 300], type=pa.int64()), {"format": "xyxy"})
    assert len(b_flat) == 1 and b_flat[0].x1 == 260.0

    with pytest.raises(RuntimeError):
        node_main()


def test_o13_stale_config_validation() -> None:
    cfg = Lift2DTo3DConfig.from_dict({"sync_window_ms": 100.0, "max_stale_ms": 40.0})
    # max_stale_ms is clamped to at least sync_window_ms
    assert cfg.max_stale_ms == 100.0
    cfg2 = Lift2DTo3DConfig.from_dict({"sync_window_ms": 100.0, "max_stale_ms": 600.0})
    assert cfg2.max_stale_ms == 600.0


def test_o13_config_validation_and_issue7_intrinsics() -> None:
    import pytest

    with pytest.raises(ValueError, match="Unsupported input_mode"):
        Lift2DTo3DConfig.from_dict({"input_mode": "radar"})
    with pytest.raises(ValueError, match="Unsupported outlier_method"):
        Lift2DTo3DConfig.from_dict({"outlier_method": "ransac_invalid"})
    with pytest.raises(ValueError, match="roi_shrink_ratio"):
        Lift2DTo3DConfig.from_dict({"roi_shrink_ratio": 1.5})
    with pytest.raises(ValueError, match="finite"):
        Lift2DTo3DConfig.from_dict({"fx": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        Lift2DTo3DConfig.from_dict({"max_depth": float("inf")})
    with pytest.raises(ValueError, match="Invalid depth bounds"):
        Lift2DTo3DConfig.from_dict({"min_depth": 5.0, "max_depth": 2.0})
    with pytest.raises(ValueError, match="buffer_size"):
        Lift2DTo3DConfig.from_dict({"buffer_size": 0})

    cfg = Lift2DTo3DConfig.from_dict(
        {
            "contract_version": "1.0.0",
            "cameras": [
                {
                    "frame": "cam0",
                    "width": 640,
                    "height": 480,
                    "fx": 580.0,
                    "fy": 585.0,
                    "cx": 315.0,
                    "cy": 235.0,
                }
            ],
        }
    )
    assert cfg.frame_id == "cam0" and cfg.fx == 580.0 and cfg.fy == 585.0


def test_o13_outlier_methods_iqr_mad_and_none() -> None:
    depth = np.full((120, 160), 2.5, dtype=np.float32)
    # Inject 10% outlier spikes inside bbox [40:120, 30:90]
    depth[30:36, 40:120] = 9.0
    box = [BBox2D(40, 30, 120, 90, 0.9, "box")]

    for method in ("iqr", "mad", "none"):
        est = Lift2DTo3DEstimator(
            Lift2DTo3DConfig(
                width=160, height=120, fx=150.0, fy=150.0, cx=80.0, cy=60.0, outlier_method=method
            )
        )
        dets, val, _ = est.lift_from_depth(box, depth)
        assert val == "ok" and np.isclose(dets[0].z, 2.5, atol=0.05)


def test_o13_out_of_order_timestamp_sync_and_stale_propagation() -> None:
    from collections import deque

    from dora_lift_2d_to_3d.main import _match_nearest

    payload_none, _, diff_inf, val_miss = _match_nearest(deque(), 1_000_000_000)
    assert payload_none is None and np.isinf(diff_inf) and val_miss == "missing"

    buf: deque[tuple[int, str, str, str]] = deque(
        [
            (1_066_000_000, "f2", "cam", "ok"),
            (1_000_000_000, "f0", "cam", "stale"),
            (1_033_000_000, "f1", "cam", "ok"),
        ]
    )
    hit, fid, diff_ms, src_val = _match_nearest(buf, 1_001_000_000)
    assert hit == "f0" and fid == "cam" and np.isclose(diff_ms, 1.0) and src_val == "stale"


def test_o13_boundary_bboxes_empty_pointcloud_and_insufficient_depth() -> None:
    est = Lift2DTo3DEstimator(
        Lift2DTo3DConfig(
            width=160, height=120, fx=150.0, fy=150.0, cx=80.0, cy=60.0, min_valid_points=20
        )
    )
    depth = np.zeros((120, 160), dtype=np.float32)
    depth[50:53, 70:73] = 2.0  # only 9 valid pixels (< min_valid_points=20)

    # Box 0: out-of-frame -> rejected; Box 1: sparse valid pixels -> low_confidence; Box 2: inverted coords still clamped
    boxes = [
        BBox2D(200, 200, 250, 250, 0.7, "oob"),
        BBox2D(60, 40, 100, 80, 0.85, "sparse"),
    ]
    dets, val, _ = est.lift_from_depth(boxes, depth)
    assert dets[0].item_validity == "rejected" and dets[0].item_reason == "invalid_bbox_bounds"
    assert (
        dets[1].item_validity == "low_confidence"
        and "insufficient_valid_depth" in dets[1].item_reason
    )
    assert val == "low_confidence"

    # Empty pointcloud preserves 2D detections as low_confidence (never crashes or drops)
    pc_dets, pc_val, _ = est.lift_from_pointcloud(
        [BBox2D(20, 20, 60, 60, 0.9, "cup")], np.empty((0, 3), dtype=np.float32)
    )
    assert (
        pc_val == "low_confidence"
        and len(pc_dets) == 1
        and pc_dets[0].item_reason == "depth_missing_in_bbox"
    )
    assert est.lift_from_pointcloud([], np.empty((0, 3), dtype=np.float32)) == ([], "ok", "")


def test_o13_empty_mask_mismatch_intrinsics_sync_and_codecs() -> None:
    import pytest

    from dora_lift_2d_to_3d._common import (
        decode_detections3d,
        encode_detections3d,
        encode_rerun_boxes3d,
    )

    est = Lift2DTo3DEstimator(
        Lift2DTo3DConfig(width=160, height=120, fx=150.0, fy=150.0, cx=80.0, cy=60.0)
    )
    est.update_intrinsics_from_metadata(
        {"camera_matrix": [300, 0, 80, 0, 300, 60, 0, 0, 1], "width": 160, "height": 120}
    )
    assert est.config.fx == 300.0 and est.config.fy == 300.0

    depth = np.full((120, 160), 2.0, dtype=np.float32)
    empty_masks = np.zeros((1, 120, 160), dtype=bool)
    dets, val, _ = est.lift_from_masks(empty_masks, depth, labels=["ghost"], confidences=[0.5])
    assert val == "rejected" and dets[0].item_reason == "empty_instance_mask"

    with pytest.raises(ValueError, match="does not match depth"):
        est.lift_from_masks(np.zeros((1, 10, 10), dtype=bool), depth)

    # Roundtrip detections3d (with 1 valid + 1 NaN low_confidence) and verify rerun boxes3d filters NaN safely
    mixed = est.make_missing_depth_detections(
        [BBox2D(10, 10, 30, 30, 0.8, "missing_obj")], "low_confidence", "unpaired"
    )
    ok_dets, _, _ = est.lift_from_depth([BBox2D(50, 40, 110, 80, 0.92, "box")], depth)
    combined = ok_dets + mixed
    dec = decode_detections3d(encode_detections3d(combined))
    assert len(dec) == 2 and dec[0].item_validity == "ok" and np.isnan(dec[1].z)
    rerun_row = encode_rerun_boxes3d(combined)[0].as_py()
    assert len(rerun_row["labels"]) == 1 and "box" in rerun_row["labels"][0]


def test_o13_manifest_and_default_config_valid() -> None:
    from pathlib import Path

    import yaml

    node_root = Path(__file__).resolve().parent.parent
    manifest = yaml.safe_load((node_root / "dora-node.yml").read_text(encoding="utf-8"))
    assert manifest["apiVersion"] == 1
    assert manifest["name"] == "dora-lift-2d-to-3d"
    assert "bbox" in manifest["inputs"] and "detections3d" in manifest["outputs"]
    cfg = Lift2DTo3DConfig.from_dict(
        yaml.safe_load((node_root / "config.yaml").read_text(encoding="utf-8"))
    )
    assert cfg.max_stale_ms >= cfg.sync_window_ms


def test_o13_packaged_default_config_outside_source_tree(
    tmp_path: object,
    monkeypatch: object,
) -> None:
    from pathlib import Path

    from dora_lift_2d_to_3d.main import load_runtime_config

    monkeypatch.delenv("CONFIG_PATH", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("INPUT_MODE", raising=False)  # type: ignore[attr-defined]
    monkeypatch.chdir(Path(str(tmp_path)))  # type: ignore[attr-defined]
    cfg = load_runtime_config()
    assert cfg.width > 0 and cfg.height > 0


def test_o13_consumes_pr113_large_binary_struct_pointcloud_zero_copy() -> None:
    import pyarrow as pa
    import pytest

    from dora_lift_2d_to_3d._common import decode_pointcloud_xyz

    # Build a 1-row Arrow Struct matching PR #113 (dora-frame-transform):
    # {points: large_binary (XYZI float32), width: uint32, height: uint32}
    xyzi = np.array(
        [
            [0.0, 0.0, 2.0, 10.0],
            [0.01, 0.0, 2.0, 12.0],
            [-0.01, 0.01, 2.0, 15.0],
            [0.0, -0.01, 2.0, 20.0],
        ],
        dtype="<f4",
    )
    struct_arr = pa.StructArray.from_arrays(
        [
            pa.array([xyzi.tobytes()], type=pa.large_binary()),
            pa.array([4], type=pa.uint32()),
            pa.array([1], type=pa.uint32()),
        ],
        names=["points", "width", "height"],
    )
    pts, fmt, _ = decode_pointcloud_xyz(struct_arr)
    assert fmt == "arrow_struct_binary_4"
    assert pts.base is not None  # zero-copy view over Arrow large_binary buffer
    assert np.allclose(pts, xyzi[:, :3])

    est = Lift2DTo3DEstimator(
        Lift2DTo3DConfig(
            width=640,
            height=480,
            fx=600.0,
            fy=600.0,
            cx=320.0,
            cy=240.0,
            min_valid_points=1,
            min_valid_ratio=0.0,
        )
    )
    dets, val, _ = est.lift_from_pointcloud([BBox2D(280, 200, 360, 280, 0.9, "target")], pts)
    assert val == "ok" and np.isclose(dets[0].z, 2.0, atol=0.02)

    # Malformed width*height disagreement must be rejected
    bad_struct = pa.StructArray.from_arrays(
        [
            pa.array([xyzi.tobytes()], type=pa.large_binary()),
            pa.array([10], type=pa.uint32()),
            pa.array([1], type=pa.uint32()),
        ],
        names=["points", "width", "height"],
    )
    with pytest.raises(ValueError, match="disagrees with"):
        decode_pointcloud_xyz(bad_struct)


def test_o13_preserves_degraded_sensor_validity_and_guards_nonfinite_intrinsics() -> None:
    from collections import deque

    from dora_lift_2d_to_3d.main import evaluate_bbox_lift

    cfg = Lift2DTo3DConfig(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    est = Lift2DTo3DEstimator(cfg)
    est.update_intrinsics_from_metadata(
        {"focal": [float("inf"), 600.0], "principal_point": [float("nan"), 240.0]}
    )
    assert est.config.fx == 600.0 and est.config.cx == 320.0

    ts = 1_763_600_000_000_000_000
    depth = _make_scene_depth()
    boxes = [BBox2D(260, 180, 380, 300, 0.95, "chair")]

    # Rejected upstream depth must not be trusted or washed to "ok"
    rej_depth_buf: deque = deque([(ts, depth, "cam_d", "rejected", "depth_crc_bad")])
    dets_rej, val_rej, rsn_rej, _, _ = evaluate_bbox_lift(
        ts, {}, boxes, est, rej_depth_buf, deque()
    )
    assert val_rej == "rejected" and rsn_rej == "depth_crc_bad"
    assert np.isnan(dets_rej[0].z)

    # Unpaired upstream pointcloud/depth still lifts geometry but preserves degraded status
    unp_depth_buf: deque = deque([(ts, depth, "cam_d", "unpaired", "rgb_unpaired")])
    dets_unp, val_unp, rsn_unp, _, _ = evaluate_bbox_lift(
        ts, {}, boxes, est, unp_depth_buf, deque()
    )
    assert val_unp == "unpaired" and rsn_unp == "rgb_unpaired"
    assert np.isclose(dets_unp[0].z, 2.0, atol=0.02)

    # Rejected upstream bbox propagates directly
    dets_b, val_b, rsn_b, _, _ = evaluate_bbox_lift(
        ts,
        {"validity": "rejected", "reason": "detector_invalid"},
        boxes,
        est,
        deque([(ts, depth, "cam_d", "ok", "")]),
        deque(),
    )
    assert val_b == "rejected" and rsn_b == "detector_invalid" and np.isnan(dets_b[0].z)


def test_o13_nonnumeric_and_rejected_intrinsics_do_not_crash_or_pollute_next_frame() -> None:
    from collections import deque

    from dora_lift_2d_to_3d.main import evaluate_bbox_lift, record_image_intrinsics

    cfg = Lift2DTo3DConfig(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    est = Lift2DTo3DEstimator(cfg)
    ts = 1_763_600_000_000_000_000
    depth = _make_scene_depth()
    depth_buf: deque = deque([(ts, depth, "cam_d", "ok", "")])
    boxes = [BBox2D(260, 180, 380, 300, 0.95, "chair")]

    # Rejected O-03 image with changed intrinsics must NOT mutate estimator
    assert (
        record_image_intrinsics(
            {"focal": [900.0, 900.0], "validity": "rejected", "reason": "bad_img"}, est
        )
        is False
    )
    assert est.config.fx == 600.0

    # Non-numeric focal in bbox metadata -> cleanly rejected without raising, next frame still runs
    _, v_bad, r_bad, _, _ = evaluate_bbox_lift(
        ts, {"focal": ["bad_num", 600.0]}, boxes, est, depth_buf, deque()
    )
    assert v_bad == "rejected" and "invalid_metadata_intrinsics" in r_bad and est.config.fx == 600.0

    # Rejected bbox with changed focal=[900, 900] must NOT pollute next metadata-free frame
    _, v_rej, _, _, _ = evaluate_bbox_lift(
        ts,
        {"focal": [900.0, 900.0], "validity": "rejected", "reason": "bad_det"},
        boxes,
        est,
        depth_buf,
        deque(),
    )
    assert v_rej == "rejected" and est.config.fx == 600.0

    # Next metadata-free frame still lifts accurately with original fx=600.0
    dets_ok, v_ok, _, _, _ = evaluate_bbox_lift(ts, {}, boxes, est, depth_buf, deque())
    assert v_ok == "ok" and np.allclose(
        [dets_ok[0].x, dets_ok[0].y, dets_ok[0].z], [0.0, 0.0, 2.0], atol=0.02
    )


def test_o13_failed_empty_rejected_sensor_not_replaced_by_older_ok_frame() -> None:
    from collections import deque

    import pyarrow as pa

    from dora_lift_2d_to_3d.main import (
        evaluate_bbox_lift,
        record_depth_event,
        record_pointcloud_event,
    )

    cfg = Lift2DTo3DConfig(
        width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0, sync_window_ms=100.0
    )
    est = Lift2DTo3DEstimator(cfg)
    boxes = [BBox2D(260, 180, 380, 300, 0.95, "chair")]

    # Good depth at t=1000ms, then empty rejected depth at t=1020ms -> bbox at t=1020ms must NOT reuse t=1000ms
    depth_buf: deque = deque(maxlen=16)
    good_d = _make_scene_depth()
    ok1, _, _ = record_depth_event(
        pa.array(good_d.ravel(), type=pa.float32()),
        {"stamp_ns": 1_000_000_000, "width": 640, "height": 480},
        cfg,
        depth_buf,
    )
    assert ok1 is True
    ok2, _, err2 = record_depth_event(
        pa.array([], type=pa.uint16()),
        {"stamp_ns": 1_020_000_000, "validity": "rejected", "reason": "depth_dropped"},
        cfg,
        depth_buf,
    )
    assert ok2 is False and err2 == "depth_dropped"
    dets, val, rsn, src, _ = evaluate_bbox_lift(1_020_000_000, {}, boxes, est, depth_buf, deque())
    assert (
        val == "rejected"
        and rsn == "depth_dropped"
        and src == "depth_rejected"
        and np.isnan(dets[0].z)
    )

    # Same check in pointcloud mode
    pc_cfg = Lift2DTo3DConfig(
        width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0, input_mode="pointcloud"
    )
    pc_est = Lift2DTo3DEstimator(pc_cfg)
    pc_buf: deque = deque(maxlen=16)
    ok_p1, _, _ = record_pointcloud_event(
        pa.array([0.0, 0.0, 2.0, 0.01, 0.0, 2.0], type=pa.float32()),
        {"stamp_ns": 1_000_000_000},
        pc_cfg,
        pc_buf,
    )
    assert ok_p1 is True
    ok_p2, _, _ = record_pointcloud_event(
        pa.array([1, 2], type=pa.float32()),  # malformed length
        {"stamp_ns": 1_020_000_000, "validity": "rejected", "reason": "pc_corrupt"},
        pc_cfg,
        pc_buf,
    )
    assert ok_p2 is False
    dets_p, val_p, rsn_p, _, _ = evaluate_bbox_lift(
        1_020_000_000, {}, boxes, pc_est, deque(), pc_buf
    )
    assert val_p == "rejected" and rsn_p == "pc_corrupt" and np.isnan(dets_p[0].z)


def test_o13_uint16_arrow_null_depth_nonfinite_bbox_and_float32_focal_bounds() -> None:
    from collections import deque

    import pyarrow as pa
    import pytest

    from dora_lift_2d_to_3d.main import evaluate_bbox_lift, record_depth_event

    # Tiny positive focal lengths that underflow/overflow in float32 rejected
    with pytest.raises(ValueError, match="float32"):
        Lift2DTo3DConfig.from_dict({"width": 4, "height": 4, "fx": 1e-46, "fy": 100.0})
    with pytest.raises(ValueError, match="non-finite"):
        Lift2DTo3DConfig.from_dict(
            {"width": 4, "height": 4, "fx": 1e-39, "fy": 100.0, "cx": 2.0, "cy": 2.0}
        )

    # uint16 Arrow depth containing null preserves 1.0 m scale (NOT 1000 m)
    cfg = Lift2DTo3DConfig(
        width=4, height=4, fx=20.0, fy=20.0, cx=2.0, cy=2.0, min_valid_points=2, min_valid_ratio=0.1
    )
    est = Lift2DTo3DEstimator(cfg)
    depth_buf: deque = deque(maxlen=4)
    u16_vals: list[int | None] = [1000] * 16
    u16_vals[5] = None
    ok, _, _ = record_depth_event(
        pa.array(u16_vals, type=pa.uint16()),
        {"stamp_ns": 1_000_000_000, "width": 4, "height": 4, "depth_scale": 0.001},
        cfg,
        depth_buf,
    )
    assert ok is True
    dets, val, _, _, _ = evaluate_bbox_lift(
        1_000_000_000, {}, [BBox2D(0, 0, 4, 4, 0.9, "obj")], est, depth_buf, deque()
    )
    assert val == "ok" and np.isclose(dets[0].z, 1.0, atol=1e-4)

    # Non-finite bbox coordinates rejected cleanly without crashing math.floor
    bad_boxes = [
        BBox2D(float("nan"), 0, 4, 4, 0.8, "bad"),
        BBox2D(0, 0, float("inf"), 4, 0.8, "inf"),
    ]
    dets_d, val_d, _ = est.lift_from_depth(bad_boxes, np.full((4, 4), 1.0, dtype=np.float32))
    assert val_d == "rejected" and all(d.item_reason == "nonfinite_bbox_bounds" for d in dets_d)
    dets_pc, val_pc, _ = est.lift_from_pointcloud(
        bad_boxes, np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    )
    assert val_pc == "rejected" and all(d.item_reason == "nonfinite_bbox_bounds" for d in dets_pc)

    # min_depth=0.0 with z=0.0 points must NOT trigger divide-by-zero or accept z=0 invalid pixels
    zero_cfg = Lift2DTo3DConfig.from_dict(
        {
            "width": 4,
            "height": 4,
            "fx": 20.0,
            "fy": 20.0,
            "cx": 2.0,
            "cy": 2.0,
            "min_depth": 0.0,
            "min_valid_points": 1,
        }
    )
    zero_est = Lift2DTo3DEstimator(zero_cfg)
    z_dets, z_val, _ = zero_est.lift_from_pointcloud(
        [BBox2D(0, 0, 4, 4, 0.9, "obj")],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float32),
    )
    assert z_val == "ok" and z_dets[0].valid_depth_points == 1 and np.isclose(z_dets[0].z, 2.0)

    # Nullable Arrow masks and nullable uint8 bbox payloads handled cleanly
    from dora_lift_2d_to_3d._common import decode_bboxes2d, decode_masks

    mask_bool = decode_masks(pa.array([True, None, False, True], type=pa.bool_()), 2, 2)
    assert mask_bool.dtype == np.bool_ and int(mask_bool.sum()) == 2
    with pytest.raises(ValueError, match="null bytes"):
        decode_bboxes2d(pa.array([91, None, 93, 32], type=pa.uint8()))
