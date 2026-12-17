"""Unit & ROS 2 Humble pointcloud_to_laserscan reference parity tests for O-19."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dora_pointcloud_to_laserscan.core import PointCloudToLaserScan, PointCloudToLaserScanConfig

# Exact C++ core loop extracted verbatim from ros-perception/pointcloud_to_laserscan
# (humble branch, src/pointcloud_to_laserscan_node.cpp, BSD-3-Clause)
ROS2_HUMBLE_REFERENCE_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 12) return 2;
    const char* in_path = argv[1];
    const char* out_path = argv[2];
    double min_height = std::atof(argv[3]);
    double max_height = std::atof(argv[4]);
    double angle_min = std::atof(argv[5]);
    double angle_max = std::atof(argv[6]);
    double angle_increment = std::atof(argv[7]);
    double range_min = std::atof(argv[8]);
    double range_max = std::atof(argv[9]);
    int use_inf = std::atoi(argv[10]);
    double inf_epsilon = std::atof(argv[11]);

    FILE* fin = std::fopen(in_path, "rb");
    if (!fin) return 3;
    std::fseek(fin, 0, SEEK_END);
    long nbytes = std::ftell(fin);
    std::fseek(fin, 0, SEEK_SET);
    size_t nfloats = static_cast<size_t>(nbytes) / sizeof(float);
    std::vector<float> pts(nfloats);
    if (std::fread(pts.data(), sizeof(float), nfloats, fin) != nfloats) return 4;
    std::fclose(fin);

    uint32_t ranges_size = static_cast<uint32_t>(std::ceil((angle_max - angle_min) / angle_increment));
    std::vector<float> ranges;
    if (use_inf) {
        ranges.assign(ranges_size, std::numeric_limits<float>::infinity());
    } else {
        ranges.assign(ranges_size, static_cast<float>(range_max + inf_epsilon));
    }

    size_t npts = nfloats / 3;
    for (size_t i = 0; i < npts; ++i) {
        float x = pts[3 * i + 0];
        float y = pts[3 * i + 1];
        float z = pts[3 * i + 2];

        if (std::isnan(x) || std::isnan(y) || std::isnan(z)) continue;
        if (z > max_height || z < min_height) continue;

        double range = std::hypot(x, y);
        if (range < range_min) continue;
        if (range > range_max) continue;

        double angle = std::atan2(y, x);
        if (angle < angle_min || angle > angle_max) continue;

        int index = static_cast<int>((angle - angle_min) / angle_increment);
        if (index >= 0 && static_cast<uint32_t>(index) < ranges_size) {
            if (range < ranges[index]) {
                ranges[index] = static_cast<float>(range);
            }
        }
    }

    FILE* fout = std::fopen(out_path, "wb");
    if (!fout) return 5;
    std::fwrite(ranges.data(), sizeof(float), ranges.size(), fout);
    std::fclose(fout);
    return 0;
}
"""


def test_o19_basic_filtering_and_min_range() -> None:
    cfg = PointCloudToLaserScanConfig.from_dict(
        {
            "min_height": -0.2,
            "max_height": 0.5,
            "angle_min": -math.pi,
            "angle_max": math.pi,
            "angle_increment": math.pi / 4.0,  # 8 bins
            "range_min": 0.5,
            "range_max": 10.0,
            "use_inf": True,
        }
    )
    conv = PointCloudToLaserScan(cfg)
    pts = np.array(
        [
            [2.0, 0.0, 0.1],  # angle=0 -> bin 4, r=2.0
            [1.5, 0.0, 0.2],  # angle=0 -> bin 4, r=1.5 (wins min)
            [0.3, 0.0, 0.1],  # below range_min -> rejected
            [12.0, 0.0, 0.1],  # above range_max -> rejected
            [1.0, 0.0, 0.9],  # above max_height -> rejected
            [np.nan, 0.0, 0.1],  # NaN -> rejected
            [0.0, 3.0, 0.0],  # angle=+pi/2 -> bin 6, r=3.0
        ],
        dtype=np.float32,
    )
    scan, stats = conv.convert(pts)
    assert len(scan.ranges) == 8
    assert stats["filled_bins"] == 2
    assert np.isclose(scan.ranges[4], 1.5, atol=1e-6)
    assert np.isclose(scan.ranges[6], 3.0, atol=1e-6)
    assert np.isinf(scan.ranges[0])


def test_o19_exact_parity_with_ros2_humble_cpp(tmp_path: Path) -> None:
    gpp = shutil.which("g++")
    if not gpp:
        pytest.skip("g++ not available to compile ROS 2 Humble C++ reference")

    cpp_file = tmp_path / "ref_ros2_pc2ls.cpp"
    exe_file = tmp_path / "ref_ros2_pc2ls"
    cpp_file.write_text(ROS2_HUMBLE_REFERENCE_CPP, encoding="utf-8")
    subprocess.run([gpp, "-O2", str(cpp_file), "-o", str(exe_file)], check=True)

    rng = np.random.default_rng(2026)
    pts = rng.uniform(low=[-15.0, -15.0, -1.5], high=[15.0, 15.0, 2.5], size=(20000, 3)).astype(
        np.float32
    )
    # Inject tricky edge cases: NaN, Inf, exact boundaries, multiple points on same ray
    pts[0] = [np.nan, 1.0, 0.0]
    pts[1] = [1.0, np.inf, 0.0]
    pts[2] = [0.1, 0.0, -0.5]  # exact min_height & range_min
    pts[3] = [5.0, 0.0, 1.5]  # exact max_height
    pts[4] = [30.0, 0.0, 0.0]  # exact range_max
    pts[5] = [2.5, 0.0, 0.0]

    in_bin = tmp_path / "cloud.bin"
    out_bin = tmp_path / "scan.bin"
    pts.tofile(in_bin)

    for use_inf in (True, False):
        cfg = PointCloudToLaserScanConfig(
            min_height=-0.5,
            max_height=1.5,
            angle_min=-math.pi,
            angle_max=math.pi,
            angle_increment=math.pi / 180.0,
            range_min=0.1,
            range_max=30.0,
            use_inf=use_inf,
            inf_epsilon=1.0,
        )
        conv = PointCloudToLaserScan(cfg)
        scan, _ = conv.convert(pts)

        subprocess.run(
            [
                str(exe_file),
                str(in_bin),
                str(out_bin),
                repr(cfg.min_height),
                repr(cfg.max_height),
                repr(cfg.angle_min),
                repr(cfg.angle_max),
                repr(cfg.angle_increment),
                repr(cfg.range_min),
                repr(cfg.range_max),
                "1" if use_inf else "0",
                repr(cfg.inf_epsilon),
            ],
            check=True,
        )
        ref_ranges = np.fromfile(out_bin, dtype=np.float32)

        assert scan.ranges.shape == ref_ranges.shape
        inf_mask_got = np.isinf(scan.ranges)
        inf_mask_ref = np.isinf(ref_ranges)
        assert np.array_equal(inf_mask_got, inf_mask_ref), (
            "Inf bin locations differ from ROS 2 reference!"
        )

        finite = ~inf_mask_ref
        max_diff = (
            float(np.max(np.abs(scan.ranges[finite] - ref_ranges[finite])))
            if np.any(finite)
            else 0.0
        )
        assert max_diff < 1e-6, f"Max diff vs ROS 2 Humble C++ reference: {max_diff}"


def test_o19_empty_cloud_dora_nav_json_and_smoke() -> None:
    from dora_pointcloud_to_laserscan._common import (
        decode_laserscan,
        decode_pointcloud_xyz,
        encode_laserscan,
        encode_pointcloud_xyz,
    )
    from dora_pointcloud_to_laserscan.main import main as node_main

    cfg = PointCloudToLaserScanConfig(
        angle_min=-1.0, angle_max=1.0, angle_increment=0.5, range_min=0.1, range_max=10.0
    )
    conv = PointCloudToLaserScan(cfg)

    empty_scan, empty_stats = conv.convert(np.empty((0, 3), dtype=np.float32))
    assert empty_stats["input_points"] == 0 and np.all(np.isinf(empty_scan.ranges))

    # DORA_NAV XYZI binary -> O-19 -> JSON LaserScan roundtrip (2 distinct angle bins)
    pts = np.array([[2.0, -1.5, 0.1], [2.0, 1.5, 0.2]], dtype=np.float32)
    nav_arr = encode_pointcloud_xyz(
        pts, output_format="dora_nav_xyzi", seq=1, stamp_ns=1_000_000_000
    )
    dec_pts, fmt, _ = decode_pointcloud_xyz(nav_arr)
    assert fmt == "dora_nav_xyzi"
    scan, stats = conv.convert(dec_pts)
    assert stats["filled_bins"] == 2
    dec_json_scan = decode_laserscan(
        encode_laserscan(
            scan, output_encoding="json", frame_id="lidar_link", stamp_ns=1_000_000_000
        )
    )
    assert np.allclose(
        dec_json_scan.ranges[np.isfinite(dec_json_scan.ranges)],
        scan.ranges[np.isfinite(scan.ranges)],
    )

    with pytest.raises(RuntimeError):
        node_main()


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"min_height": 2.0, "max_height": 1.0}, "max_height"),
        ({"angle_min": 1.0, "angle_max": 1.0}, "angle_max"),
        ({"angle_increment": 0.0}, "angle_increment"),
        ({"range_min": -0.1}, "Invalid range bounds"),
        ({"range_min": 10.0, "range_max": 5.0}, "Invalid range bounds"),
        ({"min_height": float("nan")}, "finite"),
        ({"angle_max": float("inf")}, "finite"),
        ({"angle_increment": 1e-12}, "Derived ranges_size"),
        ({"output_encoding": "xml"}, "Unsupported output_encoding"),
    ],
)
def test_o19_config_validation_rejects_invalid_params(overrides: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PointCloudToLaserScanConfig.from_dict(overrides)


def test_o19_height_and_sector_exact_boundaries_and_non_inf_fill() -> None:
    cfg = PointCloudToLaserScanConfig.from_dict(
        {
            "min_height": 0.0,
            "max_height": 0.0,  # zero-thickness exact plane z == 0.0
            "angle_min": -math.pi / 4.0,
            "angle_max": math.pi / 4.0,
            "angle_increment": math.pi / 8.0,  # 4 bins
            "range_min": 1.0,
            "range_max": 10.0,
            "use_inf": False,
            "inf_epsilon": 1.5,
        }
    )
    conv = PointCloudToLaserScan(cfg)
    pts = np.array(
        [
            [2.0, 0.0, 0.0],  # exact z == 0, angle=0 -> bin 2
            [2.0, 0.0, 0.01],  # above max_height -> rejected
            [-2.0, 0.0, 0.0],  # angle=pi outside sector -> rejected
            [1.0, 0.0, 0.0],  # exact range_min -> bin 2 wins (1.0 < 2.0)
        ],
        dtype=np.float32,
    )
    scan, stats = conv.convert(pts)
    assert len(scan.ranges) == 4
    assert stats["filled_bins"] == 1
    assert np.isclose(scan.ranges[2], 1.0)
    # Empty bins filled with range_max + inf_epsilon = 11.5
    assert np.isclose(scan.ranges[0], 11.5)


def test_o19_flio_v1_and_xyzi_zero_copy_decode_and_arrow_roundtrip() -> None:
    import struct

    import pyarrow as pa

    from dora_pointcloud_to_laserscan._common import (
        decode_laserscan,
        decode_pointcloud_xyz,
        encode_laserscan,
    )
    from dora_pointcloud_to_laserscan._common.schema import (
        FLIO_HEADER_FMT,
        FLIO_HEADER_SIZE,
        FLIO_POINT_DTYPE,
    )

    # Build a synthetic FLIO v1 binary packet (24B stride per point)
    n_pts = 4
    pts_struct = np.zeros(n_pts, dtype=FLIO_POINT_DTYPE)
    pts_struct["x"] = [2.0, 3.0, 0.0, 5.0]
    pts_struct["y"] = [0.0, 0.0, 4.0, 0.0]
    pts_struct["z"] = [0.1, 0.1, 0.2, 5.0]  # last point above max_height
    hdr = struct.pack(
        FLIO_HEADER_FMT, b"FLIO", 1, 0, 1, 0, FLIO_HEADER_SIZE, 24, 1, 12.5, n_pts, n_pts * 24, 3
    )
    flio_buf = np.frombuffer(hdr + pts_struct.tobytes(), dtype=np.uint8)
    dec_pts, fmt, ts_ns = decode_pointcloud_xyz(pa.array(flio_buf, type=pa.uint8()))
    assert fmt == "dora_nav_flio" and ts_ns == 12_500_000_000
    assert dec_pts.base is not None  # zero-copy strided view over Arrow buffer

    # Also test truncated FLIO rejection
    with pytest.raises(ValueError, match="Truncated FLIO"):
        decode_pointcloud_xyz(pa.array(flio_buf[:-10], type=pa.uint8()))

    # Test flat XYZI (16B stride) zero-copy view
    xyzi = np.array([[2.0, 0.0, 0.1, 99.0], [0.0, 4.0, 0.2, 88.0]], dtype=np.float32)
    dec_xyzi, fmt4, _ = decode_pointcloud_xyz(
        pa.array(xyzi.ravel(), type=pa.float32()), {"point_fields": "xyzi"}
    )
    assert fmt4 == "dora_flat_4" and dec_xyzi.base is not None

    # Feed strided view directly into O-19 + columnar Arrow LaserScan roundtrip
    conv = PointCloudToLaserScan(PointCloudToLaserScanConfig())
    scan, stats = conv.convert(dec_pts)
    assert stats["filled_bins"] == 2
    arrow_scan = encode_laserscan(scan, output_encoding="arrow")
    dec_scan = decode_laserscan(arrow_scan)
    assert np.array_equal(np.isinf(dec_scan.ranges), np.isinf(scan.ranges))
    finite = np.isfinite(scan.ranges)
    assert np.allclose(dec_scan.ranges[finite], scan.ranges[finite])


def test_o19_invalid_pointcloud_shape_rejected() -> None:
    conv = PointCloudToLaserScan(PointCloudToLaserScanConfig())
    with pytest.raises(ValueError, match="Expected Nx3"):
        conv.convert(np.ones((10, 2), dtype=np.float32))


def test_o19_manifest_default_config_and_bsd_notice_present() -> None:
    import yaml

    node_root = Path(__file__).resolve().parent.parent
    manifest = yaml.safe_load((node_root / "dora-node.yml").read_text(encoding="utf-8"))
    assert manifest["apiVersion"] == 1
    assert manifest["name"] == "dora-pointcloud-to-laserscan"
    assert "pointcloud" in manifest["inputs"] and "laserscan" in manifest["outputs"]
    cfg = PointCloudToLaserScanConfig.from_dict(
        yaml.safe_load((node_root / "config.yaml").read_text(encoding="utf-8"))
    )
    assert cfg.angle_max > cfg.angle_min


def test_o19_packaged_default_config_and_entrypoint_outside_source_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import sys

    from dora_pointcloud_to_laserscan.main import load_runtime_config

    monkeypatch.delenv("CONFIG_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = load_runtime_config()
    assert cfg.angle_max > cfg.angle_min

    env = {k: v for k, v in os.environ.items() if k != "CONFIG_PATH"}
    exe = shutil.which("dora-pointcloud-to-laserscan")
    cmd = [exe] if exe else [sys.executable, "-m", "dora_pointcloud_to_laserscan.main"]
    proc = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "FileNotFoundError" not in proc.stderr
    assert "config.yaml" not in proc.stderr


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ("rejected", "tf_extrapolation_error"),
        ("unpaired", "lidar_imu_unpaired"),
        ("low_confidence", "rain_returns"),
        ("stale", "cloud_expired"),
        ("rejected", ""),
    ],
)
def test_o19_preserves_upstream_degraded_validity_and_accepts_pr113_struct_binary(
    status: str, reason: str
) -> None:
    import pyarrow as pa

    from dora_pointcloud_to_laserscan._common import (
        VALIDITY_ERROR_CODES,
        HeaderBuilder,
        decode_laserscan,
        validate_header,
    )
    from dora_pointcloud_to_laserscan.main import process_pointcloud_event

    conv = PointCloudToLaserScan(PointCloudToLaserScanConfig())
    hb = HeaderBuilder(source="o19_pointcloud_to_laserscan", default_frame_id="laser_frame")

    # PR #113 Arrow Struct {points: large_binary (XYZI), width, height}
    xyzi = np.array([[2.5, 0.0, 0.1, 42.0], [0.0, 3.0, 0.2, 55.0]], dtype="<f4")
    cloud_arr = pa.StructArray.from_arrays(
        [
            pa.array([xyzi.tobytes()], type=pa.large_binary()),
            pa.array([2], type=pa.uint32()),
            pa.array([1], type=pa.uint32()),
        ],
        names=["points", "width", "height"],
    )
    in_meta = {
        "stamp_ns": 1_763_600_000_000_000_000,
        "frame_id": "base_link",
        "validity": status,
        "reason": reason,
        "task_id": "trace_o19",
    }
    payload, out_meta, val, rsn = process_pointcloud_event(cloud_arr, in_meta, conv, hb)
    scan = decode_laserscan(payload, out_meta)
    assert int(np.count_nonzero(np.isfinite(scan.ranges))) == 2
    assert out_meta["source_pointcloud_format"] == "arrow_struct_binary_4"
    assert val == status and out_meta["validity"] == status
    assert out_meta["error_code"] == VALIDITY_ERROR_CODES[status]
    assert out_meta["task_id"] == "trace_o19"
    assert validate_header(out_meta) == []
    if reason:
        assert rsn == reason and out_meta["reason"] == reason
    else:
        assert out_meta["reason"] == f"upstream_pointcloud_{status}"


def test_o19_use_inf_false_inf_epsilon_bounds_and_exact_filled_bins() -> None:
    # inf_epsilon=0 or tiny epsilon rounding equal to range_max in float32 must be rejected when use_inf=False
    with pytest.raises(ValueError, match="float32"):
        PointCloudToLaserScanConfig.from_dict(
            {"use_inf": False, "range_max": 30.0, "inf_epsilon": 0.0}
        )
    with pytest.raises(ValueError, match="float32"):
        PointCloudToLaserScanConfig.from_dict(
            {"use_inf": False, "range_max": 30.0, "inf_epsilon": 1e-12}
        )

    cfg = PointCloudToLaserScanConfig.from_dict(
        {"use_inf": False, "range_max": 10.0, "inf_epsilon": 1.0}
    )
    conv = PointCloudToLaserScan(cfg)
    empty_scan, empty_stats = conv.convert(np.empty((0, 3), dtype=np.float32))
    assert empty_stats["filled_bins"] == 0
    assert np.allclose(empty_scan.ranges, 11.0)

    pts = np.array(
        [[10.0, 0.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float32
    )  # 1 exact range_max + 1 mid-range
    scan, stats = conv.convert(pts)
    assert stats["filled_bins"] == 2 and stats["projected_points"] == 2


def test_o19_rejects_null_uint8_corrupt_flio_and_handles_null_flat_floats() -> None:
    import struct

    import pyarrow as pa

    from dora_pointcloud_to_laserscan._common import (
        HeaderBuilder,
        decode_pointcloud_xyz,
        validate_header,
    )
    from dora_pointcloud_to_laserscan._common.schema import FLIO_HEADER_FMT, FLIO_HEADER_SIZE
    from dora_pointcloud_to_laserscan.main import process_pointcloud_event

    # 1. uint8 binary buffer with Arrow null must NOT be promoted to float64 flat cloud
    with pytest.raises(ValueError, match="null bytes"):
        decode_pointcloud_xyz(pa.array([70, 76, None, 79], type=pa.uint8()))

    # 2. FLIO header with NaN timestamp rejected cleanly
    bad_flio = struct.pack(
        FLIO_HEADER_FMT, b"FLIO", 1, 0, 1, 0, FLIO_HEADER_SIZE, 24, 1, float("nan"), 0, 0, 3
    )
    with pytest.raises(ValueError, match="Non-finite FLIO timestamp"):
        decode_pointcloud_xyz(pa.array(np.frombuffer(bad_flio, dtype=np.uint8), type=pa.uint8()))

    # 3. PR #113 StructArray with null width or width=0 with nonempty bytes rejected
    xyzi = np.array([[2.0, 0.0, 0.1, 1.0]], dtype="<f4")
    bad_w = pa.StructArray.from_arrays(
        [
            pa.array([xyzi.tobytes()], type=pa.large_binary()),
            pa.array([None], type=pa.uint32()),
            pa.array([1], type=pa.uint32()),
        ],
        names=["points", "width", "height"],
    )
    with pytest.raises(ValueError, match="Invalid binary struct 'width'"):
        decode_pointcloud_xyz(bad_w)

    # 4. Flat float32 array containing an Arrow null masks that point as NaN and projects valid points cleanly
    conv = PointCloudToLaserScan(PointCloudToLaserScanConfig())
    hb = HeaderBuilder(source="o19_pointcloud_to_laserscan", default_frame_id="laser_frame")
    arr_with_null = pa.array([2.5, 0.0, 0.1, None, 3.0, 0.1], type=pa.float32())
    _, out_meta, val, _ = process_pointcloud_event(
        arr_with_null, {"stamp_ns": 1_000_000_000}, conv, hb
    )
    assert val == "ok" and out_meta["filled_bins"] == 1 and validate_header(out_meta) == []

    # 5. Empty pointcloud carrying upstream degraded status preserves rejected/stale instead of overwriting with missing
    _, empty_rej_meta, empty_rej_val, empty_rej_rsn = process_pointcloud_event(
        pa.array([], type=pa.float32()),
        {"stamp_ns": 1_000_000_000, "validity": "rejected", "reason": "upstream_depth_failed"},
        conv,
        hb,
    )
    assert empty_rej_val == "rejected" and empty_rej_rsn == "upstream_depth_failed"
    assert empty_rej_meta["validity"] == "rejected" and validate_header(empty_rej_meta) == []

    # 6. Binary struct with null points payload or empty bytes vs nonzero width*height rejected cleanly
    null_pts_struct = pa.StructArray.from_arrays(
        [
            pa.array([None], type=pa.large_binary()),
            pa.array([1], type=pa.uint32()),
            pa.array([1], type=pa.uint32()),
        ],
        names=["points", "width", "height"],
    )
    with pytest.raises(ValueError, match="null"):
        decode_pointcloud_xyz(null_pts_struct)
    empty_pts_struct = pa.StructArray.from_arrays(
        [
            pa.array([b""], type=pa.large_binary()),
            pa.array([4], type=pa.uint32()),
            pa.array([1], type=pa.uint32()),
        ],
        names=["points", "width", "height"],
    )
    with pytest.raises(ValueError, match="empty"):
        decode_pointcloud_xyz(empty_pts_struct)

    # 7. range_max overflowing float32 rejected in config
    with pytest.raises(ValueError, match="float32"):
        PointCloudToLaserScanConfig.from_dict({"range_max": 1e39})
