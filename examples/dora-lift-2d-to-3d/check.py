#!/usr/bin/env python3
"""Self-contained verification sink for standalone dora-lift-2d-to-3d (O-13) demo."""

from __future__ import annotations

import json
import math
from pathlib import Path

from dora import Node
from dora_lift_2d_to_3d._common import decode_detections3d, extract_header_dict, validate_header


def main() -> None:
    """Validate O-13 3D detections, low-confidence handling, and headers."""
    node = Node()
    received = 0
    low_conf = 0
    errors: list[str] = []
    last_hdr: dict = {}
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT":
            meta = dict(event.get("metadata") or {})
            errs = validate_header(meta)
            if errs:
                errors.extend(errs)
            dets = decode_detections3d(event["value"])
            if not dets:
                errors.append(f"frame {received}: expected detections, got empty list")
            elif any(d.item_validity == "low_confidence" for d in dets):
                low_conf += 1
                if not all(
                    d.item_reason == "depth_missing_in_bbox"
                    for d in dets
                    if d.item_validity == "low_confidence"
                ):
                    errors.append(f"frame {received}: unexpected low_confidence item_reason")
            else:
                if not all(
                    math.isfinite(d.x) and math.isfinite(d.y) and math.isfinite(d.z) for d in dets
                ):
                    errors.append(f"frame {received}: non-finite 3D position on ok detection")
            last_hdr = extract_header_dict(meta)
            received += 1
    out = {
        "operator": "O-13",
        "received": received,
        "low_confidence": low_conf,
        "header_errors": errors,
        "last_header": last_hdr,
    }
    Path("demo_output.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    assert received >= 55 and low_conf == 5 and not errors, f"Demo validation failed: {out}"


if __name__ == "__main__":
    main()
