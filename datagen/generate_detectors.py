#!/usr/bin/env python3
"""
Auto-place E2 (lane-area) detectors on every incoming lane of each TL junction.
All paths and junction IDs are read from sim_config.yaml.

Run from datagen/ directory:
    python generate_detectors.py

Output: detectors/e2_detectors.add.xml
"""
import os

import yaml
import sumolib

CFG_FILE = "sim_config.yaml"

DETECTOR_LENGTH = 150.0   # metres — long enough to capture a full queue
OUTPUT_FREQ     = 60      # seconds between detector stat flushes to XML


def load_cfg():
    with open(CFG_FILE) as f:
        return yaml.safe_load(f)


def safe_id(lane_id: str) -> str:
    return lane_id.replace("/", "_").replace("#", "_").replace("-", "m")


def main():
    cfg          = load_cfg()
    net_file     = cfg["network"]["net_file"]
    out_file     = cfg["network"]["detector_file"]
    output_dir   = cfg["simulation"]["output_dir"]

    tl_names = {v["id"]: k for k, v in cfg["junctions"].items()}

    if not os.path.exists(net_file):
        raise FileNotFoundError(f"Network file not found: {net_file}")

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    net = sumolib.net.readNet(net_file, withInternal=False)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<additionals>",
    ]

    det_count = 0
    for tl_id, name in tl_names.items():
        node = net.getNode(tl_id)
        if node is None:
            print(f"[WARN] Junction {tl_id} ({name}) not found in network — skipping")
            continue

        for edge in node.getIncoming():
            for lane in edge.getLanes():
                lane_id  = lane.getID()
                lane_len = lane.getLength()
                det_len  = min(DETECTOR_LENGTH, lane_len - 0.5)
                pos      = lane_len - det_len

                det_id = f"e2_{name}_{safe_id(lane_id)}"
                e2_out = f"../{output_dir}/e2_output.xml"

                lines.append(
                    f'    <laneAreaDetector id="{det_id}"'
                    f' lane="{lane_id}"'
                    f' pos="{pos:.2f}"'
                    f' length="{det_len:.2f}"'
                    f' freq="{OUTPUT_FREQ}"'
                    f' file="{e2_out}"'
                    f' friendlyPos="true"/>'
                )
                det_count += 1

    lines.append("</additionals>")

    with open(out_file, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Placed {det_count} E2 detectors across {len(tl_names)} junctions → {out_file}")


if __name__ == "__main__":
    main()
