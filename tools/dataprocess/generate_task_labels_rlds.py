"""
Generate traj_idx -> (traj_length, instruction, category) mapping from an RLDS/TFRecord dataset.

Reads TFRecord files to extract per-trajectory language instructions and step counts.
Output CSV columns: traj_idx, traj_length, instruction, category

Category rules:
    tracking:  "Follow the boat"
    transfer:  "Pick up the red cylinder and transfer it to the box"
    grasping:  "Pick up the pipe" / "Pick up the blue cylinder" / "Pick up the red cylinder"
    navigation: "Go to the charge station" / "Scan the ship" / "Inspect the pipeline" / "Go to the water tower"
"""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf


def classify_task(instruction):
    if instruction == "Follow the boat":
        return "tracking"
    if instruction == "Pick up the red cylinder and transfer it to the box":
        return "transfer"
    if instruction.startswith("Pick up"):
        return "grasping"
    return "navigation"


def main():
    parser = argparse.ArgumentParser(
        description="Generate traj_idx -> instruction + category mapping from RLDS dataset"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="./dataset/usim_dataset/test/0.1.0",
        help="Path to the RLDS dataset version directory (containing tfrecord files)",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Output CSV path (default: {dataset_path}/../task_labels_rlds.csv)",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    if args.output_csv:
        output_csv = args.output_csv
    else:
        output_csv = str(dataset_path.parent / "task_labels_rlds.csv")

    # Find tfrecord files in sorted order to ensure consistent traj_idx
    tfrecord_files = sorted(
        f for f in os.listdir(dataset_path) if "tfrecord" in f
    )
    print(f"Found {len(tfrecord_files)} tfrecord files")

    rows = []
    category_counter = Counter()
    traj_idx = 0

    for tf_file in tfrecord_files:
        raw = tf.data.TFRecordDataset(str(dataset_path / tf_file))
        for raw_record in raw:
            example = tf.train.Example()
            example.ParseFromString(raw_record.numpy())
            features = example.features.feature

            # Extract instruction
            inst_bytes = features["steps/language_instruction"].bytes_list.value[0]
            instruction = inst_bytes.decode("utf-8")

            # Extract traj_length from is_first count
            traj_length = len(features["steps/is_first"].int64_list.value)

            category = classify_task(instruction)
            category_counter[category] += 1
            rows.append((traj_idx, traj_length, instruction, category))
            traj_idx += 1

    # Write CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["traj_idx", "traj_length", "instruction", "category"])
        writer.writerows(rows)

    print(f"\nCategory distribution:")
    for cat, count in sorted(category_counter.items()):
        print(f"  {cat}: {count}")
    print(f"\nTotal: {len(rows)} trajectories")
    print(f"Output saved to: {output_csv}")


if __name__ == "__main__":
    main()
