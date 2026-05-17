"""
Generate traj_id -> (instruction, category) mapping from a LeRobot dataset.

Reads tasks.jsonl and parquet data files to build a CSV with columns:
    traj_id, instruction, category

Category rules:
    tracking:  "Follow the boat"
    transfer:  "Pick up the red cylinder and transfer it to the box"
    grasping:  "Pick up the pipe" / "Pick up the blue cylinder" / "Pick up the red cylinder"
    navigation: "Go to the charge station" / "Scan the ship" / "Inspect the pipeline" / "Go to the water tower"
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def classify_task(instruction: str) -> str:
    if instruction == "Follow the boat":
        return "tracking"
    if instruction == "Pick up the red cylinder and transfer it to the box":
        return "transfer"
    if instruction.startswith("Pick up"):
        return "grasping"
    return "navigation"


def main():
    parser = argparse.ArgumentParser(description="Generate traj_id -> instruction + category mapping")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="./dataset/lerobot_test",
        help="Path to the LeRobot dataset directory",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Output CSV path (default: {dataset_path}/task_labels_lerobot.csv)",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    output_csv = args.output_csv or str(dataset_path / "task_labels_lerobot.csv")

    # 1. Read tasks.jsonl -> {task_index: instruction}
    tasks_file = dataset_path / "meta" / "tasks.jsonl"
    task_map = {}
    with open(tasks_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            task_map[entry["task_index"]] = entry["task"]

    print(f"Loaded {len(task_map)} tasks:")
    for idx, task in sorted(task_map.items()):
        print(f"  task_index {idx}: {task!r} -> {classify_task(task)}")

    # 2. Read parquet files -> {episode_index: task_index}
    import pandas as pd

    data_dir = dataset_path / "data"
    # 读取所有 chunk 目录下的 parquet 文件
    parquet_files = []
    for chunk_dir in sorted(data_dir.glob("chunk-*")):
        if chunk_dir.is_dir():
            parquet_files.extend(sorted(chunk_dir.glob("episode_*.parquet")))
    print(f"\nFound {len(parquet_files)} parquet files")

    ep_info = {}  # {episode_index: (task_index, traj_length)}
    for pf in parquet_files:
        df = pd.read_parquet(pf, columns=["episode_index", "task_index"])
        grouped = df.groupby("episode_index")
        for ep_idx, group in grouped:
            ep_info[int(ep_idx)] = (int(group["task_index"].iloc[0]), len(group))

    print(f"Loaded {len(ep_info)} episode -> task_index mappings")

    # 3. Build output rows and classify
    category_counter = Counter()
    rows = []
    for ep_idx in sorted(ep_info.keys()):
        task_idx, traj_length = ep_info[ep_idx]
        instruction = task_map[task_idx]
        category = classify_task(instruction)
        category_counter[category] += 1
        rows.append((ep_idx, traj_length, instruction, category))

    # 4. Write CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["traj_id", "traj_length", "instruction", "category"])
        writer.writerows(rows)

    print(f"\nCategory distribution:")
    for cat, count in sorted(category_counter.items()):
        print(f"  {cat}: {count}")
    print(f"\nTotal: {len(rows)} trajectories")
    print(f"Output saved to: {output_csv}")


if __name__ == "__main__":
    main()
