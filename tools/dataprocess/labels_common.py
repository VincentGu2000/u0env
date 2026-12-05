"""任务指令 → 类别判定的公共实现。

LeRobot 与 RLDS 两种数据集格式的标签生成脚本（generate_task_labels_lerobot.py /
generate_task_labels_rlds.py）共用：新任务类型加入时只需改这一处。
"""

import csv
from collections import Counter


def classify_task(instruction):
    if instruction == "Follow the boat":
        return "tracking"
    if instruction == "Pick up the red cylinder and transfer it to the box":
        return "transfer"
    if instruction.startswith("Pick up"):
        return "grasping"
    return "navigation"


def write_labels_csv(output_csv, rows, id_column, category_counter):
    """按统一表头写出标签 CSV 并打印类别分布。id_column 为 'traj_id'（LeRobot）或 'traj_idx'（RLDS）。"""
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([id_column, "traj_length", "instruction", "category"])
        writer.writerows(rows)

    print(f"\nCategory distribution:")
    for cat, count in sorted(category_counter.items()):
        print(f"  {cat}: {count}")
    print(f"\nTotal: {len(rows)} trajectories")
    print(f"Output saved to: {output_csv}")
