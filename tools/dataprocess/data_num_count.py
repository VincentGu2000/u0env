#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
统计给定文件夹下所有子文件夹中的 episode 数量
例如：
root/
 ├── pick_blue/
 │    ├── episode0/
 │    ├── episode1/
 │    └── ...
 ├── pick_cyls/
 │    ├── episode0/
 │    └── ...
"""

import os
import argparse
import re
import csv
root_dir = "./dataset/origin_test"

def count_episodes(root_dir):
    episode_re = re.compile(r"^episode\d+$")
    results = {}

    # 遍历 root_dir 下的所有子文件夹
    for sub in sorted(os.listdir(root_dir)):
        sub_path = os.path.join(root_dir, sub)
        if not os.path.isdir(sub_path):
            continue
        # 统计 episode* 文件夹数量
        episodes = [
            d for d in os.listdir(sub_path)
            if episode_re.match(d) and os.path.isdir(os.path.join(sub_path, d))
        ]
        # 统计每个 episode 中的帧数并求和
        total_frames = 0
        for ep in episodes:
            ep_path = os.path.join(sub_path, ep)
            num_frames = count_frames(ep_path)
            total_frames += num_frames

        results[sub] = (len(episodes), total_frames)

    return results

def count_frames(episode_path):
    # 统计单个 episode 文件夹中的帧数（假设每个帧是一个 .pkl 文件）
    frame_re = re.compile(r"^\d+\.pkl$")
    frames = [
        f for f in os.listdir(episode_path)
        if frame_re.match(f) and os.path.isfile(os.path.join(episode_path, f))
    ]
    return len(frames)


def main():
    results = count_episodes(root_dir)

    if not results:
        print("未找到任何子文件夹。")
        return

    print(f"在 {root_dir} 下统计结果：")
    for sub, (ep_count, frame_count) in results.items():
        print(f"{sub}: {ep_count} 个 episode 文件夹, 共 {frame_count} 帧")

    total_episode = sum(ep_count for ep_count, _ in results.values())
    total_frames = sum(frame_count for _, frame_count in results.values())
    print(f"\n总计 episode 文件夹数: {total_episode}, 总计帧数: {total_frames}")
    # 保存到 CSV
    csv_path = os.path.join(root_dir, "episode_frame_summary.csv")
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Subfolder", "Episode_Count", "Total_Frames"])
        for sub, (ep_count, frame_count) in results.items():
            writer.writerow([sub, ep_count, frame_count])
        # 总计
        writer.writerow(["Total", total_episode, total_frames])

    print(f"\n统计结果已保存到: {csv_path}")

if __name__ == "__main__":
    main()
