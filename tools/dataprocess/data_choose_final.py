#!/usr/bin/env python3
import os
import shutil

# 将指定文件夹下的所有轨迹的最后一张图片集合到给定路径，并按照源路径命名
processed_dir = "./dataset/cleaned/goto_water_tower"
result_dir = "./dataset/result/goto_water_tower"
os.makedirs(result_dir, exist_ok=True)

data_size = 0
for subdir, dirs, files in os.walk(processed_dir):
    # 找到 left 文件夹
    if os.path.basename(subdir) == "left":
        # 过滤出 jpg 文件
        jpgs = [f for f in files if f.endswith(".jpg")]
        if not jpgs:
            continue

        # 按数字排序
        jpgs_sorted = sorted(jpgs, key=lambda x: int(os.path.splitext(x)[0]))
        last_jpg = jpgs_sorted[-1]

        # 构造源文件路径
        src_path = os.path.join(subdir, last_jpg)

        # 获取 pick_xxx / episodeX 信息
        parts = src_path.split(os.sep)
        # 假设路径结构是 processed/pick_xxx/episodeY/images/left/xxx.jpg
        pick_name = parts[-4]  # pick_xxx
        episode_name = parts[-3]  # episodeY
        jpg_name = os.path.splitext(last_jpg)[0]
        data_size += int(jpg_name) + 1  # 累加数据量

        # 目标文件名
        dst_name = f"{pick_name}-{episode_name}-{jpg_name}.jpg"
        dst_path = os.path.join(result_dir, dst_name)

        # 复制
        shutil.copy(src_path, dst_path)
        print(f"Copied {src_path} -> {dst_path}")

print("提取完成，共有 {} 张图片，总数据量 {} 条".format(len(os.listdir(result_dir)), data_size))
