import os, gc
import torch
from torchvision.io import VideoReader
from pathlib import Path

# 假设视频都在 lerobot/videos 下
VIDEO_DIR = Path("./dataset/lerobot_picklight/videos/chunk-000/observation.images.wrist")

bad_videos = []

def check_video_all_frames(video_path):
    """尝试逐帧解码整个视频"""
    try:
        reader = VideoReader(str(video_path), "video")
        for frame in reader:
            # 检查是否为空或不是 tensor
            if frame is None or not torch.is_tensor(frame["data"]):
                print(f"[BAD FRAME] {video_path}")
                return False
        return True
    except Exception as e:
        print(f"[ERROR] {video_path}: {e}")
        return False
    finally:
        # 显式释放内存
        gc.collect()
        torch.cuda.empty_cache()

# 遍历所有视频
video_files = sorted(VIDEO_DIR.glob("*.mp4"))
for i, video_file in enumerate(video_files, 1):
    print(f"[{i}/{len(video_files)}] 检查 {video_file} ...")
    ok = check_video_all_frames(video_file)
    if not ok:
        bad_videos.append(video_file)

print("\n=== 检查完成 ===")
print(f"总视频数: {len(video_files)}")
print(f"坏视频数: {len(bad_videos)}")
if bad_videos:
    print("坏视频列表:")
    for f in bad_videos:
        print(" -", f)
