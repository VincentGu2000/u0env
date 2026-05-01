import os
import pickle
import shutil
from pathlib import Path

# 源数据集路径
root_dir = Path("./dataset/origin")
dst_dir = Path("./dataset/cleaned")

# def is_valid_action(pkl_file):
#     """检查 action 是否有效"""
#     with open(pkl_file, "rb") as f:
#         data = pickle.load(f)
#     action = data.get("action", {})
#     return not (action.get("target_pose") is None or action.get("pwm") is None)

def clean_episode(src_episode, dst_episode, new_instruction=None):
    src_episode = Path(src_episode)
    dst_episode = Path(dst_episode)

    pkl_files = sorted(src_episode.glob("*.pkl"), key=lambda x: int(x.stem))
    original_count = len(pkl_files)
    if original_count == 0:
        print(f"{src_episode} 没有找到任何 pkl 文件，跳过")
        return False
    
    # 检查最后一个pkl的done是否为True
    with open(pkl_files[-1], "rb") as f:
        last_data = pickle.load(f)
    if not last_data.get("done", False):
        print(f"{src_episode} 最后一个 pkl 的 done 不是 True，跳过")
        return False

    if dst_episode.exists():
        shutil.rmtree(dst_episode)
    dst_episode.mkdir(parents=True, exist_ok=True)

    # 根据 left 和 right 的第一张图片编号来确定 pkl 的起始编号
    left_dir = src_episode / "images" / "left"
    right_dir = src_episode / "images" / "right"
    first_indices = []
    for sub_dir in [left_dir, right_dir]:
        if sub_dir.exists():
            img_files = sorted(sub_dir.glob("*.jpg"), key=lambda x: int(x.stem))
            if img_files:
                first_indices.append(int(img_files[0].stem))

    if not first_indices:
        print(f"{src_episode} 没有找到任何 left/right 图片文件，跳过")
        return False

    # 起始编号 = left 和 right 中编号较大的那个
    first_img_idx = max(first_indices)
    if first_img_idx != 0:
        print(f"{src_episode} 第一张图片编号不是0而是{first_img_idx}，左右编号{first_indices}")
        pkl_files = [pkl for pkl in pkl_files if int(pkl.stem) >= first_img_idx]
        if not pkl_files:
            print(f"{src_episode} 没有找到对应的 pkl 文件，跳过")
            return False

    new_idx = 0
    for pkl in pkl_files:
        with open(pkl, "rb") as f:
            data = pickle.load(f)
        if new_instruction is not None:
            data["instruction"] = new_instruction

        # 更新 observation.image.left_image 和 right_image 的路径
        if "observation" in data and "image" in data["observation"]:
            if data["observation"]["image"].get("left_image"):
                data["observation"]["image"]["left_image"] = f"left/{new_idx}.jpg"
            if data["observation"]["image"].get("right_image") is not None:
                data["observation"]["image"]["right_image"] = f"right/{new_idx}.jpg"

        new_pkl = dst_episode / f"{new_idx}.pkl"
        with open(new_pkl, "wb") as f:
            pickle.dump(data, f)

        old_idx = pkl.stem

        # 复制对应图像，支持 left 和 right
        for sub, exts in {
            "left": [".jpg"],
            "right": [".jpg"],
            # "dcam": [".png"],
            # "fls_image": [".npy"],
        }.items():
            src_dir = src_episode / "images" / sub
            if not src_dir.exists():
                continue
            dst_img_dir = dst_episode / "images" / sub
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            for ext in exts:
                src_file = src_dir / f"{old_idx}{ext}"
                if src_file.exists():
                    dst_file = dst_img_dir / f"{new_idx}{ext}"
                    shutil.copy(src_file, dst_file)

        new_idx += 1

    print(f"{src_episode} → {dst_episode} 清洗完成, 原始 {original_count} 条, 保留 {new_idx} 条数据，删除 {original_count - new_idx} 条数据。")
    return True


def clean_task(src_base, dst_base, new_instruction_text=None):
    os.makedirs(dst_base, exist_ok=True)
    if not src_base.exists():
        print(f"源路径 {src_base} 不存在，请检查！")
    else:
        episode_num = 0
        episode_total = len(list(src_base.glob("episode*")))
        episode_files = sorted(src_base.glob("episode*"), key=lambda x: int(x.name.replace("episode", "")))
        # for i in range(5):  # 只取5组，用于创建测试集
        for i in range(episode_total):
            episode = episode_files[i]
            dst_file_name = "episode" + str(episode_num)
            dst_episode = dst_base / dst_file_name
            clean_result = clean_episode(episode, dst_episode, new_instruction=new_instruction_text)
            if clean_result:
                episode_num += 1
        print(f"原始{episode_total}数据清洗完成，保留{episode_num}组，删除{episode_total - episode_num}组。")

def main():
    for subfolder in os.listdir(root_dir):
        print(f"\n处理子文件夹: {subfolder}")
        src_base = root_dir / subfolder
        dst_base = dst_dir / subfolder
        # new_instruction_text = "Pick up the red cylinder and come back."
        new_instruction_text = None  # 如果不想修改 instruction 就设为 None
        clean_task(src_base, dst_base, new_instruction_text=new_instruction_text)

if __name__ == "__main__":
    main()
