import os

# 对指定数据集路径下的文件夹从指定序号开始重命名
root_dir = "./dataset/origin/pick_bluex_shallow"
start_index = 30

def rename_episodes(root_dir, start_index=0):
    """
    将 root_dir 下的 episode 文件夹从指定编号开始重命名
    例如：episode0 -> episode51, episode1 -> episode52
    """
    # 找到所有以 episode 开头的文件夹
    episodes = [d for d in os.listdir(root_dir) if d.startswith("episode") and os.path.isdir(os.path.join(root_dir, d))]

    # 提取原编号并排序
    episodes_sorted = sorted(episodes, key=lambda x: int(x.replace("episode", "")))

    for i, ep in enumerate(episodes_sorted):
        old_path = os.path.join(root_dir, ep)
        new_name = f"episode{start_index + i}"
        new_path = os.path.join(root_dir, new_name)
        print(f"重命名: {ep} -> {new_name}")
        os.rename(old_path, new_path)

if __name__ == "__main__":
    rename_episodes(root_dir, start_index)
