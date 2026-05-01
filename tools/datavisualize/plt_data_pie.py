import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import textwrap

# 设置字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

# 输入路径
csv_paths = [
    "dataset/lerobot_full/episode_frame_summary_lerobot_full.csv",
    "dataset/lerobot_test/episode_frame_summary_lerobot_test.csv"
]
df_all = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)

# 输出路径
save_dir = "dataset/plt_image"
os.makedirs(save_dir, exist_ok=True)

def wrap_labels(labels, width=20):
    return ["\n".join(textwrap.wrap(label, width)) for label in labels]
mapping = {
    "Follow the boat": ["follow_boat"],
    "Go to the charge station": ["goto_charge_station"],
    "Go to the water tower": ["goto_water_tower"],
    "Scan the ship": [
        "scan_ship_modern", "scan_ship_ancient"
    ],
    "Inspect the pipeline": [
        "inspect_pipeline_pool", "inspect_pipeline_sea"
    ],
    "Pick up the red cylinder": [
        "pick_red_shallow", "pick_redx_shallow",
        "pick_red_factory", "pick_redx_factory"
    ],
    "Pick up the blue cylinder": [
        "pick_blue_shallow", "pick_bluex_shallow",
        "pick_blue_factory", "pick_bluex_factory"
    ],
    "Pick up the pipe": [
        "pick_pipe0_shallow", "pick_pipe1_shallow",
        "pick_pipe0_factory", "pick_pipe1_factory"
    ],
    "Pick up the red cylinder and transfer it to the box": [
        "transfer_red_shallow"
    ],
}

instr_frames = {}
for instr, folders in mapping.items():
    total = df_all[df_all["Subfolder"].isin(folders)]["Total_Frames"].sum()
    instr_frames[instr] = total

cmap = plt.get_cmap("Blues")
colors = [cmap(0.3 + 0.6*i/len(instr_frames)) for i in range(len(instr_frames))]
colors = colors[::-1]

# 让饼分开：每个饼块往外偏移 0.05
explode = [0.05] * len(instr_frames)

# 绘制饼状图
fig, ax = plt.subplots(figsize=(2.3, 2.3))
wedges, texts, autotexts = ax.pie(
    instr_frames.values(),
    labels=None, 
    autopct='%1.1f%%',
    startangle=200,
    colors=colors,
    explode=explode,
    pctdistance=0.8,  
    textprops={"fontsize": 6, "color": "white"},
    wedgeprops={'edgecolor': 'black', 'linewidth': 0.5, 'alpha': 0.99},  # 外轮廓
    # shadow=True  # 阴影
)
ax.set_aspect('equal')
wrapped_labels = wrap_labels(list(instr_frames.keys()), width=32) 

ax.legend(
    wedges,
    wrapped_labels,
    # title="Instructions",
    loc="center left",            # 图例锚点在图形左中（图例自身会放置在左边）
    bbox_to_anchor=(1.02, 0.5),   # 图例的左中点放在坐标轴右边一点
    ncol=1,
    fontsize=7,
    frameon=False
)

# plt.title("%Percentage of Total Frames Number", fontsize=6,color='#888888')
save_path = os.path.join(save_dir, "distribution_pie.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
save_path = os.path.join(save_dir, "distribution_pie.pdf")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"饼状图已保存到 {save_path}")