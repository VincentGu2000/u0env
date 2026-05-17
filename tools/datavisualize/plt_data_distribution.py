import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib.cm as cm

# 设置字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

# 输入路径
csv_paths = [
    "dataset/usim/train/episode_frame_summary_lerobot_train.csv",
    "dataset/usim/test/episode_frame_summary_lerobot_test.csv"
]
df_all = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
df_all = df_all[df_all['Subfolder'] != 'Total']

# 读取轨迹标签文件，获取每条轨迹的长度和分类
task_label_paths = [
    "dataset/usim/train/task_labels_lerobot.csv",
    "dataset/usim/test/task_labels_lerobot.csv"
]
df_labels = pd.concat([pd.read_csv(p) for p in task_label_paths], ignore_index=True)

# 输出路径
save_dir = "dataset/plt_image"
os.makedirs(save_dir, exist_ok=True)

# 按 Subfolder 分组并统计总和
df_all = df_all.groupby('Subfolder', as_index=False).sum()

# # 按 Total_Frames 列升序排序
# df_all = df_all.sort_values(by='Total_Frames', ascending=True)

# 自定义排序顺序
custom_order = [
    "pick_red_factory", "pick_red_shallow", "pick_redx_factory", "pick_redx_shallow",
    "pick_blue_factory", "pick_blue_shallow", "pick_bluex_factory", "pick_bluex_shallow",
    "pick_pipe0_factory", "pick_pipe0_shallow", "pick_pipe1_factory", "pick_pipe1_shallow",
    "transfer_red_shallow", "goto_charge_station", "goto_water_tower", "follow_boat",
    "scan_ship_modern", "scan_ship_ancient", "inspect_pipeline_sea", "inspect_pipeline_pool"
]

# 将 Subfolder 列设置为分类类型，并按照自定义顺序排序
df_all['Subfolder'] = pd.Categorical(df_all['Subfolder'], categories=custom_order, ordered=True)
df_all = df_all.sort_values(by='Subfolder')
data_frames = df_all['Total_Frames'].to_numpy()
episode_counts = df_all['Episode_Count'].to_numpy()
average_time = data_frames / 10 / episode_counts

# 处理 y 轴标签：去掉下划线，首字母大写
subfolders = [s.replace('_', ' ').capitalize() for s in df_all['Subfolder'].tolist()]
n = len(subfolders)
# insert_index = subfolders.index("Pick redx shallow") + 1  # 找到 pick_red 的最后一个任务后的位置
# subfolders.insert(insert_index, "") 
# data_frames = np.insert(data_frames, insert_index, 0)
# insert_index = subfolders.index("Pick bluex shallow") + 1
# subfolders.insert(insert_index, "") 
# data_frames = np.insert(data_frames, insert_index, 0)
# insert_index = subfolders.index("Pick pipe1 shallow") + 1
# subfolders.insert(insert_index, "") 
# data_frames = np.insert(data_frames, insert_index, 0)

# 构建新的 DataFrame, 保存到 CSV
df_output = pd.DataFrame({
    'Subfolder': subfolders,
    'Total_Frames': data_frames,
    'Episode_Count': episode_counts,
    'Average_Time_s': average_time  # 单位为秒
})
output_csv_path = os.path.join(save_dir, "task_summary.csv")
df_output.to_csv(output_csv_path, index=False)
print(f"CSV 已保存到 {output_csv_path}")

# ========== 分类统计 ==========
# 定义分类映射
category_map = {}
for task in df_all['Subfolder'].tolist():
    if task.startswith('pick_'):
        category_map[task] = 'Grasping'
    elif task == 'transfer_red_shallow':
        category_map[task] = 'Transport'
    elif task == 'follow_boat':
        category_map[task] = 'Tracking'
    else:
        category_map[task] = 'Navigation'

# 构建含分类和平均时间的数据
df_cat = df_all.copy()
df_cat['Average_Time_s'] = average_time
df_cat['Category'] = df_cat['Subfolder'].map(category_map)

total_all_frames = df_cat['Total_Frames'].sum()

category_stats = []
for cat in ['Grasping', 'Transport', 'Tracking', 'Navigation']:
    cat_df = df_cat[df_cat['Category'] == cat]
    cat_total_frames = cat_df['Total_Frames'].sum()
    cat_total_episodes = cat_df['Episode_Count'].sum()
    frame_pct = cat_total_frames / total_all_frames * 100
    
    # 计算类内所有轨迹时长的标准差
    # 从 df_labels 中获取该分类下所有轨迹的长度
    cat_label_map = {
        'Grasping': 'grasping',
        'Transport': 'transfer',
        'Tracking': 'tracking',
        'Navigation': 'navigation'
    }
    cat_labels = df_labels[df_labels['category'] == cat_label_map[cat]]
    if len(cat_labels) > 0:
        traj_times = cat_labels['traj_length'] / 10  # 转换为秒（假设帧率为10fps）
        avg_time_mean = traj_times.mean()
        avg_time_std = traj_times.std(ddof=1)
    else:
        avg_time_mean = cat_df['Average_Time_s'].mean()
        avg_time_std = cat_df['Average_Time_s'].std(ddof=1) if len(cat_df) > 1 else 0.0
    
    category_stats.append({
        'Category': cat,
        'Total_Frames': f"{cat_total_frames} ({frame_pct:.1f}%)",
        'Episode_Count': f"{cat_total_episodes}",
        'Average_Time_s': f"{avg_time_mean:.1f} (±{avg_time_std:.1f})"
    })

# 添加 Total 行
# 计算所有轨迹时长的标准差
if len(df_labels) > 0:
    all_traj_times = df_labels['traj_length'] / 10  # 转换为秒（假设帧率为10fps）
    all_avg_time_mean = all_traj_times.mean()
    all_avg_time_std = all_traj_times.std(ddof=1)
else:
    all_avg_time_mean = df_cat['Average_Time_s'].mean()
    all_avg_time_std = df_cat['Average_Time_s'].std(ddof=1)
category_stats.append({
    'Category': 'Total',
    'Total_Frames': f"{total_all_frames} (100.0%)",
    'Episode_Count': f"{df_cat['Episode_Count'].sum()}",
    'Average_Time_s': f"{all_avg_time_mean:.1f} (±{all_avg_time_std:.1f})"
})

df_category = pd.DataFrame(category_stats)
cat_csv_path = os.path.join(save_dir, "category_summary.csv")
df_category.to_csv(cat_csv_path, index=False)
print(f"分类统计 CSV 已保存到 {cat_csv_path}")
print(df_category.to_string(index=False))

cmap = plt.get_cmap('Blues')
colors = [cmap(0.3 + 0.6*i/(n)) for i in range(n)]
# colors = [cmap(0.3 + 0.6*i/(n+3)) for i in range(n+3)]

fig, ax = plt.subplots(figsize=(4.7, 3.5))
y = np.arange(len(subfolders))
bar_height = 0.6

# 只绘制 data 柱状图
ax.barh(y, data_frames, height=bar_height, color=colors, linewidth=0.5, edgecolor='black', label='data')

# 添加 Episode_Count 标注
# for i, (frame, count) in enumerate(zip(data_frames, episode_counts)):
    # ax.text(frame + 1000, y[i], f"{count}", va='center', fontsize=6, color='black')  # 偏移量为 1000

ax.set_yticks(y)
ax.set_yticklabels(subfolders, fontsize=9)
ax.invert_yaxis()  # 保持顺序一致

# 去掉坐标轴的刻度线
ax.tick_params(axis='x', length=0)  # 去掉 x 轴刻度线
ax.tick_params(axis='y', length=0)  # 去掉 y 轴刻度线

for spine in ax.spines.values():
    spine.set_linewidth(False)

max_frames = data_frames.max()
max_frames=65000
ax.set_xlim(0, max_frames)  # 留一点空白
x_ticks = np.linspace(0, max_frames, 6)
ax.set_xticks(x_ticks)
ax.set_xticklabels([f"{int(x)}" for x in x_ticks], fontsize=8)
ax.set_xlabel("Number of frames", fontsize=9)
ax.grid(axis='x', linestyle='--', alpha=0.6)

plt.tight_layout()
save_path = os.path.join(save_dir, "data_distribution.png")
plt.savefig(save_path, dpi=300)
save_path = os.path.join(save_dir, "data_distribution.pdf")
plt.savefig(save_path, dpi=300)
plt.show()
print(f"data 数据柱状图已保存到 {save_path}")