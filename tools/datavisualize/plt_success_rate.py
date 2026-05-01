import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mtick


# 设置字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

# 读取数据
root = "./dataset/eval/"
filename = "success_rate.xlsx"


df = pd.read_excel(root + filename)  
methods = ["GR00T FT","U0 Mono","U0 Bino"]

import textwrap
def wrap_labels(labels, width=10):
    """给长标签自动换行"""
    return ['\n'.join(textwrap.wrap(l, width)) for l in labels]
# 前 8 行 (任务)，4 列 (方法)
data = df.iloc[0:8, 1:5].to_numpy()

tasks = [
    "inspect_pipeline_sea",
    "scan_ship_modern",
    "scan_ship_ancient",
    "go_to_water_tower",
    "go_to_charge_station",
    "inspect_pipeline_pool",
    "follow_boat",
    "average"
]
tasks_clean = [" ".join(t.split("_")).title() for t in tasks]
def wrap_labels(labels, width=10):
    return ['\n'.join(textwrap.wrap(l, width)) for l in labels]

tasks_clean = wrap_labels([" ".join(t.split("_")).capitalize() for t in tasks], width=10)


# 渐变蓝色
colors = ["#c6dbef", "#6baed6", "#3182bd", "#08519c"]

n_tasks = len(tasks)
n_methods = len(methods)

width = 0.18  
sep = 0.05   

fig, axes = plt.subplots(1, n_tasks, figsize=(7, 2.0),
                         gridspec_kw={'wspace': 0.35})

for idx, ax in enumerate(axes):
    ax.set_ylim(0, 1)

    # 最后一个子图加背景色
    if idx == n_tasks - 1:
        ax.set_facecolor("#efefef")

    # 画柱子
    for i in range(n_methods):
        ax.bar(i * (width + sep), data[idx, i], width,
               color=colors[i],
               edgecolor="black",
               linewidth=0.5)

    # x 轴显示任务名
    ax.set_xlabel(tasks_clean[idx], fontsize=8, labelpad=4)

    # 去掉边框
    for spine in ax.spines.values():
        spine.set_visible(False)

    # y 轴
    if idx == 0:
        ax.set_ylabel("Success Rate", fontsize=8)
        ax.set_yticks(np.linspace(0, 1, 6)) 
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
        ax.tick_params(axis="y", labelsize=6, length=0.5)
    else:
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_yticklabels([])
        ax.tick_params(axis="y", labelsize=6, length=0.5)

    ax.set_xticks([])
    ax.grid(axis="y", linestyle="--", alpha=0.6, linewidth=0.5)

# 标题和图例
# fig.suptitle("Success Rate Comparison", fontsize=10, y=1.08)
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.legend(methods, ncol=4, loc="upper center",
           bbox_to_anchor=(0.7, 1.04), frameon=False, fontsize=8)

plt.savefig(root + "success_rate.png", dpi=300, bbox_inches="tight")
plt.savefig(root + "success_rate.pdf", dpi=300, bbox_inches="tight")
plt.close()
