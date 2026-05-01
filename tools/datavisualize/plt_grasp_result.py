# custom_mean_var_plot_simple.py
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from math import sqrt


save_dir = "./dataset/plt_image/"
os.makedirs(save_dir, exist_ok=True)


summary = {
    "Pick red shallow":    {'Mean': {'gr00t':0.357961694, 'fulltrain':0.310002914, 'LR':0.251491521},
               'Var':  {'gr00t':0.001340723, 'fulltrain':0.009374722, 'LR':0.003170317}},
    'Pick blue shallow':   {'Mean': {'gr00t':0.380148925, 'fulltrain':0.26513993,  'LR':0.288382041},
               'Var':  {'gr00t':0.004181056, 'fulltrain':0.005145942, 'LR':0.009997735}},
    'Pick redx shallow':   {'Mean': {'gr00t':0.331150528, 'fulltrain':0.372112484, 'LR':0.234638289},
               'Var':  {'gr00t':0.001046551, 'fulltrain':0.006335122, 'LR':0.006155233}},
    'Pick red factory':{'Mean': {'gr00t':0.383684333, 'fulltrain':0.349583314, 'LR':0.320439366},
               'Var':  {'gr00t':0.006270509, 'fulltrain':0.035253251, 'LR':0.013356068}},
    'Pick pipe0 shallow':   {'Mean': {'gr00t':0.293166636, 'fulltrain':0.284996813, 'LR':0.28096443},
               'Var':  {'gr00t':0.000613489, 'fulltrain':0.011447303, 'LR':0.001373233}},
}

tasks = list(summary.keys())
methods = ['gr00t', 'fulltrain', 'LR']
method_colors = {
    'gr00t': "#a8d0e6",   
    'fulltrain': "#5aa9e6", 
    'LR':"#367ba8",      
}


figsize = (4, 2)
box_width = 0.15
box_half_scale = 1.0
whisker_scale = 1.0
group_gap = 0.25

n_methods = len(methods)
x_base = np.arange(len(tasks)) * (1 + group_gap)
offsets = np.linspace(-0.25, 0.25, n_methods)

fig, ax = plt.subplots(figsize=figsize)

for ti, task in enumerate(tasks):
    x_centers = []  # 存储每个任务的 x 坐标
    means = []      # 存储每个任务的均值
    for mi, method in enumerate(methods):
        mean = summary[task]['Mean'][method]
        var = summary[task]['Var'][method]
        std = sqrt(var)

        x_center = x_base[ti] + offsets[mi]
        x_centers.append(x_center)
        means.append(mean)

        # x_left = x_center - box_width/2
        # height = 2.0 * box_half_scale * std
        # rect_bottom = mean - box_half_scale * std


        color = method_colors[method]
        # rect = mpatches.Rectangle(
        #     (x_left, rect_bottom), box_width, height,
        #     facecolor=color, edgecolor=color, linewidth=0.6, alpha=0.7
        # )
        # ax.add_patch(rect)

        # 中心均值线（加粗）
        # ax.hlines(mean, x_left, x_left + box_width, colors=color, linewidth=1.2, zorder=5)

        # 绘制中心点
        ax.plot(x_center, mean, 'o', color=color, markersize=3, zorder=5)

        # whisker 
        top_whisk = mean + whisker_scale * std
        bot_whisk = mean - whisker_scale * std
        ax.vlines(x_center, bot_whisk, top_whisk, colors=color, linewidth=0.6, zorder=4)
        cap_w = box_width * 0.45
        ax.hlines([top_whisk, bot_whisk], x_center - cap_w, x_center + cap_w,
                  colors=color, linewidth=0.6)
    # 连线：将相同任务的三个点连起来
    ax.plot(x_centers, means, color='gray', linewidth=0.8, linestyle='--', zorder=3)

ax.set_xticks(x_base)
ax.set_xticklabels(tasks, fontsize=5)

# 图例
method_handles = [mpatches.Patch(facecolor=method_colors[m], label=lab)
                  for m, lab in zip(methods, ['GR00T N1.5 FT', 'U0 Mono', 'U0 Bino'])]
ax.legend(handles=method_handles,
          fontsize=5, title_fontsize=5, frameon=False, loc="upper right")


for spine in ax.spines.values():
    spine.set_linewidth(0.4)
ax.tick_params(axis='both', which='major', labelsize=5, width=0.4, length=2)
ax.set_ylabel("Distance", fontsize=6)
ax.set_ylim((0.1, 0.6))
# ax.set_title("Grasping Distance Error Comparison (Mean ± Var)", fontsize=7)
ax.grid(True, linestyle='--', linewidth=0.3, alpha=0.6, axis='y')

plt.tight_layout()
png_path = os.path.join(save_dir, "grasp.png")
pdf_path = os.path.join(save_dir, "grasp.pdf")
plt.savefig(png_path, dpi=300, bbox_inches='tight')
plt.savefig(pdf_path, bbox_inches='tight')
plt.close()

print("Saved:", png_path)
print("Saved:", pdf_path)
