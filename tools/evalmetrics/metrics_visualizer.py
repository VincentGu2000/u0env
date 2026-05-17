"""
指标结果可视化模块
用于生成指标的可视化图表和保存结果
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


class MetricsVisualizer:
    """指标结果可视化"""
    
    def __init__(self, output_dir: str = "./dataset/eval/metrics"):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def save_metrics_summary(self, metrics: Dict, filename: str = "metrics_summary.json"):
        """
        保存指标汇总为 JSON
        
        Args:
            metrics: 指标字典
            filename: 输出文件名
        """
        output_path = self.output_dir / filename
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        logger.info(f"指标汇总已保存到: {output_path}")
    
    def save_metrics_csv(self, metrics: Dict, filename: str = "metrics_summary.csv"):
        """
        保存指标汇总为 CSV
        
        Args:
            metrics: 指标字典
            filename: 输出文件名
        """
        rows = []
        
        # 处理导航指标
        if 'navigation' in metrics:
            for task_code, task_metrics in metrics['navigation'].items():
                rows.append({
                    'task_code': task_code,
                    'task_type': 'navigation',
                    'success_rate': task_metrics.get('success_rate'),
                    'spl_mean': task_metrics.get('spl_mean'),
                    'spl_std': task_metrics.get('spl_std'),
                    'total_episodes': task_metrics.get('total_episodes'),
                    'successful_episodes': task_metrics.get('successful_episodes')
                })
        
        # 处理抓取指标
        if 'grasping' in metrics:
            for task_code, task_metrics in metrics['grasping'].items():
                duration = task_metrics.get('avg_success_duration', {})
                distance = task_metrics.get('gripper_object_distance', {})
                rows.append({
                    'task_code': task_code,
                    'task_type': 'grasping',
                    'success_rate': task_metrics.get('success_rate'),
                    'avg_success_duration': duration.get('mean'),
                    'grip_distance_min': distance.get('min'),
                    'grip_distance_mean': distance.get('mean'),
                    'grip_distance_std': distance.get('std'),
                    'total_episodes': task_metrics.get('total_episodes'),
                    'successful_episodes': task_metrics.get('successful_episodes')
                })
        
        # 处理搬运指标
        if 'transporting' in metrics:
            for task_code, task_metrics in metrics['transporting'].items():
                transport_dist = task_metrics.get('stage2_transport_distance', {})
                rows.append({
                    'task_code': task_code,
                    'task_type': 'transporting',
                    'success_rate': task_metrics.get('success_rate'),
                    'stage1_grasp_rate': task_metrics.get('stage1_grasp_rate'),
                    'transport_success_rate': task_metrics.get('transport_success_rate'),
                    'stage2_transport_distance_mean': transport_dist.get('mean'),
                    'stage2_transport_distance_std': transport_dist.get('std'),
                    'total_episodes': task_metrics.get('total_episodes'),
                    'successful_episodes': task_metrics.get('successful_episodes')
                })
        
        # 处理跟踪指标
        if 'tracking' in metrics:
            for task_code, task_metrics in metrics['tracking'].items():
                avg_track_dist = task_metrics.get('avg_tracking_distance', {})
                rows.append({
                    'task_code': task_code,
                    'task_type': 'tracking',
                    'success_rate': task_metrics.get('success_rate'),
                    'avg_tracking_distance_mean': avg_track_dist.get('mean'),
                    'avg_tracking_distance_std': avg_track_dist.get('std'),
                    'total_episodes': task_metrics.get('total_episodes'),
                    'successful_episodes': task_metrics.get('successful_episodes')
                })
        
        df = pd.DataFrame(rows)
        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)
        logger.info(f"指标 CSV 已保存到: {output_path}")
    
    def plot_success_rate_comparison(self, metrics: Dict, save_name: str = "success_rate_comparison"):
        """
        绘制成功率对比图
        
        Args:
            metrics: 指标字典
            save_name: 保存文件名（不含扩展名）
        """
        task_codes = []
        success_rates = []
        task_types = []
        
        # 收集所有任务的成功率
        for task_type in ['navigation', 'grasping', 'transporting', 'tracking']:
            if task_type in metrics:
                for task_code, task_metrics in metrics[task_type].items():
                    task_codes.append(task_code)
                    success_rates.append(task_metrics.get('success_rate', 0.0))
                    task_types.append(task_type)
        
        if not task_codes:
            logger.warning("没有数据可绘制成功率对比图")
            return
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # 按任务类型分组绘制
        colors = {
            'navigation': '#3182bd',
            'grasping': '#31a354',
            'transporting': '#e6550d',
            'tracking': '#756bb1'
        }
        
        x = np.arange(len(task_codes))
        bar_colors = [colors.get(tt, '#888888') for tt in task_types]
        
        bars = ax.bar(x, success_rates, color=bar_colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # 设置标签
        ax.set_xlabel('Task Code', fontsize=10)
        ax.set_ylabel('Success Rate', fontsize=10)
        ax.set_title('Success Rate Comparison Across Tasks', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(task_codes, rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        
        # 添加数值标签
        for bar, rate in zip(bars, success_rates):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{rate:.2f}',
                   ha='center', va='bottom', fontsize=7)
        
        # 添加图例
        legend_patches = [mpatches.Patch(color=color, label=task_type.capitalize())
                         for task_type, color in colors.items()]
        ax.legend(handles=legend_patches, loc='upper right', fontsize=8)
        
        plt.tight_layout()
        
        # 保存
        png_path = self.output_dir / f"{save_name}.png"
        pdf_path = self.output_dir / f"{save_name}.pdf"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"成功率对比图已保存到: {png_path}")
    
    def plot_spl_comparison(self, metrics: Dict, save_name: str = "spl_comparison"):
        """
        绘制 SPL 对比图
        
        Args:
            metrics: 指标字典
            save_name: 保存文件名（不含扩展名）
        """
        if 'navigation' not in metrics:
            logger.warning("没有导航数据可绘制 SPL 对比图")
            return
        
        task_codes = []
        spl_means = []
        spl_stds = []
        
        for task_code, task_metrics in metrics['navigation'].items():
            spl_mean = task_metrics.get('spl_mean')
            spl_std = task_metrics.get('spl_std')
            if spl_mean is not None:
                task_codes.append(task_code)
                spl_means.append(spl_mean)
                spl_stds.append(spl_std if spl_std is not None else 0.0)
        
        if not task_codes:
            logger.warning("没有 SPL 数据可绘制")
            return
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(task_codes))
        
        bars = ax.bar(x, spl_means, yerr=spl_stds, capsize=5,
                     color='#3182bd', alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # 设置标签
        ax.set_xlabel('Task Code', fontsize=10)
        ax.set_ylabel('SPL (Success weighted by Path Length)', fontsize=10)
        ax.set_title('SPL Comparison for Navigation Tasks', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(task_codes, rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        
        # 添加数值标签
        for bar, mean, std in zip(bars, spl_means, spl_stds):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{mean:.3f}±{std:.3f}',
                   ha='center', va='bottom', fontsize=7)
        
        plt.tight_layout()
        
        # 保存
        png_path = self.output_dir / f"{save_name}.png"
        pdf_path = self.output_dir / f"{save_name}.pdf"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"SPL 对比图已保存到: {png_path}")
    
    def plot_grasp_distance(self, metrics: Dict, save_name: str = "grasp_distance"):
        """
        绘制抓取距离图
        
        Args:
            metrics: 指标字典
            save_name: 保存文件名（不含扩展名）
        """
        if 'grasping' not in metrics:
            logger.warning("没有抓取数据可绘制距离图")
            return
        
        task_codes = []
        distances = []
        
        for task_code, task_metrics in metrics['grasping'].items():
            distance_data = task_metrics.get('gripper_object_distance', {})
            episode_distances = distance_data.get('episode_distances', {})
            for ep, ep_dist in episode_distances.items():
                task_codes.append(f"{task_code}_ep{ep}")
                distances.append(ep_dist.get('mean', 0.0))
        
        if not task_codes:
            logger.warning("没有抓取距离数据可绘制")
            return
        
        # 创建箱线图
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bp = ax.boxplot(distances, labels=task_codes, patch_artist=True)
        
        # 设置颜色
        for patch in bp['boxes']:
            patch.set_facecolor('#31a354')
            patch.set_alpha(0.7)
        
        # 设置标签
        ax.set_xlabel('Task Episode', fontsize=10)
        ax.set_ylabel('Gripper-Object Distance (m)', fontsize=10)
        ax.set_title('Gripper-Object Distance Distribution', fontsize=12)
        ax.set_xticklabels(task_codes, rotation=45, ha='right', fontsize=7)
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        
        # 保存
        png_path = self.output_dir / f"{save_name}.png"
        pdf_path = self.output_dir / f"{save_name}.pdf"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"抓取距离图已保存到: {png_path}")
    
    def plot_transport_distance(self, metrics: Dict, save_name: str = "transport_distance"):
        """
        绘制搬运距离图
        
        Args:
            metrics: 指标字典
            save_name: 保存文件名（不含扩展名）
        """
        if 'transporting' not in metrics:
            logger.warning("没有搬运数据可绘制距离图")
            return
        
        task_codes = []
        final_distances = []
        min_distances = []
        
        for task_code, task_metrics in metrics['transporting'].items():
            transport_data = task_metrics.get('stage2_transport_distance', {})
            episode_distances = transport_data.get('episode_distances', {})
            for ep, ep_dist in episode_distances.items():
                task_codes.append(f"{task_code}_ep{ep}")
                final_distances.append(ep_dist.get('final', 0.0))
                min_distances.append(ep_dist.get('min', 0.0))
        
        if not task_codes:
            logger.warning("没有搬运距离数据可绘制")
            return
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(14, 6))
        
        x = np.arange(len(task_codes))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, final_distances, width, label='Final Distance',
                      color='#e6550d', alpha=0.7, edgecolor='black', linewidth=0.5)
        bars2 = ax.bar(x + width/2, min_distances, width, label='Minimum Distance',
                      color='#fd8d3c', alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # 设置标签
        ax.set_xlabel('Task Episode', fontsize=10)
        ax.set_ylabel('Distance to Destination (m)', fontsize=10)
        ax.set_title('Transport Distance to Destination', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(task_codes, rotation=45, ha='right', fontsize=7)
        ax.legend(fontsize=9)
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        
        # 保存
        png_path = self.output_dir / f"{save_name}.png"
        pdf_path = self.output_dir / f"{save_name}.pdf"
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"搬运距离图已保存到: {png_path}")
    
    def generate_all_visualizations(self, metrics: Dict):
        """
        生成所有可视化图表
        
        Args:
            metrics: 指标字典
        """
        logger.info("开始生成可视化图表...")
        
        self.plot_success_rate_comparison(metrics)
        self.plot_spl_comparison(metrics)
        self.plot_grasp_distance(metrics)
        self.plot_transport_distance(metrics)
        
        logger.info("所有可视化图表生成完成")
