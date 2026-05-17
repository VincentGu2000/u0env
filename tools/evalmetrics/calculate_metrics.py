#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估指标计算主脚本
用于计算和可视化机器人评估任务的各种性能指标
"""

import argparse
import logging
import sys
from pathlib import Path

# 添加父目录到路径以便导入模块
script_dir = Path(__file__).parent
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from tools.evalmetrics.data_loader import DataLoader
from tools.evalmetrics.metrics_calculator import (
    NavigationMetrics,
    GraspingMetrics,
    TransportingMetrics,
    TrackingMetrics
)
from tools.evalmetrics.metrics_visualizer import MetricsVisualizer

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# 任务类型分类
NAVIGATION_TASKS = {'astar', 'lake', 'inspect_pipeline_pool', 'inspect_pipeline_sea'}
SCAN_TASKS = {'scan_ship_modern', 'scan_ship_ancient'}
GRASPING_TASKS = {'pick_'}  # 以 pick_ 开头的任务
TRANSPORTING_TASKS = {'transport_', 'transfer_'}  # transport_ 或 transfer_ 开头


def classify_task(task_code: str) -> str:
    """
    根据任务代码分类任务类型
    
    Args:
        task_code: 任务代码
        
    Returns:
        任务类型: 'navigation', 'grasping', 'transporting', 'tracking'
    """
    if task_code in NAVIGATION_TASKS or task_code.startswith('go_to_') or task_code.startswith('goto_') or task_code.startswith('inspect_'):
        return 'navigation'
    elif task_code in SCAN_TASKS or task_code.startswith('scan_'):
        return 'navigation'  # 扫描任务使用导航指标
    elif task_code.startswith('pick_'):
        return 'grasping'
    elif task_code.startswith('transport_') or task_code.startswith('transfer_'):
        return 'transporting'
    elif task_code.startswith('follow_'):
        return 'tracking'
    else:
        # 默认使用导航指标
        logger.warning(f"未知任务类型: {task_code}，使用导航指标")
        return 'navigation'


def calculate_all_metrics(eval_dir: str, task_codes: list = None,
                          consecutive_frames: int = 3) -> dict:
    """
    计算所有任务的指标
    
    Args:
        eval_dir: 评估数据目录
        task_codes: 要计算的任务代码列表，如果为 None 则计算所有任务
        consecutive_frames: 搬运任务中判定成功抓取的连续帧数
        
    Returns:
        包含所有指标的字典
    """
    # 初始化数据加载器
    data_loader = DataLoader(eval_dir)
    
    # 获取任务列表
    if task_codes is None:
        task_codes = data_loader.get_available_tasks()
    
    if not task_codes:
        logger.warning("没有找到任何任务")
        return {}
    
    logger.info(f"找到 {len(task_codes)} 个任务: {task_codes}")
    
    # 初始化指标计算器
    nav_metrics = NavigationMetrics(data_loader)
    grasp_metrics = GraspingMetrics(data_loader)
    transport_metrics = TransportingMetrics(data_loader)
    track_metrics = TrackingMetrics(data_loader)
    
    # 结果字典
    all_metrics = {
        'navigation': {},
        'grasping': {},
        'transporting': {},
        'tracking': {}
    }
    
    # 计算每个任务的指标
    for task_code in task_codes:
        logger.info(f"正在计算任务: {task_code}")
        
        task_type = classify_task(task_code)
        logger.info(f"  任务类型: {task_type}")
        
        try:
            if task_type == 'navigation':
                metrics = nav_metrics.calculate_all_metrics(task_code)
                all_metrics['navigation'][task_code] = metrics
            elif task_type == 'grasping':
                metrics = grasp_metrics.calculate_all_metrics(task_code)
                all_metrics['grasping'][task_code] = metrics
            elif task_type == 'transporting':
                metrics = transport_metrics.calculate_all_metrics(task_code, consecutive_frames)
                all_metrics['transporting'][task_code] = metrics
            elif task_type == 'tracking':
                metrics = track_metrics.calculate_all_metrics(task_code)
                all_metrics['tracking'][task_code] = metrics
            
            logger.info(f"  成功率: {metrics.get('success_rate', 0):.2%}")
            
        except Exception as e:
            logger.error(f"计算任务 {task_code} 的指标时出错: {e}")
            continue
    
    return all_metrics


def print_summary(metrics: dict):
    """
    打印指标汇总
    
    Args:
        metrics: 指标字典
    """
    print("\n" + "="*60)
    print("指标计算结果汇总")
    print("="*60)
    
    def _fmt(val, fmt_spec):
        """安全格式化，None 值显示为 N/A"""
        if val is None:
            return "N/A".rjust(len(fmt_spec.format(0)))
        return fmt_spec.format(val)
    
    # 导航指标
    if metrics.get('navigation'):
        print("\n【导航指标】")
        print(f"{'任务代码':<30} {'成功率':<10} {'SPL均值':<12} {'成功/总数'}")
        print("-" * 60)
        for task_code, task_metrics in metrics['navigation'].items():
            success_rate = task_metrics.get('success_rate', 0) or 0
            spl_mean = task_metrics.get('spl_mean')
            successful = task_metrics.get('successful_episodes', 0)
            total = task_metrics.get('total_episodes', 0)
            spl_str = _fmt(spl_mean, "{:.3f}")
            print(f"{task_code:<30} {success_rate:>9.2%} {spl_str:>11} {successful:>3}/{total}")
    
    # 抓取指标
    if metrics.get('grasping'):
        print("\n【抓取指标】")
        print(f"{'任务代码':<30} {'成功率':<10} {'平均时长(s)':<12} {'平均距离(m)':<12} {'成功/总数'}")
        print("-" * 80)
        for task_code, task_metrics in metrics['grasping'].items():
            success_rate = task_metrics.get('success_rate', 0) or 0
            duration = task_metrics.get('avg_success_duration', {}).get('mean')
            distance = task_metrics.get('gripper_object_distance', {}).get('mean')
            successful = task_metrics.get('successful_episodes', 0)
            total = task_metrics.get('total_episodes', 0)
            dur_str = _fmt(duration, "{:.2f}")
            dist_str = _fmt(distance, "{:.4f}")
            print(f"{task_code:<30} {success_rate:>9.2%} {dur_str:>11} {dist_str:>11} {successful:>3}/{total}")
    
    # 搬运指标
    if metrics.get('transporting'):
        print("\n【搬运指标】")
        print(f"{'任务代码':<30} {'成功率':<10} {'抓取成功率':<12} {'搬运成功率':<12} {'最终距离(m)':<12} {'成功/总数'}")
        print("-" * 95)
        for task_code, task_metrics in metrics['transporting'].items():
            success_rate = task_metrics.get('success_rate', 0) or 0
            grasp_rate = task_metrics.get('stage1_grasp_rate', 0) or 0
            transport_success_rate = task_metrics.get('transport_success_rate', 0) or 0
            transport_dist = task_metrics.get('stage2_transport_distance', {}).get('mean')
            successful = task_metrics.get('successful_episodes', 0)
            total = task_metrics.get('total_episodes', 0)
            dist_str = _fmt(transport_dist, "{:.4f}")
            print(f"{task_code:<30} {success_rate:>9.2%} {grasp_rate:>11.2%} {transport_success_rate:>11.2%} {dist_str:>11} {successful:>3}/{total}")
    
    # 跟踪指标
    if metrics.get('tracking'):
        print("\n【跟踪指标】")
        print(f"{'任务代码':<30} {'成功率':<10} {'平均跟踪距离(m)':<18} {'成功/总数'}")
        print("-" * 70)
        for task_code, task_metrics in metrics['tracking'].items():
            success_rate = task_metrics.get('success_rate', 0) or 0
            avg_track_dist = task_metrics.get('avg_tracking_distance', {}).get('mean')
            successful = task_metrics.get('successful_episodes', 0)
            total = task_metrics.get('total_episodes', 0)
            dist_str = _fmt(avg_track_dist, "{:.4f}")
            print(f"{task_code:<30} {success_rate:>9.2%} {dist_str:>17} {successful:>3}/{total}")
    
    print("\n" + "="*60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='计算和可视化机器人评估任务的各种性能指标',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 计算所有任务的指标
  python tools/evalmetrics/calculate_metrics.py --eval-dir ./dataset/eval
  
  # 计算特定任务的指标
  python tools/evalmetrics/calculate_metrics.py --task-codes inspect_pipeline_pool scan_ship_ancient
  
  # 仅生成可视化图表
  python tools/evalmetrics/calculate_metrics.py --visualize-only --metrics-file ./dataset/eval/metrics/metrics_summary.json
  
  # 设置搬运任务抓取判定阈值
  python tools/evalmetrics/calculate_metrics.py --consecutive-frames 15
        """
    )
    
    parser.add_argument(
        '--eval-dir',
        type=str,
        default='./dataset/eval',
        help='评估数据根目录 (默认: ./dataset/eval)'
    )
    
    parser.add_argument(
        '--task-codes',
        type=str,
        nargs='+',
        default=None,
        help='要计算的任务代码列表，如果未指定则计算所有任务'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='输出目录 (默认: {eval-dir}/metrics)'
    )
    
    parser.add_argument(
        '--consecutive-frames',
        type=int,
        default=3,
        help='搬运任务中判定成功抓取的连续帧数 (默认: 3)'
    )
    
    parser.add_argument(
        '--visualize-only',
        action='store_true',
        help='仅生成可视化图表，需要指定 --metrics-file'
    )
    
    parser.add_argument(
        '--metrics-file',
        type=str,
        default=None,
        help='已计算的指标文件路径 (用于 --visualize-only 模式)'
    )
    
    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='不生成可视化图表'
    )
    
    args = parser.parse_args()
    
    # 如果未指定输出目录，则使用 eval-dir/metrics
    if args.output_dir is None:
        args.output_dir = str(Path(args.eval_dir) / 'metrics')
    
    # 仅可视化模式
    if args.visualize_only:
        if args.metrics_file is None:
            logger.error("--visualize-only 模式需要指定 --metrics-file")
            return 1
        
        logger.info(f"加载指标文件: {args.metrics_file}")
        import json
        with open(args.metrics_file, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
        
        visualizer = MetricsVisualizer(args.output_dir)
        visualizer.generate_all_visualizations(metrics)
        print_summary(metrics)
        return 0
    
    # 计算指标
    logger.info("开始计算指标...")
    metrics = calculate_all_metrics(
        eval_dir=args.eval_dir,
        task_codes=args.task_codes,
        consecutive_frames=args.consecutive_frames
    )
    
    if not metrics:
        logger.error("没有计算到任何指标")
        return 1
    
    # 保存结果
    visualizer = MetricsVisualizer(args.output_dir)
    visualizer.save_metrics_summary(metrics)
    visualizer.save_metrics_csv(metrics)
    
    # 生成可视化
    if not args.no_visualize:
        visualizer.generate_all_visualizations(metrics)
    
    # 打印汇总
    print_summary(metrics)
    
    logger.info(f"所有结果已保存到: {args.output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
