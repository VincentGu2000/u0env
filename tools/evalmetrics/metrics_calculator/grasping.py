"""
抓取指标计算模块
计算抓取任务的成功率、平均成功时长和夹爪与物体距离
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class GraspingMetrics:
    """抓取指标计算"""
    
    def __init__(self, data_loader):
        """
        初始化抓取指标计算器
        
        Args:
            data_loader: 数据加载器实例
        """
        self.data_loader = data_loader
    
    def calculate_success_rate(self, results: pd.DataFrame) -> float:
        """
        计算成功率
        
        Args:
            results: 包含结果数据的 DataFrame
            
        Returns:
            成功率 (0-1)
        """
        if len(results) == 0:
            return 0.0
        
        if 'success' in results.columns:
            success_count = results['success'].sum()
            return success_count / len(results)
        elif 'result' in results.columns:
            # 兼容旧格式
            success_count = results['result'].apply(lambda x: 'success' in str(x).lower()).sum()
            return success_count / len(results)
        else:
            logger.warning("结果数据中未找到成功标志字段")
            return 0.0
    
    def calculate_avg_success_duration(self, task_code: str, successful_episodes: List[int]) -> Dict:
        """
        计算平均成功时长
        
        Args:
            task_code: 任务代码
            successful_episodes: 成功的 episode 列表
            
        Returns:
            包含平均时长统计的字典
        """
        durations = []
        
        for ep in successful_episodes:
            data = self.data_loader.load_episode_data(task_code, ep)
            if data is None or len(data) == 0:
                continue
            
            if 'timestamp' in data.columns:
                # 计算持续时间（秒）
                duration = (data['timestamp'].iloc[-1] - data['timestamp'].iloc[0]).total_seconds()
                durations.append(duration)
        
        if not durations:
            return {
                'mean': None,
                'std': None,
                'min': None,
                'max': None,
                'values': []
            }
        
        return {
            'mean': np.mean(durations),
            'std': np.std(durations),
            'min': np.min(durations),
            'max': np.max(durations),
            'values': durations
        }
    
    def calculate_gripper_object_distance(self, task_code: str, episodes: List[int]) -> Dict:
        """
        计算夹爪与物体距离统计
        
        Args:
            task_code: 任务代码
            episodes: episode 列表
            
        Returns:
            包含距离统计的字典
        """
        all_distances = []
        episode_distances = {}
        
        for ep in episodes:
            data = self.data_loader.load_episode_data(task_code, ep)
            if data is None or 'distance' not in data.columns:
                continue
            
            distances = data['distance'].dropna().values
            if len(distances) > 0:
                all_distances.extend(distances.tolist())
                episode_distances[ep] = {
                    'min': float(np.min(distances)),
                    'max': float(np.max(distances)),
                    'mean': float(np.mean(distances)),
                    'std': float(np.std(distances)) if len(distances) > 1 else 0.0,
                    'final': float(distances[-1])
                }
        
        if not all_distances:
            return {
                'min': None,
                'max': None,
                'mean': None,
                'std': None,
                'episode_distances': episode_distances
            }
        
        return {
            'min': float(np.min(all_distances)),
            'max': float(np.max(all_distances)),
            'mean': float(np.mean(all_distances)),
            'std': float(np.std(all_distances)),
            'episode_distances': episode_distances
        }
    
    def calculate_all_metrics(self, task_code: str) -> Dict:
        """
        计算任务的所有抓取指标
        
        Args:
            task_code: 任务代码
            
        Returns:
            包含所有指标的字典
        """
        # 加载结果
        results = self.data_loader.load_results(task_code)
        if len(results) == 0:
            logger.warning(f"任务 {task_code} 没有结果数据")
            return {
                'task_code': task_code,
                'success_rate': 0.0,
                'avg_success_duration': {
                    'mean': None, 'std': None, 'min': None, 'max': None, 'values': []
                },
                'gripper_object_distance': {
                    'min': None, 'max': None, 'mean': None, 'std': None, 'episode_distances': {}
                },
                'total_episodes': 0,
                'successful_episodes': 0
            }
        
        # 计算成功率
        success_rate = self.calculate_success_rate(results)
        
        # 获取所有 episode
        episodes = self.data_loader.get_episode_numbers(task_code)
        
        # 获取成功的 episode
        successful_episodes = []
        for ep in episodes:
            ep_result = results[results['episode'] == ep]
            if len(ep_result) > 0:
                success = ep_result.iloc[0].get('success', False)
                if isinstance(success, str):
                    success = 'success' in success.lower()
                if success:
                    successful_episodes.append(ep)
        
        # 计算平均成功时长
        avg_success_duration = self.calculate_avg_success_duration(task_code, successful_episodes)
        
        # 计算夹爪与物体距离
        gripper_object_distance = self.calculate_gripper_object_distance(task_code, episodes)
        
        return {
            'task_code': task_code,
            'success_rate': success_rate,
            'avg_success_duration': avg_success_duration,
            'gripper_object_distance': gripper_object_distance,
            'total_episodes': len(episodes),
            'successful_episodes': len(successful_episodes)
        }
