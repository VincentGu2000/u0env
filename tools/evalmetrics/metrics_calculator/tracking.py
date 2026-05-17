"""
跟踪指标计算模块
计算跟踪任务的成功率和成功情况下的平均跟踪距离
"""

import numpy as np
import pandas as pd
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class TrackingMetrics:
    """跟踪指标计算"""
    
    def __init__(self, data_loader):
        """
        初始化跟踪指标计算器
        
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
    
    def calculate_avg_tracking_distance(self, task_code: str,
                                         successful_episodes: List[int]) -> Dict:
        """
        计算成功情况下的平均跟踪距离
        
        对于每个成功的 episode，计算其 distance 列的均值作为该 episode 的平均跟踪距离，
        然后统计所有成功 episode 的平均跟踪距离。
        
        Args:
            task_code: 任务代码
            successful_episodes: 成功的 episode 列表
            
        Returns:
            包含平均跟踪距离统计的字典
        """
        episode_avg_distances = []
        
        for ep in successful_episodes:
            data = self.data_loader.load_episode_data(task_code, ep)
            if data is None or 'distance' not in data.columns:
                continue
            
            distances = data['distance'].dropna().values
            if len(distances) > 0:
                episode_avg_distances.append(float(np.mean(distances)))
        
        if not episode_avg_distances:
            return {
                'mean': None,
                'std': None,
                'min': None,
                'max': None,
                'values': []
            }
        
        return {
            'mean': float(np.mean(episode_avg_distances)),
            'std': float(np.std(episode_avg_distances)),
            'min': float(np.min(episode_avg_distances)),
            'max': float(np.max(episode_avg_distances)),
            'values': episode_avg_distances
        }
    
    def calculate_all_metrics(self, task_code: str) -> Dict:
        """
        计算任务的所有跟踪指标
        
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
                'avg_tracking_distance': {
                    'mean': None, 'std': None, 'min': None, 'max': None, 'values': []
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
        
        # 计算成功情况下的平均跟踪距离
        avg_tracking_distance = self.calculate_avg_tracking_distance(
            task_code, successful_episodes
        )
        
        return {
            'task_code': task_code,
            'success_rate': success_rate,
            'avg_tracking_distance': avg_tracking_distance,
            'total_episodes': len(episodes),
            'successful_episodes': len(successful_episodes)
        }
