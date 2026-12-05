"""
搬运指标计算模块
计算搬运任务的成功率、一阶段抓取成功率、搬运成功率和二阶段搬运离目的地距离
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging

from .base import BaseTaskMetrics

logger = logging.getLogger(__name__)


class TransportingMetrics(BaseTaskMetrics):
    """搬运指标计算"""

    def detect_grasp_success(self, data: pd.DataFrame, consecutive_frames: int = 3) -> bool:
        """
        检测是否成功抓取
        
        Args:
            data: 包含抓取数据的 DataFrame
            consecutive_frames: 连续抓取帧数阈值
            
        Returns:
            是否成功抓取
        """
        if data is None or 'is_grasping' not in data.columns:
            return False
        
        # 统计连续抓取帧数
        grasp_values = data['is_grasping'].values
        max_consecutive = 0
        current_consecutive = 0
        
        for value in grasp_values:
            if value == 1 or value == '1' or value is True:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max_consecutive >= consecutive_frames
    
    def calculate_stage1_grasp_rate(self, task_code: str, episodes: List[int],
                                    consecutive_frames: int = 3) -> float:
        """
        计算一阶段抓取成功率
        
        Args:
            task_code: 任务代码
            episodes: episode 列表
            consecutive_frames: 连续抓取帧数阈值
            
        Returns:
            一阶段抓取成功率 (0-1)
        """
        if not episodes:
            return 0.0
        
        grasp_success_count = 0
        
        for ep in episodes:
            data = self.data_loader.load_episode_data(task_code, ep)
            if self.detect_grasp_success(data, consecutive_frames):
                grasp_success_count += 1
        
        return grasp_success_count / len(episodes)
    
    def calculate_transport_success_rate(self, task_code: str, episodes: List[int],
                                         distance_threshold: float = 0.5) -> float:
        """
        计算搬运成功率（dest_distance 存在小于阈值的情况）
        
        Args:
            task_code: 任务代码
            episodes: episode 列表
            distance_threshold: 距离阈值（默认0.5m）
            
        Returns:
            搬运成功率 (0-1)
        """
        if not episodes:
            return 0.0
        
        transport_success_count = 0
        
        for ep in episodes:
            data = self.data_loader.load_episode_data(task_code, ep)
            if data is None or 'dest_distance' not in data.columns:
                continue
            
            # 检查 dest_distance 是否存在小于阈值的情况
            if (data['dest_distance'] < distance_threshold).any():
                transport_success_count += 1
        
        return transport_success_count / len(episodes)
    
    def calculate_stage2_transport_distance(self, task_code: str, episodes: List[int]) -> Dict:
        """
        计算二阶段搬运离目的地距离
        
        Args:
            task_code: 任务代码
            episodes: episode 列表
            
        Returns:
            包含距离统计的字典
        """
        distances = []
        episode_distances = {}
        
        for ep in episodes:
            data = self.data_loader.load_episode_data(task_code, ep)
            if data is None or 'dest_distance' not in data.columns:
                continue
            
            # 取最后一帧的距离（任务结束时的距离）
            final_distance = data['dest_distance'].iloc[-1]
            distances.append(final_distance)
            
            # 同时记录最小距离
            min_distance = data['dest_distance'].min()
            
            episode_distances[ep] = {
                'final': float(final_distance),
                'min': float(min_distance),
                'mean': float(data['dest_distance'].mean()),
                'std': float(data['dest_distance'].std()) if len(data) > 1 else 0.0
            }
        
        if not distances:
            return {
                'mean': None,
                'std': None,
                'min': None,
                'max': None,
                'episode_distances': episode_distances
            }
        
        return {
            'mean': float(np.mean(distances)),
            'std': float(np.std(distances)),
            'min': float(np.min(distances)),
            'max': float(np.max(distances)),
            'episode_distances': episode_distances
        }
    
    def calculate_all_metrics(self, task_code: str, consecutive_frames: int = 3) -> Dict:
        """
        计算任务的所有搬运指标
        
        Args:
            task_code: 任务代码
            consecutive_frames: 连续抓取帧数阈值
            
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
                'stage1_grasp_rate': 0.0,
                'transport_success_rate': 0.0,
                'stage2_transport_distance': {
                    'mean': None, 'std': None, 'min': None, 'max': None, 'episode_distances': {}
                },
                'total_episodes': 0,
                'successful_episodes': 0
            }
        
        # 计算成功率
        success_rate = self.calculate_success_rate(results)
        
        # 获取所有 episode
        episodes = self.data_loader.get_episode_numbers(task_code)
        
        # 获取成功的 episode
        successful_episodes = self.get_successful_episodes(results, episodes)

        # 计算一阶段抓取成功率
        stage1_grasp_rate = self.calculate_stage1_grasp_rate(task_code, episodes, consecutive_frames)
        
        # 计算搬运成功率（dest_distance < 0.5）
        transport_success_rate = self.calculate_transport_success_rate(task_code, episodes)
        
        # 计算二阶段搬运离目的地距离
        stage2_transport_distance = self.calculate_stage2_transport_distance(task_code, episodes)
        
        return {
            'task_code': task_code,
            'success_rate': success_rate,
            'stage1_grasp_rate': stage1_grasp_rate,
            'transport_success_rate': transport_success_rate,
            'stage2_transport_distance': stage2_transport_distance,
            'total_episodes': len(episodes),
            'successful_episodes': len(successful_episodes)
        }
