"""
导航指标计算模块
计算导航任务的成功率和SPL指标
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class NavigationMetrics:
    """导航指标计算"""
    
    def __init__(self, data_loader):
        """
        初始化导航指标计算器
        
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
    
    def calculate_spl(self, task_code: str, episode: int, success: bool) -> Optional[float]:
        """
        计算 SPL (Success weighted by Path Length) 指标
        
        Args:
            task_code: 任务代码
            episode: episode 编号
            success: 是否成功
            
        Returns:
            SPL 值，如果无法计算返回 None
        """
        if not success:
            return 0.0
        
        # 加载轨迹数据
        trajectory = self.data_loader.load_trajectory(task_code, episode)
        if trajectory is None:
            logger.warning(f"无法加载轨迹数据: {task_code}/episode_{episode}")
            return None
        
        # 加载实际路径数据
        data = self.data_loader.load_episode_data(task_code, episode)
        if data is None:
            logger.warning(f"无法加载数据: {task_code}/episode_{episode}")
            return None
        
        # 计算最短路径长度
        shortest_path = self.calculate_shortest_path(trajectory)
        
        # 计算实际路径长度
        actual_path = self.calculate_actual_path(data)
        
        if actual_path == 0:
            logger.warning(f"实际路径长度为0: {task_code}/episode_{episode}")
            return None
        
        # 计算 SPL
        spl = (shortest_path / actual_path) * 1.0  # 成功标志为 1.0
        return min(spl, 1.0)  # SPL 不应超过 1
    
    def calculate_shortest_path(self, trajectory: np.ndarray) -> float:
        """
        计算最短路径长度（从轨迹文件中计算）
        
        Args:
            trajectory: 轨迹点数组 [(x, y, z, yaw), ...]
            
        Returns:
            最短路径长度
        """
        if len(trajectory) < 2:
            return 0.0
        
        total_distance = 0.0
        for i in range(len(trajectory) - 1):
            p1 = np.array(trajectory[i][:3])  # 取 x, y, z
            p2 = np.array(trajectory[i + 1][:3])
            distance = np.linalg.norm(p2 - p1)
            total_distance += distance
        
        return total_distance
    
    def calculate_actual_path(self, data: pd.DataFrame) -> float:
        """
        计算实际路径长度（从 ROV 位置数据计算）
        
        Args:
            data: 包含 ROV 位置数据的 DataFrame
            
        Returns:
            实际路径长度
        """
        if len(data) < 2:
            return 0.0
        
        # 检查必需的列
        required_cols = ['rov_x', 'rov_y', 'rov_z']
        if not all(col in data.columns for col in required_cols):
            logger.warning(f"数据中缺少必需的列: {required_cols}")
            return 0.0
        
        total_distance = 0.0
        for i in range(len(data) - 1):
            p1 = data.iloc[i][['rov_x', 'rov_y', 'rov_z']].values
            p2 = data.iloc[i + 1][['rov_x', 'rov_y', 'rov_z']].values
            distance = np.linalg.norm(p2 - p1)
            total_distance += distance
        
        return total_distance
    
    def calculate_all_metrics(self, task_code: str) -> Dict:
        """
        计算任务的所有导航指标
        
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
                'spl_mean': None,
                'spl_std': None,
                'spl_values': [],
                'total_episodes': 0,
                'successful_episodes': 0
            }
        
        # 计算成功率
        success_rate = self.calculate_success_rate(results)
        
        # 获取所有 episode
        episodes = self.data_loader.get_episode_numbers(task_code)
        
        # 计算 SPL 值
        spl_values = []
        successful_episodes = 0
        
        for ep in episodes:
            # 检查该 episode 是否成功
            ep_result = results[results['episode'] == ep]
            if len(ep_result) > 0:
                success = ep_result.iloc[0].get('success', False)
                if isinstance(success, str):
                    success = 'success' in success.lower()
            else:
                success = False
            
            if success:
                successful_episodes += 1
                spl = self.calculate_spl(task_code, ep, True)
                if spl is not None:
                    spl_values.append(spl)
        
        # 计算 SPL 统计
        spl_mean = np.mean(spl_values) if spl_values else None
        spl_std = np.std(spl_values) if spl_values else None
        
        return {
            'task_code': task_code,
            'success_rate': success_rate,
            'spl_mean': spl_mean,
            'spl_std': spl_std,
            'spl_values': spl_values,
            'total_episodes': len(episodes),
            'successful_episodes': successful_episodes
        }
