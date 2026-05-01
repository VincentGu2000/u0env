"""
跟踪指标计算模块
计算跟踪任务的成功率
"""

import pandas as pd
from typing import Dict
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
        
        return {
            'task_code': task_code,
            'success_rate': success_rate,
            'total_episodes': len(episodes),
            'successful_episodes': len(successful_episodes)
        }
