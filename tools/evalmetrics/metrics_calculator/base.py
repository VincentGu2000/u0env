"""
指标计算基类
各任务指标计算器的公共逻辑：成功率计算与成功 episode 提取
（原四任务模块中逐字节相同的副本，抽取为单一实现）
"""

import pandas as pd
from typing import List
import logging

logger = logging.getLogger(__name__)


class BaseTaskMetrics:
    """任务指标计算基类"""

    def __init__(self, data_loader):
        """
        初始化指标计算器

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

    def get_successful_episodes(self, results: pd.DataFrame,
                                episodes: List[int]) -> List[int]:
        """
        从 results 中提取成功的 episode 列表

        Args:
            results: 包含结果数据的 DataFrame
            episodes: 全部 episode 列表

        Returns:
            成功的 episode 编号列表
        """
        successful_episodes = []
        for ep in episodes:
            ep_result = results[results['episode'] == ep]
            if len(ep_result) > 0:
                success = ep_result.iloc[0].get('success', False)
                if isinstance(success, str):
                    success = 'success' in success.lower()
                if success:
                    successful_episodes.append(ep)
        return successful_episodes
