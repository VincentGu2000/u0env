"""
数据加载模块
负责读取评估数据文件
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """数据加载器，负责读取评估数据"""
    
    def __init__(self, eval_dir: str = "./dataset/eval"):
        """
        初始化数据加载器
        
        Args:
            eval_dir: 评估数据根目录
        """
        self.eval_dir = Path(eval_dir)
        if not self.eval_dir.exists():
            raise FileNotFoundError(f"评估数据目录不存在: {eval_dir}")
    
    # 排除的非任务目录名
    EXCLUDE_DIRS = {'metrics', 'plt_image', '__pycache__'}
    
    def get_available_tasks(self) -> List[str]:
        """
        获取所有可用的任务代码
        
        Returns:
            任务代码列表
        """
        tasks = []
        for item in self.eval_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.') and item.name not in self.EXCLUDE_DIRS:
                # 还需检查是否包含 results.csv 或 logs/ 目录，以确认是有效任务
                has_results = (item / "results.csv").exists()
                has_logs = (item / "logs").is_dir()
                if has_results or has_logs:
                    tasks.append(item.name)
        return sorted(tasks)
    
    def load_results(self, task_code: str) -> pd.DataFrame:
        """
        加载 results.csv
        
        Args:
            task_code: 任务代码
            
        Returns:
            包含结果数据的 DataFrame
        """
        results_path = self.eval_dir / task_code / "results.csv"
        
        if not results_path.exists():
            logger.warning(f"结果文件不存在: {results_path}")
            return pd.DataFrame(columns=['episode', 'result'])
        
        try:
            # results.csv 实际格式: episode,result,duration (header只有2列，数据有3列)
            # 使用 names 参数强制指定列名，header=None 跳过header行
            df = pd.read_csv(results_path, header=0, names=['episode', 'result', 'duration'])
            # 解析 result 字段，值为 "success" 或 "timeout"
            df['status'] = df['result'].apply(lambda x: str(x).strip().lower() if pd.notna(x) else '')
            df['success'] = df['status'] == 'success'
            return df
        except Exception as e:
            logger.error(f"加载结果文件失败: {e}")
            return pd.DataFrame(columns=['episode', 'result', 'duration', 'status', 'success'])
    
    def load_episode_data(self, task_code: str, episode: int) -> Optional[pd.DataFrame]:
        """
        加载 episode_X_data.csv
        
        Args:
            task_code: 任务代码
            episode: episode 编号
            
        Returns:
            包含 episode 数据的 DataFrame，如果文件不存在返回 None
        """
        data_path = self.eval_dir / task_code / "logs" / f"episode_{episode}_data.csv"
        
        if not data_path.exists():
            logger.warning(f"数据文件不存在: {data_path}")
            return None
        
        try:
            df = pd.read_csv(data_path)
            # 解析时间戳
            if 'time' in df.columns:
                df['timestamp'] = pd.to_datetime(df['time'])
            return df
        except Exception as e:
            logger.error(f"加载数据文件失败: {e}")
            return None
    
    def load_trajectory(self, task_code: str, episode: int) -> Optional[np.ndarray]:
        """
        加载 episode_X_traj.npy
        
        Args:
            task_code: 任务代码
            episode: episode 编号
            
        Returns:
            包含轨迹数据的 numpy 数组，如果文件不存在返回 None
        """
        traj_path = self.eval_dir / task_code / "logs" / f"episode_{episode}_traj.npy"
        
        if not traj_path.exists():
            logger.warning(f"轨迹文件不存在: {traj_path}")
            return None
        
        try:
            traj = np.load(traj_path, allow_pickle=True)
            return traj
        except Exception as e:
            logger.error(f"加载轨迹文件失败: {e}")
            return None
    
    def load_destination(self, task_code: str, episode: int) -> Optional[Tuple[float, float, float, float]]:
        """
        加载 episode_X_desti.npy
        
        Args:
            task_code: 任务代码
            episode: episode 编号
            
        Returns:
            目标位置 (x, y, z, yaw)，如果文件不存在返回 None
        """
        desti_path = self.eval_dir / task_code / "logs" / f"episode_{episode}_desti.npy"
        
        if not desti_path.exists():
            logger.warning(f"目标文件不存在: {desti_path}")
            return None
        
        try:
            desti = np.load(desti_path, allow_pickle=True)
            return tuple(desti)
        except Exception as e:
            logger.error(f"加载目标文件失败: {e}")
            return None
    
    def get_episode_numbers(self, task_code: str) -> List[int]:
        """
        获取任务的所有 episode 编号
        
        Args:
            task_code: 任务代码
            
        Returns:
            episode 编号列表
        """
        logs_dir = self.eval_dir / task_code / "logs"
        if not logs_dir.exists():
            return []
        
        episodes = []
        for file in logs_dir.glob("episode_*_data.csv"):
            # 从文件名提取 episode 编号
            parts = file.stem.split('_')
            if len(parts) >= 2:
                try:
                    ep_num = int(parts[1])
                    episodes.append(ep_num)
                except ValueError:
                    continue
        
        return sorted(episodes)
    
    def check_data_completeness(self, task_code: str, episode: int) -> dict:
        """
        检查 episode 数据的完整性
        
        Args:
            task_code: 任务代码
            episode: episode 编号
            
        Returns:
            数据完整性检查结果字典
        """
        completeness = {
            'results_csv': False,
            'data_csv': False,
            'traj_npy': False,
            'desti_npy': False
        }
        
        results_path = self.eval_dir / task_code / "results.csv"
        completeness['results_csv'] = results_path.exists()
        
        data_path = self.eval_dir / task_code / "logs" / f"episode_{episode}_data.csv"
        completeness['data_csv'] = data_path.exists()
        
        traj_path = self.eval_dir / task_code / "logs" / f"episode_{episode}_traj.npy"
        completeness['traj_npy'] = traj_path.exists()
        
        desti_path = self.eval_dir / task_code / "logs" / f"episode_{episode}_desti.npy"
        completeness['desti_npy'] = desti_path.exists()
        
        return completeness
