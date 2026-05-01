import sys
import os
import time
import torch
import tensorboard

# 确保能找到你的rov_gym_env.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from rov_gym_env import ROVGymEnv

from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

class ProgressCallback(BaseCallback):
    def __init__(self, print_freq, verbose=0):
        super().__init__(verbose)
        self.print_freq = print_freq
        self.last_time = time.time()
        self.stop_training = False

    def _on_step(self) -> bool:
        if self.n_calls % self.print_freq == 0:
            now = time.time()
            interval = now - self.last_time
            self.last_time = now
            state = self.locals.get("new_obs", None)
            action = self.locals.get("actions", None)
            reward = self.locals.get("rewards", None)
            # print(f"Step: {self.n_calls}, dT: {interval:.2f}s, State: {state}, Action: {action}, Reward: {reward}", flush=True)
            print(f"Step: {self.n_calls}, Reward: {reward}", flush=True)
        return not self.stop_training

class RLTrainer:
    def __init__(self):
        file_dir = os.path.dirname(os.path.abspath(__file__)) + '/rl_policy/'

        self.num_envs = 12  # 并行环境数量
        self.is_finetune = True  # 是否微调已有模型
        self.model_para_name = "rov_policy_pidreward_step1.zip"
        self.log_dir = file_dir + "logs/"
        self.model_dir = file_dir + "param/"
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        self.model = None
        self.env = None
        self.callback = ProgressCallback(print_freq=10)

    def make_env(self, rank):
        def _init():
            env = ROVGymEnv(port=11311 + rank)
            return Monitor(env)
        return _init    

    def run(self):
        # 创建并行环境
        self.env = SubprocVecEnv([self.make_env(i) for i in range(self.num_envs)])

        policy_kwargs = dict(
            net_arch=[64, 32],   # 隐藏层结构
            activation_fn=torch.nn.ReLU
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=1000 * self.num_envs,  # 每 1000 步保存一次
            save_path=self.model_dir,
            name_prefix="rov_policy_checkpoint"  # 文件名前缀
        )
        
        if not self.is_finetune: # 从头训练
            self.model = TD3("MlpPolicy", self.env, verbose=1, policy_kwargs=policy_kwargs, tensorboard_log=self.log_dir)
            reset_num_timesteps=True
        else:   # 微调
            model_path = self.model_dir + self.model_para_name
            self.model = TD3.load(model_path, env=self.env, verbose=1, tensorboard_log=self.log_dir) 
            self.model.learning_rate = 2e-4
            reset_num_timesteps=False
        
        self.model.learn(total_timesteps=100000 * self.num_envs, callback=[self.callback, checkpoint_callback], reset_num_timesteps=reset_num_timesteps)
        self.model.save(self.model_dir+"rov_policy")
        print("Training complete. Model saved to:", self.model_dir+"rov_policy.zip")

    def eval(self):
        if self.env is None:
            self.env = SubprocVecEnv([self.make_env(0)])
        if self.model is None:
            model_path = self.model_dir + "rov_policy.zip"
            self.model = TD3.load(model_path, env=self.env)
        obs = self.env.reset()
        done = False
        while not done:
            action, _states = self.model.predict(obs, deterministic=True)
            obs, reward, done, info = self.env.step(action)
            if done:
                break
        self.env.close()

    def close(self):
        print("Training interrupted! Saving current model...")
        self.callback.stop_training = True
        self.model.save(self.model_dir+"rov_policy_interrupt")
        print("Model saved to:", self.model_dir+"rov_policy_interrupt.zip")
        self.env.close()

if __name__ == "__main__":
    try:
        trainer = RLTrainer()
        # trainer.run()
        trainer.eval()
    except KeyboardInterrupt:
        print("Training interrupted by user (Ctrl+C). Exiting.")
        trainer.close()
    finally:
        trainer.close()