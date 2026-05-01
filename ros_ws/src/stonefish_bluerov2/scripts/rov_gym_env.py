import gymnasium as gym
import numpy as np
from gymnasium import spaces
import rospy
from geometry_msgs.msg import Pose
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion, quaternion_matrix

import subprocess
import os
import signal
import rospkg

class ROVGymEnv(gym.Env):
    def __init__(self, port=11311):
        super().__init__()
        # 设置环境变量
        os.environ['ROS_MASTER_URI'] = f"http://localhost:{port}"
        # 状态空间：6维误差（xyz+rpy），6维加速度
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32)
        # 动作空间：6轴力，范围[-1, 1]（归一化）
        self.action_space = spaces.Box(low=-1, high=1, shape=(6,), dtype=np.float32)

        # 启动roscore
        self.proc = None
        self.ros_core = subprocess.Popen(['roscore', '-p', str(port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=os.setsid)
        rospy.sleep(0.5)  # 等待roscore启动

        # ROS初始化
        rospy.init_node("rov_gym_env", anonymous=True)
        self.pub_pwm = rospy.Publisher('/bluerov2/setpoint/pwm', Float64MultiArray, queue_size=1)
        self.pub_target = rospy.Publisher('/bluerov2/target_pose', Pose, queue_size=1)
        rospy.Subscriber('/bluerov2/odometry', Odometry, self.odom_callback)
        rospy.Subscriber("/bluerov2/imu", Imu, self.imu_callback)
        self.current_xyz = np.zeros(3)
        self.current_rpy = np.zeros(3)
        self.acceleration = np.zeros(6)
        self.target_xyz = np.zeros(3)
        self.target_rpy = np.zeros(3)
        self.current_orientation = None
        self.error = np.zeros(6)
        self._obs_ready = False

        # PID参数
        self.kp_xyz = np.array([2.5, 2.5, 1.0])
        self.ki_xyz = np.array([0.4, 0.4, 0.05])
        self.kd_xyz = np.array([3.0, 3.0, 2.0])
        self.kp_rpy = np.array([3.0, 3.0, 2.5])
        self.ki_rpy = np.array([0.2, 0.5, 0.0])
        self.kd_rpy = np.array([0.3, 0.3, 0.0])

        self.max_xyz_integral = np.array([2.0, 2.0, 2.0])
        self.max_rpy_integral = np.array([1.0, 1.5, 1.0])

        self.prev_error_xyz = np.zeros(3)
        self.prev_error_rpy = np.zeros(3)
        self.integral_xyz = np.zeros(3)
        self.integral_rpy = np.zeros(3)
        self.last_time = rospy.Time.now()

        self.pid_action = np.zeros(6)

        # 等待ROS话题准备好
        rospy.sleep(0.5)

    def odom_callback(self, msg):
        self.current_xyz[0] = msg.pose.pose.position.x
        self.current_xyz[1] = msg.pose.pose.position.y
        self.current_xyz[2] = msg.pose.pose.position.z
        self.current_orientation = msg.pose.pose.orientation
        orientation_list = [self.current_orientation.x, self.current_orientation.y, self.current_orientation.z, self.current_orientation.w]
        roll, pitch, yaw = euler_from_quaternion(orientation_list)
        self.current_rpy[:] = [roll, pitch, yaw]
        # 计算误差
        error_xyz = self.target_xyz - self.current_xyz
        error_rpy = self.target_rpy - self.current_rpy
        error_rpy[2] = (error_rpy[2] + np.pi) % (2 * np.pi) - np.pi
        # === 坐标变换：世界误差 -> 本体误差 ===
        rot_mat = quaternion_matrix(orientation_list)[:3, :3]
        body_error_xyz = np.dot(rot_mat.T, error_xyz)  # 世界误差转本体误差
        self.error[:3] = body_error_xyz
        self.error[3:] = error_rpy
        self._obs_ready = True

    def imu_callback(self, msg):
        self.acceleration[0] = msg.linear_acceleration.x
        self.acceleration[1] = msg.linear_acceleration.y
        self.acceleration[2] = msg.linear_acceleration.z
        self.acceleration[3] = msg.linear_acceleration.x
        self.acceleration[4] = msg.linear_acceleration.y
        self.acceleration[5] = msg.linear_acceleration.z

    def set_target(self, xyz, rpy):
        pose = Pose()
        pose.position.x = xyz[0]
        pose.position.y = xyz[1]
        pose.position.z = xyz[2]
        from tf.transformations import quaternion_from_euler
        q = quaternion_from_euler(rpy[0], rpy[1], rpy[2])
        pose.orientation.x = q[0]
        pose.orientation.y = q[1]
        pose.orientation.z = q[2]
        pose.orientation.w = q[3]
        self.target_xyz = np.array(xyz)
        self.target_rpy = np.array(rpy)
        self.pub_target.publish(pose)

    def pid_policy(self, error, dt):
        body_error_xyz = error[:3]
        error_rpy = error[3:]

        # 积分项
        self.integral_xyz += body_error_xyz * dt
        self.integral_rpy += error_rpy * dt
        # 如果积分饱和则控制台输出提升
        if np.any(np.abs(self.integral_xyz) >= self.max_xyz_integral):
            # rospy.logwarn("XYZ Integral term saturated.")
            self.integral_xyz = np.clip(self.integral_xyz, -self.max_xyz_integral, self.max_xyz_integral)
        if np.any(np.abs(self.integral_rpy) >= self.max_rpy_integral):
            # rospy.logwarn("RPY Integral term saturated.")
            self.integral_rpy = np.clip(self.integral_rpy, -self.max_rpy_integral, self.max_rpy_integral)

        # 微分项
        error_rate_xyz = (body_error_xyz - self.prev_error_xyz) / dt
        error_rate_rpy = (error_rpy - self.prev_error_rpy) / dt

        # PID控制
        thrust_xyz = (self.kp_xyz * body_error_xyz +
                      self.ki_xyz * self.integral_xyz +
                      self.kd_xyz * error_rate_xyz)
        thrust_rpy = (self.kp_rpy * error_rpy +
                      self.ki_rpy * self.integral_rpy +
                      self.kd_rpy * error_rate_rpy)

        self.prev_error_xyz = body_error_xyz
        self.prev_error_rpy = error_rpy

        return np.concatenate([thrust_xyz, thrust_rpy])

    def sixdof_thrust_to_pwm(self, thrust_xyz, thrust_rpy):
        pwm_norm = [0] * 8
        # 水平面分配（x, y, yaw）
        pwm_norm[0] -= thrust_xyz[0]  # x
        pwm_norm[1] -= thrust_xyz[0]
        pwm_norm[2] += thrust_xyz[0]
        pwm_norm[3] += thrust_xyz[0]

        pwm_norm[0] += thrust_xyz[1]  # y
        pwm_norm[2] += thrust_xyz[1]
        pwm_norm[1] -= thrust_xyz[1]
        pwm_norm[3] -= thrust_xyz[1]

        pwm_norm[0] += thrust_rpy[2]  # yaw
        pwm_norm[1] -= thrust_rpy[2]
        pwm_norm[2] -= thrust_rpy[2]
        pwm_norm[3] += thrust_rpy[2]

        # 垂直分配（z, roll, pitch）
        pwm_norm[4] += thrust_xyz[2]  # z
        pwm_norm[5] += thrust_xyz[2]
        pwm_norm[6] += thrust_xyz[2]
        pwm_norm[7] += thrust_xyz[2]

        pwm_norm[4] += thrust_rpy[0]  # roll
        pwm_norm[5] -= thrust_rpy[0]
        pwm_norm[6] += thrust_rpy[0]
        pwm_norm[7] -= thrust_rpy[0]

        pwm_norm[4] -= thrust_rpy[1]  # pitch
        pwm_norm[5] -= thrust_rpy[1]
        pwm_norm[6] += thrust_rpy[1]
        pwm_norm[7] += thrust_rpy[1]

        # rospy.loginfo(f"Thrust to PWM mapping: {pwm_norm}")
        for i in range(8):
            pwm_norm[i] = max(-1, min(1, pwm_norm[i]))
        return pwm_norm

    def step(self, action):
        # 1. 发送动作并等待仿真推进
        thrust_xyz, thrust_rpy = action[:3], action[3:]
        pwm_msg = Float64MultiArray()
        pwm_norm = self.sixdof_thrust_to_pwm(thrust_xyz, thrust_rpy)
        pwm_msg.data = pwm_norm
        self.pub_pwm.publish(pwm_msg)
        rospy.sleep(0.1)

        # 2. 获取状态
        obs = np.concatenate([self.error.flatten(), self.acceleration.flatten()])

        # 3. 判断是否结束
        pos_err = np.sqrt(np.linalg.norm(obs[:3]))
        pos_err_pre = np.sqrt(np.linalg.norm(self.prev_error_xyz))
        att_err = np.sqrt(np.linalg.norm(obs[3:6]))
        att_err_pre = np.sqrt(np.linalg.norm(self.prev_error_rpy))
        terminated = pos_err < 0.02 and att_err < 0.02
        truncated = self.step_count > 400   # 超过n步则终止
        self.step_count += 1

        # 4. 计算奖励
        # reward = -np.linalg.norm(action - self.pid_action)   # 预训练奖励
        reward = -(pos_err + att_err) - 0.01 * np.linalg.norm(action - self.pid_action)  # 微调奖励
        reward -= 0.001 * np.sqrt(np.linalg.norm(obs[6:]))

        if terminated:
            reward += 50.0

        if terminated or truncated:
            rospy.loginfo(f"Position error: {pos_err:.4f}, Attitude error: {att_err:.4f}")
            self.close_env()

        # 更新PID基准信号
        current_time = rospy.Time.now()
        dt = (current_time - self.last_time).to_sec()
        if dt <= 0 or dt > 0.5:
            dt = 0.1
        self.last_time = current_time
        self.pid_action = self.pid_policy(self.error, dt)

        info = {
            "pos_err": pos_err,
            "att_err": att_err,
            "rl_action": action,
        }
        return obs, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        print("Environment resetting...")
        self.start_env()
        super().reset(seed=seed)
        self.step_count = 0
        # 随机目标
        pos_bound = 1.0
        rp_bound = 0.0
        xyz = np.random.uniform([-pos_bound, -pos_bound, 9], [pos_bound, pos_bound, 11])
        rpy = np.random.uniform([-rp_bound, -rp_bound, -np.pi], [rp_bound, rp_bound, np.pi])
        self.set_target(xyz, rpy)
        # 等待观测更新
        for _ in range(20):
            if self._obs_ready:
                break
            rospy.sleep(0.1)
        # print("Reset success. New target set to:", xyz, rpy)

        obs = np.concatenate([self.error.flatten(), self.acceleration.flatten()])

        return obs, {}
    
    def close(self):
        self.close_env()
        if self.ros_core is not None:
            print("[INFO] 正在关闭 roscore...")
            os.killpg(os.getpgid(self.ros_core.pid), signal.SIGINT)  # 终止 roscore 的进程组
            self.ros_core.wait()
            self.ros_core = None
            print("[INFO] roscore 已关闭。")
    
    def start_env(self):
        stonefish_bluerov2_packdir = rospkg.RosPack().get_path('stonefish_bluerov2')
        launch_file = stonefish_bluerov2_packdir + "/launch/rl_env.launch"
        try:
            # 创建子进程，shell=False 保证安全，输出内容到后台
            self.proc = subprocess.Popen(['roslaunch', launch_file],
                                         preexec_fn=os.setsid,
                                         stdout=subprocess.DEVNULL,
                                         stderr=subprocess.STDOUT)
            rospy.sleep(7)
        except KeyboardInterrupt:
            self.close_env()

    def close_env(self):
        try:
            if self.proc is not None:
                print("[INFO] 正在关闭仿真环境...")
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
                self.proc.wait()
                self.proc = None
                print("[INFO] 仿真环境已关闭。")
        except Exception as e:
            print(f"[ERROR] 关闭仿真环境时出错: {e}")
            