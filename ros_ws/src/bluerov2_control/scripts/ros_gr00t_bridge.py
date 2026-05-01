#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS ↔ GR00T Bridge
桥接 ROS 话题与 GR00T 推理服务
- 订阅传感器数据与任务描述，构建观测字典
- 调用 GR00T 推理服务获取动作
- 发布ROV PWM 和 机械臂关节角
rosrun bluerov2_control ros_gr00t_bridge.py _host:=0.0.0.0 _port:=8000 _mode:=pwm
    host → GR00T 推理服务端的 IP
    port → 服务端 HTTP 端口
    mode → 控制模式，支持：
    pwm → 输出 /bluerov2/setpoint/pwm
    target → 输出 /bluerov2/target_pose
    
修改指令
rostopic pub /task_description std_msgs/String "Pick up the red cylinder."
"""

import rospy
import numpy as np
if not hasattr(np, "float"):
    np.float = float
from cv_bridge import CvBridge
import sys, os, time
import cv2
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, JointState, FluidPressure, Range
from std_msgs.msg import Float64MultiArray, String
from stonefish_ros.msg import DVL
from geometry_msgs.msg import Pose, PoseStamped
from scipy.spatial.transform import Rotation as R

# HTTP 客户端相关导入
import json_numpy
import requests
json_numpy.patch()

class ROSGr00tBridge:
    def __init__(self):
        rospy.init_node("ros_gr00t_bridge", anonymous=True)

        # 参数
        host = rospy.get_param("~host", "0.0.0.0")
        port = rospy.get_param("~port", 8000)
        self.server_url = f"http://{host}:{port}/act"
        rospy.loginfo(f"[Bridge] Connecting to {self.server_url}")

        self.mode = rospy.get_param("~mode", "pwm")  # "pwm" 或 "target"
        self.inference_rate = 12.0
        self.action_horizon = 16

        # obs
        self.obs = {
            "video.ego": None,
            "video.wrist": None,
            "state.joint_pos": np.zeros((1, 5), dtype=np.float32),
            "state.pwm": np.zeros((1, 8), dtype=np.float32),   #初始化为零
            "state.joint_v": np.zeros((1, 5), dtype=np.float32),
            "state.dvl_v": None,
            "state.imu_av": None,
            "state.imu_la": None,
            "state.pressure": None,
            "state.dvl_h": None,
            "annotation.human.action.task_description": None,
            # "target_pos.target_pos": np.zeros((1, 6), dtype=np.float32)
        }

        # self.obs["state.pwm"] = np.array([[-0.2314196228981018,
        #                                     -0.128255695104599,
        #                                     0.1299007087945938,
        #                                     0.251051127910614,
        #                                     -0.03340500593185425,
        #                                     -0.0051801479421556,
        #                                     0.01402554102241993,
        #                                     0.042205531150102615]])

        # action
        self.world_target_pos = None
        self.world_target_ori = None
        self.world_ego_pos = None
        self.world_ego_ori = None
        # 存储过去n步的 pwm 历史值用于平滑
        n_steps = 5
        self.pwm_cache = [np.zeros((8,), dtype=np.float32) for _ in range(n_steps)]

        # 发布器
        self.pub_pwm = rospy.Publisher("/bluerov2/setpoint/pwm", Float64MultiArray, queue_size=10)
        self.pub_joint_cmd = rospy.Publisher("/joint_cmd", Float64MultiArray, queue_size=10)
        self.pub_target = rospy.Publisher("/bluerov2/target_pose", Pose, queue_size=10)
        self.collect_instruction = rospy.Publisher("/collect_instruction", String, queue_size=1)

        # 订阅器
        self.left_img = None
        self.right_img = None
        self.hand_img = None
        self.cvbridge = CvBridge()
        rospy.Subscriber("/bluerov2/left/image_color", Image, self.left_image_callback)
        rospy.Subscriber("/bluerov2/right/image_color", Image, self.right_image_callback)
        rospy.Subscriber("/bluerov2/hand/image_color", Image, self.hand_image_callback)
        rospy.Subscriber("/joint_states", JointState, self.joint_callback)             
        rospy.Subscriber("/bluerov2/imu", Imu, self.imu_callback)               
        rospy.Subscriber("/bluerov2/pressure", FluidPressure, self.pressure_callback)       
        rospy.Subscriber("/bluerov2/dvl_sim", DVL, self.dvl_callback)  
        rospy.Subscriber("/task_description", String, self.task_callback)
        rospy.loginfo(f"[Bridge] 启动成功")
        rospy.sleep(3.0)
        self.run()

    # ---------- Callbacks ----------
    def left_image_callback(self, msg):
        try:
            cv_img = self.cvbridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            resized = cv2.resize(cv_img, (320, 240), interpolation=cv2.INTER_LINEAR)
            self.left_img = resized
            self.update_views()
        except Exception as e:
            rospy.logwarn(f"[Bridge] left_image_callback error: {e}")

    def right_image_callback(self, msg):
        try:
            cv_img = self.cvbridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            resized = cv2.resize(cv_img, (320, 240), interpolation=cv2.INTER_LINEAR)
            self.right_img = resized
            self.update_views()
        except Exception as e:
            rospy.logwarn(f"[Bridge] right_image_callback error: {e}")

    def hand_image_callback(self, msg):
        try:
            cv_img = self.cvbridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            resized = cv2.resize(cv_img, (320, 240), interpolation=cv2.INTER_LINEAR)
            self.hand_img = resized
            self.update_views()
        except Exception as e:
            rospy.logwarn(f"[Bridge] hand_image_callback error: {e}")

    def update_views(self):
        """更新所有视角图像"""
        # ego_view: right相机（主视角）
        if self.right_img is not None:
            self.obs["video.ego"] = self.right_img[np.newaxis, ...]
        
        # wrist_view: hand相机（末端视角）
        if self.hand_img is not None:
            self.obs["video.wrist"] = self.hand_img[np.newaxis, ...]

    def joint_callback(self, msg):
        self.obs["state.joint_pos"] = np.array(msg.position[:5], dtype=np.float32).reshape(1, -1)
        self.obs["state.joint_v"] = np.array(msg.velocity[:5], dtype=np.float32).reshape(1, -1)

    def imu_callback(self, msg):
        self.obs["state.imu_av"] = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], dtype=np.float32).reshape(1, -1)
        self.obs["state.imu_la"] = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z], dtype=np.float32).reshape(1, -1)

    def pressure_callback(self, msg):
        self.obs["state.pressure"] = np.array([[msg.fluid_pressure / 10000.0]], dtype=np.float32)

    def dvl_callback(self, msg: DVL):
        self.obs["state.dvl_v"] = np.array(
            [msg.velocity.x, msg.velocity.y, msg.velocity.z], dtype=np.float32).reshape(1, -1)
        self.obs["state.dvl_h"] = np.array([[msg.altitude]], dtype=np.float32)

    def task_callback(self, msg):
        if self.obs["annotation.human.action.task_description"] != [str(msg.data)]:
            self.obs["annotation.human.action.task_description"] = [str(msg.data)]
            self.collect_instruction.publish(f"{msg.data}")
            rospy.loginfo(f"[Bridge] 更新任务描述: {msg.data}")

    def run(self):
        rate = rospy.Rate(self.inference_rate)
        while not rospy.is_shutdown():
            time_start = time.time()
            action = self.try_inference()
            if action is not None:
                # self.pwm_init()
                # rospy.loginfo(f"[Bridge] 推理成功")
                for i in range(self.action_horizon):
                    self.step(action, i)
                    rate.sleep()
                # rospy.loginfo('---------------------------------')
                rospy.loginfo(f"[Bridge] 执行 {self.action_horizon} 步成功，用时：{time.time() - time_start:.2f} seconds")

    def pwm_init(self):
        pwm_cmd = self.obs["state.pwm"]
        pwm_cmd = pwm_cmd.astype(np.float64).flatten()
        self.pub_pwm.publish(Float64MultiArray(data=pwm_cmd.tolist()))

    # ---------- Inference ----------
    def try_inference(self):
        missing = [k for k, v in self.obs.items() 
                if v is None and k != "target_pos.target_pos"]
        if missing:
            rospy.logwarn_throttle(5, f"[Bridge] 等待观测数据，缺少: {missing}")
            return
        # # 查看obs数据格式
        # for k, v in self.obs.items():
        #     if v is not None:
        #         rospy.loginfo(f"{k}: shape={np.shape(v)}, dtype={getattr(v, 'dtype', type(v))}")

        try:
            response = requests.post(self.server_url, json={"observation": self.obs})
            response.raise_for_status()
            result = response.json()
            
            # HTTP 服务返回格式: [action_dict, extras_dict]
            if isinstance(result, (list, tuple)) and len(result) >= 1:
                action = result[0]  # action 包含 'action.pwm' 和 'action.joint_pos'
            else:
                action = result
            return action

        except requests.exceptions.RequestException as e:
            rospy.logerr(f"[Bridge] HTTP 请求失败: {e}")
            return None
        except Exception as e:
            rospy.logerr(f"[Bridge] 解析响应失败: {e}")
            return None

    def step(self, action, step):
        # for key, val in action.items():
            # rospy.loginfo(f"{key} -> shape {val.shape}, {val[step]}")

        if self.mode == "pwm" and "action.pwm" in action:
            pwm_cmd = action["action.pwm"][step]

            # ---------- PWM 平滑 ----------
            alpha = 0.8
            self.pwm_cache.pop(0)
            self.pwm_cache.append(pwm_cmd)
            smoothed_pwm = np.mean(self.pwm_cache, axis=0)
            pwm_cmd = alpha * pwm_cmd + (1 - alpha) * smoothed_pwm

            # ---------- PWM 截断到（-1，1） ----------
            clipped_pwm = []
            for i, val in enumerate(pwm_cmd):
                clipped_val = np.clip(val, -1.0, 1.0)
                clipped_pwm.append(clipped_val)
            pwm_cmd = np.array(clipped_pwm, dtype=np.float32)

            self.pub_pwm.publish(Float64MultiArray(data=pwm_cmd.tolist()))
            self.obs["state.pwm"] = pwm_cmd.reshape(1, -1)
            # rospy.loginfo(f"[Bridge] 发布 PWM: {pwm_cmd}")

        if "action.joint_pos" in action:
            joint_cmd = action["action.joint_pos"][step]
            self.pub_joint_cmd.publish(Float64MultiArray(data=joint_cmd.tolist()))
            # rospy.loginfo(f"[Bridge] 发布 joint_cmd: {joint_cmd}")

        # if self.mode == "target" and "target_pos.target_pos" in extras:
        #     rospy.loginfo(f"[Bridge] 发布 target_pos: {extras['target_pos.target_pos']}")



if __name__ == "__main__":
    try:
        bridge = ROSGr00tBridge()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass


