#!/usr/bin/env python3
# coding=utf-8

import rospy
import numpy as np
import tf
import enum
import random
import os
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from sensor_msgs.msg import JointState
from tf.transformations import quaternion_from_euler, euler_from_quaternion

class FollowStage(enum.Enum):
    INIT = "初始状态"
    HOMING = "返回"
    SUCCESS = "任务成功"


class ArmGripperStateMachine:
    def __init__(self):
        rospy.init_node('traj_follow', anonymous=True)

        rospy.Subscriber('/bluerov2/odometry', Odometry, self.rov_odom_callback)
        self.rov_pose_pub = rospy.Publisher("/bluerov2/target_pose", Pose, queue_size=1)

        self.state = FollowStage.INIT
        self.axis_a_pos = 0.0
        self.axis_a_effort = 0.0
        self.effort_threshold = 5
        self.rate = rospy.Rate(2)

        self.rov_pos = Pose()
        self.rov_init_pose = Pose()

        # 订阅自然语言指令
        rospy.Subscriber("/collect_instruction", String, self.instruction_callback)
        self.collect_instruction = rospy.Publisher("/collect_instruction", String, queue_size=1)

        # 订阅数据采集器就绪信号
        self.pending_instruction = None
        rospy.Subscriber("/data_collector_ready", String, self.ready_callback)

        rospy.loginfo("AutoController 已启动，等待自然语言指令...")

        # --- 读取路径文件 traj_path.npy ---
        try:
            # 尝试从 ROS 参数获取 data_path
            data_path = rospy.get_param("~data_path", "")
            if data_path:
                # data_path 格式: "task_code/episodeX"，如 "pick_pipe0_shallow/episode0"
                task_code, episode_name = data_path.split("/", 1)
                ep_match = re.search(r'\d+', episode_name)
                ep_num = ep_match.group() if ep_match else "0"
                # 构建读取路径
                project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
                log_dir = os.path.join(project_root, "dataset", "origin", task_code, "logs")
                save_path = os.path.join(log_dir, f"episode_{ep_num}_traj.npy")
            else:
                # 兼容旧方式，从当前目录读取
                save_path = os.path.join(os.path.dirname(__file__), "traj_path.npy")
            
            path_array = np.load(save_path, allow_pickle=True)
            self.path_list = path_array.tolist()  # 转成 list[(x,y,z,yaw), ...]
            rospy.loginfo(f"[INFO] 已加载 A* 路径，共 {len(self.path_list)} 个点")
        except Exception as e:
            rospy.logerr(f"[ERROR] 加载路径文件失败: {e}")
            self.path_list = []


    def ready_callback(self, msg):
        """当数据采集器就绪时启动状态机"""
        if msg.data == "start" and self.pending_instruction is not None:
            instruction = self.pending_instruction
            self.pending_instruction = None
            rospy.loginfo(f"[AutoController] 数据采集器就绪，启动状态机，指令: {instruction}")
            self.start_time = rospy.Time.now()
            self.run()

    def instruction_callback(self, msg):
        instruction = msg.data.strip()
        rospy.loginfo(f"[AutoController] 收到指令: {instruction}")

        if instruction.lower() == "exit":
            rospy.signal_shutdown("收到退出指令，关闭自动控制节点。")
            return
        elif instruction.lower() == "stop":
            rospy.loginfo("收到 stop 指令，自动控制暂停。")
            return
        elif instruction.lower() == "success":
            rospy.loginfo("收到 success 指令，自动控制已完成。")
            return
        else:   # 保存指令，等待数据采集器就绪信号
            self.pending_instruction = instruction
            rospy.loginfo(f"[AutoController] 指令已保存，等待数据采集器就绪...")

    def rov_odom_callback(self, msg):
        # 获取rov的位姿
        self.rov_pos = msg.pose.pose

    def get_init_pose(self):
        """
        获取ROV的初始位姿
        """
        init_pose = self.rov_pos
        return init_pose

    def track_target_pose(self, target_full_pos):
        """
        计算并发布 ROV 跟踪目标物体的目标位姿，偏航角始终取绝对值小于等于90度的方向
        """
        # 获取目标点位置和偏航角
        target_pos = target_full_pos.position
        target_quat = target_full_pos.orientation

        # 目标偏航角和物体姿态一致，且rov姿态调整幅度最小
        _, _, target_yaw = tf.transformations.euler_from_quaternion(
            [target_quat.x, target_quat.y, target_quat.z, target_quat.w]
        )
        _, _, rov_yaw = tf.transformations.euler_from_quaternion(
            [self.rov_pos.orientation.x, self.rov_pos.orientation.y, self.rov_pos.orientation.z, self.rov_pos.orientation.w]
        )

        if self.state == FollowStage.HOMING:
            # 如果是返航状态，直接忽略偏移
            dx, dy, dz = 0.0, 0.0, 0.0

        # 转换偏移量到世界坐标系
        offset = np.array([dx, dy, dz])
        R = np.array([
            [np.cos(target_yaw), -np.sin(target_yaw), 0],
            [np.sin(target_yaw),  np.cos(target_yaw), 0],
            [0,                  0,                 1]
        ])
        offset_rot = R.dot(offset)

        rov_pose = Pose()
        rov_pose.position.x = target_pos.x - offset_rot[0]
        rov_pose.position.y = target_pos.y - offset_rot[1]
        rov_pose.position.z = target_pos.z - offset_rot[2]
        rov_quat = tf.transformations.quaternion_from_euler(0, 0, target_yaw)
        rov_pose.orientation.x = rov_quat[0]
        rov_pose.orientation.y = rov_quat[1]
        rov_pose.orientation.z = rov_quat[2]
        rov_pose.orientation.w = rov_quat[3]
        self.rov_pose_pub.publish(rov_pose)

        start_time = rospy.Time.now()
        while not rospy.is_shutdown():
            pose_error = np.sqrt((rov_pose.position.x - self.rov_pos.position.x) ** 2 + \
                        (rov_pose.position.y - self.rov_pos.position.y) ** 2 + \
                        (rov_pose.position.z - self.rov_pos.position.z) ** 2)
            rov_target_quat = np.array([rov_pose.orientation.x, rov_pose.orientation.y, rov_pose.orientation.z, rov_pose.orientation.w])
            rov_current_quat = np.array([self.rov_pos.orientation.x, self.rov_pos.orientation.y, self.rov_pos.orientation.z, self.rov_pos.orientation.w])
            orientation_error = 2 * np.arccos(abs(np.clip(np.dot(rov_target_quat, rov_current_quat), -1.0, 1.0)))
            rospy.loginfo(f"等待ROV到位，当前位置误差: {pose_error:.4f}, 姿态误差: {orientation_error:.4f}")

            # 错误检测
            if rospy.Time.now() - start_time > rospy.Duration(120):
                rospy.logwarn("ROV长时间未到位，退出整个流程")
                self.collect_instruction.publish("exit")
                return
            # 到位检测
            if self.state == FollowStage.HOMING and pose_error < 0.3 and orientation_error < 0.10:
                rospy.loginfo("ROV到达目标点")
                break
            
            rospy.sleep(0.5)

    def run(self):
        rospy.loginfo("[INFO] 开始按顺序前往目标点")
        num_points = len(self.path_list)
        for idx, (x, y, z, yaw) in enumerate(self.path_list):
            # 加入噪声
            noise_pos = 0.15
            noise_yaw = 0.1
            x_ = x + random.uniform(-noise_pos, noise_pos)
            y_ = y + random.uniform(-noise_pos, noise_pos)
            z_ = z + random.uniform(-noise_pos, noise_pos)
            yaw_ = yaw + random.uniform(-noise_yaw, noise_yaw)

            rospy.loginfo(f"[STATE] HOMING，前往目标点 {idx+1}/{num_points}: ({x_:.3f}, {y_:.3f}, {z_:.3f}, {yaw_:.3f})")
            self.state = FollowStage.HOMING

            # 构造目标Pose
            target_pose = Pose()
            target_pose.position.x = x_
            target_pose.position.y = y_
            target_pose.position.z = z_
            quat = quaternion_from_euler(0, 0, yaw_)
            target_pose.orientation.x = quat[0]
            target_pose.orientation.y = quat[1]
            target_pose.orientation.z = quat[2]
            target_pose.orientation.w = quat[3]

            self.track_target_pose(target_full_pos=target_pose)
        # 所有点完成后，切换为SUCCESS
        self.state = FollowStage.SUCCESS
        self.collect_instruction.publish("success")
        rospy.loginfo("[INFO] 所有目标点已完成")
        rospy.sleep(1.0)

if __name__ == '__main__':
    try:
        ArmGripperStateMachine()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass