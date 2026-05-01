#!/usr/bin/env python3
# coding=utf-8

import rospy
import os
import re
import csv
import numpy as np
from datetime import datetime
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf.transformations import quaternion_matrix, quaternion_multiply
import moveit_commander


class TransportMonitor:
    def __init__(self):
        rospy.init_node('transport_monitor', anonymous=True)

        # 订阅物体位姿
        rospy.Subscriber('/box/odometry', Odometry, self.box_odom_callback)
        self.object_pose = Pose()

        # 订阅 ROV 位姿（用于计算夹爪世界坐标）
        rospy.Subscriber('/bluerov2/odometry', Odometry, self.rov_odom_callback)
        self.rov_pos = None

        # 订阅关节状态（用于获取夹爪力矩）
        rospy.Subscriber('/joint_states', JointState, self.joint_state_callback)
        self.axis_a_pos = 0.0
        self.axis_a_effort = 0.0

        # MoveIt（用于计算末端执行器世界坐标）
        moveit_commander.roscpp_initialize([])
        self.arm_group = moveit_commander.MoveGroupCommander("alpha5")

        # 发布任务结果
        self.result_pub = rospy.Publisher('/collect_instruction', String, queue_size=1)

        # 抓取判定阈值（与 eval_grasping.py 一致）
        self.distance_threshold = 0.04
        self.effort_threshold = 0.08

        # 加载搬运目标位置
        try:
            # 从 ROS 参数获取 data_path
            data_path = rospy.get_param("~data_path", "")
            if data_path:
                # data_path 格式: "task_code/episodeX"，如 "pick_pipe0_shallow/episode0"
                task_code, episode_name = data_path.split("/", 1)
                ep_match = re.search(r'\d+', episode_name)
                ep_num = ep_match.group() if ep_match else "0"
                # 构建读取路径（评估模式使用 dataset/eval）
                project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
                log_dir = os.path.join(project_root, "dataset", "eval", task_code, "logs")
                save_path = os.path.join(log_dir, f"episode_{ep_num}_desti.npy")
            else:
                # 兼容旧方式，从当前目录读取
                save_path = os.path.join(os.path.dirname(__file__), "target_pos.npy")
            
            x, y, z, yaw = np.load(save_path, allow_pickle=True)
            self.destination_pose = Pose()
            self.destination_pose.position.x = x
            self.destination_pose.position.y = y
            self.destination_pose.position.z = z
            rospy.loginfo(f"[INFO] 已加载搬运目的地位置: ({x:.2f}, {y:.2f}, {z:.2f})")
        except Exception as e:
            rospy.logerr(f"[ERROR] 加载搬运目的地位置失败: {e}")
            rospy.signal_shutdown("无法加载目标位置")
            return

        # --- 初始化 CSV 记录 ---
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(script_dir, "..", "..", "..", ".."))

        data_path = rospy.get_param("~data_path", "")
        task_code, episode_name = data_path.split("/", 1)
        ep_match = re.search(r'\d+', episode_name)
        ep_num = ep_match.group() if ep_match else "0"
        log_dir = os.path.join(project_root, "dataset", "eval", task_code, "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, f"episode_{ep_num}_data.csv")

        with open(self.log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time",
                             "obj_x", "obj_y", "obj_z",
                             "dest_dx", "dest_dy", "dest_dz", "dest_distance",
                             "grip_dx", "grip_dy", "grip_dz", "grip_distance",
                             "axis_a_pos", "axis_a_effort", "is_grasping"])

        self.rate = rospy.Rate(1)  # 1 Hz 检测

    def box_odom_callback(self, msg):
        self.object_pose = msg.pose.pose

    def rov_odom_callback(self, msg):
        self.rov_pos = msg.pose.pose

    def joint_state_callback(self, msg):
        for i, name in enumerate(msg.name):
            if name.endswith("axis_a"):
                self.axis_a_pos = msg.position[i]
                self.axis_a_effort = msg.effort[i]

    def calc_ee_pose_world(self):
        """计算机械臂末端在世界坐标系下的位置（与 eval_grasping.py 一致）"""
        ee_pose = self.arm_group.get_current_pose().pose
        ee_pos = np.array([ee_pose.position.x, ee_pose.position.y, ee_pose.position.z, 1.0])
        ee_quat = [ee_pose.orientation.x, ee_pose.orientation.y,
                   ee_pose.orientation.z, ee_pose.orientation.w]
        rov_pos = np.array([self.rov_pos.position.x, self.rov_pos.position.y,
                            self.rov_pos.position.z, 1.0])
        rov_quat = [self.rov_pos.orientation.x, self.rov_pos.orientation.y,
                    self.rov_pos.orientation.z, self.rov_pos.orientation.w]

        dx, dy, dz = 0.196, -0.084, 0.145 + 0.05
        R_ee2rov = np.array([
            [0, 0, 1, dx],
            [0, -1, 0, dy],
            [1, 0, 0, dz],
            [0, 0, 0, 1]
        ])

        ee_in_rov = R_ee2rov.dot(ee_pos)
        R_rov2world = quaternion_matrix(rov_quat)
        ee_world = R_rov2world.dot(ee_in_rov) + rov_pos
        ee_quat_world = quaternion_multiply(rov_quat, ee_quat)
        ee_world_pose = Pose()
        ee_world_pose.position.x = ee_world[0]
        ee_world_pose.position.y = ee_world[1]
        ee_world_pose.position.z = ee_world[2]
        ee_world_pose.orientation.x = ee_quat_world[0]
        ee_world_pose.orientation.y = ee_quat_world[1]
        ee_world_pose.orientation.z = ee_quat_world[2]
        ee_world_pose.orientation.w = ee_quat_world[3]
        return ee_world_pose

    def is_gripper_above_object(self, x_threshold=0.035, y_threshold=0.01):
        """检测夹爪是否在物体正上方"""
        if self.rov_pos is None or self.object_pose is None:
            return False
        pose_gripper = self.calc_ee_pose_world()
        dx = abs(pose_gripper.position.x - self.object_pose.position.x)
        dy = abs(pose_gripper.position.y - self.object_pose.position.y)
        return dx < x_threshold and dy < y_threshold

    def get_grasp_state(self):
        """判断夹爪是否正在抓取物体（与 eval_grasping.py 一致）"""
        if self.rov_pos is None or self.object_pose is None:
            return False, np.inf, 0.0, 0.0, 0.0
        pose_gripper = self.calc_ee_pose_world()
        grip_dx = pose_gripper.position.x - self.object_pose.position.x
        grip_dy = pose_gripper.position.y - self.object_pose.position.y
        grip_dz = pose_gripper.position.z - self.object_pose.position.z
        grip_distance = np.sqrt(grip_dx**2 + grip_dy**2 + grip_dz**2)

        is_grasping = (grip_distance <= self.distance_threshold and
                       self.axis_a_effort >= self.effort_threshold and
                       self.is_gripper_above_object())
        return is_grasping, grip_dx, grip_dy, grip_dz, grip_distance

    def check_success(self):
        """检查物体是否到达目的地"""
        dx = self.object_pose.position.x - self.destination_pose.position.x
        dy = self.object_pose.position.y - self.destination_pose.position.y
        dz = self.object_pose.position.z - self.destination_pose.position.z
        distance = np.sqrt(dx*dx + dy*dy + dz*dz)
        return distance, dx, dy, dz

    def run(self):
        while not rospy.is_shutdown():
            # 物体到目的地的距离
            dest_distance, dest_dx, dest_dy, dest_dz = self.check_success()

            # 夹爪抓取状态
            is_grasping, grip_dx, grip_dy, grip_dz, grip_distance = self.get_grasp_state()

            # 记录到 CSV
            with open(self.log_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([datetime.now().isoformat(),
                                 f"{self.object_pose.position.x:.4f}",
                                 f"{self.object_pose.position.y:.4f}",
                                 f"{self.object_pose.position.z:.4f}",
                                 f"{dest_dx:.4f}", f"{dest_dy:.4f}",
                                 f"{dest_dz:.4f}", f"{dest_distance:.4f}",
                                 f"{grip_dx:.4f}", f"{grip_dy:.4f}",
                                 f"{grip_dz:.4f}", f"{grip_distance:.4f}",
                                 f"{self.axis_a_pos:.4f}", f"{self.axis_a_effort:.4f}",
                                 int(is_grasping)])

            rospy.loginfo(f"物体距目的地: {dest_distance:.3f}m, "
                         f"夹爪距物体: {grip_distance:.3f}, "
                         f"抓取状态: {is_grasping}")

            if dest_distance < 0.3:
                rospy.loginfo("搬运任务成功！")
                for _ in range(10):
                    self.result_pub.publish("success")
                    rospy.sleep(0.5)
                rospy.loginfo(f"[INFO] 日志已保存到：{self.log_file}")
                break

            self.rate.sleep()

if __name__ == '__main__':
    try:
        monitor = TransportMonitor()
        monitor.run()
    except rospy.ROSInterruptException:
        pass
