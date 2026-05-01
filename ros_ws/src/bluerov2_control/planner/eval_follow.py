#!/usr/bin/env python3
# coding=utf-8

import rospy
import numpy as np
import enum
import re
import csv
import os
from datetime import datetime
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from tf.transformations import euler_from_quaternion

class FollowStage(enum.Enum):
    INIT = "初始状态"
    CHECKING = "检查中"
    SUCCESS = "任务成功"

class FollowChecker:
    def __init__(self):
        rospy.init_node('follow_checker', anonymous=True)

        rospy.Subscriber('/bluerov2/odometry', Odometry, self.rov_odom_callback)
        rospy.Subscriber('/box/odometry', Odometry, self.box_odom_callback)
        rospy.Subscriber("/collect_instruction", String, self.instruction_callback)

        self.collect_instruction = rospy.Publisher("/collect_instruction", String, queue_size=1)

        self.state = FollowStage.INIT
        self.rov_pos = Pose()
        self.object_pose = Pose()

        self.success_duration = 50.0  # 累计在容差内时间
        self.max_out_duration = 5.0   # 超出容差最大连续时间
        self.total_in_tolerance_time = 0.0
        self.out_of_tolerance_time = None
        self.last_check_time = rospy.Time.now()

        self.checking = False  # 标志位

        # --- 初始化轨迹记录 CSV ---
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(script_dir, "..", "..", "..", ".."))

        data_path = rospy.get_param("~data_path", "")
        task_code, episode_name = data_path.split("/", 1)
        ep_match = re.search(r'\d+', episode_name)
        ep_num = ep_match.group() if ep_match else "0"
        log_dir = os.path.join(project_root, "dataset", "eval", task_code, "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, f"episode_{ep_num}_data.csv")

        # 初始化CSV文件，写表头
        with open(self.log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time",
                             "rov_x", "rov_y", "rov_z", "rov_yaw",
                             "ship_x", "ship_y", "ship_z", "ship_yaw",
                             "distance", "bearing", "yaw_error"])

        # 用Timer定期检查，不阻塞回调
        rospy.Timer(rospy.Duration(0.5), self.timer_callback)

        rospy.loginfo("FollowChecker 已启动，等待自然语言指令...")

    def instruction_callback(self, msg):
        instruction = msg.data.strip()
        rospy.loginfo(f"[FollowChecker] 收到指令: {instruction}")
        if instruction:  # 收到任何指令就开始检查
            self.checking = True
            self.state = FollowStage.CHECKING
            self.total_in_tolerance_time = 0.0
            self.out_of_tolerance_time = None
            self.last_check_time = rospy.Time.now()

    def rov_odom_callback(self, msg):
        self.rov_pos = msg.pose.pose

    def box_odom_callback(self, msg):
        self.object_pose = msg.pose.pose

    def angle_diff(self, a, b):
        d = a - b
        while d > np.pi:
            d -= 2 * np.pi
        while d < -np.pi:
            d += 2 * np.pi
        return d

    def check_follow_success(self, dist_tol=6.0, yaw_tol=1.0):
        now = rospy.Time.now()
        dt = (now - self.last_check_time).to_sec()
        self.last_check_time = now

        target_pose = self.object_pose
        pose_error = np.sqrt(
            (target_pose.position.x - self.rov_pos.position.x) ** 2 +
            (target_pose.position.y - self.rov_pos.position.y) ** 2 +
            (target_pose.position.z - self.rov_pos.position.z) ** 2
        )

        # 计算 ROV→船只连线方向（ROV应朝向船只）
        bearing = np.arctan2(
            target_pose.position.y - self.rov_pos.position.y,
            target_pose.position.x - self.rov_pos.position.x
        )
        _, _, rov_yaw = euler_from_quaternion([
            self.rov_pos.orientation.x,
            self.rov_pos.orientation.y,
            self.rov_pos.orientation.z,
            self.rov_pos.orientation.w
        ])
        yaw_error = abs(self.angle_diff(bearing, rov_yaw))

        rospy.loginfo(f"位置误差: {pose_error:.3f}, 偏航误差: {yaw_error:.3f}")

        # 记录数据到CSV
        _, _, ship_yaw = euler_from_quaternion([
            target_pose.orientation.x, target_pose.orientation.y,
            target_pose.orientation.z, target_pose.orientation.w
        ])
        with open(self.log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().isoformat(),
                             f"{self.rov_pos.position.x:.4f}", f"{self.rov_pos.position.y:.4f}",
                             f"{self.rov_pos.position.z:.4f}", f"{rov_yaw:.4f}",
                             f"{target_pose.position.x:.4f}", f"{target_pose.position.y:.4f}",
                             f"{target_pose.position.z:.4f}", f"{ship_yaw:.4f}",
                             f"{pose_error:.4f}", f"{bearing:.4f}", f"{yaw_error:.4f}"])

        in_tolerance = pose_error < dist_tol and yaw_error < yaw_tol
        if in_tolerance:
            self.total_in_tolerance_time += dt
            self.out_of_tolerance_time = None    
            rospy.loginfo(f"跟随检查中，累计在误差内 {self.total_in_tolerance_time:.1f}s")
            if self.total_in_tolerance_time >= self.success_duration:
                rospy.loginfo("ROV累计在容差内时间达到要求，跟随成功")
                for _ in range(10):
                    self.collect_instruction.publish("success")
                    rospy.sleep(0.5)
                rospy.signal_shutdown("跟随成功，节点退出")
        else:
            self.total_in_tolerance_time = 0.0
            if self.out_of_tolerance_time is None:
                self.out_of_tolerance_time = now
            elif (now - self.out_of_tolerance_time).to_sec() > self.max_out_duration:
                rospy.logwarn("ROV连续超过5秒超出误差范围，任务失败")
                for _ in range(10):
                    self.collect_instruction.publish("exit")
                    rospy.sleep(0.5)
                rospy.loginfo(f"[INFO] 日志已保存到：{self.log_file}")
                rospy.signal_shutdown("任务失败，节点退出")


    def timer_callback(self, event):
        """定时器回调，每0.5s检查一次"""
        if self.checking and not rospy.is_shutdown():
            self.check_follow_success()

if __name__ == '__main__':
    try:
        FollowChecker()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
