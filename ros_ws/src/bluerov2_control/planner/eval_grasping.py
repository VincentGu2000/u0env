#!/usr/bin/env python
# coding=utf-8
import rospy
import moveit_commander
import numpy as np
import tf
import csv
from tf.transformations import quaternion_matrix, quaternion_multiply
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from sensor_msgs.msg import JointState
import os
from datetime import datetime

class GraspChecker:
    def __init__(self):
        rospy.init_node('grasp_checker', anonymous=True)
        moveit_commander.roscpp_initialize([])

        self.arm_group = moveit_commander.MoveGroupCommander("alpha5")

        rospy.Subscriber('/joint_states', JointState, self.joint_state_callback)
        rospy.Subscriber('/box/odometry', Odometry, self.box_odom_callback)
        rospy.Subscriber('/bluerov2/odometry', Odometry, self.rov_odom_callback)
        self.collect_instruction = rospy.Publisher("/collect_instruction", String, queue_size=1)

        self.axis_a_pos = 0.0
        self.axis_a_effort = 0.0
        self.rov_pos = None
        self.object_pose = None

        self.distence_threshold = 0.04  # 可根据实际调整
        self.effort_threshold = 0.08  # 可根据实际调整

        # 使用绝对路径，基于脚本文件位置计算 dataset 目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # 从 planner 目录向上4级到达项目根目录，然后进入 dataset
        project_root = os.path.abspath(os.path.join(script_dir, "..", "..", "..", ".."))

        # 从 data_path 参数解析 task_code 和 episode 编号
        # data_path 格式: "task_code/episodeX"，如 "pick_pipe0_shallow/episode0"
        data_path = rospy.get_param("~data_path", "")
        task_code, episode_name = data_path.split("/", 1)
        # 从 "episode0" 中提取数字
        import re
        ep_match = re.search(r'\d+', episode_name)
        ep_num = ep_match.group() if ep_match else "0"
        log_dir = os.path.join(project_root, "dataset", "eval", task_code, "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, f"episode_{ep_num}_data.csv")

        # 初始化CSV文件，写表头
        with open(self.log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "dx", "dy", "dz", "distance", "axis_a_pos", "axis_a_effort"])

        rospy.sleep(2.0)
        self.check_and_publish()

    def joint_state_callback(self, msg):
        # 获取夹爪关节力矩
        for i, name in enumerate(msg.name):
            if name.endswith("axis_a"):
                self.axis_a_pos = msg.position[i]
                self.axis_a_effort = msg.effort[i]

    def box_odom_callback(self, msg):
        # 获取抓取物体的位姿
        self.object_pose = msg.pose.pose

    def rov_odom_callback(self, msg):
        # 获取rov的位姿
        self.rov_pos = msg.pose.pose
    
    def calc_ee_pose_world(self):
        """
        计算机械臂末端在世界坐标系下的位置
        """
        ee_pose = self.arm_group.get_current_pose().pose
        ee_pos = np.array([ee_pose.position.x, ee_pose.position.y, ee_pose.position.z, 1.0])
        ee_quat = [ee_pose.orientation.x, ee_pose.orientation.y, ee_pose.orientation.z, ee_pose.orientation.w]
        rov_pos = np.array([self.rov_pos.position.x, self.rov_pos.position.y, self.rov_pos.position.z, 1.0])
        rov_quat = [self.rov_pos.orientation.x, self.rov_pos.orientation.y, self.rov_pos.orientation.z, self.rov_pos.orientation.w]
        
        # 机械臂x轴指向ROVz轴，y轴指向ROVy轴负方向，z轴指向ROVx轴
        dx, dy, dz = 0.196, -0.084, 0.145 + 0.05  # 夹爪基座相对于ROV中心的偏移
        R_ee2rov = np.array([
            [0, 0, 1, dx],
            [0, -1, 0, dy],
            [1, 0, 0, dz],
            [0, 0, 0, 1]
        ])
        
        # 末端在ROV本体坐标系下的位姿
        ee_in_rov = R_ee2rov.dot(ee_pos)
        # 转换到世界坐标系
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

    def get_object_distance(self):
        """
        计算夹爪与物体之间的距离
        """
        if self.rov_pos is None or self.object_pose is None:
            return np.inf
        pose_gripper = self.calc_ee_pose_world()
        dx = pose_gripper.position.x - self.object_pose.position.x
        dy = pose_gripper.position.y - self.object_pose.position.y
        dz = pose_gripper.position.z - self.object_pose.position.z
        distance = np.sqrt(dx*dx + dy*dy + dz*dz)

        # 保存一行到CSV
        with open(self.log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().isoformat(), dx, dy, dz, distance, self.axis_a_pos, self.axis_a_effort])

        rospy.loginfo(f"夹爪与物体误差: {dx:.3f}, {dy:.3f}, {dz:.3f}, 总误差: {distance:.3f}, 夹爪力矩: {self.axis_a_effort:.3f}")
        return distance

    def is_gripper_above_object(self, x_threshold=0.035, y_threshold=0.01):
        """
        检测夹爪是否在物体正上方（仅检查x、y方向偏差）
        Args:
            x_threshold: x方向距离阈值，默认0.03米 (测试时有抓取端部的情况，所以适当放宽)
            y_threshold: y方向距离阈值，默认0.03米
        Returns:
            bool: 如果夹爪在物体正上方返回True
        """
        if self.rov_pos is None or self.object_pose is None:
            return False
        pose_gripper = self.calc_ee_pose_world()
        dx = abs(pose_gripper.position.x - self.object_pose.position.x)
        dy = abs(pose_gripper.position.y - self.object_pose.position.y)
        is_above = dx < x_threshold and dy < y_threshold
        rospy.loginfo(f"夹爪与物体水平偏差: dx={dx:.3f}, dy={dy:.3f}, 是否在正上方: {is_above}")
        return is_above

    def check_and_publish(self, timeout=300.0, check_rate=1.0):
        start_time = rospy.Time.now()
        rate = rospy.Rate(check_rate)
        success_published = False
        count = 0

        while not rospy.is_shutdown():
            distance = self.get_object_distance()
            if distance <= self.distence_threshold and self.axis_a_effort >= self.effort_threshold and self.is_gripper_above_object():
                rospy.loginfo(f"判定成功 {count} 次")
                count += 1
            else:
                count = 0

            if count >= 3:
                rospy.loginfo("任务成功！发布 success")
                for _ in range(10):
                    self.collect_instruction.publish("success")
                    rospy.sleep(0.5)
                success_published = True
                break

            elapsed = (rospy.Time.now() - start_time).to_sec()
            if elapsed > timeout:
                rospy.logwarn("超时，任务失败！发布 exit")
                for _ in range(10):
                    self.collect_instruction.publish("exit")
                    rospy.sleep(0.5)
                break

            rate.sleep()

        rospy.loginfo(f"日志已保存到：{self.log_file}")
        return success_published

if __name__ == '__main__':
    try:
        GraspChecker()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
