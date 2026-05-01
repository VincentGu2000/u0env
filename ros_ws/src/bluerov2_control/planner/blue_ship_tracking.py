#!/usr/bin/env python
# coding=utf-8

import rospy
import moveit_commander
import numpy as np
import tf
import enum
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from tf.transformations import euler_from_quaternion, quaternion_matrix

class GraspStage(enum.Enum):
    INIT = "初始状态"
    FOLLOW = "跟随船"
    SUCCESS = "任务成功"

class ArmGripperStateMachine:
    def __init__(self):
        rospy.init_node('traj_follow', anonymous=True)
        rospy.Subscriber('/box/odometry', Odometry, self.box_odom_callback)
        rospy.Subscriber('/bluerov2/odometry', Odometry, self.rov_odom_callback)
        self.rov_pose_pub = rospy.Publisher("/bluerov2/target_pose", Pose, queue_size=1)

        self.state = GraspStage.INIT
        self.rate = rospy.Rate(10)

        self.object_pose = Pose()
        self.rov_pos = Pose()

        self.follow_start_time = None
        self.out_of_tolerance_time = None
        self.success_duration = 50.0
        self.max_out_duration = 5
        self.total_in_tolerance_time = 0.0  
        self.last_check_time = rospy.Time.now()  # 

        # 订阅自然语言指令
        rospy.Subscriber("/collect_instruction", String, self.instruction_callback)
        self.collect_instruction = rospy.Publisher("/collect_instruction", String, queue_size=1)

        # 订阅数据采集器就绪信号
        self.pending_instruction = None
        rospy.Subscriber("/data_collector_ready", String, self.ready_callback)

        rospy.loginfo("AutoController 已启动，等待自然语言指令...")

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

    def box_odom_callback(self, msg):
        # 获取抓取物体的位姿
        self.object_pose = msg.pose.pose
    
    def track_target_pose(self, target_full_pos):
        """
        计算并发布 ROV 跟随目标物体的目标位姿
        """
        # 获取目标点位置和偏航角
        target_pos = target_full_pos.position
        target_quat = target_full_pos.orientation

        _, _, target_yaw = tf.transformations.euler_from_quaternion(
            [target_quat.x, target_quat.y, target_quat.z, target_quat.w]
        )
        _, _, rov_yaw = tf.transformations.euler_from_quaternion(
            [self.rov_pos.orientation.x, self.rov_pos.orientation.y, self.rov_pos.orientation.z, self.rov_pos.orientation.w]
        )

        dx = 3.0
        dy = 0.0
        dz = -0.5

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

        target_yaw = np.arctan2(target_pos.y - self.rov_pos.position.y,
                                target_pos.x - self.rov_pos.position.x)
        rov_quat = tf.transformations.quaternion_from_euler(0, 0, target_yaw)
        rov_pose.orientation.x = rov_quat[0]
        rov_pose.orientation.y = rov_quat[1]
        rov_pose.orientation.z = rov_quat[2]
        rov_pose.orientation.w = rov_quat[3]

        self.rov_pose_pub.publish(rov_pose)   # 发布目标位姿

        return rov_pose


    def check_follow_success(self, rov_target_pose, dist_tol=5.0, yaw_tol=0.5):
        """
        根据当前ROV位置和目标位姿误差，判断是否成功跟随
        """
        now = rospy.Time.now()
        dt = (now - self.last_check_time).to_sec()
        self.last_check_time = now

        # 位置误差
        pose_error = np.sqrt(
            (rov_target_pose.position.x - self.rov_pos.position.x) ** 2 +
            (rov_target_pose.position.y - self.rov_pos.position.y) ** 2 +
            (rov_target_pose.position.z - self.rov_pos.position.z) ** 2
        )
        # 姿态误差
        rov_target_quat = np.array([rov_target_pose.orientation.x, rov_target_pose.orientation.y,
                                    rov_target_pose.orientation.z, rov_target_pose.orientation.w])
        rov_current_quat = np.array([self.rov_pos.orientation.x, self.rov_pos.orientation.y,
                                    self.rov_pos.orientation.z, self.rov_pos.orientation.w])
        orientation_error = 2 * np.arccos(abs(np.clip(np.dot(rov_target_quat, rov_current_quat), -1.0, 1.0)))

        # 检查是否在容差内
        in_tolerance = pose_error < dist_tol and orientation_error < yaw_tol

        if in_tolerance:
            self.total_in_tolerance_time += dt  # 累加在容差内的时间
            rospy.loginfo(f"跟随中，累计在误差内 {self.total_in_tolerance_time:.1f}s")
            if self.total_in_tolerance_time >= self.success_duration:
                rospy.loginfo("ROV累计在容差内时间达到要求，跟随成功")
                self.collect_instruction.publish("success")
                return True
        else:
            rospy.loginfo(f"超出误差范围，位置误差: {pose_error:.3f}, 姿态误差: {orientation_error:.3f}")
            # 不重置 total_in_tolerance_time，只是打印超出信息
            if self.out_of_tolerance_time is None:
                self.out_of_tolerance_time = now
            elif (now - self.out_of_tolerance_time).to_sec() > self.max_out_duration:
                rospy.logwarn("ROV连续超过5秒超出误差范围，任务失败")
                self.collect_instruction.publish("exit")
                return False
        return False


    def run(self):
        rospy.loginfo("进入跟随模式，ROV开始跟在船后……")
        while not rospy.is_shutdown():
            rov_target_pose = self.track_target_pose(target_full_pos=self.object_pose)
            
            # 检查是否跟随成功或失败
            success_or_exit = self.check_follow_success(rov_target_pose, dist_tol=5.0, yaw_tol=1.0)
            if success_or_exit:
                if self.state != GraspStage.SUCCESS:
                    self.state = GraspStage.SUCCESS
                rospy.loginfo("状态机结束，退出跟随循环。")
                break  # 成功或失败，退出循环

            self.rate.sleep()

if __name__ == '__main__':
    try:
        ArmGripperStateMachine()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass