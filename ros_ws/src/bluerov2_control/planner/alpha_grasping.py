#!/usr/bin/env python
# coding=utf-8
import rospy
import moveit_commander
import numpy as np
import tf
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState

class ArmGripperStateMachine:
    INIT = 0
    PREPARE_GRASP = 1
    TRY_GRASP = 2
    LOADED = 3

    def __init__(self):
        rospy.init_node('arm_gripper_state_machine', anonymous=True)
        moveit_commander.roscpp_initialize([])

        self.arm_group = moveit_commander.MoveGroupCommander("alpha5")
        self.gripper_group = moveit_commander.MoveGroupCommander("gripper")
        rospy.Subscriber('/joint_states', JointState, self.joint_state_callback)
        rospy.Subscriber('/box/odometry', Odometry, self.box_odom_callback)
        rospy.Subscriber('/bluerov2/odometry', Odometry, self.rov_odom_callback)
        self.rov_pose_pub = rospy.Publisher("/bluerov2/target_pose", Pose, queue_size=1)

        self.state = self.INIT
        self.axis_a_pos = 0.0
        self.axis_a_effort = 0.0
        self.effort_threshold = 5  # 可根据实际调整
        self.rate = rospy.Rate(2)

        self.object_pose = Pose()
        self.rov_pos = Pose()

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

    def track_target_object(self, is_grasping=False):
        """
        计算并发布 ROV 跟踪目标物体的目标位姿
        """
        # 获取目标点位置和偏航角
        target_pos = self.object_pose.position
        target_quat = self.object_pose.orientation
        _, _, target_yaw = tf.transformations.euler_from_quaternion(
            [target_quat.x, target_quat.y, target_quat.z, target_quat.w]
        )
        # rospy.loginfo(f"目标位置: {target_pos}, 偏航角: {target_yaw}")
        # 获取机械臂末端点在ROV坐标系下的位置和偏航角
        ee_pose = self.arm_group.get_current_pose().pose
        ee_pos = ee_pose.position
        ee_quat = ee_pose.orientation
        _, _, ee_yaw = tf.transformations.euler_from_quaternion(
            [ee_quat.x, ee_quat.y, ee_quat.z, ee_quat.w]
        )
        # rospy.loginfo(f"末端执行器位置: {ee_pos}, 偏航角: {ee_yaw}")
        # 计算ROV目标位置和偏航角（世界坐标系下）
        dx = ee_pos.z + 0.196 + 0.02
        dy = ee_pos.y - 0.084
        dz = ee_pos.x + 0.145 + 0.15
        if is_grasping:
            dz -= 0.09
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
        # rospy.loginfo(f"ROV目标位置: {rov_pose.position}, 偏航角: {target_yaw}")

        while not rospy.is_shutdown():
            pos_error = (rov_pose.position.x - self.rov_pos.position.x) ** 2 + \
                        (rov_pose.position.y - self.rov_pos.position.y) ** 2 + \
                        (rov_pose.position.z - self.rov_pos.position.z) ** 2 + \
                        (rov_pose.orientation.x - self.rov_pos.orientation.x) ** 2 + \
                        (rov_pose.orientation.y - self.rov_pos.orientation.y) ** 2 + \
                        (rov_pose.orientation.z - self.rov_pos.orientation.z) ** 2 + \
                        (rov_pose.orientation.w - self.rov_pos.orientation.w) ** 2
            if is_grasping == False and pos_error < 0.0002:
                rospy.loginfo("ROV到位")
                break
            if is_grasping == True and pos_error < 0.003:
                break
            rospy.loginfo(f"等待ROV到位，当前误差: {pos_error:.4f}")
            rospy.sleep(0.5)

    def run(self):
        while not rospy.is_shutdown():
            if self.state == self.INIT:
                rospy.loginfo("状态: 初始空载")
                self.arm_group.set_named_target("init_pose")
                self.arm_group.go(wait=True)
                self.gripper_group.set_named_target("close")
                self.gripper_group.go(wait=True)
                cmd = input("输入g准备抓取，q退出：")
                if cmd == "g":
                    self.state = self.PREPARE_GRASP
                elif cmd == "q":
                    break

            elif self.state == self.PREPARE_GRASP:
                rospy.loginfo("状态: 准备抓取")
                self.arm_group.set_named_target("armed")
                self.arm_group.go(wait=True)
                self.gripper_group.set_named_target("open")
                self.gripper_group.go(wait=True)
                cmd = input("输入t尝试抓取，i收回机械臂，q退出：")
                if cmd == "t":
                    self.state = self.TRY_GRASP
                elif cmd == "i":
                    self.state = self.INIT
                elif cmd == "q":
                    break

            elif self.state == self.TRY_GRASP:
                rospy.loginfo("状态: 尝试抓取")
                self.track_target_object(is_grasping=False)
                # 缓慢关闭夹爪
                axis_a_pos = self.axis_a_pos
                while self.axis_a_pos > 0.0001 and self.axis_a_effort < self.effort_threshold and not rospy.is_shutdown():
                    self.track_target_object(is_grasping=True)
                    print(f"当前夹爪开度: {axis_a_pos*51*2*180/3.14}, 力矩: {self.axis_a_effort}")
                    axis_a_pos -= 0.0001  # 缓慢闭合
                    if axis_a_pos < 0.0002:
                        axis_a_pos = 0.0
                    self.gripper_group.set_joint_value_target([axis_a_pos])
                    self.gripper_group.go(wait=True)
                    cmd = input("是否继续闭合夹爪？(y/n): ")
                    if cmd.lower() == 'n':
                        break
                rospy.loginfo("夹爪力矩达到阈值，停止闭合")
                # 检查夹爪是否成功抓取
                cmd = input("输入c确认抓取成功，r重试，q退出：")
                if cmd == "c":
                    self.state = self.LOADED
                elif cmd == "r":
                    self.state = self.PREPARE_GRASP
                elif cmd == "q":
                    break

            elif self.state == self.LOADED:
                rospy.loginfo("状态: 带载")
                # 可等待指令或自动进入释放流程
                # # 略收回机械臂，检查物体是否随机械臂移动（可根据实际传感器或末端位置判断，这里假设直接进入成功）
                # self.arm_group.set_named_target("test_pose")
                # self.arm_group.go(wait=True)
                # rospy.loginfo("状态: 抓取成功")
                # # 收回机械臂
                self.arm_group.set_named_target("init_pose")
                self.arm_group.go(wait=True)
                # 示例：等待用户输入
                cmd = input("输入r释放物体，q退出：")
                if cmd == "r":
                    self.state = self.PREPARE_GRASP
                elif cmd == "q":
                    break

            self.rate.sleep()

        moveit_commander.roscpp_shutdown()

if __name__ == '__main__':
    try:
        sm = ArmGripperStateMachine()
        sm.run()
    except rospy.ROSInterruptException:
        pass
