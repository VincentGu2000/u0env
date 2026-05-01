#!/usr/bin/env python
# coding=utf-8

import rospy
import moveit_commander
import numpy as np
import tf
import enum
import random
import os
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from sensor_msgs.msg import JointState
from tf.transformations import quaternion_matrix

class GraspStage(enum.Enum):
    INIT = "初始状态"
    SEARCH_OBJECT = "搜索目标"
    PREPARE_GRASP = "准备抓取"
    TRY_GRASP = "尝试抓取"
    REDIRECT = "调整航向"
    TRANSPORTING = "搬运"
    SUCCESS = "任务成功"


class ArmGripperStateMachine:
    def __init__(self):
        rospy.init_node('arm_gripper_state_machine', anonymous=True)
        moveit_commander.roscpp_initialize([])

        self.arm_group = moveit_commander.MoveGroupCommander("alpha5")
        self.gripper_group = moveit_commander.MoveGroupCommander("gripper")
        rospy.Subscriber('/joint_states', JointState, self.joint_state_callback)
        rospy.Subscriber('/box/odometry', Odometry, self.box_odom_callback)
        rospy.Subscriber('/bluerov2/odometry', Odometry, self.rov_odom_callback)
        self.rov_pose_pub = rospy.Publisher("/bluerov2/target_pose", Pose, queue_size=1)

        self.state = GraspStage.INIT
        self.axis_a_pos = 0.0
        self.axis_a_effort = 0.0

        self.distence_threshold = 0.032  # 可根据实际调整
        self.effort_threshold = 0.08  # 可根据实际调整
        self.rate = rospy.Rate(2)

        self.object_pose = Pose()
        self.rov_pos = Pose()

        # 订阅自然语言指令
        rospy.Subscriber("/collect_instruction", String, self.instruction_callback)
        self.collect_instruction = rospy.Publisher("/collect_instruction", String, queue_size=1)

        # 订阅数据采集器就绪信号
        self.pending_instruction = None
        rospy.Subscriber("/data_collector_ready", String, self.ready_callback)

        rospy.loginfo("AutoController 已启动，等待自然语言指令...")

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
                save_path = os.path.join(log_dir, f"episode_{ep_num}_desti.npy")
            else:
                # 兼容旧方式，从当前目录读取
                save_path = os.path.join(os.path.dirname(__file__), "target_pos.npy")
            
            x, y, z, yaw = np.load(save_path, allow_pickle=True)
            self.destination_pose = Pose()
            self.destination_pose.position.x = x
            self.destination_pose.position.y = y
            self.destination_pose.position.z = z
            q = tf.transformations.quaternion_from_euler(0, 0, yaw)
            self.destination_pose.orientation.x = q[0]
            self.destination_pose.orientation.y = q[1]
            self.destination_pose.orientation.z = q[2]
            self.destination_pose.orientation.w = q[3]
            rospy.loginfo(f"[INFO] 已加载搬运目的地位置: ({x:.2f}, {y:.2f}, {z:.2f}, {yaw:.2f})")
        except Exception as e:
            rospy.logerr(f"[ERROR] 加载搬运目的地位置失败: {e}")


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
        
        # 计算末端在ROV本体坐标系下的位姿
        ee_in_rov = R_ee2rov.dot(ee_pos)
        # 转换到世界坐标系
        R_rov2world = quaternion_matrix(rov_quat)
        ee_world = R_rov2world.dot(ee_in_rov) + rov_pos
        ee_quat_world = tf.transformations.quaternion_multiply(rov_quat, ee_quat)
        ee_world_pose = Pose()
        ee_world_pose.position.x = ee_world[0]
        ee_world_pose.position.y = ee_world[1]
        ee_world_pose.position.z = ee_world[2]
        ee_world_pose.orientation.x = ee_quat_world[0]
        ee_world_pose.orientation.y = ee_quat_world[1]
        ee_world_pose.orientation.z = ee_quat_world[2]
        ee_world_pose.orientation.w = ee_quat_world[3]
        
        return ee_world_pose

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
        rospy.loginfo(f"目标偏航角: {target_yaw:.3f}, ROV当前偏航角: {rov_yaw:.3f}")
        def wrap_to_pi(a):
            return (a + np.pi) % (2 * np.pi) - np.pi
        cands = [target_yaw, wrap_to_pi(target_yaw + np.pi)]
        diffs = [abs(wrap_to_pi(rov_yaw - c)) for c in cands]
        target_yaw = cands[diffs.index(min(diffs))]
        rospy.loginfo(f"调整目标偏航角为: {target_yaw:.3f}")

        dx, dy, dz = 0.0, 0.0, 0.0
        if self.state == GraspStage.SEARCH_OBJECT:
            # 搜索目标时，保持一定距离悬停（添加随机扰动以提高泛化性）
            dx = random.uniform(0.0, 0.6)  # 前方距离随机：0.4-0.6米
            dy = random.uniform(-0.2, 0.2)  # 侧面偏移随机：-0.2到0.2米
            dz = random.uniform(0.3, 0.4)  # 高度随机：0.3-0.4米
            rospy.loginfo(f"SEARCH_OBJECT随机偏移: dx={dx:.3f}, dy={dy:.3f}, dz={dz:.3f}")
        elif self.state in [GraspStage.PREPARE_GRASP, GraspStage.TRY_GRASP, GraspStage.TRANSPORTING]:
            # 获取机械臂末端点在ROV坐标系下的位置和偏航角，以计算ROV目标位置偏移量
            ee_pos = self.arm_group.get_current_pose().pose.position
            dx = ee_pos.z + 0.196 + random.uniform(-0.005, 0.005)
            dy = ee_pos.y - 0.084 + random.uniform(-0.003, 0.003)
            dz = ee_pos.x + 0.145 + 0.15 + random.uniform(-0.005, 0.005)
            dz -= 0.075 + random.uniform(-0.003, 0.003) if self.state == GraspStage.TRY_GRASP else 0.0
            if self.state == GraspStage.TRANSPORTING:
                target_pos.z -= 0.5     # 上升0.5米，避免碰撞
                target_yaw = rov_yaw    # rov偏航角保持不变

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

            # 在PREPARE_GRASP和TRY_GRASP状态下，检测圆柱是否在夹爪中心
            if self.state in [GraspStage.PREPARE_GRASP, GraspStage.TRY_GRASP]:
                if self.is_object_in_gripper():
                    rospy.loginfo("检测到圆柱在夹爪中心，立即执行抓取！")
                    grasp_result = self.grasp_object()
                    if grasp_result:
                        self.state = GraspStage.REDIRECT
                    else:
                        self.state = GraspStage.TRY_GRASP
                    return True

            # 错误检测
            if rospy.Time.now() - start_time > rospy.Duration(30):
                rospy.logwarn("ROV长时间未到位，退出整个流程")
                self.collect_instruction.publish("exit")
                return False
            # if pose_error > 3.0:
            #     rospy.loginfo("物体可能穿模，退出整个流程")
            #     self.collect_instruction.publish("exit")
            #     return False
            # 到位检测
            if self.state in [GraspStage.SEARCH_OBJECT, GraspStage.TRANSPORTING] and pose_error < 0.1 and orientation_error < 0.05:
                return True
            if self.state in [GraspStage.PREPARE_GRASP, GraspStage.TRY_GRASP] and pose_error < 0.03 and orientation_error < 0.05:
                return True
            if self.state == GraspStage.REDIRECT and orientation_error < 0.02:
                return True
            rospy.sleep(0.5)

    def get_object_distance(self):
        """
        计算夹爪与物体之间的距离
        """
        pose_gripper = self.calc_ee_pose_world()
        dx = pose_gripper.position.x - self.object_pose.position.x
        dy = pose_gripper.position.y - self.object_pose.position.y
        dz = pose_gripper.position.z - self.object_pose.position.z
        distance = np.sqrt(dx*dx + dy*dy + dz*dz)
        rospy.loginfo(f"夹爪与物体误差: {dx:.3f}, {dy:.3f}, {dz:.3f}, 总误差: {distance:.3f}, 夹爪力矩: {self.axis_a_effort:.3f}")
        return distance

    def is_gripper_above_object(self, x_threshold=0.02, y_threshold=0.03):
        """
        检测夹爪是否在物体正上方（仅检查x、y方向偏差）
        Args:
            x_threshold: x方向距离阈值，默认0.02米
            y_threshold: y方向距离阈值，默认0.03米
        Returns:
            bool: 如果夹爪在物体正上方返回True
        """
        pose_gripper = self.calc_ee_pose_world()
        dx = abs(pose_gripper.position.x - self.object_pose.position.x)
        dy = abs(pose_gripper.position.y - self.object_pose.position.y)
        is_above = dx < x_threshold and dy < y_threshold
        rospy.loginfo(f"夹爪与物体水平偏差: dx={dx:.3f}, dy={dy:.3f}, 是否在正上方: {is_above}")
        return is_above
    
    def is_object_in_gripper(self):
        """
        检测圆柱是否在夹爪中心
        """
        distance = self.get_object_distance()
        pose_state = self.is_gripper_above_object()
        return distance < self.distence_threshold and pose_state

    def grasp_object(self):
        """
        执行抓取动作
        """
        self.gripper_group.set_joint_value_target([0.015])
        self.gripper_group.go(wait=True)
        rospy.sleep(2)
        gripper_dis = 0.025 - self.axis_a_pos*0.83*2
        for i in range(3):
            distance = self.get_object_distance()
            if distance <= self.distence_threshold and self.axis_a_effort >= self.effort_threshold:
                rospy.sleep(0.5)
                continue
            else:
                rospy.loginfo("抓取失败")
                rospy.loginfo(f"抓取检测: distance={distance:.3f}, effort={self.axis_a_effort:.3f}, gripper_dis={gripper_dis:.3f}, joint_pos={self.axis_a_pos:.3f}")
                return False
        rospy.loginfo("抓取成功")
        rospy.loginfo(f"抓取检测: distance={distance:.3f}, effort={self.axis_a_effort:.3f}, gripper_dis={gripper_dis:.3f}, joint_pos={self.axis_a_pos:.3f}")
        return True

    def is_mission_success(self):
        dx = self.object_pose.position.x - self.destination_pose.position.x
        dy = self.object_pose.position.y - self.destination_pose.position.y
        dz = self.object_pose.position.z - self.destination_pose.position.z
        distance = np.sqrt(dx*dx + dy*dy + dz*dz)
        rospy.loginfo(f"物体与搬运目的地距离: {distance:.3f}")
        if distance > 0.3:  
            rospy.loginfo("物体未搬运到指定位置，任务失败")
            self.collect_instruction.publish("exit")
            return False
        return True

    def run(self):
        while not rospy.is_shutdown():
            if self.state == GraspStage.INIT:
                rospy.loginfo("状态: INIT")
                self.arm_group.set_named_target("armed")
                self.arm_group.go(wait=True)
                self.gripper_group.set_named_target("open")
                self.gripper_group.go(wait=True)
                self.state = GraspStage.SEARCH_OBJECT

            elif self.state == GraspStage.SEARCH_OBJECT:
                rospy.loginfo("状态: SEARCH_OBJECT")
                result = self.track_target_pose(target_full_pos=self.object_pose)
                if not result:
                    return
                self.state = GraspStage.PREPARE_GRASP

            elif self.state == GraspStage.PREPARE_GRASP:
                rospy.loginfo("状态: PREPARE_GRASP")
                self.arm_group.set_named_target("armed")
                self.arm_group.go(wait=True)
                self.gripper_group.set_named_target("open")
                self.gripper_group.go(wait=True)
                result = self.track_target_pose(target_full_pos=self.object_pose)
                if not result:
                    return
                if self.state == GraspStage.PREPARE_GRASP:
                    # 到位后检查是否在物体正上方，否则继续调整位置
                    if self.is_gripper_above_object():
                        rospy.loginfo("ROV到位且在物体正上方")
                        self.state = GraspStage.TRY_GRASP
                    else:
                        # 保持PREPARE_GRASP状态，再次track_target_pose
                        rospy.loginfo("ROV到位但不在物体正上方，继续调整位置")

            elif self.state == GraspStage.TRY_GRASP:
                rospy.loginfo("状态: TRY_GRASP")
                self.gripper_group.set_named_target("open")
                self.gripper_group.go(wait=True)
                result = self.track_target_pose(target_full_pos=self.object_pose)
                if not result:
                    return
                if self.state == GraspStage.TRY_GRASP:
                    rospy.loginfo("ROV到位但物体不在夹爪中，上浮，PREPARE_GRASP")
                    self.state = GraspStage.PREPARE_GRASP
                
            elif self.state == GraspStage.REDIRECT:
                rospy.loginfo("状态: REDIRECT")
                # 调整ROV朝向目标地点
                destination_direction = Pose()
                destination_direction.position = self.rov_pos.position
                destination_direction.position.z -= 0.5
                target_yaw = np.arctan2(self.destination_pose.position.y - self.rov_pos.position.y,
                                        self.destination_pose.position.x - self.rov_pos.position.x)
                q = tf.transformations.quaternion_from_euler(0, 0, target_yaw)
                destination_direction.orientation.x = q[0]
                destination_direction.orientation.y = q[1]
                destination_direction.orientation.z = q[2]
                destination_direction.orientation.w = q[3]
                result = self.track_target_pose(target_full_pos=destination_direction)
                if not result:
                    return
                self.state = GraspStage.TRANSPORTING
                
            elif self.state == GraspStage.TRANSPORTING:
                rospy.loginfo("状态: TRANSPORTING")
                result = self.track_target_pose(target_full_pos=self.destination_pose)
                if not result:
                    return
                self.gripper_group.set_named_target("open")
                self.gripper_group.go(wait=True)
                rospy.sleep(1.5)
                
                if self.is_mission_success():
                    self.state = GraspStage.SUCCESS
                else:
                    self.state = GraspStage.INIT

            elif self.state == GraspStage.SUCCESS:
                rospy.loginfo("状态: 任务成功，用时: {:.1f}秒".format((rospy.Time.now() - self.start_time).to_sec()))
                self.collect_instruction.publish("success")
                rospy.sleep(1.0)
                break

            self.rate.sleep()

        moveit_commander.roscpp_shutdown()

if __name__ == '__main__':
    try:
        ArmGripperStateMachine()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass