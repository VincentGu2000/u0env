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
import tf
from tf.transformations import quaternion_from_euler, euler_from_quaternion

class FollowStage(enum.Enum):
    INIT = "初始状态"
    HOMING = "返回"
    SUCCESS = "任务成功"

# 导航类场景：只需到达终点
NAVIGATION_SCN_TYPES = {"astar", "lake"}
# 扫描类场景：宽松容差 + 50%路径点
SCAN_SCN_TYPES = {"ship_modern", "ship_ancient"}

class TrajChecker:
    def __init__(self):
        rospy.init_node('traj_checker', anonymous=True)

        rospy.Subscriber('/bluerov2/odometry', Odometry, self.rov_odom_callback)

        self.state = FollowStage.INIT
        self.rov_pos = Pose()

        # 订阅自然语言指令
        rospy.Subscriber("/collect_instruction", String, self.instruction_callback)
        self.collect_instruction = rospy.Publisher("/collect_instruction", String, queue_size=1)
        rospy.loginfo("TrajChecker 已启动，等待自然语言指令...")

        # --- 读取路径文件 traj_path.npy ---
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
                save_path = os.path.join(log_dir, f"episode_{ep_num}_traj.npy")
            else:
                # 兼容旧方式，从当前目录读取
                save_path = os.path.join(os.path.dirname(__file__), "traj_path.npy")
            
            path_array = np.load(save_path, allow_pickle=True)
            self.path_list = path_array.tolist()  # 转成 list[(x,y,z,yaw), ...]
            rospy.loginfo(f"[INFO] 已加载路径，共 {len(self.path_list)} 个点")
        except Exception as e:
            rospy.logerr(f"[ERROR] 加载路径文件失败: {e}")
            self.path_list = []

        # --- 确定评估模式 ---
        scn_type = rospy.get_param("~scn_type", "")
        if scn_type in NAVIGATION_SCN_TYPES:
            self.tracking_mode = "navigation"
            rospy.loginfo(f"[INFO] 评估模式: 导航 (scn_type={scn_type})，只需到达终点")
        elif scn_type in SCAN_SCN_TYPES:
            self.tracking_mode = "scan"
            rospy.loginfo(f"[INFO] 评估模式: 扫描 (scn_type={scn_type})，宽松容差 + 到达终点 + ≥50%路径点")
        else:
            self.tracking_mode = "inspection"
            rospy.loginfo(f"[INFO] 评估模式: 巡检 (scn_type={scn_type})，需到达终点 + ≥75%路径点")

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
            writer.writerow(["time", "rov_x", "rov_y", "rov_z", "rov_roll", "rov_pitch", "rov_yaw",
                             "endpoint_dx", "endpoint_dy", "endpoint_dz", "endpoint_distance"])

        rospy.sleep(2.0)

    def instruction_callback(self, msg):
        instruction = msg.data.strip()
        rospy.loginfo(f"[TrajChecker] 收到指令: {instruction}")

        if instruction.lower() in ["exit", "stop", "success"]:
            rospy.loginfo(f"[TrajChecker] 指令 {instruction}，节点不执行控制")
            return
        else:
            rospy.loginfo("启动轨迹检查...")
            self.run()

    def rov_odom_callback(self, msg):
        self.rov_pos = msg.pose.pose

    def angle_diff(self, a, b):
        """计算两个角度的最小差值，范围 [-pi, pi]"""
        d = a - b
        while d > np.pi:
            d -= 2*np.pi
        while d < -np.pi:
            d += 2*np.pi
        return abs(d)

    def get_rov_euler(self):
        """获取ROV的欧拉角"""
        if self.rov_pos is None:
            return 0.0, 0.0, 0.0
        quat = [self.rov_pos.orientation.x, self.rov_pos.orientation.y,
                self.rov_pos.orientation.z, self.rov_pos.orientation.w]
        roll, pitch, yaw = euler_from_quaternion(quat)
        return roll, pitch, yaw

    def log_trajectory(self, endpoint_pos):
        """记录ROV轨迹点到CSV"""
        if self.rov_pos is None:
            return

        rov_x = self.rov_pos.position.x
        rov_y = self.rov_pos.position.y
        rov_z = self.rov_pos.position.z
        roll, pitch, yaw = self.get_rov_euler()

        # 计算到终点的距离
        dx = endpoint_pos[0] - rov_x
        dy = endpoint_pos[1] - rov_y
        dz = endpoint_pos[2] - rov_z
        distance = np.sqrt(dx*dx + dy*dy + dz*dz)

        with open(self.log_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().isoformat(),
                             f"{rov_x:.4f}", f"{rov_y:.4f}", f"{rov_z:.4f}",
                             f"{roll:.4f}", f"{pitch:.4f}", f"{yaw:.4f}",
                             f"{dx:.4f}", f"{dy:.4f}", f"{dz:.4f}", f"{distance:.4f}"])

    def check_points_reached(self, pos_tol=2.0, yaw_tol=0.5, timeout_per_point=120):
        """
        对所有路径点进行匹配检查，错过一个点不影响其他点
        同时记录ROV轨迹数据
        """
        start_time = rospy.Time.now()
        num_points = len(self.path_list)
        reached_flags = [False] * num_points
        rate = rospy.Rate(2)  # 每秒检查两次

        # 终点坐标（路径最后一个点）
        endpoint_pos = (self.path_list[-1][0], self.path_list[-1][1], self.path_list[-1][2])

        while not rospy.is_shutdown():
            all_reached = True
            for idx, (x, y, z, yaw) in enumerate(self.path_list):
                if reached_flags[idx]:
                    continue  # 已到达的点跳过

                # 目标点
                target_pose = Pose()
                target_pose.position.x = x
                target_pose.position.y = y
                target_pose.position.z = z
                quat = quaternion_from_euler(0, 0, yaw)
                target_pose.orientation.x = quat[0]
                target_pose.orientation.y = quat[1]
                target_pose.orientation.z = quat[2]
                target_pose.orientation.w = quat[3]

                # 位置误差
                dx = target_pose.position.x - self.rov_pos.position.x
                dy = target_pose.position.y - self.rov_pos.position.y
                dz = target_pose.position.z - self.rov_pos.position.z
                pos_error = np.sqrt(dx*dx + dy*dy + dz*dz)

                # 偏航角误差
                _, _, target_yaw = euler_from_quaternion([
                    target_pose.orientation.x,
                    target_pose.orientation.y,
                    target_pose.orientation.z,
                    target_pose.orientation.w
                ])
                _, _, rov_yaw = euler_from_quaternion([
                    self.rov_pos.orientation.x,
                    self.rov_pos.orientation.y,
                    self.rov_pos.orientation.z,
                    self.rov_pos.orientation.w
                ])
                yaw_error = self.angle_diff(target_yaw, rov_yaw)
                
                if pos_error <= pos_tol and yaw_error <= yaw_tol:
                    reached_flags[idx] = True
                    reached_count = sum([1 for r in reached_flags if r])
                    rospy.loginfo(f"[INFO] 到达目标点 {idx+1}/{num_points}  "
                                f"(已到达: {reached_count}/{num_points}, "
                                f"位置误差={pos_error:.3f}, 偏航误差={yaw_error:.3f})")
                else:
                    all_reached = False

            # 记录ROV轨迹
            self.log_trajectory(endpoint_pos)

            elapsed = (rospy.Time.now() - start_time).to_sec()
            if all_reached:
                rospy.loginfo("[INFO] 所有目标点已到达 ")
                break
            # 终点已到达但并非所有目标点都到达，立即退出
            if reached_flags[-1]:
                rospy.loginfo(f"[INFO] 已到达终点，结束检查 (到达目标点: {sum([1 for r in reached_flags if r])}/{num_points})")
                break
            if elapsed > timeout_per_point * num_points:
                rospy.logwarn("[WARN] 超时检查完轨迹")
                break

            rate.sleep()

        return reached_flags

    def run(self):
        rospy.loginfo(f"[INFO] 开始轨迹检查 (模式: {self.tracking_mode})")
        # 根据模式设置容差
        if self.tracking_mode == "scan":
            reached_flags = self.check_points_reached(pos_tol=5.0, yaw_tol=1.0)
        elif self.tracking_mode == "navigation":
            reached_flags = self.check_points_reached(pos_tol=1.0, yaw_tol=3.14)
        else:
            reached_flags = self.check_points_reached(pos_tol=2.0, yaw_tol=0.5)
        num_points = len(reached_flags)
        reached_count = sum([1 for r in reached_flags if r])
        endpoint_reached = reached_flags[-1] if num_points > 0 else False

        rospy.loginfo(f"[INFO] 到达目标点数量: {reached_count}/{num_points}")
        rospy.loginfo(f"[INFO] 终点到达: {endpoint_reached}")

        # 统一判定逻辑：所有任务都需要到达终点
        if self.tracking_mode == "navigation":
            # 导航模式：只需到达终点
            if endpoint_reached:
                rospy.loginfo("[INFO] 导航模式：已到达终点，任务成功")
                self.state = FollowStage.SUCCESS
                for _ in range(10):
                    self.collect_instruction.publish("success")
                    rospy.sleep(0.5)
            else:
                rospy.logwarn("[WARN] 导航模式：未到达终点，任务失败")
                self.state = FollowStage.HOMING
                for _ in range(10):
                    self.collect_instruction.publish("exit")
                    rospy.sleep(0.5)
        else:
            # 巡检模式：需要到达终点 + ≥75%路径点
            threshold = 0.5 if self.tracking_mode == "scan" else 0.75
            if endpoint_reached and reached_count >= threshold * num_points:
                rospy.loginfo(f"[INFO] {self.tracking_mode}模式：到达终点且经过 {reached_count}/{num_points} 个点，任务成功")
                self.state = FollowStage.SUCCESS
                for _ in range(10):
                    self.collect_instruction.publish("success")
                    rospy.sleep(0.5)
            else:
                reason = []
                if not endpoint_reached:
                    reason.append("未到达终点")
                if reached_count < threshold * num_points:
                    reason.append(f"经过点数不足 ({reached_count}/{num_points} < {threshold*100:.0f}%)")
                rospy.logwarn(f"[WARN] {self.tracking_mode}模式：{'，'.join(reason)}，任务失败")
                self.state = FollowStage.HOMING
                for _ in range(10):
                    self.collect_instruction.publish("exit")
                    rospy.sleep(0.5)

        rospy.sleep(1.0)
        rospy.loginfo(f"[INFO] 日志已保存到：{self.log_file}")

if __name__ == '__main__':
    try:
        TrajChecker()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
