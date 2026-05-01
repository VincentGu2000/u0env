#!/usr/bin/env python
import rospy
import threading
import time
import os
import pickle
import cv2
import shutil

import numpy as np
np.float = float
from cv_bridge import CvBridge

from datetime import datetime
from sensor_msgs.msg import Image, Imu, JointState, Range, FluidPressure, CameraInfo, LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose, PoseStamped
from std_msgs.msg import Float64MultiArray, Int16, String
from stonefish_ros.msg import DVL, INS
import copy

class VLADataCollector:
    def __init__(self):
        rospy.sleep(3.0)  # 等待仿真初始化
        rospy.init_node('vla_data_collector', anonymous=True)

        # 读取参数
        try:
            self.sample_rate = rospy.get_param("~sample_rate", 10.0)
        except KeyError:
            rospy.logwarn("未找到 ~sample_rate 参数，使用默认值 10.0 Hz")
            self.sample_rate = 10.0
        try:
            self.data_path = rospy.get_param("~save_dir", os.getcwd())
        except KeyError:
            rospy.logwarn("未找到 ~save_dir 参数，使用当前工作目录")
            self.data_path = "./dataset/episode0"
        # 如果文件夹已经存在则清空，避免数据混合
        if os.path.exists(self.data_path):
            shutil.rmtree(self.data_path)
        os.makedirs(self.data_path, exist_ok=True)

        self.image_save_dir = os.path.join(self.data_path, "images")
        self.right_cam_dir = os.path.join(self.image_save_dir, "right")
        self.left_cam_dir = os.path.join(self.image_save_dir, "left")
        self.hand_cam_dir = os.path.join(self.image_save_dir, "hand")
        self.dcam_dir = os.path.join(self.image_save_dir, "dcam")
        self.fls_dir = os.path.join(self.image_save_dir, "fls_image")
        os.makedirs(self.right_cam_dir, exist_ok=True)
        os.makedirs(self.left_cam_dir, exist_ok=True)
        os.makedirs(self.hand_cam_dir, exist_ok=True)
        os.makedirs(self.dcam_dir, exist_ok=True)
        os.makedirs(self.fls_dir, exist_ok=True)

        # 数据缓存
        self.latest_data = {
            'timestamp': None,  # 采样时间戳
            'instruction': "",  # 用户输入的采集指令
            'observation': {
                'image': {  # 图像数据
                    'left_camera_info': None,
                    'left_image': None,
                    'right_camera_info': None,
                    'right_image': None,
                    'hand_camera_info': None,
                    'hand_image': None,
                    'dcam_info': None,
                    'dcam': None,
                    'fls_image': None,      # FLS图像（sensor_msgs/Image）
                    'fls_display': None,    # FLS显示图像（sensor_msgs/Image）
                },
                'state': {  # 传感器数据
                    # 这部分是仿真直接给出的世界坐标系下的真值，实际无法直接获得
                    'odom': None,           # ROV位姿消息（nav_msgs/Odometry）
                    'object_odom': None,    # 物体位姿消息（nav_msgs/Odometry）

                    # 实际根据如下传感器数据估计ROV在世界坐标系下的位姿
                    'pressure': None,       # 压力传感器消息（sensor_msgs/FluidPressure）
                    'imu': None,            # IMU消息（sensor_msgs/Imu）
                    'dvl': None,            # DVL消息（stonefish_ros/DVL）
                    'altitude': None,       # 水下高度传感器消息（sensor_msgs/Range）
                    'multibeam': None,      # 多波束测深消息（sensor_msgs/LaserScan）
                    'ins': None,            # INS消息（stonefish_ros/INS）

                    # 机械臂数据，实际可获取
                    'joint_states': None,   # 机械臂关节状态（sensor_msgs/JointState）
                    'ee_pose': None,        # 末端执行器位姿（geometry_msgs/PoseStamped）
                },
            },
            'action': {  # ROV数据
                'target_pose': None,    # ROV目标位姿（geometry_msgs/PoseStamped）
                'pwm': None,            # 推进器PWM值（std_msgs/Float64MultiArray.data）
                'ee_target_pose': None, # 机械臂末端目标位姿（geometry_msgs/PoseStamped）
                'desired_joint_state': None, # 机械臂期望关节状态（sensor_msgs/JointState）
            },
            'reward': None,     # 奖励值（一般在强化学习时使用）
            'done': 0,          # 当前任务进度，完成任务为True
        }

        self.image_cache = {
            'left_image': None,
            'right_image': None,
            'hand_image': None,
            'dcam': None,
            'fls_image': None,
            'fls_display': None,
        }
        self.cvbridge = CvBridge()

        # 订阅所有话题
        rospy.Subscriber("/bluerov2/left/camera_info", CameraInfo, lambda msg: self.update_latest(['observation', 'image', 'left_camera_info'], msg))
        rospy.Subscriber("/bluerov2/left/image_color", Image, self.left_image_callback)
        rospy.Subscriber("/bluerov2/right/camera_info", CameraInfo, lambda msg: self.update_latest(['observation', 'image', 'right_camera_info'], msg))
        rospy.Subscriber("/bluerov2/right/image_color", Image, self.right_image_callback)
        rospy.Subscriber("/bluerov2/hand/camera_info", CameraInfo, lambda msg: self.update_latest(['observation', 'image', 'hand_camera_info'], msg))
        rospy.Subscriber("/bluerov2/hand/image_color", Image, self.hand_image_callback)
        rospy.Subscriber("/bluerov2/dcam/camera_info", CameraInfo, lambda msg: self.update_latest(['observation', 'image', 'dcam_info'], msg))
        rospy.Subscriber("/bluerov2/dcam/image_depth", Image, self.dcam_callback)
        rospy.Subscriber("/bluerov2/fls/image", Image, self.fls_image_callback)
        rospy.Subscriber("/bluerov2/fls/display", Image, self.fls_display_callback)

        rospy.Subscriber("/bluerov2/odometry", Odometry, lambda msg: self.update_latest(['observation', 'state', 'odom'], msg))
        rospy.Subscriber("/box/odometry", Odometry, lambda msg: self.update_latest(['observation', 'state', 'object_odom'], msg))
        rospy.Subscriber("/bluerov2/pressure", FluidPressure, lambda msg: self.update_latest(['observation', 'state', 'pressure'], msg))
        rospy.Subscriber("/bluerov2/imu", Imu, lambda msg: self.update_latest(['observation', 'state', 'imu'], msg))
        rospy.Subscriber("/bluerov2/dvl_sim", DVL, lambda msg: self.update_latest(['observation', 'state', 'dvl'], msg))
        rospy.Subscriber("/bluerov2/altitude", Range, lambda msg: self.update_latest(['observation', 'state', 'altitude'], msg))
        rospy.Subscriber("/bluerov2/multibeam", LaserScan, lambda msg: self.update_latest(['observation', 'state', 'multibeam'], msg))
        rospy.Subscriber("/bluerov2/INS", INS, lambda msg: self.update_latest(['observation', 'state', 'ins'], msg))

        rospy.Subscriber("/joint_states", JointState, lambda msg: self.update_latest(['observation', 'state', 'joint_states'], msg))
        rospy.Subscriber("/alpha_ee_pose", PoseStamped, lambda msg: self.update_latest(['observation', 'state', 'ee_pose'], msg))

        rospy.Subscriber("/bluerov2/target_pose", Pose, lambda msg: self.update_latest(['action', 'target_pose'], msg))
        rospy.Subscriber("/bluerov2/setpoint/pwm", Float64MultiArray, lambda msg: self.update_latest(['action', 'pwm'], msg.data))
        rospy.Subscriber("/alpha_ee_target_pose", PoseStamped, lambda msg: self.update_latest(['action', 'ee_target_pose'], msg))
        rospy.Subscriber("/bluerov2/desired_joint_state", JointState, lambda msg: self.update_latest(['action', 'desired_joint_state'], msg))

        # 用于接收自然语言指令，启动或终止采集
        rospy.Subscriber("/collect_instruction", String, self.instruction_callback)

        # 用于通知 planner 数据采集器已就绪
        self.ready_publisher = rospy.Publisher("/data_collector_ready", String, queue_size=1)

        self.collecting = False
        self.output_data = []
        self.frame_count = None

        # 数据就绪检查配置
        self.required_images = ['left_image', 'right_image', 'hand_image']  # 必须的图像
        self.required_states = ['odom', 'imu', 'dvl']  # 必须的状态数据

        # 控制台输入指令
        # self.listen_thread = threading.Thread(target=self.listen_instruction)
        # self.listen_thread.start()

    def check_data_ready(self):
        """检查所有必要数据是否已就绪"""
        missing = []
        for key in self.required_images:
            if self.image_cache.get(key) is None:
                missing.append(f"图像 {key}")
        for key in self.required_states:
            if self.latest_data['observation']['state'].get(key) is None:
                missing.append(f"状态 {key}")
        if missing:
            return False, f"未就绪: {', '.join(missing)}"
        return True, "数据已就绪"

    def wait_until_ready(self, timeout=60.0):
        """等待数据就绪，带超时"""
        rospy.loginfo("等待数据就绪...")
        start_time = time.time()
        while time.time() - start_time < timeout:
            ready, msg = self.check_data_ready()
            if ready:
                rospy.loginfo(msg)
                return True
            rospy.logwarn_throttle(1.0, f"等待数据就绪: {msg}")
            rospy.sleep(0.2)
        rospy.logerr(f"数据就绪超时 ({timeout}s)")
        return False

    def listen_instruction(self):
        while not rospy.is_shutdown():
            instruction = input("\n请输入指令开始采集 (输入 exit 退出)：\n>>> ")
            if instruction.strip().lower() == "exit":
                rospy.signal_shutdown("用户中止采集。")
                return
            self.latest_data['instruction'] = instruction
            self.start_collecting()

    def instruction_callback(self, msg):
        instruction = msg.data.strip()
        if instruction.lower() == "exit":
            rospy.logwarn("收到退出指令，关闭数据采集节点。")
            self.collecting = False
            rospy.signal_shutdown("用户中止采集")
            return
        elif instruction.lower() == "stop":
            rospy.logwarn("收到停止采集指令，停止当前采集。")
            self.collecting = False
            return
        elif instruction.lower() == "success":
            self.latest_data['done'] = 1
            self.save_sample()
            rospy.logwarn("任务成功，停止当前采集。")
            self.collecting = False
            return
        else:
            rospy.logwarn(f"[DataCollector] 收到采集指令: {instruction}")
            self.latest_data['instruction'] = instruction
            self.start_collecting()

    def start_collecting(self):
        # 等待数据就绪
        if not self.wait_until_ready(timeout=30.0):
            rospy.logerr("数据就绪超时，取消采集")
            return

        self.frame_count = 0
        self.collecting = True
        self.output_data = []
        rospy.loginfo("开始采集数据。")

        # 通知 planner 数据采集器已就绪，可以启动状态机
        self.ready_publisher.publish("start")

        rate = rospy.Rate(self.sample_rate)
        while not rospy.is_shutdown() and self.collecting:
            self.save_sample()
            rate.sleep()

    def save_sample(self):
        frame_count = self.frame_count
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.latest_data['timestamp'] = timestamp

        # 保存图像为文件，并记录路径
        left_path = None
        right_path = None
        hand_path = None
        dcam_path = None
        fls_image_path = None
        fls_display_path = None

        # 图像保存
        left_img = self.image_cache['left_image']
        if left_img is not None:
            left_path = os.path.join(self.left_cam_dir, f"{frame_count}.jpg")
            cv2.imwrite(left_path, left_img)
        right_img = self.image_cache['right_image']
        if right_img is not None:
            right_path = os.path.join(self.right_cam_dir, f"{frame_count}.jpg")
            cv2.imwrite(right_path, right_img)
        hand_img = self.image_cache['hand_image']
        if hand_img is not None:
            hand_path = os.path.join(self.hand_cam_dir, f"{frame_count}.jpg")
            cv2.imwrite(hand_path, hand_img)
        dcam = self.image_cache['dcam']
        if dcam is not None:
            dcam_path = os.path.join(self.dcam_dir, f"{frame_count}.png")
            cv2.imwrite(dcam_path, dcam)
        fls_img = self.image_cache['fls_image']
        if fls_img is not None:
            fls_image_path = os.path.join(self.fls_dir, f"{frame_count}.npy")
            np.save(fls_image_path, fls_img)
        fls_disp = self.image_cache['fls_display']
        if fls_disp is not None:
            fls_display_path = os.path.join(self.fls_dir, f"{frame_count}.npy")
            np.save(fls_display_path, fls_disp)

        # 拷贝数据并补充路径信息
        sample = copy.deepcopy(self.latest_data)
        def rel(p):  # 转换为相对路径
            return os.path.relpath(p, self.image_save_dir) if p is not None else None
        sample['observation']['image']['left_image'] = rel(left_path if left_img is not None else None)
        sample['observation']['image']['right_image'] = rel(right_path if right_img is not None else None)
        sample['observation']['image']['hand_image'] = rel(hand_path if hand_img is not None else None)
        sample['observation']['image']['dcam'] = rel(dcam_path if dcam is not None else None)
        sample['observation']['image']['fls_image'] = rel(fls_image_path if fls_img is not None else None)
        sample['observation']['image']['fls_display'] = rel(fls_display_path if fls_disp is not None else None)

        self.output_data.append(sample)
        # print(f"[{timestamp}] 采样完成。")

        # 保存为pkl（可选：每个样本单独保存或最后统一保存）
        pkl_path = os.path.join(self.data_path, f"{frame_count}.pkl")
        with open(pkl_path, 'wb') as f:
            pickle.dump(sample, f)
        self.frame_count += 1

    def to_serializable(self, obj):
        """递归转换ROS消息/复杂对象为可序列化的基本类型"""
        # ROS message
        if hasattr(obj, "__slots__") and hasattr(obj, "_slot_types"):
            result = {}
            for slot in obj.__slots__:
                result[slot] = self.to_serializable(getattr(obj, slot))
            return result
        # numpy array
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        # list/tuple
        if isinstance(obj, (list, tuple)):
            return [self.to_serializable(x) for x in obj]
        # dict
        if isinstance(obj, dict):
            return {k: self.to_serializable(v) for k, v in obj.items()}
        # 基本类型
        if isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        # 兜底（其他未知对象，先转成字符串）
        return str(obj)

    def update_latest(self, keys, value):
        """递归更新self.latest_data的多级key"""
        d = self.latest_data
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = self.to_serializable(value)

    def left_image_callback(self, msg):
        try:
            # 转换 ROS Image 消息为 numpy array (RGB8或BGR8)
            img = self.cvbridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.image_cache['left_image'] = img
        except Exception as e:
            rospy.logwarn(f"left_image_callback 转换失败: {e}")

    def right_image_callback(self, msg):
        try:
            img = self.cvbridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.image_cache['right_image'] = img
        except Exception as e:
            rospy.logwarn(f"right_image_callback 转换失败: {e}")

    def hand_image_callback(self, msg):
        try:
            img = self.cvbridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.image_cache['hand_image'] = img
        except Exception as e:
            rospy.logwarn(f"hand_image_callback 转换失败: {e}")

    def dcam_callback(self, msg):
        try:
            # 深度图通常是32FC1或16UC1
            depth_img = self.cvbridge.imgmsg_to_cv2(msg) # shape: H x W, dtype=float32 or uint16
            if msg.encoding == "32FC1":
                # 如果是32位浮点深度图，转换为uint16（假设以毫米为单位）
                depth_img = np.clip(depth_img * 1000, 0, 65535).astype(np.uint16)
            elif msg.encoding == "16UC1":
                # 如果是16位无符号整数深度图，直接使用
                depth_img = depth_img.astype(np.uint16)
            else:
                rospy.logwarn(f"dcam_callback 不支持的编码格式: {msg.encoding}")
            self.image_cache['dcam'] = depth_img
        except Exception as e:
            rospy.logwarn(f"dcam_callback 转换失败: {e}")

    def fls_image_callback(self, msg):
        img = self.cvbridge.imgmsg_to_cv2(msg)
        self.image_cache['fls_image'] = img

    def fls_display_callback(self, msg):
        img = self.cvbridge.imgmsg_to_cv2(msg)
        self.image_cache['fls_display'] = img

if __name__ == "__main__":
    try:
        collector = VLADataCollector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
