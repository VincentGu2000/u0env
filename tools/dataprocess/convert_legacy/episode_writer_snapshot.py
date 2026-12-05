#!/usr/bin/env python
# episode-v2 数据布局（均位于 episode 根目录，pkl 内路径为相对此根）：
#   frames.pkl        pickle 流：纯帧记录，每个保留帧 1 条 dict（逐帧追加+flush）；格式说明见本文件头注释
#   videos/<cam>.mp4  采集时流式写 <cam>.mkv（崩溃可播），finalize 时 ffmpeg -c copy 无损 remux，成功后删 mkv
#   images/dcam/i.png 深度图逐帧 PNG（uint16 毫米），不堆叠
#   声呐 fls_image/fls_display：逐帧 zlib 压缩嵌入 frames.pkl 所属帧记录（2026-12 起替代 fls.npz 整包写出）
#   meta.json         episode 摘要；其存在即 episode 完整结束的标志（崩溃 episode 无此文件）
# 对齐不变式：第 i 条 pkl == 各视频第 i 帧 == fls 嵌入字段所属帧；dcam/i.png 存在时同属第 i 帧
# 缺帧规则：相机集合由首帧决定（left/right 必需，hand 可无——dataset_old 两相机数据）；
#           集合内任一路缺失或分辨率突变 → 整帧丢弃，所有流同步跳过，帧号不增加
# 视频文件引用不带扩展名（"videos/left"），读取端先找 .mp4、找不到回退 .mkv（remux 失败时保留 mkv）
import rospy
import threading
import time
import os
import json
import pickle
import zlib
import subprocess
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

from pathlib import Path


class _ImageioSink(object):
    """imageio-ffmpeg 流式 h264/mkv 写入。输入为 BGR 帧，内部转 RGB。"""
    def __init__(self, path, fps, size, log):
        import imageio
        self.path = Path(path)
        self._w = imageio.get_writer(
            str(path), fps=fps, codec="libx264", quality=None,
            macro_block_size=1,
            ffmpeg_params=["-crf", "18"])

    def append(self, img_bgr):
        self._w.append_data(np.ascontiguousarray(img_bgr[:, :, ::-1]))

    def close(self):
        self._w.close()


class _Cv2Sink(object):
    """cv2.VideoWriter 后备后端：优先 avc1(H264)，退化 MJPG（体积≈jpg 序列，仅保住流式与文件数）。"""
    def __init__(self, path, fps, size, log):
        for fourcc in ("avc1", "MJPG"):
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc),
                                fps, (size[1], size[0]))
            if w.isOpened():
                if fourcc == "MJPG":
                    log("cv2 无 H264 编码器，%s 退化为 MJPG（体积≈jpg序列）" % path, warn=True)
                self._w = w
                self.path = Path(path)
                return
            w.release()
        raise RuntimeError("cv2.VideoWriter 打开失败: %s" % path)

    def append(self, img_bgr):
        self._w.write(img_bgr)

    def close(self):
        self._w.release()


def _default_sink_cls():
    """视频后端选择：优先 imageio-ffmpeg（自带 ffmpeg 二进制，h264 有保证），缺则 cv2。"""
    try:
        import imageio  # noqa: F401
        import imageio_ffmpeg  # noqa: F401
        return _ImageioSink
    except ImportError:
        return _Cv2Sink


def _find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = None
    return exe


def _remux_to_mp4(mkv_path, log):
    """mkv 无损 remux 为 mp4（stream copy）。成功删 mkv 返回 mp4 路径；失败保留 mkv 返回 None。"""
    exe = _find_ffmpeg()
    if exe is None:
        log("无 ffmpeg 可用，保留 mkv 原始文件: %s" % mkv_path, warn=True)
        return None
    mp4 = mkv_path.with_suffix(".mp4")
    r = subprocess.run(
        [exe, "-y", "-loglevel", "error", "-i", str(mkv_path),
         "-c", "copy", "-movflags", "+faststart", str(mp4)])
    if r.returncode == 0 and mp4.exists() and mp4.stat().st_size > 0:
        os.remove(str(mkv_path))
        return mp4
    log("remux 失败，保留 mkv: %s" % mkv_path, warn=True)
    return None


class EpisodeWriter(object):
    """episode-v2 写出器：pkl 追加流 + 三路流式视频 + 声呐堆叠 + 深度逐帧 PNG。

    数据异常（缺帧/分辨率突变）→ add_frame 返回 False，整帧丢弃；
    基础设施故障（视频后端初始化失败等）→ 抛异常，由调用方终止本 episode。
    meta.json 只在 finalize 成功后写出，作为 episode 完整性的判据。
    """
    CAMERAS = ("left", "right", "hand")

    def __init__(self, root, fps, log=None, sink_cls=None):
        self.root = Path(root)
        self.fps = float(fps)
        self._log = log or (lambda msg, warn=False: print(("[WARN] " if warn else "") + str(msg)))
        self._sink_cls = sink_cls or _default_sink_cls()
        self._begun = False
        self._finalized = False

    def begin(self, instruction):
        if self._begun and not self._finalized:
            self.finalize(done=0)
        (self.root / "videos").mkdir(parents=True, exist_ok=True)
        (self.root / "images" / "dcam").mkdir(parents=True, exist_ok=True)
        self._instruction = instruction or ""
        self._pkl = open(self.root / "frames.pkl", "wb")
        self._sinks = {}
        self._sizes = {}
        self._cams = None
        self._fls_shape = {}
        self._frame_idx = 0
        self._begun = True
        self._finalized = False
        self._log("episode-v2 写出器就绪: %s（视频后端 %s）" % (self.root, self._sink_cls.__name__))
        return self

    def add_frame(self, sample, images, dcam, fls_image, fls_display):
        """images: {cam: BGR ndarray 或 None}；dcam/fls_*: ndarray 或 None（可缺，不影响保留）。
        返回 True 表示帧已保留。帧内写入顺序：视频 → dcam png → 声呐压缩 → pkl（pkl 落盘即该帧完整）。"""
        if not (self._begun and not self._finalized):
            raise RuntimeError("EpisodeWriter 未 begin 或已 finalize")
        # 相机集合由首个有效帧决定（dataset_old 等两相机数据无 hand）；left/right 为核心，缺失不建集合
        if self._cams is None:
            cams = tuple(c for c in self.CAMERAS if images.get(c) is not None)
            if not ("left" in cams and "right" in cams):
                self._log("丢帧 %d: left/right 缺失，无法确定相机集合" % self._frame_idx, warn=True)
                return False
            self._cams = cams
            if len(cams) < len(self.CAMERAS):
                self._log("相机集合 %s（缺 %s，两相机时代数据）"
                          % (list(cams), [c for c in self.CAMERAS if c not in cams]))
        cams = self._cams
        # 缺帧规则：集合内任一路缺失 → 整帧丢弃（集合外迟到的相机忽略，不扩集合）
        for cam in cams:
            if images.get(cam) is None:
                self._log("丢帧 %d: %s 缺失" % (self._frame_idx, cam), warn=True)
                return False
        # 形状守卫 + 惰性建流
        for cam in cams:
            img = images[cam]
            if img.ndim != 3 or img.shape[2] != 3:
                self._log("丢帧 %d: %s 形状异常 %s" % (self._frame_idx, cam, img.shape), warn=True)
                return False
            size = (int(img.shape[0]), int(img.shape[1]))
            if cam in self._sizes and self._sizes[cam] != size:
                self._log("丢帧 %d: %s 分辨率突变 %s -> %s"
                          % (self._frame_idx, cam, self._sizes[cam], size), warn=True)
                return False
            if cam not in self._sinks:
                mkv = self.root / "videos" / ("%s.mkv" % cam)
                try:
                    self._sinks[cam] = self._sink_cls(mkv, self.fps, size, self._log)
                except Exception as e:
                    self._log("视频后端初始化失败（%s）: %s" % (cam, e), warn=True)
                    raise
                self._sizes[cam] = size
        i = self._frame_idx
        # 1) 视频帧
        for cam in cams:
            self._sinks[cam].append(images[cam])
        # 2) 深度图：逐帧 PNG，缺失仅本路跳过（uint8 8mm 级量化在 dcam_callback 完成）
        has_dcam = False
        if dcam is not None:
            cv2.imwrite(str(self.root / "images" / "dcam" / ("%d.png" % i)), dcam)
            has_dcam = True
        # 3) 声呐：逐帧 zlib 压缩嵌入本帧 pkl 记录（随 4) 的 dump+flush 同步落盘，无收尾批量写）
        fls_fields = {}
        for key, arr in (("fls_image", fls_image), ("fls_display", fls_display)):
            if arr is not None:
                arr = np.ascontiguousarray(arr)
                shape = self._fls_shape.get(key)
                if shape is None:
                    self._fls_shape[key] = arr.shape
                elif arr.shape != shape:
                    self._log("帧 %d: %s 形状突变 %s -> %s，本帧该路按缺失处理"
                              % (i, key, shape, arr.shape), warn=True)
                    arr = None
            if arr is not None:
                fls_fields[key] = {
                    "zlib": zlib.compress(arr.tobytes(), 6),
                    "shape": tuple(arr.shape),
                    "dtype": arr.dtype.name,
                }
        # 4) pkl 引用（相对 episode 根目录）
        refs = sample.setdefault("observation", {}).setdefault("image", {})
        for cam, key in (("left", "left_image"), ("right", "right_image"), ("hand", "hand_image")):
            if cam in cams:
                refs[key] = {"file": "videos/%s" % cam, "frame": i}
            else:
                refs[key] = None  # 本 episode 无此相机（两相机时代数据）
        refs["dcam"] = ("images/dcam/%d.png" % i) if has_dcam else None
        for key in ("fls_image", "fls_display"):
            refs[key] = fls_fields.get(key)
        sample["frame"] = i
        pickle.dump(sample, self._pkl)
        self._pkl.flush()
        self._frame_idx += 1
        return True

    def finalize(self, done=0):
        if not self._begun or self._finalized:
            return
        self._finalized = True
        files = {"frames": "frames.pkl", "dcam_dir": "images/dcam"}
        video_files = {}
        for cam, sink in self._sinks.items():
            try:
                sink.close()
            except Exception as e:
                self._log("关闭 %s 视频失败: %s" % (cam, e), warn=True)
                continue
            mkv = self.root / "videos" / ("%s.mkv" % cam)
            if not mkv.exists():
                continue
            mp4 = _remux_to_mp4(mkv, self._log)
            video_files[cam] = "videos/%s" % (mp4.name if mp4 is not None else mkv.name)
        if video_files:
            files["videos"] = video_files
        try:
            self._pkl.close()
        except Exception:
            pass
        n = self._frame_idx
        meta = {
            "instruction": self._instruction,
            "frames": n, "fps": self.fps, "done": done,
            "files": files,
        }
        with open(str(self.root / "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        self._log("episode 完成: %d 帧 → %s" % (n, self.root))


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

        # episode-v2 写出器（目录布局在其 begin/finalize 内维护）
        self.writer = EpisodeWriter(self.data_path, fps=self.sample_rate, log=self._writer_log)
        self._save_lock = threading.Lock()
        rospy.on_shutdown(self._on_shutdown)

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

        # 数据就绪检查配置
        self.required_images = ['left_image', 'right_image', 'hand_image']  # 必须的图像
        self.required_states = ['odom', 'imu', 'dvl']  # 必须的状态数据

        # 控制台输入指令
        # self.listen_thread = threading.Thread(target=self.listen_instruction)
        # self.listen_thread.start()

        self.collecting = False

    def _writer_log(self, msg, warn=False):
        (rospy.logwarn if warn else rospy.loginfo)("[writer] %s" % msg)

    def _on_shutdown(self):
        """任意退出路径（exit 指令、Ctrl-C、异常）下尽力收尾：finalize 幂等，未 begin 时为空操作。"""
        self.collecting = False
        try:
            self.writer.finalize(done=self.latest_data.get('done', 0) or 0)
        except Exception as e:
            rospy.logerr("[writer] 收尾失败: %s" % e)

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

        self.collecting = True
        self.writer.begin(self.latest_data.get('instruction', ''))
        rospy.loginfo("开始采集数据。")

        # 通知 planner 数据采集器已就绪，可以启动状态机
        self.ready_publisher.publish("start")

        rate = rospy.Rate(self.sample_rate)
        try:
            while not rospy.is_shutdown() and self.collecting:
                self.save_sample()
                rate.sleep()
        finally:
            # 正常/中断路径统一收尾；崩溃（进程死亡）时无 meta.json，读取端以此判定不完整
            try:
                self.writer.finalize(done=self.latest_data.get('done', 0) or 0)
            except Exception as e:
                rospy.logerr("[writer] finalize 失败: %s" % e)

    def save_sample(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.latest_data['timestamp'] = timestamp

        # 拷贝数据；图像引用（视频/深度/声呐）由写出器按帧号回填
        sample = copy.deepcopy(self.latest_data)
        with self._save_lock:
            try:
                self.writer.add_frame(
                    sample,
                    images={cam: self.image_cache['%s_image' % cam] for cam in EpisodeWriter.CAMERAS},
                    dcam=self.image_cache.get('dcam'),
                    fls_image=self.image_cache.get('fls_image'),
                    fls_display=self.image_cache.get('fls_display'),
                )
            except Exception as e:
                # 基础设施故障（区别于缺帧丢弃）：终止本 episode，避免产出错位数据
                rospy.logerr("[writer] 写出异常，停止本 episode 采集: %s" % e)
                self.collecting = False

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
                return
            # 8 位量化（与 tools/dataprocess/requant_dcam_8bit.py 同一映射）：
            #   v8 = min(255, (d_mm + 4) // 8)，量程 0-2.048m、每级 8mm、四舍五入；
            #   恢复 d = v8 * 8 mm，255 即 ≥2.04m 饱和。PNG dtype 自描述，读取端按 dtype 分派。
            self.image_cache['dcam'] = np.minimum(
                (depth_img.astype(np.uint32) + 4) // 8, 255).astype(np.uint8)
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
