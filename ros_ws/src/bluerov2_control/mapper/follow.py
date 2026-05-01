#!/usr/bin/env python3

import argparse
import random
import math
import re
import shutil
import os
import rospkg
import numpy as np

# 路径配置
rospack = rospkg.RosPack()
scn_pack_path = rospack.get_path('stonefish_bluerov2')

# 场景配置字典 - 根据场景类型选择不同配置
SCENARIO_CONFIGS = {
    "pipesea": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_pipesea.scn",
        "pool_size": (10.5, 40, 10.5),
        "deep_pool_size": (0, 0, 0),
        "deep_pool_center": (0, 0, 0),
        "num_include_copies": 28,
        "robot_range": {"x": (-2, 2), "y": (-18, -17), "z": (9.0, 9.5)},
        "forbidden_points": [
            (0, 15.5), (0, 15), (0, 13), (0, 11), (0, 9), (0, 7), (0, 5.5), (0, 4), (0, 2.5), (0, 1.5), (0, 0), (0, -1.5), (0, -3), (0, -4.5), (0, -5.5), (0, -6.5),
            (0, -8), (0, -10), (0, -12), (0, -14), (0, -15), (0, -15.5)
        ],
        "path_list": [
            (0.0, -15.0, 8.0, 1.57),
            (0.0, -13.5, 8.0, 1.57),
            (0.0, -12.0, 8.0, 1.57),
            (0.0, -10.5, 8.0, 1.57),
            (0.0, -9.5, 8.0, 1.57),
            (0.0, -7.0, 8.0, 1.57),
            (0.0, -6.5, 8.0, 1.57),
            (0.0, -4.0, 8.0, 1.57),
            (0.0, -3.5, 8.0, 1.57),
            (0.0, -2.5, 8.0, 1.57),
            (0.0, -1.0, 8.0, 1.57),
            (0.0, 1.00, 8.0, 1.57),
            (0.0, 2.50, 8.0, 1.57),
            (0.0, 4.00, 8.0, 1.57),
            (0.0, 5.50, 8.0, 1.57),
            (0.0, 6.50, 8.0, 1.57),
            (0.0, 9.00, 8.0, 1.57),
            (0.0, 9.50, 8.0, 1.57),
            (0.0, 11.0, 8.0, 1.57),
            (0.0, 12.5, 8.0, 1.57),
            (0.0, 13.5, 8.0, 1.57),
            (0.0, 15.0, 8.0, 1.57)
        ],
        "env_obj_file": "env_obj_pipe.scn",
        "yaw_target": None,  # 使用实际 target_pos
        "z_range": None,  # 使用默认 z 范围
        "replace_orientation": True,  # 替换机器人姿态
        "description": "管道条纹场景 - 长管道巡检",
    },
    "pipetank": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_pipetank.scn",
        "pool_size": (10.5, 11.5, 2.5),
        "deep_pool_size": (2, 5, 2),
        "deep_pool_center": (0, 2.75, 2.9),
        "num_include_copies": 0,
        "robot_range": {"x": (2.0, 2.5), "y": (-5.0, -3.0), "z": (1.5, 2)},
        "forbidden_points": [
            (1.254, -3.867), (2.426, -3.839), (2.832, -2.727), (2.913, -1.729),
            (2.407, -0.622), (1.333, -0.188), (0.312, -0.212), (-0.492, -0.009),
            (-0.707, 1.310), (-0.731, 2.808), (-1.125, 3.913), (-2.263, 3.946),
            (-2.676, 2.376), (-2.670, 0.409), (-2.627, -1.544), (-3.064, 3.159),
            (-4.623, 3.659)
        ],
        "path_list": [
            (1.254, -3.867, 1.0, -0.785),
            (2.426, -3.839, 1.0, 0.785),
            (2.832, -2.727, 1.0, 1.570),
            (2.813, -1.729, 1.0, 1.570),
            (2.407, -0.622, 1.0, 2.356),
            (1.333, -0.188, 1.0, 3.139),
            (0.312, -0.212, 1.0, 3.139),
            (-0.492, -0.009, 1.0, 2.356),
            (-0.707, 1.310, 1.0, 1.570),
            (-0.731, 2.808, 1.0, 1.570),
            (-1.125, 3.913, 1.0, 2.356),
            (-2.263, 3.946, 1.0, -2.356),
            (-2.676, 2.376, 1.0, -1.570),
            (-2.670, 0.409, 1.0, -1.570),
            (-2.627, -1.544, 1.0, -1.570),
            (-3.064, -3.159, 1.0, -2.356),
        ],
        "env_obj_file": "env_obj.scn",
        "yaw_target": (2.832, -2.727),  # 使用固定点计算 yaw
        "z_range": None,  # 使用默认 z 范围
        "replace_orientation": True,  # 替换机器人姿态
        "description": "管道水箱场景 - 水箱巡检",
    },
    "shiptrack": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_shiptrack.scn",
        "pool_size": (20.5, 41.5, 2.5),
        "deep_pool_size": (2, 5, 2),
        "deep_pool_center": (0, 2.75, 2.9),
        "num_include_copies": 0,
        "robot_range": {"x": (-1.5, -1.0), "y": (-17.0, -16.5), "z": (0.3, 0.5)},
        "forbidden_points": [],  # 空列表
        "path_list": [
            (0.0, -8.0, 0.3, 2.356),
            (-1.5, -6.5, 0.3, 0.785),
            (0.0, -5.0, 0.3, 1.570),
            (0.0, -2.5, 0.3, 2.356),
            (-1.5, -1.0, 0.3, 0.785),
            (0.0, 1.0, 0.3, 1.570),
            (0.0, 3.5, 0.3, 1.570),
            (0.0, 5.0, 0.3, 2.356),
            (-1.5, 6.5, 0.3, 2.356),
        ],
        "env_obj_file": "env_obj.scn",
        "yaw_target": (0.10, -15.0),  # 使用固定点计算 yaw（船只跟踪目标）
        "z_range": (1/36, 1),  # z 范围：pool_size[2]*1/36 到 pool_size[2]
        "replace_orientation": False,  # 不替换机器人姿态
        "description": "船只跟踪场景 - 固定路径巡检",
    },
}

# 通用场景特征
COMMON_FEATURES = {
    "min_distance": 0.4,
    "objects": ["stone", "shell", "grass", "coral", "redstone"],
    "target_name": "bluecyl",
    "forbidden_radius": 1.0,
}


class ScenarioManager:
    def __init__(self, paths, features, forbidden_points, path_list, env_obj_file, yaw_target, z_range=None, replace_orientation=True, task_code=None, episode_num=None, mode=None):
        self.paths = paths
        self.features = features
        self.template_path = self.paths["scn"] + ".template"
        self.template_path = self.template_path.replace("scnfile", "template")
        self.forbidden_points = forbidden_points
        self.path_list = path_list
        self.env_obj_file = env_obj_file
        self.yaw_target = yaw_target
        self.z_range = z_range  # z 范围因子 (min_factor, max_factor)，相对于 pool_size[2]
        self.replace_orientation = replace_orientation  # 是否替换机器人姿态
        self.task_code = task_code
        self.episode_num = episode_num
        self.mode = mode


    # ----------- 基础工具 -----------
    def read_file(self, path):
        with open(path, "r") as f:
            return f.read()

    def write_file(self, path, content):
        # 检查文件是否存在，若不存在则从对应template复制
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            shutil.copyfile(self.template_path, path)
            print(f"[INFO] 文件不存在，已从模板创建: {path}")
        with open(path, "w") as f:
            f.write(content)

    # ----------- 模板管理 -----------
    def ensure_template(self):
        """确保有模板文件，没有就用当前 scn 生成"""
        if not os.path.exists(self.template_path):
            shutil.copyfile(self.paths["scn"], self.template_path)
            print(f"[INFO] 模板文件不存在，已创建: {self.template_path}")
        else:
            print(f"[INFO] 已检测到模板文件: {self.template_path}")

    def load_from_template(self):
        """读取模板内容作为初始场景"""
        return self.read_file(self.template_path)

    # ----------- 随机位置生成器 -----------
    def generate_random_position(self, existing_positions, role="object"):
        while True:
            x = random.uniform(-self.features["pool_size"][0]/2, self.features["pool_size"][0]/2)
            y = random.uniform(-self.features["pool_size"][1]/2, self.features["pool_size"][1]/2)
            
            # 根据 z_range 配置计算 z 范围
            if self.z_range is not None:
                z_min = self.features["pool_size"][2] * self.z_range[0]
                z_max = self.features["pool_size"][2] * self.z_range[1]
            else:
                z_min = self.features["pool_size"][2] - 2
                z_max = self.features["pool_size"][2]
            z = random.uniform(z_min, z_max)

            # 机器人位置额外限制
            if role == "robot":
                robot_range = self.features.get("robot_range")
                if robot_range:
                    if not (robot_range["x"][0] <= x <= robot_range["x"][1] and
                            robot_range["y"][0] <= y <= robot_range["y"][1] and
                            robot_range["z"][0] <= z <= robot_range["z"][1]):
                        continue

            if self._in_deep_pool(x, y, z):
                continue
            if self._is_valid_position(x, y, z, existing_positions):
                existing_positions.append((x, y, z))
                return x, y, z


    def _in_deep_pool(self, x, y, z):
        cx, cy, cz = self.features["deep_pool_center"]
        sx, sy, sz = self.features["deep_pool_size"]
        return (cx - sx/2 <= x <= cx + sx/2 and
                cy - sy/2 <= y <= cy + sy/2 and
                cz - sz/2 <= z <= cz + sz/2)

    def _is_valid_position(self, x, y, z, existing_positions):
        # 1. 与已有位置保持最小距离
        for px, py, pz in existing_positions:
            if math.sqrt((x - px)**2 + (y - py)**2 + (z - pz)**2) < self.features["min_distance"]:
                return False

        # 2. 避开禁区点
        for fx, fy in self.forbidden_points:
            if math.sqrt((x - fx)**2 + (y - fy)**2) < self.features["forbidden_radius"]:
                return False

        return True

    def replace_jer_value(self, content, jer_value):
        """替换 scn 文件中的 jer 参数"""
        return re.sub(
            r'(jerlov=")[^"]*(")',
            lambda m: m.group(1) + f"{jer_value:.3f}" + m.group(2),
            content,
            count=1  # 只替换第一个匹配
        )

    def replace_sun_value(self, content, azimuth_range=(-180.0, 180.0), elevation_range=(30.0, 90.0)):
        azimuth = random.uniform(*azimuth_range)
        elevation = random.uniform(*elevation_range)
        return re.sub(
            r'(<sun\s+azimuth=")[^"]*("\s+elevation=")[^"]*(")',
            lambda m: f'{m.group(1)}{azimuth:.1f}{m.group(2)}{elevation:.1f}{m.group(3)}',
            content,
            count=1
        ), azimuth, elevation

    def calculate_robot_pose(self, robot_pos, target_pos):
        # 根据配置决定 yaw 计算方式
        if self.yaw_target is not None:
            # 使用固定点计算 yaw（pipetank）
            dx = self.yaw_target[0] - robot_pos[0]
            dy = self.yaw_target[1] - robot_pos[1]
        else:
            # 使用实际 target_pos 计算 yaw（pipesea）
            dx = target_pos[0] - robot_pos[0]
            dy = target_pos[1] - robot_pos[1]
        
        yaw = math.atan2(dy, dx)
        roll, pitch = 0.0, 0.0
        return (
            f"{robot_pos[0]:.3f} {robot_pos[1]:.3f} {robot_pos[2]:.3f}",
            f"{roll:.3f} {pitch:.3f} {yaw:.3f}",
            f"{target_pos[0]:.3f} {target_pos[1]:.3f} {target_pos[2]:.3f}"
        )

    def replace_robot_and_target(self, content, robot_pos, robot_ori, target_pos, target_rpy="0.0 0.0 0.0", target_name=None):
        if target_name is None:
            target_name = self.features["target_name"]

        # 替换机器人位置
        content = re.sub(
            r'(<arg name="position" value=")[^"]*(")',
            lambda m: m.group(1) + robot_pos + m.group(2),
            content,
            count=1
        )
        # 替换机器人姿态（根据配置决定是否替换）
        if self.replace_orientation:
            content = re.sub(
                r'(<arg name="orientation" value=")[^"]*(")',
                lambda m: m.group(1) + robot_ori + m.group(2),
                content,
                count=1
            )

                # 替换catch_target dynamic块（look/mesh/world_transform/传感器等）
        def target_repl(m):
            return f"""<looks>
        <look name="{target_name}_surface" rgb="0.7 0.7 0.7" roughness="0.6" metalness="0.3" texture="{target_name}/{target_name}.png"/>
    </looks>
    <dynamic name="{target_name}" type="model" physics="submerged">
        <physical>
            <mesh filename="cyl/cyl.obj" scale="1.0"/>
            <origin rpy="0.0 0.0 0.0" xyz="0.0 0.0 0.0"/>
        </physical>
        <visual>
            <mesh filename="{target_name}/{target_name}.obj" scale="1.0"/>
            <origin rpy="0.0 0.0 0.0" xyz="0.0 0.0 0.0"/>
        </visual>
        <material name="Target_obj"/>
        <look name="{target_name}_surface"/>
        <world_transform rpy="{target_rpy}" xyz="{target_pos}"/>
        <sensor name="odometry_box" type="odometry" rate="10.0">
            <origin rpy="0.0 0.0 0.0" xyz="0.0 0.0 0.0"/>
            <ros_publisher topic="/box/odometry"/>
        </sensor>
    </dynamic>"""

        # 匹配catch_target dynamic块（注释掉的也会被替换）
        content = re.sub(
            r'<looks>\s*<look name="catch_target_surface"[^>]*>.*?</looks>\s*<dynamic name="catch_target"[^>]*>.*?</dynamic>',
            target_repl,
            content,
            flags=re.DOTALL
        )
        return content


    def insert_objects(self, content, existing_positions, num_copies=1):
        blocks = []
        for _ in range(num_copies):
            positions = {}
            current_positions = existing_positions.copy()
            for obj_name in self.features["objects"]:
                positions[obj_name] = self.generate_random_position(current_positions)
            yaws = {obj: random.uniform(-math.pi, math.pi) for obj in self.features["objects"]}

            block = f'    <include file="$(find stonefish_bluerov2)/scenarios/objects/{self.env_obj_file}">\n'
            for obj_name in self.features["objects"]:
                x, y, _ = positions[obj_name]
                block += f'        <arg name="{obj_name}_position" value="{x:.3f} {y:.3f}"/>\n'
                block += f'        <arg name="{obj_name}_yaw" value="{yaws[obj_name]:.3f}"/>\n'
            block += '    </include>\n'
            blocks.append(block)

        return re.sub(r'</scenario>\s*$', "".join(blocks) + "\n</scenario>", content, flags=re.IGNORECASE)

    # ----------- 主流程 -----------
    def run(self):
        random.seed(None)

        # step1: 确保模板存在
        self.ensure_template()

        # step2: 从模板加载场景
        content = self.load_from_template()

        # step3: 替换 jer值与光照
        jer_value = 0.15
        content = self.replace_jer_value(content, jer_value)
        print(f"[INFO] 已设置 jer = {jer_value:.3f}")

        content, azimuth, elevation = self.replace_sun_value(content)
        print(f"[INFO] 已设置太阳角度 azimuth={azimuth:.1f}°, elevation={elevation:.1f}°")

        # step4: 随机机器人和目标位置，距离不大于1米
        max_dist = 1.0
        while True:
            robot_pos = self.generate_random_position([], role="robot")
            # 生成目标点，直到距离不大于3米
            for _ in range(100):
                target_pos = self.generate_random_position([robot_pos])
                dist = math.sqrt(
                    (robot_pos[0] - target_pos[0]) ** 2 +
                    (robot_pos[1] - target_pos[1]) ** 2 +
                    (robot_pos[2] - target_pos[2]) ** 2
                )
                if dist <= max_dist:
                    break
            else:
                # 100次都不满足，重新生成robot_pos
                continue
            break
        robot_position, robot_orientation, target_position = self.calculate_robot_pose(robot_pos, target_pos)
        content = self.replace_robot_and_target(content, robot_position, robot_orientation, target_position)
        print("[INFO] 已替换机器人和目标位置。")

        # step5: 插入随机物体
        content = self.insert_objects(content, [robot_pos, target_pos], self.features["num_include_copies"])
        print(f"[INFO] 已生成 {self.features['num_include_copies']} 个 include 块。")

        # step6: 写回到 scn
        self.write_file(self.paths["scn"], content)
        print("[INFO] 场景文件写回完成。")

        # 保存路径到对应任务的 logs 目录
        if self.task_code and self.episode_num:
            # 提取 episode 编号（如 episode0 -> 0）
            ep_match = re.search(r'\d+', self.episode_num)
            ep_num = ep_match.group() if ep_match else "0"
            # 根据模式选择保存目录
            mode_dir = "eval" if self.mode == "eval" else "origin"
            # 构建保存路径
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
            log_dir = os.path.join(project_root, "dataset", mode_dir, self.task_code, "logs")
            os.makedirs(log_dir, exist_ok=True)
            save_path = os.path.join(log_dir, f"episode_{ep_num}_traj.npy")
        else:
            # 兼容旧方式，保存到 planner 目录
            save_path = os.path.join(os.path.dirname(__file__), "../planner/traj_path.npy")
        np.save(save_path, np.array(self.path_list))
        print(f"[INFO] 固定路径已保存到 {save_path}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='场景生成器 - Pipe管道系列（含船只跟踪）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""可用场景类型:
  pipesea    - 管道条纹场景 - 长管道巡检
  pipetank   - 管道水箱场景 - 水箱巡检
  shiptrack  - 船只跟踪场景 - 固定路径巡检

示例:
  python pipe.py pipesea
  python pipe.py pipetank
  python pipe.py shiptrack"""
    )
    parser.add_argument(
        'scene_type',
        choices=SCENARIO_CONFIGS.keys(),
        help='场景类型'
    )
    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='列出所有可用的场景类型'
    )
    parser.add_argument(
        '--task_code',
        type=str,
        default=None,
        help='任务代码（用于保存路径文件，如origin_picknewpolicy2/pick_red_factory）'
    )
    parser.add_argument(
        '--episode_num',
        type=str,
        default=None,
        help='episode 编号（用于保存路径文件，如episode0）'
    )
    parser.add_argument(
        '--mode',
        type=str,
        default=None,
        choices=['collect', 'eval'],
        help='运行模式：collect（数据采集）或 eval（评估）'
    )
    return parser.parse_args()


def list_scenarios():
    """列出所有可用的场景类型"""
    print("可用的场景类型:")
    print("-" * 60)
    for name, config in SCENARIO_CONFIGS.items():
        print(f"  {name:<20} - {config['description']}")
    print("-" * 60)


if __name__ == "__main__":
    args = parse_args()
    
    if args.list:
        list_scenarios()
        exit(0)
    
    config = SCENARIO_CONFIGS[args.scene_type]
    print(f"[INFO] 选择的场景类型: {args.scene_type}")
    print(f"[INFO] 场景描述: {config['description']}")
    
    paths = {"scn": config["scn"]}
    features = {
        **COMMON_FEATURES,
        "pool_size": config["pool_size"],
        "deep_pool_size": config["deep_pool_size"],
        "deep_pool_center": config["deep_pool_center"],
        "num_include_copies": config["num_include_copies"],
        "robot_range": config.get("robot_range"),
    }
    
    manager = ScenarioManager(
        paths, features,
        config["forbidden_points"],
        config["path_list"],
        config["env_obj_file"],
        config.get("yaw_target"),
        config.get("z_range"),
        config.get("replace_orientation", True),
        args.task_code,
        args.episode_num,
        args.mode
    )
    manager.run()
