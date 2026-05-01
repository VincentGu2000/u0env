#!/usr/bin/env python3
"""
场景生成器 - Pick抓取系列
合并自 factory.py 和 shallow.py
支持浅水抓取和工厂抓取等多种场景
"""

import argparse
import random
import math
import re
import shutil
import os
import rospkg

# 路径配置
rospack = rospkg.RosPack()
scn_pack_path = rospack.get_path('stonefish_bluerov2')

# 场景配置字典 - 根据场景类型选择不同配置
SCENARIO_CONFIGS = {
    # ========== Factory 工厂场景 ==========
    "factory": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_alpha5_robotiq_factory.scn",
        "target_name": "bluecyl",
        "num_include_copies": 0,
        "target_range": {"x": (3.0, 5.0), "y": (-4, -2)},
        "jer_value": 0.15,
        "jer_random": False,
        "replace_sun": True,
        "replace_target": True,
        "pool_size": (10, -20, 12),
        "deep_pool_size": (0, 0, 0),  # 无深水池
        "deep_pool_center": (0, 0, 0),
        "z_range_factor": (None, None),  # 使用默认 z 范围
        "description": "工厂基础场景 - 抓取蓝色圆柱",
    },
    "factory_multi_red": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_alpha5_robotiq_factory_multi_red.scn",
        "target_name": "bluecyl",
        "num_include_copies": 0,
        "target_range": {"x": (3.0, 5.0), "y": (-4, -2)},
        "jer_value": 0.15,
        "jer_random": False,
        "replace_sun": True,
        "replace_target": True,
        "pool_size": (10, -20, 12),
        "deep_pool_size": (0, 0, 0),
        "deep_pool_center": (0, 0, 0),
        "z_range_factor": (None, None),
        "description": "工厂多干扰物场景 - 抓取蓝色圆柱",
    },
    "factory_multi_blue": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_alpha5_robotiq_factory_multi_blue.scn",
        "target_name": "redcyl",
        "num_include_copies": 0,
        "target_range": {"x": (3.0, 5.0), "y": (-4, -2)},
        "jer_value": 0.15,
        "jer_random": False,
        "replace_sun": True,
        "replace_target": True,
        "pool_size": (10, -20, 12),
        "deep_pool_size": (0, 0, 0),
        "deep_pool_center": (0, 0, 0),
        "z_range_factor": (None, None),
        "description": "工厂多干扰物场景 - 抓取红色圆柱",
    },
    # ========== Shallow 浅水场景 ==========
    "shallow": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_alpha5_robotiq_shallow.scn",
        "target_name": "redcyl",
        "num_include_copies": 6,
        "target_range": {"x": (-4, 4), "y": (-4, 4)},
        "jer_value": 0.15,
        "jer_random": False,
        "replace_sun": True,
        "replace_target": True,
        "pool_size": (10.5, 11.5, 2.6),
        "deep_pool_size": (2, 5, 2),
        "deep_pool_center": (0, 2.75, 2.9),
        "z_range_factor": (5/6, 1),  # z 范围：pool_size[2]*5/6 到 pool_size[2]
        "description": "浅水场景 - 抓取圆柱",
    },
    "shallow_multi_red": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_alpha5_robotiq_shallow_multi_red.scn",
        "target_name": "bluecyl",
        "num_include_copies": 7,
        "target_range": {"x": (-1, 1), "y": (-1, 1)},
        "jer_value": 0.15,
        "jer_random": False,
        "replace_sun": True,
        "replace_target": True,
        "pool_size": (10.5, 11.5, 2.6),
        "deep_pool_size": (2, 5, 2),
        "deep_pool_center": (0, 2.75, 2.9),
        "z_range_factor": (5/6, 1),
        "description": "浅水多干扰物场景 - 抓取蓝色圆柱",
    },
    "shallow_multi_blue": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_alpha5_robotiq_shallow_multi_blue.scn",
        "target_name": "redcyl",
        "num_include_copies": 7,
        "target_range": {"x": (-1, 1), "y": (-1, 1)},
        "jer_value": 0.15,
        "jer_random": False,
        "replace_sun": True,
        "replace_target": True,
        "pool_size": (10.5, 11.5, 2.6),
        "deep_pool_size": (2, 5, 2),
        "deep_pool_center": (0, 2.75, 2.9),
        "z_range_factor": (5/6, 1),
        "description": "浅水多干扰物场景 - 抓取红色圆柱",
    },
    "shallowfixed": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_alpha5_robotiq_shallowfixed.scn",
        "target_name": "bluecyl",
        "num_include_copies": 0,
        "target_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
        "jer_value": 0.15,
        "jer_random": False,
        "replace_sun": False,
        "replace_target": False,
        "pool_size": (10.5, 11.5, 2.6),
        "deep_pool_size": (2, 5, 2),
        "deep_pool_center": (0, 2.75, 2.9),
        "z_range_factor": (5/6, 1),
        "description": "浅水固定场景 - 抓取蓝色圆柱（目标位置固定）",
    },
}

# 通用场景特征
COMMON_FEATURES = {
    "min_distance": 0.4,
    "objects": ["stone", "shell", "grass", "coral", "redstone"],
}


class ScenarioManager:
    def __init__(self, paths, features):
        self.paths = paths
        self.features = features
        self.template_path = self.paths["scn"] + ".template"
        self.template_path = self.template_path.replace("scnfile", "template")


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
    def generate_random_position(self, existing_positions, custom_range=None):
        while True:
            if custom_range:
                x = random.uniform(*custom_range["x"])
                y = random.uniform(*custom_range["y"])
                z = random.uniform(*custom_range["z"])
            else:
                x = random.uniform(-self.features["pool_size"][0]/2, self.features["pool_size"][0]/2)
                y = random.uniform(-self.features["pool_size"][1]/2, self.features["pool_size"][1]/2)
                # 根据 z_range_factor 计算 z 范围
                z_min_factor, z_max_factor = self.features["z_range_factor"]
                if z_min_factor is not None:
                    z_min = self.features["pool_size"][2] * z_min_factor
                else:
                    z_min = self.features["pool_size"][2] - 1
                if z_max_factor is not None:
                    z_max = self.features["pool_size"][2] * z_max_factor
                else:
                    z_max = self.features["pool_size"][2]
                z = random.uniform(z_min, z_max)
            
            # 检查是否在深水池中（如果有深水池配置）
            if self._in_deep_pool(x, y, z):
                continue
            if self._is_valid_position(x, y, z, existing_positions):
                existing_positions.append((x, y, z))
                return x, y, z

    def _in_deep_pool(self, x, y, z):
        """检查位置是否在深水池内"""
        cx, cy, cz = self.features["deep_pool_center"]
        sx, sy, sz = self.features["deep_pool_size"]
        # 如果深水池尺寸为0，则不检查
        if sx == 0 and sy == 0 and sz == 0:
            return False
        return (cx - sx/2 <= x <= cx + sx/2 and
                cy - sy/2 <= y <= cy + sy/2 and
                cz - sz/2 <= z <= cz + sz/2)

    def _is_valid_position(self, x, y, z, existing_positions):
        for px, py, pz in existing_positions:
            if math.sqrt((x - px)**2 + (y - py)**2 + (z - pz)**2) < self.features["min_distance"]:
                return False
        return True

    # ----------- 场景修改 -----------
    def replace_jer_value(self, content, jer_value):
        """替换 scn 文件中的 jer 参数"""
        return re.sub(
            r'(jerlov=")[^"]*(")',
            lambda m: m.group(1) + f"{jer_value:.3f}" + m.group(2),
            content,
            count=1  # 只替换第一个匹配
        )

    def replace_sun_value(self, content, azimuth_range=(-180.0, 180.0), elevation_range=(10.0, 90.0)):
        azimuth = random.uniform(*azimuth_range)
        elevation = random.uniform(*elevation_range)
        return re.sub(
            r'(<sun\s+azimuth=")[^"]*("\s+elevation=")[^"]*(")',
            lambda m: f'{m.group(1)}{azimuth:.1f}{m.group(2)}{elevation:.1f}{m.group(3)}',
            content,
            count=1
        ), azimuth, elevation

    def calculate_robot_pose(self, robot_pos, target_pos):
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
        # 替换机器人姿态
        content = re.sub(
            r'(<arg name="orientation" value=")[^"]*(")',
            lambda m: m.group(1) + robot_ori + m.group(2),
            content,
            count=1
        )

        # 根据配置决定是否替换目标物体
        if self.features.get("replace_target", True):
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

            block = '    <include file="$(find stonefish_bluerov2)/scenarios/objects/env_obj.scn">\n'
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

        # step3: 替换 jer值
        if self.features.get("jer_random", False):
            jer_value = random.uniform(*self.features["jer_value"])
        else:
            jer_value = self.features["jer_value"]
        content = self.replace_jer_value(content, jer_value)
        print(f"[INFO] 已设置 jer = {jer_value:.3f}")

        # step3.5: 根据配置决定是否替换太阳角度
        if self.features.get("replace_sun", True):
            content, azimuth, elevation = self.replace_sun_value(content)
            print(f"[INFO] 已设置太阳角度 azimuth={azimuth:.1f}°, elevation={elevation:.1f}°")

        # step4: 随机机器人和目标位置，距离不大于1米
        max_dist = 1.0
        # 目标物体生成范围
        z_min_factor, z_max_factor = self.features["z_range_factor"]
        if z_min_factor is not None:
            z_min = self.features["pool_size"][2] * z_min_factor
        else:
            z_min = self.features["pool_size"][2] - 1
        if z_max_factor is not None:
            z_max = self.features["pool_size"][2] * z_max_factor
        else:
            z_max = self.features["pool_size"][2]
        
        target_range = {
            "x": self.features["target_range"]["x"],
            "y": self.features["target_range"]["y"],
            "z": (z_min, z_max)
        }
        while True:
            robot_pos = self.generate_random_position([])
            # 生成目标点，直到距离不大于1米
            for _ in range(100):
                target_pos = self.generate_random_position([robot_pos], custom_range=target_range)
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


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='场景生成器 - Pick抓取系列（合并Factory和Shallow）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""可用场景类型:
  工厂场景:
    factory            - 工厂基础场景 - 抓取蓝色圆柱
    factory_multi_red  - 工厂多干扰物场景 - 抓取蓝色圆柱
    factory_multi_blue - 工厂多干扰物场景 - 抓取红色圆柱

  浅水场景:
    shallow            - 浅水场景 - 抓取红色圆柱
    shallow_multi_red  - 浅水多干扰物场景 - 抓取蓝色圆柱
    shallow_multi_blue - 浅水多干扰物场景 - 抓取红色圆柱
    shallowfixed       - 浅水固定场景 - 抓取蓝色圆柱（目标位置固定）

示例:
  python pick.py factory
  python pick.py shallow
  python pick.py shallowfixed
  python pick.py factory --target_name redcyl"""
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
        '--target_name',
        type=str,
        default=None,
        help='目标物体名称（覆盖配置中的默认值，如redcyl, bluecyl, pipe0等）'
    )
    parser.add_argument(
        '--task_code',
        type=str,
        default=None,
        help='任务代码（用于保存路径文件）'
    )
    parser.add_argument(
        '--episode_num',
        type=str,
        default=None,
        help='episode 编号（用于保存路径文件）'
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
    print("  工厂场景:")
    for name in ["factory", "factory_multi_red", "factory_multi_blue"]:
        config = SCENARIO_CONFIGS[name]
        print(f"    {name:<20} - {config['description']}")
    print("  浅水场景:")
    for name in ["shallow", "shallow_multi_red", "shallow_multi_blue", "shallowfixed"]:
        config = SCENARIO_CONFIGS[name]
        print(f"    {name:<20} - {config['description']}")
    print("-" * 60)


if __name__ == "__main__":
    args = parse_args()
    
    if args.list:
        list_scenarios()
        exit(0)
    
    config = SCENARIO_CONFIGS[args.scene_type]
    print(f"[INFO] 选择的场景类型: {args.scene_type}")
    print(f"[INFO] 场景描述: {config['description']}")
    
    # 确定target_name：命令行参数优先，否则使用配置中的默认值
    target_name = args.target_name if args.target_name else config["target_name"]
    print(f"[INFO] 目标物体: {target_name}")
    
    paths = {"scn": config["scn"]}
    features = {
        **COMMON_FEATURES,
        "target_name": target_name,
        "num_include_copies": config["num_include_copies"],
        "target_range": config["target_range"],
        "jer_value": config["jer_value"],
        "jer_random": config["jer_random"],
        "replace_sun": config["replace_sun"],
        "replace_target": config["replace_target"],
        "pool_size": config["pool_size"],
        "deep_pool_size": config["deep_pool_size"],
        "deep_pool_center": config["deep_pool_center"],
        "z_range_factor": config["z_range_factor"],
    }
    
    manager = ScenarioManager(paths, features)
    manager.run()
