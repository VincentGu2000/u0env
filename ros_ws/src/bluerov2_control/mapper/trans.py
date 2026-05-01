#!/usr/bin/env python3
"""
场景生成器 - Trans传输系列
支持浅水传输场景
"""

import argparse
import random
import math
import os
import shutil
import re
import numpy as np
import rospkg

# ----------------- 路径配置 -----------------
rospack = rospkg.RosPack()
scn_pack_path = rospack.get_path('stonefish_bluerov2')

# ----------------- 场景配置字典 -----------------
SCENARIO_CONFIGS = {
    "shallow_trans": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_alpha5_robotiq_shallow_trans.scn",
        "pool_size": (10.5, 11.5, 2.6),
        "min_distance": 0.4,
        "objects": ["stone", "shell", "grass", "coral", "redstone"],
        "num_include_copies": 7,
        "target_name": "redcyl",
        "description": "浅水传输场景 - 抓取并运输红色圆柱",
    },
}

# 通用场景特征
COMMON_FEATURES = {
    "jer_value": 0.15,
}

# ----------------- ScenarioManager -----------------
class ScenarioManager:
    def __init__(self, paths, features, task_code=None, episode_num=None, mode=None):
        self.paths = paths
        self.features = features
        self.template_path = self.paths["scn"].replace("scnfile", "template") + ".template"
        self.task_code = task_code
        self.episode_num = episode_num
        self.mode = mode

    # ----------------- 文件工具 -----------------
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

    def ensure_template(self):
        if not os.path.exists(self.template_path):
            shutil.copyfile(self.paths["scn"], self.template_path)
            print(f"[INFO] 模板文件不存在，已创建: {self.template_path}")
        else:
            print(f"[INFO] 模板文件已存在: {self.template_path}")

    def load_from_template(self):
        return self.read_file(self.template_path)

    # ----------- 随机位置生成器 -----------
    def generate_random_position(self, existing_positions, role="object"):
        while True:
            x = random.uniform(-self.features["pool_size"][0]/2, self.features["pool_size"][0]/2)
            y = random.uniform(-self.features["pool_size"][1]/2, self.features["pool_size"][1]/2)
            z = random.uniform(self.features["pool_size"][2]-2, self.features["pool_size"][2])

            # 机器人位置额外限制
            if role == "robot":
                if not (3.2 <= x <= 4 and -0.5 <= y <= 0.5 and 2.0 <= z <= 2.3):
                    continue
            if role == "target":
                if not (2.5 <= x <= 2.8 and -0.25 <= y <= 0.25 and 2.3 <= z <= 2.4):
                    continue
            if self._is_valid_position(x, y, z, existing_positions):
                existing_positions.append((x, y, z))
                return x, y, z

    def _is_valid_position(self, x, y, z, existing_positions):
        for px, py, pz in existing_positions:
            if math.sqrt((x - px)**2 + (y - py)**2 + (z - pz)**2) < self.features["min_distance"]:
                return False
        return True

    # ----------------- 修改 jer 值 -----------------
    def replace_jer_value(self, content, jer_value):
        return re.sub(
            r'(jerlov=")[^"]*(")',
            lambda m: m.group(1) + f"{jer_value:.3f}" + m.group(2),
            content,
            count=1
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

    # ----------------- 计算姿态 -----------------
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

    def replace_robot_and_target(self, content, robot_pos, robot_ori, target_pos,  target_name=None):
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

        # 替换目标物体 dynamic 块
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
        <world_transform rpy="0.0 0.0 0.0" xyz="{target_pos}"/>
        <sensor name="odometry_box" type="odometry" rate="10.0">
            <origin rpy="0.0 0.0 0.0" xyz="0.0 0.0 0.0"/>
            <ros_publisher topic="/box/odometry"/>
        </sensor>
    </dynamic>"""

        content = re.sub(
            r'<looks>\s*<look name="catch_target_surface"[^>]*>.*?</looks>\s*<dynamic name="catch_target"[^>]*>.*?</dynamic>',
            target_repl,
            content,
            flags=re.DOTALL
        )
        return content
    # ----------------- 随机生成 container -----------------
    def generate_random_container(self, existing_positions=[], custom_range=None):
        # 使用 generate_random_position 的逻辑生成 container 位置
        return self.generate_random_position(existing_positions, custom_range)

    def replace_container(self, content, container_pos):
        # container_pos 是 (x, y, z)
        container_block = f"""<looks>
        <look name="container_surface" rgb="0.7 0.7 0.7" roughness="0.6" metalness="0.3" texture="container/container5.png"/>
    </looks>
    <static name="container" type="model" physics="submerged">
        <physical>
            <mesh filename="container/container6.obj" scale="1.0"/>
            <origin rpy="3.14 0.0 0.0" xyz="0.0 0.0 0.0"/>
        </physical>
        <material name="Rock"/>
        <look name="container6_surface"/>
        <world_transform xyz="{container_pos[0]:.3f} {container_pos[1]:.3f} 3.0" rpy="0.0 0.0 0.0"/>
    </static>"""

        # 替换原有 container，如果没有匹配到则追加到 </scenario> 前
        pattern = r'<looks>\s*<look name="container_surface"[^>]*>.*?</static>'
        if re.search(pattern, content, flags=re.DOTALL):
            content = re.sub(pattern, container_block, content, flags=re.DOTALL)
        else:
            content = re.sub(r'</scenario>', container_block + "\n</scenario>", content, flags=re.IGNORECASE)

        return content


    # ----------------- 插入随机物体 -----------------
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

    # ----------------- 主流程 -----------------
    def run(self):
        random.seed(None)
        self.ensure_template()
        content = self.load_from_template()

         # step3: 替换 jer值与光照
        jer_value = 0.15
        content = self.replace_jer_value(content, jer_value)
        print(f"[INFO] 已设置 jer = {jer_value:.3f}")

        content, azimuth, elevation = self.replace_sun_value(content)
        print(f"[INFO] 已设置太阳角度 azimuth={azimuth:.1f}°, elevation={elevation:.1f}°")

        # 生成机器人和抓取目标位置
        robot_pos = self.generate_random_position([], role="robot")
        target_pos = self.generate_random_position([robot_pos], role="target")

        robot_position, robot_orientation, target_position = self.calculate_robot_pose(robot_pos, target_pos)
        content = self.replace_robot_and_target(content, robot_position, robot_orientation, target_position)
        print("[INFO] 已替换机器人和目标位置。")

        container_x, container_y = 0.0, 0.0
        container_z = 3.0
        container_pos = (container_x, container_y, container_z)

        content = self.replace_container(content, container_pos)

        # 保存 container 位置和朝向到 npy
        dx = -robot_pos[0] + container_x
        dy = -robot_pos[1] + container_y
        container_yaw = math.atan2(dy, dx)  

        # 保存 container 位置和朝向到对应任务的 logs 目录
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
            save_container_path = os.path.join(log_dir, f"episode_{ep_num}_desti.npy")
        else:
            # 兼容旧方式，保存到 planner 目录
            save_container_path = os.path.join(os.path.dirname(__file__), "../planner/target_pos.npy")
        np.save(save_container_path, np.array([container_x, container_y, container_z-0.1, container_yaw]))
        print(f"[INFO] container 位置和朝向已保存到 {save_container_path}")

        # 插入随机物体
        content = self.insert_objects(content, [robot_pos, target_pos], self.features["num_include_copies"])
        print(f"[INFO] 已生成 {self.features['num_include_copies']} 个 include 块。")

        # 写回 scn 文件
        self.write_file(self.paths["scn"], content)
        print("[INFO] 场景文件写回完成。")

        return robot_pos, target_pos

# ----------------- 参数解析 -----------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="传输场景生成器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python trans.py shallow_trans
  python trans.py shallow_trans --target_name redcyl
  python trans.py --list"""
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
        help='目标物体名称（覆盖配置中的默认值，如redcyl, bluecyl等）'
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


# ----------------- 执行 -----------------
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
        "pool_size": config["pool_size"],
        "min_distance": config["min_distance"],
        "objects": config["objects"],
        "num_include_copies": config["num_include_copies"],
        "target_name": target_name,
    }
    
    manager = ScenarioManager(paths, features, args.task_code, args.episode_num, args.mode)
    robot_pos, target_pos = manager.run()
    print(f"机器人位置: {robot_pos}")
    print(f"抓取目标位置: {target_pos}")
