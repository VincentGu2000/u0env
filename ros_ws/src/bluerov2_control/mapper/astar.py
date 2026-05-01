#!/usr/bin/env python3
import argparse
import random
import math
import re
import shutil
import os
import rospkg
import heapq
import numpy as np
from scipy.interpolate import CubicSpline

# 路径配置
rospack = rospkg.RosPack()
scn_pack_path = rospack.get_path('stonefish_bluerov2')

# 场景配置字典 - 根据场景类型选择不同配置
SCENARIO_CONFIGS = {
    "astar": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_astar.scn",
        "pool_size": (12, 14, 3),
        "objects": ["stone", "redstone", "container"],
        "num_include_copies": 2,
        "robot_pos": (-3, 7, 2.2),
        "robot_pos_random": False,
        "target_pos": (4, -7, 2.2),
        "obstacle_shapes": {
            "stone": ("circle", 4),
            "redstone": ("circle", 4),
            "container": ("rect", (6, 6)),
            "ship": ("ellipse", (50, 18))
        },
        "env_obj_file": "env_obja.scn",
        "extra_obstacles": None,
        "description": "A*导航场景 - 障碍物环境",
    },
    "lake": {
        "scn": scn_pack_path + "/scenarios/scnfile/bluerov2_lake.scn",
        "pool_size": (10, 12, 1),
        "objects": ["grass", "stone"],
        "num_include_copies": 15,
        "robot_pos": None,  # 随机生成
        "robot_pos_random": True,
        "robot_z_fixed": 0.3,
        "target_pos": (0, -6.0, 0.3),
        "obstacle_shapes": {
            "stone": ("none", None),
            "grass": ("none", None),
            "solar_panel": ("circle", 1),
        },
        "env_obj_file": "env_obj_lake.scn",
        "extra_obstacles": [
            ("solar_panel", (0.0, 0.0, 3.0)),
            ("solar_panel", (0.0, 3.0, 3.0)),
            ("solar_panel", (3.0, 0.0, 3.0)),
            ("solar_panel", (0.0, -3.0, 3.0)),
            ("solar_panel", (-3.0, 0.0, 3.0)),
            ("solar_panel", (-3.0, 3.0, 3.0)),
            ("solar_panel", (-3.0, -3.0, 3.0)),
            ("solar_panel", (3.0, -3.0, 3.0)),
            ("solar_panel", (3.0, 3.0, 3.0)),
            ("solar_panel", (4.0, -5.0, 1.0)),
        ],
        "description": "湖泊场景 - 浅水环境带太阳能板",
    },
}

# 通用场景特征
COMMON_FEATURES = {
    "grid_size": 0.5,
    "min_distance": 3,
}

PATH_LIST = []


class ScenarioManager:
    def __init__(self, paths, features, path_list, obstacle_shapes, env_obj_file, task_code=None, episode_num=None, mode=None):
        self.paths = paths
        self.features = features
        self.template_path = self.paths["scn"] + ".template"
        self.template_path = self.template_path.replace("scnfile", "template")
        self.path_list = path_list
        self.obstacle_shapes = obstacle_shapes
        self.env_obj_file = env_obj_file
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
        if not os.path.exists(self.template_path):
            shutil.copyfile(self.paths["scn"], self.template_path)
            print(f"[INFO] 模板文件不存在，已创建: {self.template_path}")
        else:
            print(f"[INFO] 已检测到模板文件: {self.template_path}")

    def load_from_template(self):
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
                z = random.uniform(self.features["pool_size"][2]-1, self.features["pool_size"][2])
            if self._is_valid_position(x, y, z, existing_positions):
                existing_positions.append((x, y, z))
                return x, y, z

    def _is_valid_position(self, x, y, z, existing_positions):
        for px, py, pz in existing_positions:
            if math.sqrt((x - px)**2 + (y - py)**2 + (z - pz)**2) < self.features["min_distance"]:
                return False
        return True

    # ----------- 网格 & A* -----------
    def grid_index(self, x, y, x_min, y_min, grid_size):
        ix = int(round((x - x_min) / grid_size))
        iy = int(round((y - y_min) / grid_size))
        return ix, iy

    def grid_center(self, ix, iy, x_min, y_min, grid_size):
        x = x_min + ix * grid_size
        y = y_min + iy * grid_size
        return x, y

    def add_circular_obstacle(self, obstacles, ix, iy, radius_cells, x_num, y_num):
        for dx in range(-radius_cells, radius_cells+1):
            for dy in range(-radius_cells, radius_cells+1):
                if dx**2 + dy**2 <= radius_cells**2:
                    nx, ny = ix + dx, iy + dy
                    if 0 <= nx < x_num and 0 <= ny < y_num:
                        obstacles.add((nx, ny))

    def add_rectangular_obstacle(self, obstacles, ix, iy, width_cells, height_cells, x_num, y_num):
        half_w, half_h = width_cells // 2, height_cells // 2
        for dx in range(-half_w, half_w+1):
            for dy in range(-half_h, half_h+1):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < x_num and 0 <= ny < y_num:
                    obstacles.add((nx, ny))
    
    def add_elliptical_obstacle(self, obstacles, ix, iy, a, b, x_num, y_num):
        for dx in range(-a, a + 1):
            for dy in range(-b, b + 1):
                if (dx ** 2) / (a ** 2) + (dy ** 2) / (b ** 2) <= 1:
                    nx, ny = ix + dx, iy + dy
                    if 0 <= nx < x_num and 0 <= ny < y_num:
                        obstacles.add((nx, ny))


    def astar(self, start, goal, obstacles, x_num, y_num):
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return path[::-1]
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
                neighbor = (current[0]+dx, current[1]+dy)
                if 0 <= neighbor[0] < x_num and 0 <= neighbor[1] < y_num and neighbor not in obstacles:
                    step_cost = math.sqrt(2) if dx != 0 and dy != 0 else 1
                    tentative_g = g_score[current] + step_cost
                    if neighbor not in g_score or tentative_g < g_score[neighbor]:
                        g_score[neighbor] = tentative_g
                        f = tentative_g + math.hypot(goal[0]-neighbor[0], goal[1]-neighbor[1])
                        heapq.heappush(open_set, (f, neighbor))
                        came_from[neighbor] = current
        return None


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
        dx = target_pos[0] - robot_pos[0]
        dy = target_pos[1] - robot_pos[1]
        yaw = math.atan2(dy, dx)
        return (
            f"{robot_pos[0]:.3f} {robot_pos[1]:.3f} {robot_pos[2]:.3f}",
            f"0.000 0.000 {yaw:.3f}",
            f"{target_pos[0]:.3f} {target_pos[1]:.3f} {target_pos[2]:.3f}"
        )

    def replace_robot_and_target(self, content, robot_pos, robot_ori, target_pos):
        content = re.sub(
            r'(<arg name="position" value=")[^"]*(")',
            lambda m: m.group(1) + robot_pos + m.group(2),
            content,
            count=1
        )
        content = re.sub(
            r'(<arg name="orientation" value=")[^"]*(")',
            lambda m: m.group(1) + robot_ori + m.group(2),
            content,
            count=1
        )
        return content

    # ---------- 插入障碍物 ----------
    def insert_objects(self, content, existing_positions, num_copies=1):
        blocks = []
        all_positions = []  # 改成 (obj_name, x, y, z)
        for _ in range(num_copies):
            positions = {}
            current_positions = existing_positions.copy()
            for obj_name in self.features["objects"]:
                positions[obj_name] = self.generate_random_position(current_positions)
            yaws = {obj: random.uniform(-math.pi, math.pi) for obj in self.features["objects"]}
            block = f'    <include file="$(find stonefish_bluerov2)/scenarios/objects/{self.env_obj_file}">\n'
            for obj_name in self.features["objects"]:
                x, y, z = positions[obj_name]
                block += f'        <arg name="{obj_name}_position" value="{x:.3f} {y:.3f}"/>\n'
                block += f'        <arg name="{obj_name}_yaw" value="{yaws[obj_name]:.3f}"/>\n'
                all_positions.append((obj_name, x, y, z))  # 存储 obj_name
            block += '    </include>\n'
            blocks.append(block)
        new_content = re.sub(r'</scenario>\s*$', "".join(blocks) + "\n</scenario>", content, flags=re.IGNORECASE)
        return new_content, all_positions

    # ---------- A*路径规划 ----------
    def plan_astar_path(self, pool_size, grid_size, robot_pos, target_pos, object_positions):
        x_min, x_max = -pool_size[0]/2, pool_size[0]/2
        y_min, y_max = -pool_size[1]/2, pool_size[1]/2
        x_num = int((x_max - x_min) / grid_size) + 1
        y_num = int((y_max - y_min) / grid_size) + 1

        obstacles = set()
        for obj_name, ox, oy, oz in object_positions:
            ix, iy = self.grid_index(ox, oy, x_min, y_min, grid_size)
            shape_info = self.obstacle_shapes.get(obj_name, ("rect", (1,1)))
            if shape_info[0] == "none":
                continue  
            if shape_info[0] == "circle":
                radius_cells = shape_info[1]
                self.add_circular_obstacle(obstacles, ix, iy, radius_cells, x_num, y_num)
            elif shape_info[0] == "ellipse":
                a, b = shape_info[1]
                self.add_elliptical_obstacle(obstacles, ix, iy, a, b, x_num, y_num)
            else:
                width_cells, height_cells = shape_info[1]
                self.add_rectangular_obstacle(obstacles, ix, iy, width_cells, height_cells, x_num, y_num)

        start = self.grid_index(robot_pos[0], robot_pos[1], x_min, y_min, grid_size)
        goal = self.grid_index(target_pos[0], target_pos[1], x_min, y_min, grid_size)

        path = self.astar(start, goal, obstacles, x_num, y_num)
        if path is None:
            print("[ERROR] A*未找到路径")
            return [], obstacles
        return [(*self.grid_center(ix, iy, x_min, y_min, grid_size), robot_pos[2]) for ix, iy in path], obstacles


    # ---------- 直线优化 ----------
    def optimize_path_line_of_sight(self, path, grid_size, pool_size, obstacles):
        """
        直线优化：如果两个节点之间没有障碍，则直接连线
        """
        x_min, x_max = -pool_size[0]/2, pool_size[0]/2
        y_min, y_max = -pool_size[1]/2, pool_size[1]/2
        x_num = int((x_max - x_min) / grid_size) + 1
        y_num = int((y_max - y_min) / grid_size) + 1

        def line_of_sight(p1, p2):
            # 检查两点间是否有障碍
            x0, y0 = self.grid_index(p1[0], p1[1], x_min, y_min, grid_size)
            x1, y1 = self.grid_index(p2[0], p2[1], x_min, y_min, grid_size)
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            sx = 1 if x0 < x1 else -1
            sy = 1 if y0 < y1 else -1
            err = dx - dy
            while True:
                if (x0, y0) in obstacles:
                    return False
                if x0 == x1 and y0 == y1:
                    break
                e2 = 2 * err
                if e2 > -dy:
                    err -= dy
                    x0 += sx
                if e2 < dx:
                    err += dx
                    y0 += sy
            return True

        optimized = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if line_of_sight(path[i], path[j]):
                    break
                j -= 1
            optimized.append(path[j])
            i = j
        return optimized

    # ---------- 样条平滑 ----------
    def smooth_path_cubic_spline(self, path, factor=5):
        """
        使用三次样条平滑路径
        factor 控制插值点的数量
        """
        path = np.array(path)
        t = np.arange(len(path))
        x = path[:, 0]
        y = path[:, 1]
        z = path[:, 2]

        cs_x = CubicSpline(t, x)
        cs_y = CubicSpline(t, y)
        cs_z = CubicSpline(t, z)

        t_new = np.linspace(0, len(path) - 1, len(path) * factor)
        smooth_x = cs_x(t_new)
        smooth_y = cs_y(t_new)
        smooth_z = cs_z(t_new)

        return list(zip(smooth_x, smooth_y, smooth_z))

    # ---------- 打印栅格地图 ----------
    def print_grid_map(self, pool_size, grid_size, object_positions, path=None):
        x_min, x_max = -pool_size[0]/2, pool_size[0]/2
        y_min, y_max = -pool_size[1]/2, pool_size[1]/2
        x_num = int((x_max - x_min) / grid_size) + 1
        y_num = int((y_max - y_min) / grid_size) + 1

        grid_map = [['.' for _ in range(x_num)] for _ in range(y_num)]

        obstacles = set()
        for obj_name, ox, oy, oz in object_positions:
            ix, iy = self.grid_index(ox, oy, x_min, y_min, grid_size)
            shape_info = self.obstacle_shapes.get(obj_name, ("rect", (1,1)))
            if shape_info[0] == "none":
                continue
            if shape_info[0] == "circle":
                radius_cells = shape_info[1]
                self.add_circular_obstacle(obstacles, ix, iy, radius_cells, x_num, y_num)
            elif shape_info[0] == "ellipse":
                a, b = shape_info[1]
                self.add_elliptical_obstacle(obstacles, ix, iy, a, b, x_num, y_num)
            else:
                width_cells, height_cells = shape_info[1]
                self.add_rectangular_obstacle(obstacles, ix, iy, width_cells, height_cells, x_num, y_num)

        for ix, iy in obstacles:
            grid_map[y_num-1-iy][ix] = '#'

        if path:
            for x, y, z in path:
                ix, iy = self.grid_index(x, y, x_min, y_min, grid_size)
                grid_map[y_num-1-iy][ix] = '*'

        for row in grid_map:
            print("".join(row))


    # ----------- 主流程，返回带 yaw 的路径 -----------
    def run(self, robot_pos=None, target_pos=None, num_copies=None, seed=None):
        """
        生成场景、计算障碍物、A*路径，并返回 [(x, y, z, yaw), ...]
        同时更新全局 PATH_LIST
        """
        if seed is not None:
            random.seed(seed)
        else:
            random.seed(None)

        # 根据配置决定机器人位置生成方式
        robot_pos_random = self.features.get("robot_pos_random", False)
        if robot_pos is None:
            if robot_pos_random:
                # 随机生成机器人位置（lake场景）
                robot_z_fixed = self.features.get("robot_z_fixed", None)
                z_range = (robot_z_fixed, robot_z_fixed) if robot_z_fixed is not None else (self.features["pool_size"][2]-1, self.features["pool_size"][2])
                robot_pos = self.generate_random_position([], custom_range={
                    "x": (-self.features["pool_size"][0]/2, self.features["pool_size"][0]/2),
                    "y": (-self.features["pool_size"][1]/2, self.features["pool_size"][1]/2),
                    "z": z_range
                })
            else:
                robot_pos = self.features.get("robot_pos")

        if target_pos is None:
            target_pos = self.features.get("target_pos")
        if num_copies is None:
            num_copies = self.features["num_include_copies"]

        self.ensure_template()
        content = self.load_from_template()

        # step3: 替换 jer值与光照
        jer_value = 0.15
        content = self.replace_jer_value(content, jer_value)
        print(f"[INFO] 已设置 jer = {jer_value:.3f}")

        content, azimuth, elevation = self.replace_sun_value(content)
        print(f"[INFO] 已设置太阳角度 azimuth={azimuth:.1f}°, elevation={elevation:.1f}°")

        # 重试
        max_retries = 10
        for attempt in range(max_retries):
            if robot_pos is None:
                robot_pos = self.generate_random_position([])
            if target_pos is None:
                target_pos = self.generate_random_position([robot_pos])

            # 替换机器人和目标位置
            robot_position, robot_orientation, target_position = self.calculate_robot_pose(robot_pos, target_pos)
            content_tmp = self.replace_robot_and_target(content, robot_position, robot_orientation, target_position)

            # 插入障碍物对象
            content_tmp, obstacle_positions = self.insert_objects(content_tmp, [robot_pos, target_pos], num_copies)

            # 添加额外障碍物（如 solar_panel）
            extra_obstacles = self.features.get("extra_obstacles")
            if extra_obstacles:
                for obs_name, obs_pos in extra_obstacles:
                    obstacle_positions.append((obs_name, *obs_pos))

            # 计算基础 A* 路径
            astar_path, obstacles = self.plan_astar_path(
                self.features["pool_size"], self.features["grid_size"],
                robot_pos, target_pos, obstacle_positions
            )

            if astar_path:  # 找到了路径
                content = content_tmp
                print(f"[INFO] A* 在第 {attempt+1} 次尝试找到路径，点数: {len(astar_path)}")
                break
            else:
                print(f"[WARN] A* 未找到路径，重试 {attempt+1}/{max_retries}")
                robot_pos, target_pos = None, None  # 下次重新随机
        else:
            print("[ERROR] 重试多次后仍未找到可行路径")
            return []

        # 写回场景文件
        self.write_file(self.paths["scn"], content)
        print("[INFO] 场景文件写回完成。")
        astar_path, obstacles = self.plan_astar_path(self.features["pool_size"], self.features["grid_size"], robot_pos, target_pos, obstacle_positions)
        # 直线优化
        optimized_path = self.optimize_path_line_of_sight(astar_path, self.features["grid_size"],self.features["pool_size"], obstacles)
        print(f"[INFO] 直线优化后路径点数: {len(optimized_path)}")



        # 样条平滑
        # smooth_path = self.smooth_path_cubic_spline(optimized_path)
        # print(f"[INFO] 平滑后路径点数: {len(smooth_path)}")

        # # 计算 yaw 并保存
        # path_with_yaw_smooth = []
        # for i in range(len(smooth_path)):
        #     x, y, z = smooth_path[i]
        #     if i < len(smooth_path) - 1:
        #         next_x, next_y, _ = smooth_path[i + 1]
        #         yaw = math.atan2(next_y - y, next_x - x)
        #     else:
        #         prev_x, prev_y, _ = smooth_path[i - 1]
        #         yaw = math.atan2(y - prev_y, x - prev_x)
        #     path_with_yaw_smooth.append((x, y, z, yaw))

        # smooth_save_path = os.path.join(os.path.dirname(__file__), "astar_path.npy")
        # np.save(smooth_save_path, np.array(path_with_yaw_smooth))
        # print(f"[INFO] 平滑路径已保存到 {smooth_save_path}")

        # manager.print_grid_map(manager.features["pool_size"], manager.features["grid_size"], obstacle_positions, smooth_path)



        path_with_yaw_smooth = []
        for i in range(len(optimized_path)):
            x, y, z = optimized_path[i]
            if i < len(optimized_path) - 1:
                next_x, next_y, _ = optimized_path[i + 1]
                yaw = math.atan2(next_y - y, next_x - x)
            else:
                prev_x, prev_y, _ = optimized_path[i - 1]
                yaw = math.atan2(y - prev_y, x - prev_x)
            path_with_yaw_smooth.append((x, y, z, yaw))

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
            smooth_save_path = os.path.join(log_dir, f"episode_{ep_num}_traj.npy")
        else:
            # 兼容旧方式，保存到 planner 目录
            smooth_save_path = os.path.join(os.path.dirname(__file__), "../planner/traj_path.npy")
        np.save(smooth_save_path, np.array(path_with_yaw_smooth))
        print(f"[INFO] 直线优化路径已保存到 {smooth_save_path}")

        self.print_grid_map(self.features["pool_size"], self.features["grid_size"], obstacle_positions, optimized_path)



        return path_with_yaw_smooth


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='场景生成器 - A*导航系列',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""可用场景类型:
  astar  - A*导航场景 - 障碍物环境
  lake   - 湖泊场景 - 浅水环境带太阳能板

示例:
  python astar.py astar
  python astar.py lake"""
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
        "objects": config["objects"],
        "num_include_copies": config["num_include_copies"],
        "robot_pos": config.get("robot_pos"),
        "robot_pos_random": config.get("robot_pos_random", False),
        "robot_z_fixed": config.get("robot_z_fixed"),
        "target_pos": config.get("target_pos"),
        "extra_obstacles": config.get("extra_obstacles"),
    }
    
    manager = ScenarioManager(
        paths, features, [],
        config["obstacle_shapes"],
        config["env_obj_file"],
        args.task_code,
        args.episode_num,
        args.mode
    )
    path_with_yaw = manager.run()
