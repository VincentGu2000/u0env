#!/usr/bin/env python3
"""
场景生成器统一入口
用法: rosrun bluerov2_control mapper_setup.py <scn_type>

将原本的 rosrun bluerov2_control $scn_type.py 改为
rosrun bluerov2_control mapper_setup.py $scn_type
"""

import sys
import argparse
import subprocess
import os

# 场景类型到脚本的映射
SCN_TYPE_TO_SCRIPT = {
    # astar.py - A*导航场景
    "astar": "astar",
    "lake": "astar",
    
    # follow.py - 跟踪场景
    "pipesea": "follow",
    "pipetank": "follow",
    "shiptrack": "follow",
    
    # pick.py - 抓取场景
    "factory": "pick",
    "factory_multi_red": "pick",
    "factory_multi_blue": "pick",
    "shallow": "pick",
    "shallow_multi_red": "pick",
    "shallow_multi_blue": "pick",
    "shallowfixed": "pick",
    
    # scan.py - 扫描场景
    "ship_modern": "scan",
    "ship_ancient": "scan",
    
    # trans.py - 传输场景
    "shallow_trans": "trans",
}

# 按脚本分组的场景类型（用于显示）
SCENARIO_GROUPS = {
    "A*导航场景 (astar.py)": ["astar", "lake"],
    "跟踪场景 (follow.py)": ["pipesea", "pipetank", "shiptrack"],
    "抓取场景 (pick.py)": [
        "factory", "factory_multi_red", "factory_multi_blue",
        "shallow", "shallow_multi_red", "shallow_multi_blue", "shallowfixed"
    ],
    "扫描场景 (scan.py)": ["ship_modern", "ship_ancient"],
    "传输场景 (trans.py)": ["shallow_trans"],
}


def get_all_scn_types():
    """获取所有可用的场景类型"""
    return list(SCN_TYPE_TO_SCRIPT.keys())


def list_all_scenarios():
    """列出所有可用的场景类型"""
    print("可用的场景类型:")
    print("-" * 60)
    
    for group_name, scn_types in SCENARIO_GROUPS.items():
        print(f"\n  {group_name}:")
        for scn_type in scn_types:
            print(f"    {scn_type}")
    
    print("\n" + "-" * 60)
    print(f"总计: {len(SCN_TYPE_TO_SCRIPT)} 个场景类型")


def run_script(script_name, scn_type, target_name=None, task_code=None, episode_num=None, mode=None):
    """
    运行指定的脚本
    
    Args:
        script_name: 脚本名称（不含.py后缀）
        scn_type: 场景类型
        target_name: 目标物体名称（可选，仅抓取/传输类场景需要）
        task_code: 任务代码（用于保存路径文件）
        episode_num: episode 编号（用于保存路径文件）
        mode: 运行模式（collect 或 eval）
    
    Returns:
        int: 退出码
    """
    script_path = os.path.join(os.path.dirname(__file__), f"{script_name}.py")
    
    if not os.path.exists(script_path):
        print(f"[ERROR] 脚本不存在: {script_path}")
        return 1
    
    # 构建命令参数
    cmd = [sys.executable, script_path, scn_type]
    
    # 仅对需要target_name的脚本传递参数（pick.py和trans.py）
    needs_target_name = script_name in ["pick", "trans"]
    if needs_target_name and target_name and target_name != "none":
        cmd.extend(["--target_name", target_name])
        print(f"[INFO] 传递target_name: {target_name}")
    
    # 传递任务代码和 episode 编号（用于保存路径文件）
    if task_code:
        cmd.extend(["--task_code", task_code])
        print(f"[INFO] 传递task_code: {task_code}")
    if episode_num:
        cmd.extend(["--episode_num", episode_num])
        print(f"[INFO] 传递episode_num: {episode_num}")
    if mode:
        cmd.extend(["--mode", mode])
        print(f"[INFO] 传递mode: {mode}")
    
    # 使用 subprocess 调用脚本
    result = subprocess.run(cmd)
    
    return result.returncode


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="场景生成器统一入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  rosrun bluerov2_control mapper_setup.py astar
  rosrun bluerov2_control mapper_setup.py lake
  rosrun bluerov2_control mapper_setup.py factory
  rosrun bluerov2_control mapper_setup.py shallow_trans
  rosrun bluerov2_control mapper_setup.py factory --target_name redcyl
  rosrun bluerov2_control mapper_setup.py --list"""
    )
    parser.add_argument(
        'scn_type',
        nargs='?',
        choices=get_all_scn_types(),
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
        help='目标物体名称（仅抓取/传输类场景需要，如redcyl, bluecyl, pipe0等）'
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


def main():
    """主函数"""
    args = parse_args()
    
    if args.list:
        list_all_scenarios()
        return 0
    
    if not args.scn_type:
        parser = argparse.ArgumentParser()
        parser.print_help()
        print("\n使用 --list 查看所有可用的场景类型")
        return 1
    
    # 检查场景类型是否有效
    if args.scn_type not in SCN_TYPE_TO_SCRIPT:
        print(f"[ERROR] 未知的场景类型: {args.scn_type}")
        print("使用 --list 查看所有可用的场景类型")
        return 1
    
    # 路由到对应脚本
    script_name = SCN_TYPE_TO_SCRIPT[args.scn_type]
    print(f"[INFO] 路由到脚本: {script_name}.py")
    print(f"[INFO] 场景类型: {args.scn_type}")
    if args.target_name:
        print(f"[INFO] 目标物体: {args.target_name}")
    if args.task_code:
        print(f"[INFO] 任务代码: {args.task_code}")
    if args.episode_num:
        print(f"[INFO] Episode 编号: {args.episode_num}")
    print("-" * 40)
    
    return run_script(script_name, args.scn_type, args.target_name, args.task_code, args.episode_num, args.mode)


if __name__ == "__main__":
    sys.exit(main())
