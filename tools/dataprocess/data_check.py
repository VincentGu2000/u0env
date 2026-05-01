"""
检查给定文件夹及其子文件夹下所有 .pkl 文件的 data["instruction"] 内容是否一致。
"""

import os
import pickle
import argparse

root_dir = "./dataset/cleaned"

def collect_instructions(root_dir):
    instructions = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.endswith(".pkl"):
                fpath = os.path.join(dirpath, fname)
                try:
                    with open(fpath, "rb") as f:
                        data = pickle.load(f)
                    if "instruction" not in data:
                        print(f"[警告] {fpath} 中没有 'instruction' 键")
                        continue
                    instr = data["instruction"]
                    instructions[fpath] = instr
                except Exception as e:
                    print(f"[错误] 无法读取 {fpath}: {e}")
    return instructions


def check_consistency(instructions):
    if not instructions:
        print("未找到任何 pkl 文件。")
        return
    unique_instructions = set(instructions.values())
    if len(unique_instructions) == 1:
        print(f"所有 {len(instructions)} 个文件的 instruction 内容一致：")
        print(list(unique_instructions)[0])
    else:
        print(f"共发现 {len(unique_instructions)} 种不同的 instruction 内容：")
        for i, instr in enumerate(unique_instructions, 1):
            print(f"[{i}] {instr!r}")
        # print("\n具体文件对应关系：")
        # for fpath, instr in instructions.items():
        #     print(f"{fpath} -> {instr!r}")


if __name__ == "__main__":
    # 仅对 root_dir 的子文件夹进行检查
    for subfolder in os.listdir(root_dir):
        print(f"\n检查子文件夹: {subfolder}")
        folder_path = os.path.join(root_dir, subfolder)
        instructions = collect_instructions(folder_path)
        check_consistency(instructions)