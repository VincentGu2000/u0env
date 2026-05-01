import pickle
import pprint

pkl_path = "./dataset/cleaned/pick_pipe0_shallow/episode0/8.pkl"

def pretty_print(data, indent=0):
    """递归结构化打印，dict 的 key 与 value 在同一行"""
    prefix = " " * indent
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, (dict, list)):
                # 对复杂结构递归打印
                print(f"{prefix}{k}:")
                pretty_print(v, indent + 4)
            else:
                # 简单值直接打印在一行
                print(f"{prefix}{k}: {v}")
    elif isinstance(data, list):
        print(f"{prefix}{data}")
    else:
        print(f"{prefix}{data}")

def load_and_print_pkl(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    print("内容如下：")
    if isinstance(data, (dict, list)):
        pretty_print(data)
    else:
        pprint.pprint(data)

if __name__ == "__main__":
    load_and_print_pkl(pkl_path)
