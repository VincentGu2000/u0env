import os
import tarfile
import zstandard as zstd
from tqdm import tqdm

def compress_folder_to_zst(folder_path, output_path, ignore_dirs=None, threads=4, level=3):
    """
    使用 Zstandard 多线程压缩整个文件夹
    :param folder_path: 要压缩的文件夹
    :param output_path: 输出的压缩文件路径 (建议以 .tar.zst 结尾)
    :param ignore_dirs: 要忽略的目录名称列表 (如 ["dcam"])
    :param threads: 使用的线程数
    :param level: 压缩等级 (1-22，数值越高压缩率越好，速度越慢)
    """
    if ignore_dirs is None:
        ignore_dirs = []

    tar_path = output_path.replace(".zst", ".tar")

    # 收集需要打包的文件
    file_list = []
    for root, dirs, files in os.walk(folder_path):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for file in files:
            file_path = os.path.join(root, file)
            arcname = os.path.relpath(file_path, folder_path)
            file_list.append((file_path, arcname))

    # 先生成 tar 文件
    with tarfile.open(tar_path, "w") as tarf:
        for file_path, arcname in tqdm(file_list, desc=f"打包 {os.path.basename(folder_path)}", unit="file"):
            tarf.add(file_path, arcname=arcname)

    # 再用 zstd 多线程压缩 tar
    cctx = zstd.ZstdCompressor(level=level, threads=threads)
    with open(tar_path, "rb") as f_in, open(output_path, "wb") as f_out:
        cctx.copy_stream(f_in, f_out)

    os.remove(tar_path)
    print(f"压缩完成: {output_path}")


if __name__ == "__main__":
    dataset_folder = "./dataset/pick"
    ignore_dirs = ["dcam", "fls_image"]

    # 遍历 dataset 下的所有 episodex 文件夹
    for episode_name in os.listdir(dataset_folder):
        episode_path = os.path.join(dataset_folder, episode_name)
        if os.path.isdir(episode_path):  # 确保是文件夹
            output_zip = os.path.join(dataset_folder, f"{episode_name}.tar.zst")
            compress_folder_to_zst(
                folder_path=episode_path,
                output_path=output_zip,
                ignore_dirs=ignore_dirs,
                threads=32,
                level=8
            )
