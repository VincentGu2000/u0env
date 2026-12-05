"""episode-v2 数据格式 IO 公共约定（单一实现）。

episode-v2 布局：episode 目录内 frames.pkl（pickle 追加流，一帧一个 dict）、
videos/<cam>.mp4|.mkv、images/dcam/<idx>.png、meta.json（完整性标志）。
视频引用不带扩展名：先 .mp4，回退 .mkv。

声呐（fls_image/fls_display）随所属帧逐帧存于 frames.pkl 记录内：
zlib 压缩 dict（zlib/shape/dtype 三键），缺失帧为 None——用 read_fls_field 解码。
2026-12 前的旧 episode 为 finalize 整包 fls.npz（引用形如 {"file": "fls.npz",
"frame": i}），read_fls_field 同样支持，读取端无需区分两代。

深度图 dtype 即格式约定：uint16 = 原始毫米；uint8 = 8mm 级量化
（v8 = min(255, (d_mm + 4) // 8)，恢复 d = v8 * 8 mm，255 = ≥ 2.04m 饱和）。
量化映射与采集器 dcam_callback 必须保持一致，修改前先核对两侧。
"""
import pickle
import zlib
from pathlib import Path

import numpy as np


def load_frames_pkl(pkl_path, catch_all=False):
    """读 frames.pkl（pickle 追加流）为帧列表。

    catch_all=False：仅 EOFError 终止，损坏记录抛出异常（正常读取路径）；
    catch_all=True ：任何异常都终止读取（核验/回滚等防御场景）。
    """
    frames = []
    with open(str(pkl_path), "rb") as f:
        while True:
            try:
                frames.append(pickle.load(f))
            except EOFError:
                break
            except Exception:
                if not catch_all:
                    raise
                break
    return frames


def find_episode_video(episode_dir, cam):
    """按约定解析相机视频路径：videos/<cam>.mp4 优先，回退 .mkv；都不存在返回 None。"""
    episode_dir = Path(episode_dir)
    for ext in (".mp4", ".mkv"):
        p = episode_dir / "videos" / (cam + ext)
        if p.exists():
            return p
    return None


def open_episode_video(episode_dir, cam):
    """打开 episode-v2 视频流。视频引用不带扩展名：先 .mp4，回退 .mkv。"""
    import cv2
    episode_dir = Path(episode_dir)
    for ext in (".mp4", ".mkv"):
        p = episode_dir / "videos" / (cam + ext)
        if p.exists():
            cap = cv2.VideoCapture(str(p))
            if cap.isOpened():
                return cap
            cap.release()
    return None


def quantize_depth_u8(img_u16):
    """uint16 毫米 → uint8 量级（四舍五入到最近 8mm，≥2.04m 饱和 255）。"""
    return np.minimum((img_u16.astype(np.uint32) + 4) // 8, 255).astype(np.uint8)


def dequantize_depth_u8(img_u8):
    """uint8 量级 → 毫米（float32）。"""
    return img_u8.astype(np.float32) * 8.0


def read_fls_field(episode_dir, key, field):
    """解码一帧声呐数据，返回 ndarray（可写副本）或 None。

    key: 槽位名 "fls_image" / "fls_display"（旧版 npz 成员名与槽位名相同）。
    field: frames.pkl 帧记录 observation.image 中该槽位的值，三种形态：
      - None：该帧该路无数据
      - {"zlib", "shape", "dtype"}：新版逐帧压缩（2026-12 起随帧落盘）
      - {"file": "fls.npz", "frame": i}：旧版 finalize 整包堆叠（读取时按帧切片）
    """
    if not field:
        return None
    if "zlib" in field:
        arr = np.frombuffer(zlib.decompress(field["zlib"]),
                            dtype=np.dtype(field["dtype"])).reshape(tuple(field["shape"]))
        return arr.copy()  # frombuffer 只读视图，交出可写副本
    npz_path = Path(episode_dir) / field["file"]
    if not npz_path.exists():
        return None
    with np.load(str(npz_path)) as z:
        if key not in z.files:
            return None
        return np.asarray(z[key][field["frame"]])


def read_dcam_frame(episode_dir, idx):
    """读 episode-v2 深度帧并按 PNG dtype 还原为毫米：
    uint16 = 原始毫米；uint8 = 8mm 级量化（v8 * 8 mm，255 = >= 2.04 m 饱和）。"""
    import cv2
    p = Path(episode_dir) / "images" / "dcam" / ("%d.png" % idx)
    if not p.exists():
        return None
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype == np.uint8:
        return dequantize_depth_u8(img)
    return img.astype(np.float32)
