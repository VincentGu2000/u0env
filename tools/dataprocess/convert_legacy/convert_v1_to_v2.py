#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""旧版 episode（逐帧 pkl + jpg/png/npy）→ episode-v2（frames.pkl 流 + mp4 + 声呐逐帧嵌入）离线转换器。

与线上采集器共用同一条写出路径：直接 import episode_writer_snapshot（采集器快照）
里的 EpisodeWriter，在线离线行为完全一致（含缺帧丢弃规则、对齐不变式、meta.json 完整性标志）。

用法（在装有 numpy + cv2 的环境运行，建议 ros_env；推荐另装 imageio imageio-ffmpeg）：
  # 单 episode 转换 + 核验（新目录默认为 <src>_v2，源目录绝不改动）
  python convert_v1_to_v2.py --src /path/to/episode0 --verify
  # 指定输出目录
  python convert_v1_to_v2.py --src /path/to/episode0 --dst /path/to/episode0_v2
  # 批量：递归找出所有含逐帧 pkl 的 episode 目录，镜像目录结构写入 dst_root
  python convert_v1_to_v2.py --batch --src /path/to/dataset/dataset_new \
      --dst-root /path/to/dataset/dataset_new_v2

核验内容（--verify）：
  1. 新视频帧数 == frames.pkl 条数
  2. 抽样帧与旧 jpg 的 PSNR（h264 crf18 正常应 >35dB，<30dB 告警）
  3. 深度 png 与旧 png 逐像素相等（无损，必须完全一致）
  4. 声呐逐帧嵌入字段与旧 npy 完全一致（无损，必须完全一致）
说明：旧采集器 fls_image/fls_display 写同一路径、display 后写覆盖 image，
      磁盘上实际只存在 display 数据。转换器检测到同路径时按 display 归档，fls_image 不产生成员。
"""
import argparse
import json
import math
import os
import pickle
import re
import shutil
import sys
import types
from pathlib import Path

import numpy as np

# 共享 episode-v2 IO 约定（frames.pkl 读取等），位于上一级 dataprocess 目录
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from episode_io import load_frames_pkl, read_fls_field  # noqa: E402


# ---- ROS 桩：vla_data_collector.py 顶部 import 了 rospy/msgs，转换场景无 ROS 也能导入 ----
def _stub_ros():
    def _mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    class _Msg(object):
        def __init__(self, *a, **k):
            pass

    _mod("rospy",
         loginfo=lambda *a, **k: None, logwarn=lambda *a, **k: None,
         logerr=lambda *a, **k: None, sleep=lambda s: None,
         Rate=lambda hz: type("R", (), {"sleep": staticmethod(lambda: None)})(),
         get_param=lambda *a, **k: None, is_shutdown=lambda: False,
         on_shutdown=lambda f: None, signal_shutdown=lambda r: None,
         init_node=lambda *a, **k: None, ROSInterruptException=Exception,
         Subscriber=object, Publisher=object)
    _mod("cv_bridge", CvBridge=type("CvBridge", (), {"imgmsg_to_cv2": staticmethod(lambda m, desired_encoding=None: None)}))
    for pkg, names in {
        "sensor_msgs": ["Image", "Imu", "JointState", "Range", "FluidPressure", "CameraInfo", "LaserScan"],
        "nav_msgs": ["Odometry"],
        "geometry_msgs": ["Pose", "PoseStamped"],
        "std_msgs": ["Float64MultiArray", "Int16", "String"],
        "stonefish_ros": ["DVL", "INS"],
    }.items():
        _mod(pkg)
        sub = _mod(pkg + ".msg")
        for n in names:
            setattr(sub, n, type(n, (_Msg,), {}))


def _import_writer():
    """优先同目录的 episode_writer_snapshot.py（采集器快照，离线转换专用），
    回退仓库标准布局的主仓采集器（已删离线深度搬移入口，仅应急）。"""
    here = Path(__file__).resolve().parent
    candidates = [here / "episode_writer_snapshot.py",
                  here.parents[1] / "ros_ws" / "src" / "bluerov2_control" / "scripts" / "vla_data_collector.py"]
    for c in candidates:
        if c.exists():
            sys.path.insert(0, str(c.parent))
            _stub_ros()
            V = __import__(c.stem)  # 快照与主仓模块名不同，按文件名动态导入
            if not hasattr(V, "EpisodeWriter"):
                raise SystemExit("%s 是旧版（无 EpisodeWriter）: %s" % (c.name, c))
            return V
    raise SystemExit("找不到可用的写出器模块，尝试位置: %s" % [str(c) for c in candidates])


CAM_KEYS = {"left": "left_image", "right": "right_image", "hand": "hand_image"}


def load_old_samples(src):
    """按帧号数字序加载全部逐帧 pkl。"""
    src = Path(src)
    pkls = []
    for f in src.iterdir():
        if f.is_file() and re.fullmatch(r"\d+\.pkl", f.name):
            pkls.append(f)
    if not pkls:
        raise SystemExit("目录内没有逐帧 pkl（\\d+.pkl）: %s" % src)
    pkls.sort(key=lambda p: int(p.stem))
    samples = []
    for p in pkls:
        with open(str(p), "rb") as f:
            samples.append((p.name, pickle.load(f)))
    return samples


def _resolve(src_episode, rel):
    """按 pkl 记录的相对路径解析旧文件，兼容两种布局：
    训练采集在 episode 根下有 images/ 包裹层；仿真评测相机目录直接在 episode 根下。"""
    if not rel:
        return None
    p = Path(rel)
    if p.is_absolute():
        return p
    for cand in (src_episode / p, src_episode / "images" / p):
        if cand.exists():
            return cand
    return src_episode / p  # 都不存在时返回首选位置，由调用方报错


def _dir_bytes(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def convert_episode(src, dst, fps=10.0, overwrite=False):
    """转换单个 episode。返回 (kept_names, dropped_names, fls_note)。源目录不做任何写操作。"""
    import cv2
    src, dst = Path(src), Path(dst)
    V = _import_writer()
    if dst.exists():
        if not overwrite:
            raise SystemExit("目标已存在（--overwrite 可覆盖目标，仅删目标）: %s" % dst)
        shutil.rmtree(str(dst))
    samples = load_old_samples(src)
    images_dir = src / "images"

    # 防御：left/right 引用须逐帧存在且文件在盘；hand 允许整集缺失（dataset_old 两相机数据），
    # 部分帧缺 hand 由写出器丢帧规则处理。违背则中止，避免整集被丢帧规则清空
    def _core_ok(s):
        img = s.get("observation", {}).get("image", {})
        for key in ("left_image", "right_image"):
            rel = img.get(key)
            if not rel or not _resolve(src, rel).exists():
                return False
        return True

    bad = [name for name, s in samples if not _core_ok(s)]
    if bad:
        raise SystemExit("旧数据存在 left/right 缺失的帧（%d 帧，如 %s），先人工核查再转换"
                         % (len(bad), bad[:5]))

    instruction = samples[0][1].get("instruction", "")
    done = samples[-1][1].get("done", 0) or 0
    writer = V.EpisodeWriter(dst, fps=fps)
    writer.begin(instruction)
    kept, dropped = [], []
    fls_same_cnt = 0
    for name, s in samples:
        img_refs = s["observation"]["image"]
        imgs = {}
        for cam, key in CAM_KEYS.items():
            p = _resolve(src, img_refs.get(key))
            imgs[cam] = cv2.imread(str(p)) if p else None  # 两相机老数据无 hand 键 → None，不进相机集合
        # 深度图按 ndarray 读入重写（PNG 无损编码，像素级不变）：源文件原地保留，
        # 核验时新旧两侧都可读；核验通过后随源 episode 一并删除
        dcam_path = _resolve(src, img_refs.get("dcam"))
        dcam_arr = cv2.imread(str(dcam_path), cv2.IMREAD_UNCHANGED) if (dcam_path and dcam_path.exists()) else None
        # fls 同路径覆盖 bug：同一路径且 display 引用存在 → 数据是 display；仅 image 引用 → 数据是 image
        fi_ref, fd_ref = img_refs.get("fls_image"), img_refs.get("fls_display")
        fls_img = fls_disp = None
        if fi_ref and fd_ref and fi_ref == fd_ref:
            arr = np.load(str(_resolve(src, fd_ref)))
            fls_disp, fls_same_cnt = arr, fls_same_cnt + 1
        else:
            if fi_ref:
                fls_img = np.load(str(_resolve(src, fi_ref)))
            if fd_ref:
                fls_disp = np.load(str(_resolve(src, fd_ref)))
        s["_source_pkl"] = name  # 核验时反查旧文件
        if writer.add_frame(s, imgs, dcam_arr, fls_img, fls_disp):
            kept.append(name)
        else:
            dropped.append(name)
    fls_note = ("fls_image/fls_display 同路径，按 display 归档（%d 帧）" % fls_same_cnt) if fls_same_cnt else ""
    writer.finalize(done=done)  # 转换溯源信息只打日志，不写入数据文件
    return kept, dropped, fls_note


def _psnr(a, b):
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float((diff * diff).mean())
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)


def _read_video_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit("视频打不开: %s" % path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def verify_episode(src, dst, max_frames=50, out=None):
    """逐项核验，打印报告，全部通过返回 True。out: 显式输出流（多线程下勿用 redirect_stdout）。"""
    import cv2
    src, dst = Path(src), Path(dst)
    ok = True
    _p = print if out is None else (lambda *a, **k: print(*a, file=out))

    def check(cond, msg):
        _p(("  [OK] " if cond else "  [FAIL] ") + msg)
        if not cond:
            return False
        return True

    frames = load_frames_pkl(dst / "frames.pkl", catch_all=True)
    n = len(frames)
    images_dir = src / "images"
    meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))

    print("核验 %s （%d 帧，instruction=%r）" % (dst, n, meta.get("instruction", "")))
    # 1) 视频帧数与抽样 PSNR（按实际落盘的视频文件遍历，两相机数据无 hand）
    step = max(1, n // max_frames)
    vcams = sorted({p.stem for p in (dst / "videos").glob("*.mp4")}
                   | {p.stem for p in (dst / "videos").glob("*.mkv")})
    for cam in vcams:
        vpath = dst / "videos" / ("%s.mp4" % cam)
        if not vpath.exists():
            vpath = dst / "videos" / ("%s.mkv" % cam)
        vframes = _read_video_frames(vpath)
        ok &= check(len(vframes) == n, "%s 视频帧数 %d == pkl 帧数 %d" % (cam, len(vframes), n))
        psnrs = []
        for i in range(0, n, step):
            fr = frames[i]
            ref_key = CAM_KEYS[cam]
            # 旧路径记录在转换前的 sample 里；_source_pkl 反查
            with open(str(src / fr["_source_pkl"]), "rb") as g:
                old_sample = pickle.load(g)
            old = cv2.imread(str(_resolve(src, old_sample["observation"]["image"][ref_key])))
            psnrs.append(_psnr(old, vframes[i]))
        lo = min(psnrs)
        print("  [%s] %s 抽样 %d 帧 PSNR: min=%.1f dB mean=%.1f dB%s"
              % ("OK" if lo >= 30 else "WARN", cam, len(psnrs), lo, sum(psnrs) / len(psnrs),
                 "" if lo >= 35 else "（<35dB，建议抽查画面）"))
        if lo < 30:
            ok = False
    # 2) 深度 png 逐像素一致
    n_dcam = n_bad_dcam = 0
    for i in range(0, n, step):
        if frames[i]["observation"]["image"].get("dcam"):
            with open(str(src / frames[i]["_source_pkl"]), "rb") as g:
                old_sample = pickle.load(g)
            old = cv2.imread(str(_resolve(src, old_sample["observation"]["image"]["dcam"])), cv2.IMREAD_UNCHANGED)
            new = cv2.imread(str(dst / frames[i]["observation"]["image"]["dcam"]), cv2.IMREAD_UNCHANGED)
            n_dcam += 1
            if not (old is not None and new is not None and np.array_equal(old, new)):
                n_bad_dcam += 1
    ok &= check(n_bad_dcam == 0, "深度 png 抽样 %d 帧逐像素一致" % n_dcam)
    # 3) 声呐逐帧嵌入字段与旧 npy 完全一致
    n_fls_checked = 0
    for key in ("fls_image", "fls_display"):
        valid_idx = [i for i in range(n) if frames[i]["observation"]["image"].get(key)]
        if not valid_idx:
            continue
        n_bad = 0
        for i in valid_idx[::step]:
            with open(str(src / frames[i]["_source_pkl"]), "rb") as g:
                old_sample = pickle.load(g)
            old_ref = old_sample["observation"]["image"].get(key)
            if not old_ref:
                n_bad += 1
                continue
            old = np.load(str(_resolve(src, old_ref)))
            new = read_fls_field(dst, key, frames[i]["observation"]["image"][key])
            if new is None or not np.array_equal(old, new):
                n_bad += 1
            n_fls_checked += 1
        ok &= check(n_bad == 0, "%s 抽样与旧 npy 完全一致（有效 %d 帧）" % (key, len(valid_idx)))
    if not n_fls_checked:
        print("  [SKIP] 无声呐数据")
    # 4) 尺寸对比（深度 png 已 mv 进新目录，旧体积须加回才可比）
    moved = _dir_bytes(dst / "images" / "dcam") if (dst / "images" / "dcam").exists() else 0.0
    old_mb, new_mb = (_dir_bytes(src) + moved) / 1e6, _dir_bytes(dst) / 1e6
    print("  体积: 旧 %.1f MB → 新 %.1f MB（%.1f%%）" % (old_mb, new_mb, 100.0 * new_mb / max(old_mb, 1e-9)))
    print("核验结果: %s" % ("PASS" if ok else "FAIL"))
    return ok


def batch_convert(src_root, dst_root, fps=10.0):
    """递归发现含逐帧 pkl 的 episode 目录，镜像结构批量转换；已转换（dst 有 meta.json）跳过。"""
    src_root, dst_root = Path(src_root), Path(dst_root)
    if src_root.resolve() == dst_root.resolve():
        raise SystemExit("--dst-root 不能与 --src 相同")
    eps = []
    for dirpath, dirnames, filenames in os.walk(str(src_root)):
        if "frames.pkl" in filenames:
            continue
        if any(re.fullmatch(r"\d+\.pkl", f) for f in filenames):
            eps.append(Path(dirpath))
    eps.sort()
    print("发现 %d 个 episode 待转换" % len(eps))
    n_ok = n_skip = n_fail = 0
    for ep in eps:
        dst = dst_root / ep.relative_to(src_root)
        if (dst / "meta.json").exists():
            n_skip += 1
            print("[skip] %s" % dst)
            continue
        try:
            kept, dropped, _ = convert_episode(ep, dst, fps=fps, overwrite=False)
            n_ok += 1
            print("[ok] %s: %d/%d 帧%s, %.1f→%.1f MB"
                  % (ep.relative_to(src_root), len(kept), len(kept) + len(dropped),
                     ("（丢弃 %d）" % len(dropped)) if dropped else "",
                     _dir_bytes(ep) / 1e6, _dir_bytes(dst) / 1e6))
        except SystemExit as e:
            n_fail += 1
            print("[fail] %s: %s" % (ep, e))
        except Exception as e:
            n_fail += 1
            print("[fail] %s: %r" % (ep, e))
    print("批量完成: ok=%d skip=%d fail=%d" % (n_ok, n_skip, n_fail))


def main():
    ap = argparse.ArgumentParser(description="旧 episode → episode-v2 转换器（源目录只读）")
    ap.add_argument("--src", required=True, help="单集模式: 旧 episode 目录; 批量模式: 数据根目录")
    ap.add_argument("--dst", default=None, help="单集模式输出目录（默认 <src>_v2）")
    ap.add_argument("--dst-root", default=None, help="批量模式输出根目录")
    ap.add_argument("--fps", type=float, default=10.0, help="采样率（旧数据无记录，默认 10.0）")
    ap.add_argument("--batch", action="store_true", help="递归批量转换")
    ap.add_argument("--overwrite", action="store_true", help="目标目录已存在时覆盖目标（仅删目标）")
    ap.add_argument("--verify", action="store_true", help="转换后核验（单集模式）")
    args = ap.parse_args()

    V = _import_writer()
    print("视频后端: %s%s" % (V._default_sink_cls().__name__,
                             "" if V._default_sink_cls() is V._ImageioSink else
                             "（建议 pip install imageio imageio-ffmpeg 获得 H264 压缩）"))
    if args.batch:
        if not args.dst_root:
            ap.error("--batch 需要 --dst-root")
        batch_convert(args.src, args.dst_root, fps=args.fps)
        return
    dst = Path(args.dst) if args.dst else Path(str(args.src) + "_v2")
    kept, dropped, fls_note = convert_episode(args.src, dst, fps=args.fps, overwrite=args.overwrite)
    print("转换完成: 保留 %d / 共 %d 帧%s" % (len(kept), len(kept) + len(dropped),
                                             ("，丢弃 %d 帧（缺帧/坏图）" % len(dropped)) if dropped else ""))
    if fls_note:
        print("fls 说明: " + fls_note)
    if args.verify:
        sys.exit(0 if verify_episode(args.src, dst) else 1)


if __name__ == "__main__":
    main()
