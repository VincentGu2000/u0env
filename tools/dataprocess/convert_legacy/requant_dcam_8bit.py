#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""episode-v2 深度图就地重量化：uint16 毫米 → uint8、量程 0-2.048m、每级 8mm。

依据（2026-11-29 定案）：
- 实测深度 99.9% 像素 ≤ 8.7m，相邻帧均值差 132-346mm，16 位毫米精度对训练无意义；
- 真实水下深度相机有效距离 1.5-3m（消费级）/ 7-15m（工业激光扫描），远场靠声呐兜底；
- 深度图约占新格式 episode 目录九成体积，8 位化后预计降到当前 30-45%。

映射与恢复：
  编码 v8 = min(255, (d_mm + 4) // 8)   # 四舍五入到最近 8mm 级
  恢复 d  = v8 * 8 (mm)；v8 == 255 表示 ≥ 2.04m（饱和，远场梯度有意丢弃）
dtype 即格式约定：uint8 = 8mm 级量化，uint16 = 原始毫米，下游按 dtype 分派，meta.json 不动。

就地覆盖、有损不可逆：启动前抽 --backup-episodes 个 episode 的帧0/中间帧原件到备份目录。
幂等可续跑：已是 uint8 的 png 跳过；只处理带 meta.json 的完整 episode，不影响正在转换的目录。

用法（ros_env）：
  python requant_dcam_8bit.py --root /path/to/dataset/new_data --workers 4
  python requant_dcam_8bit.py --self-test   # 合成数据自测（需 numpy + cv2）
"""
import argparse
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# 共享深度量化约定，位于上一级 dataprocess 目录
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from episode_io import quantize_depth_u8  # noqa: E402

PNG_LEVEL = 6  # zlib 压缩级；离线批处理取均衡值


def requant_episode(ep):
    """单 episode 就地转换。返回 (ep, n_done, n_skip, old_bytes, new_bytes, err)。
    n_skip：已是 uint8 的帧（续跑）；err 非 None 表示该 episode 中止，已转的帧保持 8 位。"""
    import cv2
    ep = Path(ep)
    dcam = ep / "images" / "dcam"
    if not dcam.is_dir():
        return str(ep), 0, 0, 0, 0, None
    n_done = n_skip = 0
    old_bytes = new_bytes = 0
    for p in sorted(dcam.glob("*.png")):
        old_bytes += p.stat().st_size
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            return str(ep), n_done, n_skip, old_bytes, new_bytes, "读不出 %s" % p.name
        if img.dtype != np.uint16:
            n_skip += 1  # 已是 8 位（续跑），或本就异常
            new_bytes += p.stat().st_size
            continue
        tmp = p.with_name(p.name + ".tmp.png")
        if not cv2.imwrite(str(tmp), quantize_depth_u8(img), [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL]):
            tmp.unlink(missing_ok=True)
            return str(ep), n_done, n_skip, old_bytes, new_bytes, "写失败 %s" % p.name
        os.replace(str(tmp), str(p))
        n_done += 1
        new_bytes += p.stat().st_size
    return str(ep), n_done, n_skip, old_bytes, new_bytes, None


def find_episodes(root):
    """收集带 meta.json 且有 images/dcam 的完整 episode（正在转换的目录无 meta.json，天然排除）。"""
    eps = []
    for dirpath, dirnames, filenames in os.walk(str(root)):
        if "meta.json" in filenames and (Path(dirpath) / "images" / "dcam").is_dir():
            eps.append(Path(dirpath))
    eps.sort()
    return eps


def backup_samples(eps, root, backup_dir, k):
    """抽前 k 个 episode 的帧0/中间帧备份原件（只备份仍是 uint16 的，续跑不重复）。"""
    import cv2
    saved_eps = 0
    for ep in eps:
        if saved_eps >= k:
            break
        pngs = sorted((ep / "images" / "dcam").glob("*.png"))
        if not pngs:
            continue
        picks = {pngs[0], pngs[len(pngs) // 2]}
        copied = 0
        for p in picks:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None or img.dtype != np.uint16:
                continue  # 已转过或读不出，不备份
            dst = backup_dir / ep.relative_to(root) / p.name
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(p), str(dst))
            copied += 1
        if copied:
            saved_eps += 1
    return saved_eps


def self_test():
    import cv2
    d = Path(tempfile.mkdtemp(prefix="rq_test_"))
    try:
        dcam = d / "images" / "dcam"
        dcam.mkdir(parents=True)
        raw = np.array([[0, 3, 4, 11, 12], [2043, 2044, 2047, 5000, 65535]], dtype=np.uint16)
        exp = np.array([[0, 0, 1, 1, 2], [255, 255, 255, 255, 255]], dtype=np.uint8)
        got = quantize_depth_u8(raw)
        assert np.array_equal(got, exp), "量化边界错误: %r" % got.tolist()
        cv2.imwrite(str(dcam / "0.png"), raw)
        _, n_done, n_skip, ob, nb, err = requant_episode(str(d))
        assert err is None and n_done == 1 and n_skip == 0, (err, n_done, n_skip)
        back = cv2.imread(str(dcam / "0.png"), cv2.IMREAD_UNCHANGED)
        assert back.dtype == np.uint8 and np.array_equal(back, exp), "落盘往返不一致"
        assert int(back[0, 2]) * 8 == 8, "恢复语义: 1 级 = 8mm"
        _, n2_done, n2_skip, _, nb2, _ = requant_episode(str(d))
        assert n2_done == 0 and n2_skip == 1 and nb2 == nb, "续跑应全跳过"
        print("self-test: PASS（单帧 %d B → %d B，%.0f%%）" % (ob, nb, 100.0 * nb / ob))
    finally:
        shutil.rmtree(str(d), ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="episode-v2 深度图 16 位毫米 → 8 位 0-2.048m 就地重量化")
    ap.add_argument("--root", default="dataset/new_data")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--backup-dir", default=None, help="原件备份目录（默认 <root>/../dcam16_backup_sample）")
    ap.add_argument("--backup-episodes", type=int, default=30, help="抽多少个 episode 各备份 2 帧")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个 episode（冒烟用）")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    root = Path(args.root)
    eps = find_episodes(root)
    if args.limit:
        eps = eps[:args.limit]
    if not eps:
        print("没有待处理的 episode")
        return
    backup_dir = Path(args.backup_dir) if args.backup_dir else root.parent / "dcam16_backup_sample"
    n_bak = backup_samples(eps, root, backup_dir, args.backup_episodes)
    print("episode %d 个，备份原件 %d 个 episode → %s，workers=%d" % (len(eps), n_bak, backup_dir, args.workers))

    stats = {"eps": 0, "done": 0, "skip": 0, "fails": [], "old": 0.0, "new": 0.0}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(requant_episode, str(ep)): ep for ep in eps}
        for i, fut in enumerate(as_completed(futs), 1):
            _, n_done, n_skip, ob, nb, err = fut.result()
            stats["eps"] += 1
            stats["done"] += n_done
            stats["skip"] += n_skip
            stats["old"] += ob
            stats["new"] += nb
            if err:
                stats["fails"].append(err)
            if i % 25 == 0 or i == len(eps):
                r = 100.0 * stats["new"] / max(stats["old"], 1.0)
                print("进度 %d/%d  帧 转 %d 跳 %d  体积 %.1f→%.1f MB（%.0f%%）"
                      % (i, len(eps), stats["done"], stats["skip"],
                         stats["old"] / 1e6, stats["new"] / 1e6, r), flush=True)
    print("全部完成: episode %d，转 %d 帧、跳过 %d 帧，体积 %.1f→%.1f MB（%.0f%%），失败 %d%s"
          % (stats["eps"], stats["done"], stats["skip"], stats["old"] / 1e6, stats["new"] / 1e6,
             100.0 * stats["new"] / max(stats["old"], 1.0), len(stats["fails"]),
             ("，如 " + stats["fails"][0]) if stats["fails"] else ""))


if __name__ == "__main__":
    main()
