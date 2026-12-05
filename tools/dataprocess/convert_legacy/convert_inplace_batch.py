#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""episode-v2 原地批量转换驱动（进程池版）：转一条、验一条、过则删源；深度 png 与非 episode 文件 mv。

用法（服务器 staging 目录内）：
  # 冒烟（不删源）
  python convert_inplace_batch.py --limit 1 --no-delete
  # 全量（nohup 后台，正常优先级）
  nohup python convert_inplace_batch.py --workers 12 > inplace_$(date +%m%d_%H%M).log 2>&1 &

规则：
  - episode 单元：convert → verify → PASS 则 rm -rf 源 episode；FAIL 则深度 png 搬回源、删新目录、记 FAIL 日志
  - 任务/战役层的非 episode 文件（results.csv、logs/ 等）：该层最后一个 episode 成功删除后整体 mv 到镜像层
  - 清空判定只到任务/战役层为止，根名层（dataset_new 等）不动：lerobot_* 等范围外内容永远留在原地
  - 旧三根目录保留空壳（目录骨架不动）
  - 断点续跑：源已删 = 已完成跳过；源在而新目录有 meta.json = 上次断在验后删前，补验后删；
    源在而新目录无 meta.json = 上次断在转换中途的半成品，深度 png 搬回、删半成品、本轮重转
  - 进程池而非线程：核验与 pkl 解析是 Python 密集型，线程版被 GIL 限制在约 4 核
"""
import argparse
import io
import os
import pickle
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from episode_io import load_frames_pkl  # noqa: E402

import convert_v1_to_v2 as C  # noqa: E402  (内部自会导入同目录的 episode_writer_snapshot)

COUNTERS = {}
OUT_ROOT = None
BASE = None
BASE = None


def log(msg):
    print("[%s] %s" % (time.strftime("%m%d %H:%M:%S"), msg), flush=True)


def discover_episodes(base, roots):
    """递归发现 episode 目录（含 0.pkl）；发现后不再下钻。"""
    episodes = []
    for r in roots:
        for dirpath, dirnames, filenames in os.walk(str(base / r)):
            if "0.pkl" in filenames:
                episodes.append(Path(dirpath))
                dirnames[:] = []  # episode 内部不再遍历
    episodes.sort()
    return episodes


def build_parent_counters(base, episodes):
    """任务/战役层挂名 episode 计数。止于根名层之下（根名层永远不参与清空迁移）。"""
    counters = {}
    for ep in episodes:
        p = ep.parent
        while p.parent != base and p != base:
            counters[p] = counters.get(p, 0) + 1
            p = p.parent
    return counters


def has_episode_inside(d):
    return any(re.fullmatch(r"\d+\.pkl", f.name) for f in d.iterdir())


def finalize_parent_if_empty(parent, dst_parent):
    """该层 episode 全部删除后：mv 非 episode 文件到镜像层，源层留空壳。带防御：含 pkl 的目录不动。"""
    if not parent.exists():
        return
    dst_parent.mkdir(parents=True, exist_ok=True)
    for item in list(parent.iterdir()):
        if re.fullmatch(r"episode\d+", item.name):
            continue  # 防御：计数归零后不应再有 episode
        if item.is_dir() and (has_episode_inside(item) or item.name.startswith("lerobot")):
            continue  # 防御：疑似未转 episode 容器或范围外数据，绝不搬
        tgt = dst_parent / item.name
        if tgt.exists():
            continue
        try:
            shutil.move(str(item), str(tgt))
        except Exception as e:
            log("[warn] 迁移 %s 失败: %s" % (item, e))


def on_source_deleted(src_ep):
    """源 episode 删除后递减各层计数，归零层迁移非 episode 文件。仅主进程调用。"""
    p = src_ep.parent
    while p in COUNTERS:
        COUNTERS[p] -= 1
        if COUNTERS[p] <= 0:
            finalize_parent_if_empty(p, OUT_ROOT / p.relative_to(BASE))
        p = p.parent


def rollback_dcam(src_ep, dst_ep):
    """把新目录里 mv 过来的深度 png 按帧号映射搬回源目录（失败/中断时保源完整）。"""
    pkl = dst_ep / "frames.pkl"
    frames = load_frames_pkl(pkl, catch_all=True) if pkl.exists() else []
    for fr in frames:
        ref = fr.get("observation", {}).get("image", {}).get("dcam")
        src_name = fr.get("_source_pkl")
        if not ref or not src_name:
            continue
        with open(str(src_ep / src_name), "rb") as g:
            old_sample = pickle.load(g)
        old_rel = old_sample["observation"]["image"].get("dcam")
        if not old_rel:
            continue
        old_abs = C._resolve(src_ep, old_rel)
        new_abs = dst_ep / ref
        if new_abs.exists() and not old_abs.exists():
            old_abs.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(new_abs), str(old_abs))


def quiet_verify(src_ep, dst_ep):
    """核验并静默其输出（显式输出流，无全局重定向）；失败时把核验报告打出来。"""
    buf = io.StringIO()
    try:
        ok = C.verify_episode(src_ep, dst_ep, out=buf)
    except Exception as e:
        log("[FAIL] verify 异常 %s: %r" % (src_ep, e))
        return False
    if not ok:
        log("[FAIL] 核验未过 %s，报告:\n%s" % (src_ep, buf.getvalue().rstrip()))
    return ok


def _cleanup_bad_dst(src_ep, dst_ep):
    try:
        if dst_ep.exists():
            rollback_dcam(src_ep, dst_ep)
            shutil.rmtree(str(dst_ep))
    except Exception:
        log("[FAIL] %s 回滚异常，请人工检查（源目录未删）" % src_ep)


def process_episode(src_ep, dst_ep, fps, delete):
    """工作进程内执行，返回结果标签。"""
    try:
        if not src_ep.exists():
            return "skip"  # 源已删：此前已完成
        if dst_ep.exists() and not (dst_ep / "meta.json").exists():
            _cleanup_bad_dst(src_ep, dst_ep)  # 上次转换中途的半成品：深度搬回、删目录、本轮重转
        if (dst_ep / "meta.json").exists():
            # 上次断在验后删前：补验后删
            if quiet_verify(src_ep, dst_ep):
                if delete:
                    shutil.rmtree(str(src_ep))
                return "resumed"
            _cleanup_bad_dst(src_ep, dst_ep)
            return "fail"
        C.convert_episode(src_ep, dst_ep, fps=fps, overwrite=False)
        if quiet_verify(src_ep, dst_ep):
            if delete:
                shutil.rmtree(str(src_ep))
            return "ok"
        _cleanup_bad_dst(src_ep, dst_ep)
        return "fail"
    except SystemExit as e:
        log("[FAIL] %s: %s" % (src_ep, e))
        _cleanup_bad_dst(src_ep, dst_ep)
        return "fail"
    except Exception as e:
        log("[FAIL] %s: %r" % (src_ep, e))
        _cleanup_bad_dst(src_ep, dst_ep)
        return "fail"


def _work(job):
    src, dst, fps, delete = job
    return process_episode(Path(src), Path(dst), fps, delete), src


def main():
    global COUNTERS, OUT_ROOT, BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="dataset")
    ap.add_argument("--roots", nargs="+", default=["dataset_new", "dataset_old", "eval_results"])
    ap.add_argument("--out", default="new_data")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（冒烟）")
    ap.add_argument("--no-delete", action="store_true", help="只转换核验，不删源（冒烟）")
    args = ap.parse_args()

    base = Path(args.base)
    if args.limit and not args.no_delete:
        args.no_delete = True
        log("--limit 冒烟自动转为不删源（防切片层计数提前归零误触发迁移）")
    BASE = base
    OUT_ROOT = base / args.out
    episodes = discover_episodes(base, args.roots)
    if args.limit:
        episodes = episodes[:args.limit]
    COUNTERS = build_parent_counters(base, episodes)
    delete = not args.no_delete
    log("发现 %d 个 episode（roots=%s workers=%d delete=%s）"
        % (len(episodes), args.roots, args.workers, delete))

    stats = {"ok": 0, "resumed": 0, "skip": 0, "fail": 0}
    jobs = [(str(ep), str(OUT_ROOT / ep.relative_to(base)), args.fps, delete) for ep in episodes]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            r, src = fut.result()
            stats[r] += 1
            if r in ("ok", "resumed") and delete:
                on_source_deleted(Path(src))
            done += 1
            if done % 25 == 0 or done == len(jobs):
                log("进度 %d/%d  %s" % (done, len(jobs), stats))

    log("全部完成: %s" % stats)
    if stats["fail"]:
        log("存在失败 episode，源目录保留未删，见上方 FAIL 行")


if __name__ == "__main__":
    main()
