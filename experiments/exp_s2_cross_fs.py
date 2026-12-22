#!/usr/bin/env python3
"""Exp S2: Cross-File-System (ext4, XFS, F2FS) and Media (NVMe SSD vs SATA HDD) Generality."""
import json
import os
import re
import subprocess as sp
import sys
import time
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np

from apptune.knob_driver import (
    KnobDriver,
    EXT4_KNOB_SPECS,
    XFS_KNOB_SPECS,
    F2FS_KNOB_SPECS,
    DEFAULT_EXT4_CFG,
)
from apptune.validator import SafetyValidator
from apptune.search import HistoryStore, HistoryEntry, HybridSurrogateTuner
from apptune.baselines import rule_based_recommend, BOAppTuner
from apptune.resolver import LocalLLMClient, propose_knob_prior

ENV = os.environ.copy()
ENV["LC_ALL"] = "C"
NVME = Path(os.environ.get("APPTUNE_WORK_DIR", "/tmp/apptune_work"))
HDD = Path(os.environ.get("APPTUNE_HDD_DIR", "/tmp/apptune_hdd"))
MNT = NVME / "exp_s2_mnt"
CG = Path("/sys/fs/cgroup/apptune_s2")


def sh(cmd, check=True):
    return sp.run(cmd, shell=True, env=ENV, text=True, capture_output=True, check=check)


def set_cg_mem(mem_mb):
    CG.mkdir(exist_ok=True)
    (CG / "memory.max").write_text(str(mem_mb * 1024 * 1024))
    if (CG / "memory.swap.max").exists():
        (CG / "memory.swap.max").write_text("0")


def default_cfg_for(specs):
    d = dict(DEFAULT_EXT4_CFG)
    cfg = {}
    for s in specs:
        n = s["name"]
        if n in d:
            cfg[n] = d[n]
        elif n == "allocsize":
            cfg[n] = "64k"
        elif n == "background_gc":
            cfg[n] = "on"
        else:
            cfg[n] = s["choices"][0] if s["type"] == "cat" else s["low"]
    return cfg


def eval_seqscan(driver, data_file, cfg, secs=1.2):
    driver.apply(cfg)
    sh("sync && echo 3 > /proc/sys/vm/drop_caches")
    t0, s0 = driver.read_block_stat()
    out = sp.run(
        f"fio --name=seq --filename={data_file} --bs=4k --rw=read --ioengine=psync "
        f"--runtime={secs} --time_based --output-format=json",
        shell=True, env=ENV,
        preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())),
        text=True, capture_output=True, check=True,
    ).stdout
    t1, s1 = driver.read_block_stat()
    r = json.loads(out)["jobs"][0]["read"]
    bw_mbs = r["bw_bytes"] / (1024.0 * 1024.0)
    p99_us = (r["clat_ns"].get("percentile") or {}).get("99.000000", 0.0) / 1e3
    return {"bw_mbs": bw_mbs, "p99_us": p99_us}, driver.summarize_io(t0, s0, t1, s1)


def eval_leaf32k(driver, data_file, cfg, workers=32, secs=1.3, seed=42, sz_mb=1500):
    driver.apply(cfg)
    sh("sync && echo 3 > /proc/sys/vm/drop_caches")
    code = f"""import concurrent.futures, os, random, time
def worker(wid):
    fd = os.open('{data_file}', os.O_RDONLY)
    rng = random.Random({seed * 100} + wid)
    sz = {sz_mb} * 1024 * 1024
    lats = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < {secs}:
        s = time.monotonic()
        off = rng.randrange(0, sz - 131072, 4096)
        for k in range(8):
            os.pread(fd, 4096, off + k * 4096)
        lats.append((time.monotonic() - s) * 1000.0)
    os.close(fd)
    return lats
with concurrent.futures.ThreadPoolExecutor(max_workers={workers}) as ex:
    all_l = sum(ex.map(worker, range({workers})), [])
all_l.sort()
print(f"{{len(all_l)/{secs}:.4f}} {{all_l[int(0.95*len(all_l))]:.5f}}")
"""
    t0, s0 = driver.read_block_stat()
    out = sp.run(
        ["python3", "-c", code],
        preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())),
        text=True, capture_output=True, check=True,
    ).stdout.strip().split()
    t1, s1 = driver.read_block_stat()
    ops_s, p95_ms = float(out[0]), float(out[1])
    return {"ops_s": ops_s, "p95_ms": p95_ms}, driver.summarize_io(t0, s0, t1, s1)


def eval_rocksdb_readseq(driver, rdb_dir, cfg, num_keys=1200000, dur=3):
    driver.apply(cfg)
    sh("sync && echo 3 > /proc/sys/vm/drop_caches")
    t0, s0 = driver.read_block_stat()
    out = sp.run(
        f"db_bench --benchmarks=readseq --use_existing_db=1 --db={rdb_dir} "
        f"--num={num_keys} --value_size=512 --compression_type=none --cache_size=8388608 "
        f"--advise_random_on_open=false --compaction_readahead_size=0 --threads=1 --duration={int(dur)} --sync=0 --histogram=1",
        shell=True, env=ENV,
        preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())),
        text=True, capture_output=True, check=True,
    ).stdout
    t1, s1 = driver.read_block_stat()
    m_ops = re.search(r"readseq\s*:\s*[\d.]+\s*micros/op\s*([\d.]+)\s*ops/sec", out)
    return {"ops_s": float(m_ops.group(1)), "p95_ms": 0.002}, driver.summarize_io(t0, s0, t1, s1)


def steps_to_pct(trace, best_score, frac=0.90):
    if best_score <= 0:
        return len(trace)
    thresh = best_score * frac
    for t in trace:
        if t["score"] >= thresh:
            return int(t["eval_step"])
    return len(trace)


def tune_workload(label, driver, specs, def_cfg, eval_fn, metric_key, def_fn_args, warm_hs=None, intent="bw:max", family="seq", minimize=False, fs_type="ext4", desc="", intent_desc=""):
    def_runs = [eval_fn(driver, def_cfg, **def_fn_args) for _ in range(3)]
    def_app = {k: float(np.mean([a[k] for a, _ in def_runs])) for k in def_runs[0][0]}
    def_io = {k: float(np.mean([io[k] for _, io in def_runs])) for k in def_runs[0][1]}
    ctx_feat = {"app_throughput": def_app.get("bw_mbs", def_app.get("ops_s", 1.0)), "app_p95_ms": def_app.get("p95_ms", def_app.get("p99_us", 1.0) / 1000.0), **def_io}
    print(f"  [{label}] Default: {def_app}", flush=True)

    llm = LocalLLMClient(threads=8, ctx=2048)
    try:
        prior_cfg, prior_ms = propose_knob_prior(
            llm, fs_type, specs, desc or label, intent_desc or intent, def_app, def_io, default_cfg=def_cfg,
        )
    finally:
        llm.close()
    print(f"  [{label}] Stage-1 LLM Prior ({prior_ms:.0f} ms): ra={prior_cfg['read_ahead_kb']}, sched={prior_cfg['scheduler']}", flush=True)

    def score_of(app):
        if minimize:
            return 100.0 * (1.0 - app[metric_key] / max(1e-9, def_app[metric_key]))
        return 100.0 * (app[metric_key] / max(1e-9, def_app[metric_key]) - 1.0)

    rule_cfg = rule_based_recommend(def_io, specs)
    rule_runs = [eval_fn(driver, rule_cfg, **def_fn_args)[0] for _ in range(3)]
    rule_g = [score_of(a) for a in rule_runs]

    seeds = [11, 22, 33]
    budget = 14
    bo_g, bo_steps, bo_s90, ap_g, ap_steps, ap_s90, best_cfgs, ap_extra = [], [], [], [], [], [], [], []
    for sd in seeds:
        val = SafetyValidator.default_ext4(durability_sensitive=True)
        bo = BOAppTuner(specs, val, budget=budget, n_init=4, seed=sd)
        bo_res = bo.optimize(lambda c: score_of(eval_fn(driver, c, **def_fn_args)[0]))
        bv = [eval_fn(driver, bo_res["best_cfg"], **def_fn_args)[0] for _ in range(2)]
        bo_g.append(float(np.mean([score_of(a) for a in bv])))
        bo_steps.append(int(bo_res["best_eval_step"]))
        bo_s90.append(steps_to_pct(bo_res["trace"], bo_res["best_score"], 0.90))

        warm_cfgs = []
        if warm_hs and sd in warm_hs:
            hc_list, _ = warm_hs[sd].select_history(intent, family, ctx_feat, mode="similarity")
            for hc in hc_list:
                proj = dict(def_cfg)
                for k, v in hc.items():
                    if k in proj:
                        proj[k] = v
                warm_cfgs.append(proj)

        tuner = HybridSurrogateTuner(specs, val, budget=budget, n_init=4, seed=sd)
        ap_res = tuner.optimize(
            lambda c: score_of(eval_fn(driver, c, **def_fn_args)[0]),
            history_cfgs=warm_cfgs,
            prior_cfgs=[prior_cfg],
        )
        av = [eval_fn(driver, ap_res["best_cfg"], **def_fn_args)[0] for _ in range(2)]
        ap_g.append(float(np.mean([score_of(a) for a in av])))
        ap_steps.append(int(ap_res["best_eval_step"]))
        ap_s90.append(steps_to_pct(ap_res["trace"], ap_res["best_score"], 0.90))
        best_cfgs.append(ap_res["best_cfg"])
        ap_extra.append({k: float(np.mean([a[k] for a in av])) for k in av[0]})
        if warm_hs is not None:
            warm_hs[sd].add(HistoryEntry(intent, family, ctx_feat, ap_res["population"], ap_res["scores"], ap_res["elites"]))
        print(f"    Seed {sd}: Rule={np.mean(rule_g):+.2f}%, BO={bo_g[-1]:+.2f}% (s90={bo_s90[-1]}), AppTune={ap_g[-1]:+.2f}% (s90={ap_s90[-1]}, ra={ap_res['best_cfg']['read_ahead_kb']})", flush=True)

    return {
        "default": def_app,
        "prior_cfg": prior_cfg,
        "prior_ms": prior_ms,
        "Rule-based": {"mean": float(np.mean(rule_g)), "std": float(np.std(rule_g)), "cfg": rule_cfg},
        "BO-App": {"mean": float(np.mean(bo_g)), "std": float(np.std(bo_g)), "vals": bo_g, "step_mean": float(np.mean(bo_steps)), "step90_mean": float(np.mean(bo_s90))},
        "AppTune": {"mean": float(np.mean(ap_g)), "std": float(np.std(ap_g)), "vals": ap_g, "step_mean": float(np.mean(ap_steps)), "step90_mean": float(np.mean(ap_s90)),
                    "best_cfgs": best_cfgs, "tuned_metrics": ap_extra},
    }


def main():
    sh("echo '+memory +io' > /sys/fs/cgroup/cgroup.subtree_control || true", check=False)
    sh(f"umount -f {MNT} || umount -l {MNT} || true", check=False)
    for line in sh("losetup -a", check=False).stdout.splitlines():
        if "s2_" in line:
            sh(f"losetup -d {line.split(':')[0]} || true", check=False)

    backends = [
        ("NVMe_ext4", NVME / "s2_ext4.img", "6G", "ext4", EXT4_KNOB_SPECS, "mkfs.ext4 -q -F {dev}", "commit=5,relatime", 256, True, True),
        ("NVMe_xfs",  NVME / "s2_xfs.img",  "6G", "xfs",  XFS_KNOB_SPECS,  "mkfs.xfs -q -f {dev}",  "relatime",          256, True, False),
        ("NVMe_f2fs", NVME / "s2_f2fs.img", "6G", "f2fs", F2FS_KNOB_SPECS, "mkfs.f2fs -q -f {dev}", "relatime",          256, True, True),
        ("HDD_ext4",  HDD / "s2_hdd.img",   "4G", "ext4", EXT4_KNOB_SPECS, "mkfs.ext4 -q -F {dev}", "commit=5,relatime", 256, False, False),
    ]

    partial_p = (Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))) / "exp_s2_partial.json")
    results = {}
    if "--resume" in sys.argv and partial_p.exists():
        results = json.loads(partial_p.read_text())
        print(f"Resuming S2 from partial keys: {list(results.keys())}", flush=True)
    hs_seq = {sd: HistoryStore(distance_threshold=0.2) for sd in [11, 22, 33]}
    hs_leaf = {sd: HistoryStore(distance_threshold=0.2) for sd in [11, 22, 33]}

    for key, img_path, img_sz, fs_type, specs, mkfs_cmd, mnt_opts, mem_mb, run_leaf, run_rdb in backends:
        if key in results:
            print(f"\n=== SKIP COMPLETED {key} ({fs_type}) ===", flush=True)
            continue
        print(f"\n=== BACKEND {key} ({fs_type}) ===", flush=True)
        set_cg_mem(mem_mb)
        sh(f"truncate -s {img_sz} {img_path}")
        loop_dev = sh(f"losetup --find --show --direct-io=on {img_path}").stdout.strip()
        ln = Path(loop_dev).name
        b_res = {}
        try:
            sh(mkfs_cmd.format(dev=loop_dev))
            MNT.mkdir(parents=True, exist_ok=True)
            sh(f"mount -o {mnt_opts} {loop_dev} {MNT}")
            data_f = MNT / "data.dat"
            sz_mb = 500 if "HDD" in key else 1500
            sh(f"fio --name=mk --filename={data_f} --size={sz_mb}M --bs=1M --rw=write --direct=0 --end_fsync=1 > /dev/null")
            sh("sync")

            driver = KnobDriver(ln, MNT, fs_type=fs_type)
            def_cfg = default_cfg_for(specs)

            is_hdd = "HDD" in key
            b_res["SeqScan_4K"] = tune_workload(
                f"{key}/SeqScan_4K", driver, specs, def_cfg,
                lambda d, c, df: eval_seqscan(d, df, c, secs=1.3 if not is_hdd else 2.5),
                "p99_us" if is_hdd else "bw_mbs", {"df": data_f}, warm_hs=hs_seq if not is_hdd else None,
                intent="p99:min" if is_hdd else "bw:max", family=f"seq_{fs_type}", minimize=is_hdd,
                fs_type=fs_type,
                desc="Sequential 4 KiB streaming read table scan",
                intent_desc="Minimize P99 read tail latency" if is_hdd else "Maximize sustained sequential throughput (MiB/s)",
            )
            if run_leaf:
                b_res["Leaf32K_32W"] = tune_workload(
                    f"{key}/Leaf32K_32W", driver, specs, def_cfg,
                    lambda d, c, df: eval_leaf32k(d, df, c, workers=32, secs=1.3, sz_mb=sz_mb),
                    "ops_s", {"df": data_f}, warm_hs=hs_leaf,
                    intent="ops:max", family=f"leaf_{fs_type}",
                    fs_type=fs_type,
                    desc="OLTP 32-worker 32 KiB B-tree random-leaf index lookups under 256MB RAM cap",
                    intent_desc="Maximize random lookup throughput (ops/s)",
                )
            if fs_type == "f2fs":
                b_res["SeqScan_4K_P99"] = tune_workload(
                    f"{key}/SeqScan_4K_P99", driver, specs, def_cfg,
                    lambda d, c, df: eval_seqscan(d, df, c, secs=1.3),
                    "p99_us", {"df": data_f}, warm_hs=None,
                    intent="p99:min", family="seq_f2fs_p99", minimize=True,
                    fs_type=fs_type,
                    desc="Sequential 4 KiB streaming read scan on F2FS",
                    intent_desc="Minimize P99 request read latency (us)",
                )
            if run_rdb and fs_type == "f2fs":
                if data_f.exists():
                    data_f.unlink()
                rdb_dir = MNT / "rdb"; rdb_dir.mkdir()
                sh(f"db_bench --benchmarks=fillrandom,compact --db={rdb_dir} --num=1200000 --value_size=512 --compression_type=none --write_buffer_size=8388608 --threads=4 --sync=0")
                sh("sync")
                b_res["RocksDB_ReadSeq"] = tune_workload(
                    f"{key}/RocksDB_ReadSeq", driver, specs, def_cfg,
                    lambda d, c, rdir: eval_rocksdb_readseq(d, rdir, c, num_keys=1200000, dur=3),
                    "ops_s", {"rdir": rdb_dir}, warm_hs=None,
                    intent="ops:max", family="rdb_f2fs",
                    fs_type=fs_type,
                    desc="RocksDB sequential iterator scan (readseq) on F2FS",
                    intent_desc="Maximize sequential KV scan throughput (ops/s)",
                )
            results[key] = b_res
            Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))).mkdir(exist_ok=True)
            (Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))) / "exp_s2_partial.json").write_text(json.dumps(results, indent=2))
        finally:
            try:
                KnobDriver(os.environ.get("APPTUNE_BLOCK_DEV", "nvme0n1"), None).apply(DEFAULT_EXT4_CFG)
            except Exception:
                pass
            sh("sysctl -q -w vm.dirty_background_ratio=10 vm.dirty_ratio=20 vm.dirty_expire_centisecs=3000 vm.dirty_writeback_centisecs=500", check=False)
            sh(f"umount -f {MNT} || umount -l {MNT} || true", check=False)
            sh(f"losetup -d {loop_dev} || true", check=False)
            if Path(img_path).exists():
                Path(img_path).unlink()

    (Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))) / "exp_s2_cross_fs.json").write_text(json.dumps(results, indent=2))
    print("SAVED exp_s2_cross_fs.json", flush=True)
    sh(f"rmdir {CG} {MNT} || true", check=False)


if __name__ == "__main__":
    main()
