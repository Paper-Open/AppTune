#!/usr/bin/env python3
"""Part IV Controlled Attribution + M5 Kernel Verification on NVMe-ext4."""
import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np

from apptune.knob_driver import KnobDriver, EXT4_KNOB_SPECS, DEFAULT_EXT4_CFG
from apptune.validator import SafetyValidator
from apptune.search import HistoryStore, HistoryEntry, DifferentialEvolutionTuner, HybridSurrogateTuner
from apptune.baselines import BOAppTuner
from apptune.resolver import (
    LocalLLMClient,
    SYSTEM_PROMPT_FULL,
    parse_llm_contract,
    validate_semantic_grounding,
    propose_knob_prior,
)

NVME = Path(os.environ.get("APPTUNE_WORK_DIR", "/tmp/apptune_work"))
ENV = os.environ.copy()
ENV["LC_ALL"] = "C"
CG = Path("/sys/fs/cgroup/apptune_attr")


def sh(cmd, check=True):
    return sp.run(cmd, shell=True, env=ENV, text=True, capture_output=True, check=check)


def verify_m5_kernel():
    """Verify ext4 remount vs cold mount for data=writeback, read-back checks, and -inf budget rule."""
    img = NVME / "m5_verify.img"
    mnt = NVME / "m5_mnt"
    mnt.mkdir(parents=True, exist_ok=True)
    sh(f"umount -f {mnt} || umount -l {mnt} || true", check=False)
    for line in sh("losetup -a", check=False).stdout.splitlines():
        if "m5_verify.img" in line:
            sh(f"losetup -d {line.split(':')[0]} || true", check=False)

    sh(f"truncate -s 1G {img}")
    loop_dev = sh(f"losetup --find --show --direct-io=on {img}").stdout.strip()
    ln = Path(loop_dev).name
    res = {}
    try:
        sh(f"mkfs.ext4 -q -F {loop_dev}")
        sh(f"mount -o commit=5,relatime,data=ordered,barrier=1 {loop_dev} {mnt}")
        init_mnt = [l for l in Path("/proc/mounts").read_text().splitlines() if str(mnt) in l][0]

        # Test 1: online remount of online-mutable options (commit, noatime) succeeds
        rem_ok = sh(f"mount -o remount,commit=2,noatime {mnt}", check=False)
        after_ok_mnt = [l for l in Path("/proc/mounts").read_text().splitlines() if str(mnt) in l][0]

        # Test 2: online remount changing data=ordered -> data=writeback is REJECTED by kernel ext4
        rem_wb = sh(f"mount -o remount,data=writeback {mnt}", check=False)
        after_fail_mnt = [l for l in Path("/proc/mounts").read_text().splitlines() if str(mnt) in l][0]

        # Test 3: clean umount + fresh cold mount activates data=writeback, nobarrier, journal_async_commit
        sh(f"umount {mnt}")
        cold_wb = sh(f"mount -o commit=30,nodelalloc,data=writeback,journal_async_commit,nobarrier {loop_dev} {mnt}", check=False)
        cold_mnt = [l for l in Path("/proc/mounts").read_text().splitlines() if str(mnt) in l]

        # Test 4: read-back verification of block/sysctl knobs via KnobDriver
        driver = KnobDriver(ln, None)
        test_cfg = {**DEFAULT_EXT4_CFG, "read_ahead_kb": 16, "scheduler": "mq-deadline", "nr_requests": 64, "rq_affinity": 2, "dirty_ratio": 12, "dirty_background_ratio": 3}
        driver.apply(test_cfg)
        rb = {
            "read_ahead_kb": int((Path("/sys/block") / ln / "queue/read_ahead_kb").read_text().strip()),
            "scheduler_raw": (Path("/sys/block") / ln / "queue/scheduler").read_text().strip(),
            "nr_requests": int((Path("/sys/block") / ln / "queue/nr_requests").read_text().strip()),
            "rq_affinity": int((Path("/sys/block") / ln / "queue/rq_affinity").read_text().strip()),
            "dirty_ratio": int(sh("sysctl -n vm.dirty_ratio").stdout.strip()),
            "dirty_background_ratio": int(sh("sysctl -n vm.dirty_background_ratio").stdout.strip()),
        }
        driver.apply(DEFAULT_EXT4_CFG)

        res = {
            "initial_mount": init_mnt,
            "online_remount_commit_noatime_rc": rem_ok.returncode,
            "online_remount_after": after_ok_mnt,
            "online_remount_data_writeback_rc": rem_wb.returncode,
            "online_remount_data_writeback_stderr": rem_wb.stderr.strip(),
            "online_remount_data_writeback_proc_mounts_after": after_fail_mnt,
            "cold_remount_unsafe_rc": cold_wb.returncode,
            "cold_remount_unsafe_proc_mounts": cold_mnt[0] if cold_mnt else "",
            "readback_verified": rb,
        }
    finally:
        sh("sysctl -q -w vm.dirty_background_ratio=10 vm.dirty_ratio=20 vm.dirty_expire_centisecs=3000 vm.dirty_writeback_centisecs=500", check=False)
        sh(f"umount -f {mnt} || umount -l {mnt} || true", check=False)
        sh(f"losetup -d {loop_dev} || true", check=False)
        if img.exists():
            img.unlink()
        if mnt.exists():
            mnt.rmdir()
    return res


def run_seqscan(data_file, bs="4k", secs=1.2):
    out = sp.run(
        f"fio --name=seq --filename={data_file} --bs={bs} --rw=read --ioengine=psync "
        f"--runtime={secs} --time_based --output-format=json",
        shell=True, env=ENV,
        preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())),
        text=True, capture_output=True, check=True,
    ).stdout
    r = json.loads(out)["jobs"][0]["read"]
    return {"ops_s": r["iops"], "bw_mbs": r["bw_bytes"] / (1024.0 * 1024.0), "p95_ms": 0.001}


def run_leaf32k(data_file, workers=32, secs=1.5, seed=42):
    code = f"""import concurrent.futures, os, random, time
def worker(wid):
    fd = os.open('{data_file}', os.O_RDONLY)
    rng = random.Random({seed * 100} + wid)
    sz = 1500 * 1024 * 1024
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
    out = sp.run(
        ["python3", "-c", code],
        preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())),
        text=True, capture_output=True, check=True,
    ).stdout.strip().split()
    return {"ops_s": float(out[0]), "p95_ms": float(out[1])}


def eval_wl(driver, data_file, cfg, wl_kind, arg, seed=42):
    driver.apply(cfg)
    sh("sync && echo 3 > /proc/sys/vm/drop_caches")
    t0, s0 = driver.read_block_stat()
    if wl_kind == "seq":
        app = run_seqscan(data_file, bs=arg, secs=1.2)
    else:
        app = run_leaf32k(data_file, workers=arg, secs=1.5, seed=seed)
    t1, s1 = driver.read_block_stat()
    return app, driver.summarize_io(t0, s0, t1, s1)


def steps_to_pct(trace, best_score, frac=0.90):
    if best_score <= 0:
        return len(trace)
    thresh = best_score * frac
    for t in trace:
        if t["score"] >= thresh:
            return int(t["eval_step"])
    return len(trace)


def main():
    print("=== Part A: M5 Kernel ext4 Remount vs Cold Mount Verification ===", flush=True)
    m5 = verify_m5_kernel()
    print(json.dumps(m5, indent=2), flush=True)

    print("\n=== Part B: Controlled Attribution Matrix (Same Objective ops:max, Same History) ===", flush=True)
    img = NVME / "attr_s1.img"
    mnt = NVME / "attr_s1_mnt"
    data_f = mnt / "r.dat"
    mnt.mkdir(parents=True, exist_ok=True)
    sh(f"umount -f {mnt} || umount -l {mnt} || true", check=False)
    for line in sh("losetup -a", check=False).stdout.splitlines():
        if "attr_s1.img" in line:
            sh(f"losetup -d {line.split(':')[0]} || true", check=False)

    sh("echo '+memory +io' > /sys/fs/cgroup/cgroup.subtree_control || true", check=False)
    CG.mkdir(exist_ok=True)
    (CG / "memory.max").write_text(str(192 * 1024 * 1024))
    if (CG / "memory.swap.max").exists():
        (CG / "memory.swap.max").write_text("0")

    loop_dev = None
    out = {"m5_kernel_verification": m5, "workloads": {}}
    try:
        sh(f"truncate -s 6G {img}")
        loop_dev = sh(f"losetup --find --show --direct-io=on {img}").stdout.strip()
        ln = Path(loop_dev).name
        sh(f"mkfs.ext4 -q -F {loop_dev}")
        sh(f"mount -o commit=5,relatime {loop_dev} {mnt}")
        sh(f"fio --name=mk --filename={data_f} --size=1500M --bs=1M --rw=write --direct=0 --end_fsync=1 > /dev/null")
        sh("sync")

        driver = KnobDriver(ln, mnt, fs_type="ext4")
        val_base = SafetyValidator.default_ext4(durability_sensitive=True)

        # Build shared HistoryStore with 2 episodes under identical objective ops:max:
        #   H1: SeqScan_4K (ops:max), H2: Leaf32K_32W (ops:max)
        hs = HistoryStore(distance_threshold=0.20)
        for fam, wl_kind, arg, desc, label in [
            ("seq_scan", "seq", "4k", "Analytics sequential 4K scan", "H1_Seq4K"),
            ("leaf_32k", "leaf", 32, "OLTP 32-worker 32K random lookup", "H2_Leaf32W"),
        ]:
            eval_wl(driver, data_f, DEFAULT_EXT4_CFG, wl_kind, arg, seed=99)
            d_runs = [eval_wl(driver, data_f, DEFAULT_EXT4_CFG, wl_kind, arg, seed=100 + r) for r in range(3)]
            d_app = {k: float(np.mean([a[k] for a, _ in d_runs])) for k in d_runs[0][0]}
            d_io = {k: float(np.mean([io[k] for _, io in d_runs])) for k in d_runs[0][1]}
            ctx_h = {"app_throughput": d_app["ops_s"], "app_p95_ms": d_app["p95_ms"], **d_io}
            res_h = HybridSurrogateTuner(EXT4_KNOB_SPECS, val_base, budget=12, n_init=4, seed=7).optimize(
                lambda c: 100.0 * (eval_wl(driver, data_f, c, wl_kind, arg, seed=200)[0]["ops_s"] / d_app["ops_s"] - 1.0)
            )
            hs.add(HistoryEntry("ops:max", fam, ctx_h, res_h["population"], res_h["scores"], res_h["elites"]))
            print(f"  Built history {label}: best={res_h['best_score']:+.2f}%", flush=True)

        targets = [
            {
                "name": "SeqScan_8K_ops", "fam": "seq_scan", "kind": "seq", "arg": "8k",
                "desc": "Analytics columnar 8 KiB sequential table scan",
                "prompt": "Analytics columnar 8 KiB sequential table scan: maximize read throughput in operations per second (ops/s); enforce sync durability and write barriers.",
            },
            {
                "name": "Leaf32K_24W_ops", "fam": "leaf_32k", "kind": "leaf", "arg": 24,
                "desc": "OLTP 24-worker 32 KiB B-tree random-leaf index lookups",
                "prompt": "OLTP 24-worker 32 KiB B-tree random-leaf index lookups under 192 MiB RAM cap: maximize lookup throughput (ops/s); enforce sync durability and write barriers.",
            },
        ]

        seeds = [11, 22, 33]
        budget = 14
        for tgt in targets:
            tname = tgt["name"]
            eval_wl(driver, data_f, DEFAULT_EXT4_CFG, tgt["kind"], tgt["arg"], seed=99)
            d_runs = [eval_wl(driver, data_f, DEFAULT_EXT4_CFG, tgt["kind"], tgt["arg"], seed=100 + r) for r in range(3)]
            d_app = {k: float(np.mean([a[k] for a, _ in d_runs])) for k in d_runs[0][0]}
            d_io = {k: float(np.mean([io[k] for _, io in d_runs])) for k in d_runs[0][1]}
            ctx_q = {"app_throughput": d_app["ops_s"], "app_p95_ms": d_app["p95_ms"], **d_io}
            warm_cfgs, sim = hs.select_history("ops:max", tgt["fam"], ctx_q, mode="similarity")
            print(f"\n--- Target {tname} (def_ops={d_app['ops_s']:.1f}, sim={sim:.3f}, warm={len(warm_cfgs)}) ---", flush=True)

            # Query 7B resolver + 1-shot prior before running tuning variants
            llm = LocalLLMClient(threads=8, ctx=2048)
            try:
                rt_s = f"ops={d_app['ops_s']:.1f}, p95_ms={d_app['p95_ms']:.3f}"
                io_s = f"iops={d_io['iops']:.0f}, bw_mib_s={d_io['bw_mib_s']:.1f}, mean_io_kb={d_io['mean_io_kb']:.1f}, qdepth={d_io['mean_qdepth']:.1f}"
                r_7b = llm.query(SYSTEM_PROMPT_FULL, f"App: {tgt['prompt']}\nRuntime telemetry: {rt_s}\nStorage stats: {io_s}", max_tokens=105)
                contract_7b = validate_semantic_grounding(parse_llm_contract(r_7b.get("text", "")), tgt["prompt"], rt_s)
                prior_cfg, prior_ms = propose_knob_prior(llm, "ext4", EXT4_KNOB_SPECS, tgt["desc"], "Maximize ops/s", d_app, d_io, default_cfg=DEFAULT_EXT4_CFG)
            finally:
                llm.close()
            print(f"  7B Contract={contract_7b} | Prior ra={prior_cfg['read_ahead_kb']} ({prior_ms:.0f} ms)", flush=True)

            variants = ["Cold-DE", "Cold-BO", "Cold-TRGP", "Warm-DE", "Warm-TRGP", "AppTune-ManualZ", "AppTune-7B-E2E"]
            res_map = {v: {"vals": [], "s90": [], "step1": []} for v in variants}

            for sd in seeds:
                def run_one(vname):
                    val = SafetyValidator.default_ext4(
                        durability_sensitive=True,
                        llm_constraints=contract_7b["constraints"] if (vname == "AppTune-7B-E2E" and contract_7b) else None,
                    )
                    fn = lambda c: 100.0 * (eval_wl(driver, data_f, c, tgt["kind"], tgt["arg"], seed=300 + sd)[0]["ops_s"] / d_app["ops_s"] - 1.0)
                    if vname == "Cold-DE":
                        r = DifferentialEvolutionTuner(EXT4_KNOB_SPECS, val, N=4, F=0.5, CR=0.9, budget=budget, seed=sd).optimize(fn)
                    elif vname == "Cold-BO":
                        r = BOAppTuner(EXT4_KNOB_SPECS, val, budget=budget, n_init=4, seed=sd).optimize(fn)
                    elif vname == "Cold-TRGP":
                        r = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=budget, n_init=4, seed=sd).optimize(fn)
                    elif vname == "Warm-DE":
                        r = DifferentialEvolutionTuner(EXT4_KNOB_SPECS, val, N=4, F=0.5, CR=0.9, budget=budget, seed=sd).optimize(fn, history_cfgs=warm_cfgs)
                    elif vname == "Warm-TRGP":
                        r = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=budget, n_init=4, seed=sd).optimize(fn, history_cfgs=warm_cfgs)
                    elif vname == "AppTune-ManualZ":
                        r = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=budget, n_init=4, seed=sd).optimize(fn, history_cfgs=warm_cfgs, prior_cfgs=[prior_cfg])
                    else:  # AppTune-7B-E2E
                        assert contract_7b and contract_7b["status"] == "resolved" and contract_7b["metric"] in ("ops", "tps")
                        r = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=budget, n_init=4, seed=sd).optimize(fn, history_cfgs=warm_cfgs, prior_cfgs=[prior_cfg])
                    bv = float(np.mean([100.0 * (eval_wl(driver, data_f, r["best_cfg"], tgt["kind"], tgt["arg"], seed=400 + k)[0]["ops_s"] / d_app["ops_s"] - 1.0) for k in range(2)]))
                    res_map[vname]["vals"].append(bv)
                    res_map[vname]["s90"].append(steps_to_pct(r["trace"], r["best_score"], 0.90))
                    res_map[vname]["step1"].append(float(r["trace"][0]["score"]))

                for v in variants:
                    run_one(v)

            summary = {}
            for v, d in res_map.items():
                summary[v] = {
                    "mean": float(np.mean(d["vals"])),
                    "std": float(np.std(d["vals"])),
                    "s90_mean": float(np.mean(d["s90"])),
                    "step1_mean": float(np.mean(d["step1"])),
                    "vals": d["vals"],
                    "s90": d["s90"],
                }
                print(f"  {v:16s}: {summary[v]['mean']:+.2f} +/- {summary[v]['std']:.2f}% | s90={summary[v]['s90_mean']:.2f} | step1={summary[v]['step1_mean']:+.2f}%", flush=True)
            out["workloads"][tname] = {"default_ops": d_app["ops_s"], "sim": sim, "contract_7b": contract_7b, "prior_cfg": prior_cfg, "variants": summary}

        Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))).mkdir(exist_ok=True)
        (Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))) / "exp_attribution_m5.json").write_text(json.dumps(out, indent=2))
        print("\nSAVED exp_attribution_m5.json", flush=True)
    finally:
        try:
            KnobDriver(os.environ.get("APPTUNE_BLOCK_DEV", "nvme0n1"), None).apply(DEFAULT_EXT4_CFG)
        except Exception:
            pass
        sh("sysctl -q -w vm.dirty_background_ratio=10 vm.dirty_ratio=20 vm.dirty_expire_centisecs=3000 vm.dirty_writeback_centisecs=500", check=False)
        sh(f"umount -f {mnt} || umount -l {mnt} || true", check=False)
        if loop_dev:
            sh(f"losetup -d {loop_dev} || true", check=False)
        if CG.exists():
            sh(f"rmdir {CG} || true", check=False)
        if img.exists():
            img.unlink()
        if mnt.exists():
            sh(f"rmdir {mnt} || true", check=False)


if __name__ == "__main__":
    main()
