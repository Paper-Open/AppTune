#!/usr/bin/env python3
"""Exp S1: Online Workload Shift (SeqScan <-> Leaf32K) + 6 Baselines on NVMe-ext4."""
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
from apptune.search import HistoryStore, HistoryEntry, HybridSurrogateTuner
from apptune.baselines import rule_based_recommend, RLStorageTuner, BOAppTuner
from apptune.resolver import LocalLLMClient, propose_knob_prior

NVME = Path(os.environ.get("APPTUNE_WORK_DIR", "/tmp/apptune_work"))
ENV = os.environ.copy()
ENV["LC_ALL"] = "C"
IMG = NVME / "exp_s1.img"
MNT = NVME / "exp_s1_mnt"
CG = Path("/sys/fs/cgroup/apptune_s1")
DATA_FILE = MNT / "r.dat"


def sh(cmd, check=True):
    return sp.run(cmd, shell=True, env=ENV, text=True, capture_output=True, check=check)


def run_seqscan(bs="4k", secs=1.3):
    out = sp.run(
        f"fio --name=seq --filename={DATA_FILE} --bs={bs} --rw=read --ioengine=psync "
        f"--runtime={secs} --time_based --output-format=json",
        shell=True, env=ENV,
        preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())),
        text=True, capture_output=True, check=True,
    ).stdout
    r = json.loads(out)["jobs"][0]["read"]
    bw_mbs = r["bw_bytes"] / (1024.0 * 1024.0)
    p95_us = (r["clat_ns"].get("percentile") or {}).get("95.000000", 0.0) / 1e3
    p99_us = (r["clat_ns"].get("percentile") or {}).get("99.000000", 0.0) / 1e3
    return {"bw_mbs": bw_mbs, "ops_s": r["iops"], "p95_ms": p95_us / 1e3, "p99_us": p99_us}


def run_leaf32k(workers=32, secs=1.4, seed=42):
    code = f"""import concurrent.futures, os, random, time
def worker(wid):
    fd = os.open('{DATA_FILE}', os.O_RDONLY)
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
print(f"{{len(all_l)/{secs}:.4f}} {{all_l[int(0.95*len(all_l))]:.5f}} {{all_l[int(0.99*len(all_l))]:.5f}}")
"""
    out = sp.run(
        ["python3", "-c", code],
        preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())),
        text=True, capture_output=True, check=True,
    ).stdout.strip().split()
    ops_s, p95_ms, p99_ms = float(out[0]), float(out[1]), float(out[2])
    return {"ops_s": ops_s, "bw_mbs": ops_s * 32.0 / 1024.0, "p95_ms": p95_ms, "p99_us": p99_ms * 1000.0}


def eval_phase_cfg(driver, cfg, ph, seed=42):
    driver.apply(cfg)
    sh("sync && echo 3 > /proc/sys/vm/drop_caches")
    t0, s0 = driver.read_block_stat()
    if ph["kind"] == "seq":
        app = run_seqscan(bs=ph["bs"], secs=ph["secs"])
    else:
        app = run_leaf32k(workers=ph["workers"], secs=ph["secs"], seed=seed)
    t1, s1 = driver.read_block_stat()
    io_obs = driver.summarize_io(t0, s0, t1, s1)
    return app, io_obs


def score_metric(app_obs, default_obs, metric_key):
    cur = app_obs[metric_key]
    base = default_obs[metric_key]
    return 100.0 * (cur / max(1e-9, base) - 1.0)


def get_llm_direct_configs(phases):
    llm = LocalLLMClient(threads=8, ctx=2048)
    sys_p = (
        "You are an expert Linux kernel tuner. Recommend ONE ext4/Linux JSON config with keys: "
        "commit (1-5), atime_mode ('noatime'|'relatime'), dirty_background_ratio (1-10), dirty_ratio (5-20), "
        "dirty_expire_centisecs (100-3000), dirty_writeback_centisecs (100-500), read_ahead_kb (8-1024), "
        "scheduler ('mq-deadline'|'none'), nr_requests (32-256), rq_affinity (0|1|2). Return ONLY JSON."
    )
    out = {}
    val = SafetyValidator.default_ext4(durability_sensitive=True)
    try:
        for ph in phases:
            usr = f"Workload: {ph['name']} ({ph['desc']}), Intent: {ph['intent_desc']}"
            resp = llm.query(sys_p, usr, max_tokens=160)
            import re
            m = re.search(r"\{.*\}", resp.get("text", ""), re.DOTALL)
            cfg = dict(DEFAULT_EXT4_CFG)
            if m:
                try:
                    raw = json.loads(m.group(0))
                    for k in DEFAULT_EXT4_CFG:
                        if k in raw:
                            cfg[k] = raw[k]
                except Exception:
                    pass
            _, fixed, _ = val.validate_and_repair(cfg, allow_repair=True)
            out[ph["name"]] = fixed
    finally:
        llm.close()
    return out


def steps_to_pct(trace, best_score, frac=0.90):
    if best_score <= 0:
        return len(trace)
    thresh = best_score * frac
    for t in trace:
        if t["score"] >= thresh:
            return int(t["eval_step"])
    return len(trace)


def main():
    phases = [
        {"name": "P1_SeqScan_4K", "family": "seq_scan", "kind": "seq", "bs": "4k", "secs": 1.3,
         "metric_key": "ops_s", "intent_id": "ops:max",
         "desc": "Analytics graph-edge sequential 4 KiB streaming scan", "intent_desc": "Maximize read operation throughput (ops/s)"},
        {"name": "P2_Leaf32K_32W", "family": "leaf_32k", "kind": "leaf", "workers": 32, "secs": 2.0,
         "metric_key": "ops_s", "intent_id": "ops:max",
         "desc": "OLTP 32-worker 32 KiB B-tree random-leaf index lookups", "intent_desc": "Maximize lookup operation throughput (ops/s)"},
        {"name": "P3_SeqScan_8K", "family": "seq_scan", "kind": "seq", "bs": "8k", "secs": 1.3,
         "metric_key": "ops_s", "intent_id": "ops:max",
         "desc": "Analytics columnar 8 KiB sequential table scan", "intent_desc": "Maximize read operation throughput (ops/s)"},
        {"name": "P4_Leaf32K_24W", "family": "leaf_32k", "kind": "leaf", "workers": 24, "secs": 2.0,
         "metric_key": "ops_s", "intent_id": "ops:max",
         "desc": "OLTP 24-worker 32 KiB B-tree random-leaf index lookups", "intent_desc": "Maximize lookup operation throughput (ops/s)"},
    ]

    llm_direct_cfgs = get_llm_direct_configs(phases)
    print("LLM-Direct cfgs:", json.dumps(llm_direct_cfgs, indent=2), flush=True)

    # Cleanup any stray s1 mounts first
    sh(f"umount -f {MNT} || umount -l {MNT} || true", check=False)
    for line in sh("losetup -a", check=False).stdout.splitlines():
        if "exp_s1.img" in line:
            sh(f"losetup -d {line.split(':')[0]} || true", check=False)

    MNT.mkdir(parents=True, exist_ok=True)
    sh("echo '+memory +io' > /sys/fs/cgroup/cgroup.subtree_control || true", check=False)
    CG.mkdir(exist_ok=True)
    (CG / "memory.max").write_text(str(192 * 1024 * 1024))
    if (CG / "memory.swap.max").exists():
        (CG / "memory.swap.max").write_text("0")

    loop_dev = None
    out = {"phases": {}, "llm_direct_cfgs": llm_direct_cfgs, "budget": 14, "N": 4, "seeds": [11, 22, 33]}
    try:
        sh(f"truncate -s 6G {IMG}")
        loop_dev = sh(f"losetup --find --show --direct-io=on {IMG}").stdout.strip()
        ln = Path(loop_dev).name
        sh(f"mkfs.ext4 -q -F {loop_dev}")
        sh(f"mount -o commit=5,relatime {loop_dev} {MNT}")
        sh(f"fio --name=mk --filename={DATA_FILE} --size=1500M --bs=1M --rw=write --direct=0 --end_fsync=1 > /dev/null")
        sh("sync")

        driver = KnobDriver(ln, MNT, fs_type="ext4")
        seeds = [11, 22, 33]
        budget = 14
        hs_app = {s: HistoryStore(distance_threshold=0.2) for s in seeds}
        hs_intent = {s: HistoryStore(distance_threshold=0.2) for s in seeds}

        for ph in phases:
            pname = ph["name"]
            mkey = ph["metric_key"]
            print(f"\n=== PHASE {pname} ===", flush=True)

            # Warm once then 3 repeats of Default
            eval_phase_cfg(driver, DEFAULT_EXT4_CFG, ph, seed=99)
            def_runs = [eval_phase_cfg(driver, DEFAULT_EXT4_CFG, ph, seed=100 + r) for r in range(3)]
            def_app = {k: float(np.mean([a[k] for a, _ in def_runs])) for k in def_runs[0][0]}
            def_io = {k: float(np.mean([io[k] for _, io in def_runs])) for k in def_runs[0][1]}
            ctx_feat = {
                "app_throughput": def_app[mkey],
                "app_p95_ms": def_app["p95_ms"],
                **def_io,
            }
            print(f"Default: {def_app}", flush=True)

            # Stage-1 1-shot LLM telemetry-grounded prior (closed before I/O benchmarks)
            llm_prior = LocalLLMClient(threads=8, ctx=2048)
            try:
                prior_cfg, prior_ms = propose_knob_prior(
                    llm_prior, "ext4", EXT4_KNOB_SPECS, ph["desc"], ph["intent_desc"],
                    def_app, def_io, default_cfg=DEFAULT_EXT4_CFG,
                )
            finally:
                llm_prior.close()
            print(f"Stage-1 LLM Prior ({prior_ms:.0f} ms): ra={prior_cfg['read_ahead_kb']}, sched={prior_cfg['scheduler']}, nr={prior_cfg['nr_requests']}", flush=True)

            # Rule-based & LLM-Direct
            rule_cfg = rule_based_recommend(def_io, EXT4_KNOB_SPECS)
            rule_runs = [eval_phase_cfg(driver, rule_cfg, ph, seed=200 + r)[0] for r in range(3)]
            rule_gains = [score_metric(a, def_app, mkey) for a in rule_runs]
            rule_p95s = [a["p95_ms"] for a in rule_runs]

            ld_cfg = llm_direct_cfgs[pname]
            ld_runs = [eval_phase_cfg(driver, ld_cfg, ph, seed=300 + r)[0] for r in range(3)]
            ld_gains = [score_metric(a, def_app, mkey) for a in ld_runs]
            ld_p95s = [a["p95_ms"] for a in ld_runs]

            print(f"Rule-based: gain={np.mean(rule_gains):+.2f}% (ra={rule_cfg['read_ahead_kb']}) | LLM-Direct: gain={np.mean(ld_gains):+.2f}% (ra={ld_cfg['read_ahead_kb']})", flush=True)

            rl_gains, rl_p95s, rl_cfgs = [], [], []
            bo_gains, bo_p95s, bo_steps, bo_s90, bo_traces = [], [], [], [], []
            iw_gains, iw_p95s, iw_steps, iw_s90, iw_traces = [], [], [], [], []
            ap_gains, ap_p95s, ap_steps, ap_s90, ap_traces, ap_cfgs, ap_sims = [], [], [], [], [], [], []

            for sd in seeds:
                val = SafetyValidator.default_ext4(durability_sensitive=True)

                # RL-based
                rl = RLStorageTuner(EXT4_KNOB_SPECS, val, budget=budget, seed=sd)
                def eval_rl(c):
                    a, io = eval_phase_cfg(driver, c, ph, seed=400 + sd)
                    return score_metric(a, def_app, mkey), io
                rl_res = rl.optimize(eval_rl, def_io)
                rv = [eval_phase_cfg(driver, rl_res["best_cfg"], ph, seed=450 + r)[0] for r in range(2)]
                rl_gains.append(float(np.mean([score_metric(a, def_app, mkey) for a in rv])))
                rl_p95s.append(float(np.mean([a["p95_ms"] for a in rv])))
                rl_cfgs.append(rl_res["best_cfg"])

                # BO-App (cold start)
                bo = BOAppTuner(EXT4_KNOB_SPECS, val, budget=budget, n_init=4, seed=sd)
                bo_res = bo.optimize(lambda c: score_metric(eval_phase_cfg(driver, c, ph, seed=500 + sd)[0], def_app, mkey))
                bv = [eval_phase_cfg(driver, bo_res["best_cfg"], ph, seed=550 + r)[0] for r in range(2)]
                bo_g = float(np.mean([score_metric(a, def_app, mkey) for a in bv]))
                bo_gains.append(bo_g)
                bo_p95s.append(float(np.mean([a["p95_ms"] for a in bv])))
                bo_steps.append(int(bo_res["best_eval_step"]))
                bo_s90.append(steps_to_pct(bo_res["trace"], bo_res["best_score"], 0.90))
                bo_traces.append([t["score"] for t in bo_res["trace"]])

                # Intent-Warm (blind intent transfer ablation without context similarity or LLM prior fallback)
                iw_cfgs, iw_sim = hs_intent[sd].select_history(ph["intent_id"], ph["family"], ctx_feat, mode="intent")
                tuner_iw = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=budget, n_init=4, seed=sd)
                iw_res = tuner_iw.optimize(lambda c: score_metric(eval_phase_cfg(driver, c, ph, seed=600 + sd)[0], def_app, mkey), history_cfgs=iw_cfgs)
                iv = [eval_phase_cfg(driver, iw_res["best_cfg"], ph, seed=650 + r)[0] for r in range(2)]
                iw_g = float(np.mean([score_metric(a, def_app, mkey) for a in iv]))
                iw_gains.append(iw_g)
                iw_p95s.append(float(np.mean([a["p95_ms"] for a in iv])))
                iw_steps.append(int(iw_res["best_eval_step"]))
                iw_s90.append(steps_to_pct(iw_res["trace"], iw_res["best_score"], 0.90))
                iw_traces.append([t["score"] for t in iw_res["trace"]])
                hs_intent[sd].add(HistoryEntry(ph["intent_id"], ph["family"], ctx_feat, iw_res["population"], iw_res["scores"], iw_res["elites"]))

                # AppTune 2.0 (Context-Clustered Similarity Warm Start + Stage-1 LLM Prior + Zoomed TR OK-GP)
                warm_cfgs, ap_sim = hs_app[sd].select_history(ph["intent_id"], ph["family"], ctx_feat, mode="similarity")
                tuner_ap = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=budget, n_init=4, seed=sd)
                ap_res = tuner_ap.optimize(
                    lambda c: score_metric(eval_phase_cfg(driver, c, ph, seed=700 + sd)[0], def_app, mkey),
                    history_cfgs=warm_cfgs,
                    prior_cfgs=[prior_cfg],
                )
                av = [eval_phase_cfg(driver, ap_res["best_cfg"], ph, seed=750 + r)[0] for r in range(2)]
                ap_g = float(np.mean([score_metric(a, def_app, mkey) for a in av]))
                ap_gains.append(ap_g)
                ap_p95s.append(float(np.mean([a["p95_ms"] for a in av])))
                ap_steps.append(int(ap_res["best_eval_step"]))
                ap_s90.append(steps_to_pct(ap_res["trace"], ap_res["best_score"], 0.90))
                ap_traces.append([t["score"] for t in ap_res["trace"]])
                ap_cfgs.append(ap_res["best_cfg"])
                ap_sims.append(float(ap_sim))
                hs_app[sd].add(HistoryEntry(ph["intent_id"], ph["family"], ctx_feat, ap_res["population"], ap_res["scores"], ap_res["elites"]))

                print(
                    f"  Seed {sd} (warm={len(warm_cfgs)}, sim={ap_sim:.2f}): "
                    f"RL={rl_gains[-1]:+.1f}%, BO={bo_gains[-1]:+.1f}% (s90={bo_s90[-1]}), "
                    f"IntentWarm={iw_gains[-1]:+.1f}% (step1={iw_traces[-1][0]:+.1f}%), "
                    f"AppTune={ap_gains[-1]:+.1f}% (s90={ap_s90[-1]}, step1={ap_traces[-1][0]:+.1f}%, ra={ap_res['best_cfg']['read_ahead_kb']})",
                    flush=True,
                )

            out["phases"][pname] = {
                "default_app": def_app,
                "prior_cfg": prior_cfg,
                "prior_ms": prior_ms,
                "Rule-based": {"mean": float(np.mean(rule_gains)), "std": float(np.std(rule_gains)), "p95_ms": float(np.mean(rule_p95s)), "cfg": rule_cfg},
                "LLM-Direct": {"mean": float(np.mean(ld_gains)), "std": float(np.std(ld_gains)), "p95_ms": float(np.mean(ld_p95s)), "cfg": ld_cfg},
                "RL-based": {"mean": float(np.mean(rl_gains)), "std": float(np.std(rl_gains)), "vals": rl_gains, "p95_ms": float(np.mean(rl_p95s)), "cfgs": rl_cfgs},
                "BO-App": {"mean": float(np.mean(bo_gains)), "std": float(np.std(bo_gains)), "vals": bo_gains, "p95_ms": float(np.mean(bo_p95s)), "steps": bo_steps, "steps_90": bo_s90, "traces": bo_traces},
                "Intent-Warm": {"mean": float(np.mean(iw_gains)), "std": float(np.std(iw_gains)), "vals": iw_gains, "p95_ms": float(np.mean(iw_p95s)), "steps": iw_steps, "steps_90": iw_s90, "traces": iw_traces},
                "AppTune": {"mean": float(np.mean(ap_gains)), "std": float(np.std(ap_gains)), "vals": ap_gains, "p95_ms": float(np.mean(ap_p95s)), "steps": ap_steps, "steps_90": ap_s90, "traces": ap_traces, "best_cfgs": ap_cfgs, "sims": ap_sims},
            }
            Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))).mkdir(exist_ok=True)
            (Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))) / "exp_s1_partial.json").write_text(json.dumps(out, indent=2))

        (Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))) / "exp_s1_workload_shift.json").write_text(json.dumps(out, indent=2))
        print("SAVED exp_s1_workload_shift.json", flush=True)
    finally:
        try:
            KnobDriver(os.environ.get("APPTUNE_BLOCK_DEV", "nvme0n1"), None).apply(DEFAULT_EXT4_CFG)
        except Exception:
            pass
        sh("sysctl -q -w vm.dirty_background_ratio=10 vm.dirty_ratio=20 vm.dirty_expire_centisecs=3000 vm.dirty_writeback_centisecs=500", check=False)
        sh(f"umount -f {MNT} || umount -l {MNT} || true", check=False)
        if loop_dev:
            sh(f"losetup -d {loop_dev} || true", check=False)
        sh(f"rmdir {CG} {MNT} || true", check=False)
        if IMG.exists():
            IMG.unlink()


if __name__ == "__main__":
    main()
