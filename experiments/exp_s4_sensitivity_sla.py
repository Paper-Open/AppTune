#!/usr/bin/env python3
"""Exp S4 Part 2 (Clean): tau in {0.01, 0.05, 0.20, 0.50, 2.0}, Budget in {6, 10, 14}, and Live LLM Enforcement on NVMe-ext4."""
import json
import os
import subprocess as sp
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import numpy as np

from apptune.knob_driver import KnobDriver, EXT4_KNOB_SPECS, DEFAULT_EXT4_CFG
from apptune.validator import SafetyValidator
from apptune.search import HistoryStore, HistoryEntry, HybridSurrogateTuner
from apptune.baselines import BOAppTuner
from apptune.resolver import (
    LocalLLMClient,
    SYSTEM_PROMPT_FULL,
    parse_llm_contract,
    validate_semantic_grounding,
    propose_knob_prior,
)

ENV = os.environ.copy()
ENV["LC_ALL"] = "C"
NVME = Path(os.environ.get("APPTUNE_WORK_DIR", "/tmp/apptune_work"))
IMG = NVME / "s4_clean.img"
MNT = NVME / "s4_clean_mnt"
CG = Path("/sys/fs/cgroup/apptune_s4c")


def sh(cmd, check=True):
    return sp.run(cmd, shell=True, env=ENV, text=True, capture_output=True, check=check)


def eval_seq(driver, data_f, cfg, bs="4k", numjobs=1, secs=1.2):
    driver.apply(cfg)
    sh("sync && echo 3 > /proc/sys/vm/drop_caches")
    t0, s0 = driver.read_block_stat()
    out = sp.run(
        f"fio --name=seq --filename={data_f} --bs={bs} --rw=read --ioengine=psync "
        f"--numjobs={numjobs} --group_reporting=1 --runtime={secs} --time_based --output-format=json",
        shell=True, env=ENV,
        preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())),
        text=True, capture_output=True, check=True,
    ).stdout
    t1, s1 = driver.read_block_stat()
    r = json.loads(out)["jobs"][0]["read"]
    return {"bw_mbs": r["bw_bytes"] / (1024.0 * 1024.0), "p95_ms": 0.001}, driver.summarize_io(t0, s0, t1, s1)


def eval_leaf(driver, data_f, cfg, npages=8, workers=32, secs=1.2):
    driver.apply(cfg)
    sh("sync && echo 3 > /proc/sys/vm/drop_caches")
    code = f"""import concurrent.futures, os, random, time
def w(wid):
    fd = os.open('{data_f}', os.O_RDONLY); rng = random.Random(7700 + wid); sz = 1500 * 1024 * 1024
    lats = []; t0 = time.monotonic()
    while time.monotonic() - t0 < {secs}:
        s = time.monotonic(); off = rng.randrange(0, sz - 131072, 4096)
        for k in range({npages}): os.pread(fd, 4096, off + k * 4096)
        lats.append((time.monotonic() - s) * 1000.0)
    os.close(fd); return lats
with concurrent.futures.ThreadPoolExecutor({workers}) as ex: all_l = sum(ex.map(w, range({workers})), [])
all_l.sort()
print(f"{{len(all_l)/{secs}:.4f}} {{all_l[int(0.95*len(all_l))]:.5f}}")
"""
    t0, s0 = driver.read_block_stat()
    out = sp.run(["python3", "-c", code], preexec_fn=lambda: (CG / "cgroup.procs").write_text(str(os.getpid())), text=True, capture_output=True, check=True).stdout.strip().split()
    t1, s1 = driver.read_block_stat()
    return {"ops_s": float(out[0]), "p95_ms": float(out[1])}, driver.summarize_io(t0, s0, t1, s1)


def steps_to_pct(trace, best_score, frac=0.90):
    thresh = best_score * frac
    for t in trace:
        if t["score"] >= thresh:
            return int(t["eval_step"])
    return len(trace)


def main():
    res_path = (Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))) / "exp_s4_sens_crash.json")
    out = json.loads(res_path.read_text()) if res_path.exists() else {}

    sh("echo '+memory +io' > /sys/fs/cgroup/cgroup.subtree_control || true", check=False)
    CG.mkdir(exist_ok=True)
    (CG / "memory.max").write_text(str(256 * 1024 * 1024))
    if (CG / "memory.swap.max").exists():
        (CG / "memory.swap.max").write_text("0")

    sh(f"truncate -s 6G {IMG}")
    loop_dev = sh(f"losetup --find --show --direct-io=on {IMG}").stdout.strip()
    ln = Path(loop_dev).name
    try:
        sh(f"mkfs.ext4 -q -F {loop_dev}")
        MNT.mkdir(parents=True, exist_ok=True)
        sh(f"mount -o commit=5,relatime {loop_dev} {MNT}")
        data_f = MNT / "r.dat"
        sh(f"fio --name=mk --filename={data_f} --size=1500M --bs=1M --rw=write --direct=0 --end_fsync=1 > /dev/null")
        sh("sync")

        driver = KnobDriver(ln, MNT, fs_type="ext4")
        val = SafetyValidator.default_ext4(durability_sensitive=True)

        # Baseline of query target SeqScan 4k
        eval_seq(driver, data_f, DEFAULT_EXT4_CFG, bs="4k", secs=1.2)
        def_runs = [eval_seq(driver, data_f, DEFAULT_EXT4_CFG, bs="4k", secs=1.2) for _ in range(3)]
        def_bw = float(np.mean([a["bw_mbs"] for a, _ in def_runs]))
        def_io = {k: float(np.mean([io[k] for _, io in def_runs])) for k in def_runs[0][1]}
        ctx_seq_4k = {"app_throughput": def_bw, "app_p95_ms": 0.001, **def_io}
        print(f"Target SeqScan_4K Default BW = {def_bw:.1f} MiB/s", flush=True)

        # Collect 4 real historical runs: (1) SeqScan_4K (1J), (2) SeqScan_8K (4J), (3) Leaf32K (32W), (4) Leaf32K (16W)
        de_seq1 = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=14, n_init=4, seed=7).optimize(
            lambda c: 100.0 * (eval_seq(driver, data_f, c, bs="4k", numjobs=1, secs=1.2)[0]["bw_mbs"] / def_bw - 1.0)
        )
        eval_seq(driver, data_f, DEFAULT_EXT4_CFG, bs="8k", numjobs=4, secs=1.2)
        s8_runs = [eval_seq(driver, data_f, DEFAULT_EXT4_CFG, bs="8k", numjobs=4, secs=1.2) for _ in range(3)]
        s8_bw = float(np.mean([a["bw_mbs"] for a, _ in s8_runs]))
        s8_io = {k: float(np.mean([io[k] for _, io in s8_runs])) for k in s8_runs[0][1]}
        ctx_seq_8k = {"app_throughput": s8_bw, "app_p95_ms": 0.001, **s8_io}
        de_seq2 = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=14, n_init=4, seed=9).optimize(
            lambda c: 100.0 * (eval_seq(driver, data_f, c, bs="8k", numjobs=4, secs=1.2)[0]["bw_mbs"] / s8_bw - 1.0)
        )

        eval_leaf(driver, data_f, DEFAULT_EXT4_CFG, npages=8, workers=32, secs=1.2)
        lf_runs = [eval_leaf(driver, data_f, DEFAULT_EXT4_CFG, npages=8, workers=32, secs=1.2) for _ in range(3)]
        lf_ops = float(np.mean([a["ops_s"] for a, _ in lf_runs]))
        lf_p95 = float(np.mean([a["p95_ms"] for a, _ in lf_runs]))
        lf_io = {k: float(np.mean([io[k] for _, io in lf_runs])) for k in lf_runs[0][1]}
        ctx_leaf32 = {"app_throughput": lf_ops, "app_p95_ms": lf_p95, **lf_io}
        de_leaf32 = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=14, n_init=4, seed=13).optimize(
            lambda c: 100.0 * (eval_leaf(driver, data_f, c, npages=8, workers=32, secs=1.2)[0]["ops_s"] / lf_ops - 1.0)
        )

        eval_leaf(driver, data_f, DEFAULT_EXT4_CFG, npages=8, workers=16, secs=1.2)
        l16_runs = [eval_leaf(driver, data_f, DEFAULT_EXT4_CFG, npages=8, workers=16, secs=1.2) for _ in range(3)]
        l16_ops = float(np.mean([a["ops_s"] for a, _ in l16_runs]))
        l16_p95 = float(np.mean([a["p95_ms"] for a, _ in l16_runs]))
        l16_io = {k: float(np.mean([io[k] for _, io in l16_runs])) for k in l16_runs[0][1]}
        ctx_leaf16 = {"app_throughput": l16_ops, "app_p95_ms": l16_p95, **l16_io}
        de_leaf16 = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=14, n_init=4, seed=17).optimize(
            lambda c: 100.0 * (eval_leaf(driver, data_f, c, npages=8, workers=16, secs=1.2)[0]["ops_s"] / l16_ops - 1.0)
        )

        # Query context is a fresh 2-job 4K SeqScan run (3-repeat baseline)
        eval_seq(driver, data_f, DEFAULT_EXT4_CFG, bs="4k", numjobs=2, secs=1.2)
        q_runs = [eval_seq(driver, data_f, DEFAULT_EXT4_CFG, bs="4k", numjobs=2, secs=1.2) for _ in range(3)]
        q_def_bw = float(np.mean([a["bw_mbs"] for a, _ in q_runs]))
        q_io = {k: float(np.mean([io[k] for _, io in q_runs])) for k in q_runs[0][1]}
        ctx_query = {"app_throughput": q_def_bw, "app_p95_ms": 0.001, **q_io}
        print(f"Query SeqScan_2J Default BW = {q_def_bw:.1f} MiB/s", flush=True)

        def build_hs(tau_val):
            h = HistoryStore(distance_threshold=tau_val)
            h.add(HistoryEntry("bw:max", "seq_scan", ctx_seq_4k, de_seq1["population"], de_seq1["scores"], de_seq1["elites"]))
            h.add(HistoryEntry("bw:max", "seq_scan", ctx_seq_8k, de_seq2["population"], de_seq2["scores"], de_seq2["elites"]))
            h.add(HistoryEntry("bw:max", "leaf_32k", ctx_leaf32, de_leaf32["population"], de_leaf32["scores"], de_leaf32["elites"]))
            h.add(HistoryEntry("bw:max", "leaf_32k", ctx_leaf16, de_leaf16["population"], de_leaf16["scores"], de_leaf16["elites"]))
            return h

        tau_results = {}
        for tau in [0.01, 0.05, 0.20, 0.50, 2.0]:
            gains, step1s, s90s, bsteps, warmlens, sims = [], [], [], [], [], []
            for sd in [11, 22, 33]:
                hs = build_hs(tau)
                warm_cfgs, sim = hs.select_history("bw:max", "seq_scan", ctx_query, mode="similarity")
                tuner_t = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=10, n_init=4, seed=sd)
                r_t = tuner_t.optimize(lambda c: 100.0 * (eval_seq(driver, data_f, c, bs="4k", numjobs=2, secs=1.2)[0]["bw_mbs"] / q_def_bw - 1.0), history_cfgs=warm_cfgs)
                bv = np.mean([100.0 * (eval_seq(driver, data_f, r_t["best_cfg"], bs="4k", numjobs=2, secs=1.2)[0]["bw_mbs"] / q_def_bw - 1.0) for _ in range(2)])
                gains.append(float(bv))
                step1s.append(float(r_t["trace"][0]["score"]))
                bsteps.append(int(r_t["best_eval_step"]))
                s90s.append(steps_to_pct(r_t["trace"], r_t["best_score"], 0.90))
                warmlens.append(len(warm_cfgs))
                sims.append(float(sim))
            tau_results[str(tau)] = {
                "gain_mean": float(np.mean(gains)), "gain_std": float(np.std(gains)),
                "step1_mean": float(np.mean(step1s)),
                "step_mean": float(np.mean(bsteps)), "step90_mean": float(np.mean(s90s)),
                "warm_len": warmlens[0], "sim": sims[0], "gains": gains, "step1s": step1s, "steps90": s90s,
            }
            print(f"tau={tau}: {tau_results[str(tau)]}", flush=True)
        out["tau_sensitivity"] = tau_results

        # Budget sensitivity (AppTune Warm vs AppTune Cold Surrogate vs BO-App on Query SeqScan_2J for B in {6, 10, 14})
        budget_results = {}
        warm_opt, _ = build_hs(0.20).select_history("bw:max", "seq_scan", ctx_query, mode="similarity")
        for bud in [6, 10, 14]:
            wc_g, cd_g, bo_g = [], [], []
            for sd in [11, 22, 33]:
                r_w = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=bud, n_init=4, seed=sd).optimize(
                    lambda c: 100.0 * (eval_seq(driver, data_f, c, bs="4k", numjobs=2, secs=1.2)[0]["bw_mbs"] / q_def_bw - 1.0),
                    history_cfgs=warm_opt,
                )
                r_c = HybridSurrogateTuner(EXT4_KNOB_SPECS, val, budget=bud, n_init=4, seed=sd).optimize(
                    lambda c: 100.0 * (eval_seq(driver, data_f, c, bs="4k", numjobs=2, secs=1.2)[0]["bw_mbs"] / q_def_bw - 1.0),
                    history_cfgs=None,
                )
                r_b = BOAppTuner(EXT4_KNOB_SPECS, val, budget=bud, n_init=4, seed=sd).optimize(
                    lambda c: 100.0 * (eval_seq(driver, data_f, c, bs="4k", numjobs=2, secs=1.2)[0]["bw_mbs"] / q_def_bw - 1.0),
                )
                wc_g.append(float(np.mean([100.0 * (eval_seq(driver, data_f, r_w["best_cfg"], bs="4k", numjobs=2, secs=1.2)[0]["bw_mbs"] / q_def_bw - 1.0) for _ in range(2)])))
                cd_g.append(float(np.mean([100.0 * (eval_seq(driver, data_f, r_c["best_cfg"], bs="4k", numjobs=2, secs=1.2)[0]["bw_mbs"] / q_def_bw - 1.0) for _ in range(2)])))
                bo_g.append(float(np.mean([100.0 * (eval_seq(driver, data_f, r_b["best_cfg"], bs="4k", numjobs=2, secs=1.2)[0]["bw_mbs"] / q_def_bw - 1.0) for _ in range(2)])))
            budget_results[str(bud)] = {
                "warm_mean": float(np.mean(wc_g)), "warm_std": float(np.std(wc_g)),
                "cold_mean": float(np.mean(cd_g)), "cold_std": float(np.std(cd_g)),
                "bo_mean": float(np.mean(bo_g)), "bo_std": float(np.std(bo_g)),
            }
            print(f"budget={bud}: {budget_results[str(bud)]}", flush=True)
        out["budget_sensitivity"] = budget_results

        # Live LLM constraint injection, prior generation, & abstention gating (after storage tuning, no CPU overlap)
        llm = LocalLLMClient(threads=8, ctx=2048)
        try:
            con_app = "RocksDB mixed cluster: maximize ops/s; enforce sync durability, write barriers, commit <= 2s, dirty_ratio <= 10%, and read_ahead_kb <= 128 KiB."
            r_con = llm.query(
                SYSTEM_PROMPT_FULL,
                f"App: {con_app}\nRuntime telemetry: ops=45600, p95_ms=1.30\nStorage stats: iops=240000",
                max_tokens=105,
            )
            c_con = validate_semantic_grounding(parse_llm_contract(r_con.get("text", "")), con_app, "ops=45600, p95_ms=1.30")
            abs_app = "MySQL cluster: simultaneously maximize TPS and minimize P95 latency with strictly equal priority—do not pick one over the other; keep sync durability and barriers."
            r_abs = llm.query(
                SYSTEM_PROMPT_FULL,
                f"App: {abs_app}\nRuntime telemetry: tps=1900, p95_ms=25.0\nStorage stats: iops=15000",
                max_tokens=105,
            )
            c_abs = validate_semantic_grounding(parse_llm_contract(r_abs.get("text", "")), abs_app, "tps=1900, p95_ms=25.0")
            assert c_con is not None and c_con["status"] == "resolved", f"Unexpected c_con: {c_con}"
            prior_llm, _ = propose_knob_prior(
                llm, "ext4", EXT4_KNOB_SPECS, con_app, "Maximize ops/s",
                {"ops_s": lf_ops, "p95_ms": lf_p95}, lf_io, default_cfg=DEFAULT_EXT4_CFG,
                constraints=c_con["constraints"],
            )
        finally:
            llm.close()

        assert c_abs is not None, f"Unexpected c_abs: {c_abs}"
        val_llm = SafetyValidator.default_ext4(durability_sensitive=True, llm_constraints=c_con["constraints"])
        tuner_llm = HybridSurrogateTuner(EXT4_KNOB_SPECS, val_llm, budget=12, n_init=4, seed=42)
        res_llm = tuner_llm.optimize(
            lambda c: 100.0 * (eval_leaf(driver, data_f, c, npages=8, workers=32, secs=1.2)[0]["ops_s"] / lf_ops - 1.0),
            prior_cfgs=[prior_llm],
        )
        all_evals_satisfy = all(
            t["cfg"]["commit"] <= 2 and t["cfg"]["dirty_ratio"] <= 10 and t["cfg"]["read_ahead_kb"] <= 128
            for t in res_llm["trace"]
        )
        llm_v_ops = float(np.mean([eval_leaf(driver, data_f, res_llm["best_cfg"], npages=8, workers=32, secs=1.2)[0]["ops_s"] for _ in range(2)]))
        out["live_llm_enforcement"] = {
            "resolved_contract": c_con,
            "abstain_contract": c_abs,
            "abstain_halted_tuning": (c_abs["status"] == "abstain"),
            "all_evaluated_satisfy_llm_constraints": all_evals_satisfy,
            "best_cfg": res_llm["best_cfg"],
            "ops_gain_pct": float(100.0 * (llm_v_ops / lf_ops - 1.0)),
            "validator_stats": res_llm["validator_stats"],
        }
        print("live_llm_enforcement:", json.dumps(out["live_llm_enforcement"], indent=2), flush=True)

        res_path.write_text(json.dumps(out, indent=2))
        print("SAVED clean exp_s4_sens_crash.json", flush=True)
    finally:
        try:
            KnobDriver(os.environ.get("APPTUNE_BLOCK_DEV", "nvme0n1"), None).apply(DEFAULT_EXT4_CFG)
        except Exception:
            pass
        sh("sysctl -q -w vm.dirty_background_ratio=10 vm.dirty_ratio=20 vm.dirty_expire_centisecs=3000 vm.dirty_writeback_centisecs=500", check=False)
        sh(f"umount -f {MNT} || umount -l {MNT} || true", check=False)
        sh(f"losetup -d {loop_dev} || true", check=False)
        sh(f"rmdir {CG} {MNT} || true", check=False)
        if IMG.exists():
            IMG.unlink()


if __name__ == "__main__":
    main()
