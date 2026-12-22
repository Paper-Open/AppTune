#!/usr/bin/env python3
"""Exp S4: dm-flakey FS Crash Consistency + Live LLM Constraint Injection + Tau Sensitivity."""
import hashlib
import json
import os
import re
import shutil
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
from apptune.search import HistoryStore, HistoryEntry, DifferentialEvolutionTuner
from apptune.resolver import LocalLLMClient, SYSTEM_PROMPT_FULL, parse_llm_contract

ENV = os.environ.copy()
ENV["LC_ALL"] = "C"
BASE = Path(os.environ.get("APPTUNE_WORK_DIR", "/tmp/apptune_work"))
MNT_S4 = BASE / "exp_s4_mnt"
CG_S4 = Path("/sys/fs/cgroup/apptune_s4")


def sh(cmd, check=True):
    return sp.run(cmd, shell=True, env=ENV, text=True, capture_output=True, check=check)


def run_dm_flakey_crash_trial(cfg_name, mount_opts, sync_wal=True, trials=20):
    """Real ext4 crash consistency over dm-flakey with error_writes power-cut injection."""
    img = BASE / "s4_crash.img"
    mnt = BASE / "s4_crash_mnt"
    mnt.mkdir(parents=True, exist_ok=True)
    sh(f"truncate -s 1G {img}")
    loop_dev = sh(f"losetup --find --show --direct-io=on {img}").stdout.strip()
    sectors = int(sh(f"blockdev --getsz {loop_dev}").stdout.strip())
    dm_name = "apptune_flakey"
    dm_dev = f"/dev/mapper/{dm_name}"

    mount_ok_cnt = 0
    wal_integrity_ok_cnt = 0
    ckpt_integrity_ok_cnt = 0
    ack_ok_cnt = 0

    try:
        for _ in range(trials):
            sh(f"dmsetup remove {dm_name} 2>/dev/null || true", check=False)
            sh(f'dmsetup create {dm_name} --table "0 {sectors} flakey {loop_dev} 0 180 0"')
            sh(f"mkfs.ext4 -q -F {dm_dev}")
            sh(f"mount -o {mount_opts} {dm_dev} {mnt}")
            wal = mnt / "wal"
            wal.mkdir()
            sh("sync")

            ack_log = (Path(os.environ.get("APPTUNE_WORK_DIR", "/tmp/apptune_work")) / "apptune_s4_ack.log")
            ack_log.unlink(missing_ok=True)

            writer_code = f'''import os, hashlib, time
ack = open("{ack_log}", "a", buffering=1)
seq = 0
sync_wal = {sync_wal}
while True:
    seq += 1
    p = "{wal}/tx_" + f"{{seq:05d}}.dat"
    body = (f"TX={{seq:08d}}|").encode() + b"X" * (4096 - 12 - 64)
    dig = hashlib.sha256(body).hexdigest().encode()
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, body + dig)
    if sync_wal:
        os.fsync(fd)
    os.close(fd)
    if sync_wal:
        dfd = os.open("{wal}", os.O_RDONLY)
        os.fsync(dfd)
        os.close(dfd)
    ack.write(f"{{seq}}\\n")
    os.fsync(ack.fileno())

    cp = "{wal}/ckpt_" + f"{{seq:05d}}.dat"
    cbody = (f"CK={{seq:08d}}|").encode() + b"C" * (65536 - 12 - 64)
    cdig = hashlib.sha256(cbody).hexdigest().encode()
    cfd = os.open(cp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(cfd, cbody + cdig)
    os.close(cfd)
'''
            proc = sp.Popen(["python3", "-c", writer_code], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
            time.sleep(0.45)
            sh(f'dmsetup reload {dm_name} --table "0 {sectors} flakey {loop_dev} 0 0 180 1 error_writes"')
            sh(f"dmsetup suspend --noflush {dm_name}")
            sh(f"dmsetup resume {dm_name}")
            proc.kill()
            proc.wait()
            sh(f"umount -l {mnt}")
            time.sleep(0.1)

            sh(f'dmsetup reload {dm_name} --table "0 {sectors} flakey {loop_dev} 0 180 0"')
            sh(f"dmsetup suspend --noflush {dm_name}")
            sh(f"dmsetup resume {dm_name}")

            m_res = sh(f"mount -o {mount_opts} {dm_dev} {mnt}", check=False)
            if m_res.returncode == 0:
                mount_ok_cnt += 1
                acked = [int(x) for x in ack_log.read_text().splitlines() if x.strip()] if ack_log.exists() else []
                ok_seqs = set()
                corrupt_tx = 0
                corrupt_ckpt = 0
                for f in wal.glob("tx_*.dat"):
                    raw = f.read_bytes()
                    if len(raw) != 4096 or hashlib.sha256(raw[:-64]).hexdigest().encode() != raw[-64:]:
                        corrupt_tx += 1
                    else:
                        ok_seqs.add(int(re.search(rb"TX=(\d+)\|", raw).group(1)))
                for f in wal.glob("ckpt_*.dat"):
                    raw = f.read_bytes()
                    if len(raw) > 0 and (len(raw) != 65536 or hashlib.sha256(raw[:-64]).hexdigest().encode() != raw[-64:]):
                        corrupt_ckpt += 1
                if corrupt_tx == 0:
                    wal_integrity_ok_cnt += 1
                if corrupt_ckpt == 0:
                    ckpt_integrity_ok_cnt += 1
                if corrupt_tx == 0 and all(s in ok_seqs for s in acked):
                    ack_ok_cnt += 1
                sh(f"umount {mnt}")
            else:
                sh(f"umount -f {mnt} 2>/dev/null || true", check=False)
    finally:
        sh(f"umount -f {mnt} 2>/dev/null || true", check=False)
        sh(f"dmsetup remove {dm_name} 2>/dev/null || true", check=False)
        sh(f"losetup -d {loop_dev} 2>/dev/null || true", check=False)
        if img.exists():
            img.unlink()
        if mnt.exists():
            shutil.rmtree(mnt, ignore_errors=True)

    return {
        "config": cfg_name,
        "trials": trials,
        "mount_replay_ok": mount_ok_cnt,
        "wal_integrity_ok": wal_integrity_ok_cnt,
        "ckpt_integrity_ok": ckpt_integrity_ok_cnt,
        "acks_preserved": ack_ok_cnt,
    }


def main():
    out = {}
    print("=== Part 1: dm-flakey Crash-Consistency Validation (20 trials each) ===", flush=True)
    out["crash_validation"] = [
        run_dm_flakey_crash_trial("Default", "commit=5,nodelalloc,data=ordered,barrier=1", sync_wal=True, trials=20),
        run_dm_flakey_crash_trial("AppTune", "commit=2,noatime,nodelalloc,data=ordered,barrier=1", sync_wal=True, trials=20),
        run_dm_flakey_crash_trial("Unsafe-FS", "commit=30,nodelalloc,data=writeback,journal_async_commit,nobarrier", sync_wal=True, trials=20),
        run_dm_flakey_crash_trial("Async-Control", "commit=30,nodelalloc,data=writeback,nobarrier", sync_wal=False, trials=20),
    ]
    print(json.dumps(out["crash_validation"], indent=2), flush=True)

    print("=== Part 2: Live LLM Constraint Injection & Tau Sensitivity on RocksDB ===", flush=True)
    llm = LocalLLMClient(threads=8, ctx=2048)
    try:
        r_con = llm.query(
            SYSTEM_PROMPT_FULL,
            "App: RocksDB mixed store: maximize ops/s; enforce sync durability, write barriers, commit <= 2s, dirty_ratio <= 10%, and read_ahead_kb <= 128 KiB.\nRuntime telemetry: ops=168000\nStorage stats: iops=26000",
            max_tokens=105,
        )
        c_con = parse_llm_contract(r_con.get("text", ""))
        r_abs = llm.query(
            SYSTEM_PROMPT_FULL,
            "App: RocksDB node: simultaneously maximize ops/s and minimize P99 latency with strictly equal priority; do not choose one.\nRuntime telemetry: ops=150000\nStorage stats: iops=22000",
            max_tokens=105,
        )
        c_abs = parse_llm_contract(r_abs.get("text", ""))
    finally:
        llm.close()

    print("Live LLM constraint contract:", json.dumps(c_con), flush=True)
    print("Live LLM abstain contract:", json.dumps(c_abs), flush=True)

    sh("echo '+memory +io' > /sys/fs/cgroup/cgroup.subtree_control || true", check=False)
    CG_S4.mkdir(exist_ok=True)
    (CG_S4 / "memory.max").write_text(str(384 * 1024 * 1024))
    if (CG_S4 / "memory.swap.max").exists():
        (CG_S4 / "memory.swap.max").write_text("0")

    img = BASE / "s4_rdb.img"
    loop_dev = None
    try:
        sh(f"truncate -s 8G {img}")
        loop_dev = sh(f"losetup --find --show --direct-io=on {img}").stdout.strip()
        ln = Path(loop_dev).name
        sh(f"mkfs.ext4 -q -F {loop_dev}")
        MNT_S4.mkdir(parents=True, exist_ok=True)
        sh(f"mount -o commit=5,relatime {loop_dev} {MNT_S4}")
        rdb = MNT_S4 / "rdb"
        rdb.mkdir()
        sh(f"db_bench --benchmarks=fillrandom,compact --db={rdb} --num=600000 --value_size=512 --compression_type=none --write_buffer_size=8388608 --threads=4 --sync=0")

        driver = KnobDriver(ln, MNT_S4, fs_type="ext4")

        def eval_rdb(cfg, dur=4, warm=1):
            driver.apply(cfg)
            sh("sync && echo 3 > /proc/sys/vm/drop_caches")
            def run_once(s):
                return sp.run(
                    f"db_bench --benchmarks=readwhilewriting --use_existing_db=1 --db={rdb} "
                    f"--num=600000 --value_size=512 --compression_type=none --cache_size=16777216 "
                    f"--write_buffer_size=8388608 --threads=8 --duration={s} --sync=1 --histogram=1",
                    shell=True, env=ENV,
                    preexec_fn=lambda: (CG_S4 / "cgroup.procs").write_text(str(os.getpid())),
                    text=True, capture_output=True, check=True,
                ).stdout
            if warm > 0:
                run_once(warm)
            t0, s0 = driver.read_block_stat()
            txt = run_once(dur)
            t1, s1 = driver.read_block_stat()
            ops = float(re.search(r"readwhilewriting\s*:\s*[\d.]+\s*micros/op\s*([\d.]+)\s*ops/sec", txt).group(1))
            return ops, driver.summarize_io(t0, s0, t1, s1)

        eval_rdb(DEFAULT_EXT4_CFG, dur=4, warm=2)
        def_ops = float(np.mean([eval_rdb(DEFAULT_EXT4_CFG, dur=5, warm=1)[0] for _ in range(3)]))
        print(f"RocksDB baseline ops/s = {def_ops:.1f}", flush=True)

        # 2b. Live LLM-constraint enforcement test
        val_llm = SafetyValidator.default_ext4(durability_sensitive=True, llm_constraints=c_con["constraints"])
        de_llm = DifferentialEvolutionTuner(EXT4_KNOB_SPECS, val_llm, N=4, F=0.5, CR=0.9, budget=12, seed=42)
        res_llm = de_llm.optimize(lambda c: 100.0 * (eval_rdb(c, dur=5, warm=1)[0] / def_ops - 1.0))
        all_evals_satisfy = all(
            t["cfg"]["commit"] <= 2 and t["cfg"]["dirty_ratio"] <= 10 and t["cfg"]["read_ahead_kb"] <= 128
            for t in res_llm["trace"]
        )
        out["live_llm_enforcement"] = {
            "resolved_contract": c_con,
            "abstain_contract": c_abs,
            "abstain_halted_tuning": (c_abs["status"] == "abstain"),
            "all_evaluated_satisfy_llm_constraints": all_evals_satisfy,
            "best_cfg": res_llm["best_cfg"],
            "ops_gain_pct": float(res_llm["best_score"]),
            "validator_stats": res_llm["validator_stats"],
        }
        print("Live LLM enforcement:", json.dumps(out["live_llm_enforcement"], indent=2), flush=True)

        # 2c. Clustering distance threshold tau sensitivity
        val_base = SafetyValidator.default_ext4(durability_sensitive=True)
        _, base_io = eval_rdb(DEFAULT_EXT4_CFG, dur=4, warm=1)
        ctx_rww = {"app_throughput": def_ops, "app_p95_ms": 0.45, **base_io}
        de_h1 = DifferentialEvolutionTuner(EXT4_KNOB_SPECS, val_base, N=4, budget=10, seed=7).optimize(
            lambda c: 100.0 * (eval_rdb(c, dur=4, warm=1)[0] / def_ops - 1.0)
        )
        ctx_seq = {
            "app_throughput": def_ops * 0.35, "app_p95_ms": 4.2, "iops": base_io["iops"] * 0.2,
            "bw_mib_s": base_io["bw_mib_s"] * 2.5, "read_fraction": 0.96, "mean_io_kb": 256.0, "mean_qdepth": 1.0,
        }
        bad_pop = [{**DEFAULT_EXT4_CFG, "read_ahead_kb": 512, "dirty_ratio": 20, "dirty_background_ratio": 10, "commit": 5, "scheduler": "none"} for _ in range(4)]

        tau_results = {}
        for tau in [0.05, 0.20, 0.50, 2.0]:
            gains, steps = [], []
            for sd in [11, 22, 33]:
                hs = HistoryStore(distance_threshold=tau)
                hs.add(HistoryEntry("ops:max", "rocksdb_rww", ctx_rww, de_h1["population"], de_h1["scores"], de_h1["elites"]))
                hs.add(HistoryEntry("ops:max", "seq_scan", ctx_seq, bad_pop, [2.0]*4, bad_pop[:2]))
                warm_cfgs, sim = hs.select_history("ops:max", "rocksdb_rww", ctx_rww, mode="similarity")
                de_t = DifferentialEvolutionTuner(EXT4_KNOB_SPECS, val_base, N=4, budget=10, seed=sd)
                r_t = de_t.optimize(lambda c: 100.0 * (eval_rdb(c, dur=4, warm=1)[0] / def_ops - 1.0), history_cfgs=warm_cfgs)
                gains.append(float(r_t["best_score"]))
                steps.append(int(r_t["best_eval_step"]))
            tau_results[str(tau)] = {
                "gain_mean": float(np.mean(gains)), "gain_std": float(np.std(gains)),
                "step_mean": float(np.mean(steps)), "step_std": float(np.std(steps)),
                "gains": gains, "steps": steps,
            }
            print(f"tau={tau}: {tau_results[str(tau)]}", flush=True)
        out["tau_sensitivity"] = tau_results

        Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))).mkdir(exist_ok=True)
        (Path(os.environ.get("APPTUNE_RESULTS_DIR", str(REPO_ROOT / "results"))) / "exp_s4_sens_crash.json").write_text(json.dumps(out, indent=2))
        print("SAVED exp_s4_sens_crash.json", flush=True)
    finally:
        try:
            KnobDriver(os.environ.get("APPTUNE_BLOCK_DEV", "nvme0n1"), None).apply(DEFAULT_EXT4_CFG)
        except Exception:
            pass
        sp.run(f"umount -f {MNT_S4}", shell=True)
        if loop_dev:
            sp.run(f"losetup -d {loop_dev}", shell=True)
        if CG_S4.exists():
            sp.run(f"rmdir {CG_S4}", shell=True)
        if img.exists():
            img.unlink()


if __name__ == "__main__":
    main()
