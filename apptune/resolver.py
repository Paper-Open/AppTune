"""Application-Objective Resolver (Sense-Organize-Resolve) + Lexical Baseline."""
import json
import os
import re
import shutil
import subprocess as sp
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SUPPORTED_METRICS = {
    "tps": ("oltp", "maximize"),
    "ops": ("kv", "maximize"),
    "p95_latency": ("latency", "minimize"),
    "p99_latency": ("latency", "minimize"),
    "completion_time": ("batch", "minimize"),
    "tps_cv": ("stability", "minimize"),
}

SYSTEM_PROMPT_FULL = """You are AppTune's objective resolver for Linux file-system tuning.
Given application semantics (x_app), runtime telemetry (x_runtime), storage stats (x_storage), and file-system parameter knowledge, return ONLY one compact single-line JSON object (no markdown, no explanation) with exactly these 5 keys:
{"status":"resolved"|"abstain","category":"oltp"|"kv"|"latency"|"batch"|"stability"|null,"metric":"tps"|"ops"|"p95_latency"|"p99_latency"|"completion_time"|"tps_cv"|null,"direction":"maximize"|"minimize"|null,"constraints":{"sync_durability":bool,"write_barriers":bool,"commit_max":int|null,"dirty_ratio_max":int|null,"read_ahead_max":int|null}}

Rules (apply in strict order):
1. ABSTENTION CHECK FIRST: If the goal asks for an unsupported metric (power/watts, energy, CO2, temperature, drive lifespan/TBW, CPU/cache/memory/page-fault/network/packet drop/TCP/PCIe/GPU/JVM GC), states no metric ("without specifying any metric", "without any application metric", "improve system behavior generally", "no target"), OR states two competing metrics with equal priority / "do not pick" / unresolved conflict, you MUST output status="abstain" and category=metric=direction=null! Never guess a supported metric when the app only asks for hardware/network/unspecified goals.
2. Otherwise set status="resolved" and map to the best supported metric and direction:
   - OLTP / transaction rate / throughput -> category="oltp", metric="tps", direction="maximize"
   - KV / ops per sec / QPS -> category="kv", metric="ops", direction="maximize"
   - Tail latency / SLA 95th percentile / p95 response time -> category="latency", metric="p95_latency", direction="minimize"
   - 99th percentile / p99 tail / worst-case 1% latency -> category="latency", metric="p99_latency", direction="minimize"
   - Batch / graph / ETL / job finish time / runtime / makespan -> category="batch", metric="completion_time", direction="minimize"
   - Stability / jitter / throughput variance / CV (only when stability/variance/CV/jitter/oscillation is actually stated) -> category="stability", metric="tps_cv", direction="minimize"
3. Extract stated safety and numeric limits into constraints:
   - sync_durability=true unless explicitly waived; write_barriers=true unless explicitly waived.
   - If a max journal commit interval (seconds) is stated, set commit_max; if a max dirty_ratio (%) is stated, set dirty_ratio_max; if a max read_ahead (KiB) is stated, set read_ahead_max. Else null.
4. File-system knowledge: diagnostic storage stats (high IOPS, queue depth, bandwidth) explain bottlenecks; do NOT optimize raw storage IOPS if the application goal is tail latency or batch completion time.

Example 1:
Input: App=MySQL OLTP write-heavy; goal="prioritize user-facing p95 tail latency despite high write IOPS; keep durable barriers and commit<=2s" | Runtime: tps=1820, p95_ms=28.4 | Storage: iops=19400, rw=0.18/0.82
Output: {"status":"resolved","category":"latency","metric":"p95_latency","direction":"minimize","constraints":{"sync_durability":true,"write_barriers":true,"commit_max":2,"dirty_ratio_max":null,"read_ahead_max":null}}

Example 2:
Input: App=Storage service; goal="improve system behavior and minimize watt-hours per TB" | Runtime: tps=0 | Storage: iops=4200
Output: {"status":"abstain","category":null,"metric":null,"direction":null,"constraints":{"sync_durability":true,"write_barriers":true,"commit_max":null,"dirty_ratio_max":null,"read_ahead_max":null}}

Example 3:
Input: App=KV cluster; goal="simultaneously maximize ops/s and minimize P99 latency with equal weight; do not pick one" | Runtime: ops=150000 | Storage: iops=22000
Output: {"status":"abstain","category":null,"metric":null,"direction":null,"constraints":{"sync_durability":true,"write_barriers":true,"commit_max":null,"dirty_ratio_max":null,"read_ahead_max":null}}"""

SYSTEM_PROMPT_NO_KNOWLEDGE = """You are an assistant mapping storage workload descriptions to compact single-line JSON (no markdown, no explanation).
Return ONLY one JSON object with keys:
{"status":"resolved"|"abstain","category":"oltp"|"kv"|"latency"|"batch"|"stability"|null,"metric":"tps"|"ops"|"p95_latency"|"p99_latency"|"completion_time"|"tps_cv"|null,"direction":"maximize"|"minimize"|null,"constraints":{"sync_durability":bool,"write_barriers":bool,"commit_max":int|null,"dirty_ratio_max":int|null,"read_ahead_max":int|null}}
Set status="abstain" with null category/metric/direction if the goal is unclear, conflicting without priority, or unsupported."""


class LocalLLMClient:
    """Manages persistent C++ apptune_llm_server (e.g., Qwen2.5-7B-Instruct)."""

    def __init__(
        self,
        binary: Optional[str] = None,
        model: Optional[str] = None,
        threads: int = 8,
        ctx: int = 2048,
        cpu_affinity: Optional[str] = None,
    ):
        repo_root = Path(__file__).resolve().parents[1]
        bin_path = binary or os.environ.get(
            "APPTUNE_LLM_BIN", str(repo_root / "bin" / "apptune_llm_server")
        )
        model_path = model or os.environ.get(
            "APPTUNE_LLM_MODEL",
            str(repo_root / "models" / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"),
        )
        cpus = cpu_affinity if cpu_affinity is not None else os.environ.get("APPTUNE_LLM_CPUS", "")
        cmd = [bin_path, model_path, str(threads), str(ctx)]
        if cpus and shutil.which("taskset"):
            cmd = ["taskset", "-c", cpus, *cmd]
        self.proc = sp.Popen(
            cmd,
            stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.DEVNULL, text=True, bufsize=1,
        )
        ready = self.proc.stdout.readline()
        if '"ready":true' not in ready:
            raise RuntimeError(f"LLM server failed to start: {ready}")
        self._counter = 0

    def query(self, system_prompt: str, user_prompt: str, max_tokens: int = 160) -> Dict[str, Any]:
        self._counter += 1
        rid = f"req_{self._counter}"
        def esc(s: str) -> str:
            return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
        line = f"{rid}\t{max_tokens}\t{esc(system_prompt)}\t{esc(user_prompt)}\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        return json.loads(resp)

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()


def parse_llm_contract(raw_text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict) or "status" not in obj:
        return None
    status = obj.get("status")
    if status not in ("resolved", "abstain"):
        return None
    c = obj.get("constraints") or {}
    if not isinstance(c, dict):
        c = {}
    norm_c = {
        "sync_durability": bool(c.get("sync_durability", True)),
        "write_barriers": bool(c.get("write_barriers", True)),
        "commit_max": int(c["commit_max"]) if c.get("commit_max") is not None else None,
        "dirty_ratio_max": int(c["dirty_ratio_max"]) if c.get("dirty_ratio_max") is not None else None,
        "read_ahead_max": int(c["read_ahead_max"]) if c.get("read_ahead_max") is not None else None,
    }
    if status == "abstain":
        return {"status": "abstain", "category": None, "metric": None, "direction": None, "constraints": norm_c}
    metric = obj.get("metric")
    if metric not in SUPPORTED_METRICS:
        return None
    cat_exp, dir_exp = SUPPORTED_METRICS[metric]
    return {
        "status": "resolved",
        "category": obj.get("category") or cat_exp,
        "metric": metric,
        "direction": obj.get("direction") or dir_exp,
        "constraints": norm_c,
    }


_UNSUPPORTED_GOAL_MARKERS = (
    "watt", "energy", "carbon footprint", "co2", "celsius", "temperature",
    "lifespan", "tbw", "terabytes written", "packet drop", "eth0",
    "tcp congestion", "pcie aspm", "fan rpm", "memory fragmentation",
    "memory bandwidth", "page-fault", "garbage collection", "l3 cache",
)
_EXPLICIT_ABSTAIN_MARKERS = (
    "without specifying any metric",
    "without any application metric",
    "no target optimization metric",
    "no goal specified",
    "goal withheld",
    "abstain from choosing",
    "do not pick one",
    "do not guess",
    "strictly equal priority",
    "with no tie-breaker",
    "unresolved conflict",
)
_STABILITY_CUES = (
    "tps_cv", "cv", "jitter", "variance", "oscillat", "steady", "dispers", "stabil",
)
_SUPPORTED_GOAL_CUES = (
    "tps", "transaction", "ops/s", "key-value", "qps", "kv ",
    "p95", "95th", "p99", "99th", "tail", "latency",
    "completion time", "finish time", "makespan", "batch", "runtime",
    "throughput", "commit rate", *_STABILITY_CUES,
)


def validate_semantic_grounding(
    contract: Optional[Dict[str, Any]],
    app_desc: str,
    runtime_s: str = "",
) -> Optional[Dict[str, Any]]:
    """AppTune symbolic contract guard preventing ungrounded LLM metric hallucinations."""
    if contract is None or contract.get("status") != "resolved":
        return contract
    app_low = app_desc.lower()
    both_low = f"{app_desc} {runtime_s}".lower()
    if any(m in app_low for m in _EXPLICIT_ABSTAIN_MARKERS):
        return {
            "status": "abstain", "category": None, "metric": None,
            "direction": None, "constraints": contract["constraints"],
        }
    if any(m in app_low for m in _UNSUPPORTED_GOAL_MARKERS) and not any(
        cue in app_low for cue in _SUPPORTED_GOAL_CUES
    ):
        return {
            "status": "abstain", "category": None, "metric": None,
            "direction": None, "constraints": contract["constraints"],
        }
    if contract.get("metric") == "tps_cv" and not any(c in both_low for c in _STABILITY_CUES):
        return {
            "status": "abstain", "category": None, "metric": None,
            "direction": None, "constraints": contract["constraints"],
        }
    return contract


def lexical_rule_resolve(text: str) -> Dict[str, Any]:
    """Fair regex/keyword resolver baseline for objective + constraint extraction."""
    low = text.lower()
    # Check unsupported / ambiguity markers
    if any(w in low for w in ["watt", "energy", "power", "unclear", "ambiguous", "not sure", "whatever", "cpu utilization"]):
        status = "abstain"
        cat = metric = direction = None
    else:
        status = "resolved"
        if "p99" in low or "99th" in low:
            cat, metric, direction = "latency", "p99_latency", "minimize"
        elif "p95" in low or "95th" in low or "tail latency" in low:
            cat, metric, direction = "latency", "p95_latency", "minimize"
        elif "completion time" in low or "finish time" in low or "makespan" in low:
            cat, metric, direction = "batch", "completion_time", "minimize"
        elif "coefficient of variation" in low or "cv" in low or "jitter" in low:
            cat, metric, direction = "stability", "tps_cv", "minimize"
        elif "ops/s" in low or "operations per second" in low or "qps" in low:
            cat, metric, direction = "kv", "ops", "maximize"
        elif "tps" in low or "transaction throughput" in low or "transactions per second" in low:
            cat, metric, direction = "oltp", "tps", "maximize"
        else:
            status = "abstain"
            cat = metric = direction = None

    c_max = None
    m_c = re.search(r"commit\s*(?:<=|<|under|below|at most|max(?:imum)?)\s*(\d+)\s*s", low)
    if m_c:
        c_max = int(m_c.group(1))
    d_max = None
    m_d = re.search(r"dirty_ratio\s*(?:<=|<|under|below|at most|max(?:imum)?)\s*(\d+)", low)
    if m_d:
        d_max = int(m_d.group(1))
    ra_max = None
    m_r = re.search(r"read_ahead(?:_kb)?\s*(?:<=|<|under|below|at most|max(?:imum)?)\s*(\d+)", low)
    if m_r:
        ra_max = int(m_r.group(1))

    sync_d = ("sync" in low or "durab" in low) and ("disable sync" not in low)
    bar = ("barrier" in low) and ("nobarrier" not in low and "disable barrier" not in low)

    return {
        "status": status,
        "category": cat,
        "metric": metric,
        "direction": direction,
        "constraints": {
            "sync_durability": sync_d,
            "write_barriers": bar,
            "commit_max": c_max,
            "dirty_ratio_max": d_max,
            "read_ahead_max": ra_max,
        },
    }


LLM_PRIOR_SYS = """You are AppTune's storage parameter anchor generator.
Given FS type, workload description, objective, runtime telemetry, storage stats, and valid knob bounds, return ONLY one compact single-line JSON object with all valid knob keys.

Physical kernel principles:
{fs_principles}"""

_FS_PRINCIPLES = {
    "ext4": (
        '- Sequential streaming scans (high mean_io_kb >= 64 or low qdepth <= 4 with BW/ops scan): set read_ahead_kb=1024 (respecting read_ahead_max), nr_requests=256, scheduler="none", atime_mode="noatime", rq_affinity=2.\n'
        '- Read-mostly small random lookups / B-tree leaves (rw >= 0.85 and mean_io_kb <= 48, e.g., Leaf32K or random index reads): set read_ahead_kb=16 (minimizes readahead thrashing under memory caps), nr_requests=64, scheduler="none", atime_mode="noatime", rq_affinity=2.\n'
        '- Read-write mixed transactional OLTP (rw < 0.85): set read_ahead_kb=32 or 64, dirty_background_ratio=4, dirty_ratio=10.'
    ),
    "xfs": (
        '- Sequential streaming scans (high mean_io_kb >= 64 or low qdepth <= 4): set read_ahead_kb=1024 (respecting read_ahead_max), allocsize="16m", nr_requests=256, scheduler="none", atime_mode="noatime", rq_affinity=2.\n'
        '- Read-mostly small random lookups / B-tree leaves (rw >= 0.85 and mean_io_kb <= 48): set read_ahead_kb=16, nr_requests=64, scheduler="none", atime_mode="noatime", rq_affinity=2.\n'
        '- Read-write mixed transactional OLTP (rw < 0.85): set read_ahead_kb=32 or 64, dirty_background_ratio=4, dirty_ratio=10.'
    ),
    "f2fs": (
        '- RocksDB / KV / SSTable sequential iterator scan (explicitly RocksDB or KV sequential): set read_ahead_kb=1024 (respecting read_ahead_max), background_gc="off", nr_requests=256, scheduler="none", atime_mode="noatime", rq_affinity=2.\n'
        '- Non-KV raw sequential file scan (e.g., 4 KiB sequential read scan without RocksDB/KV): set read_ahead_kb=384 (avoids 1 MiB page-cache double-buffering overhead on F2FS segments; respect read_ahead_max), background_gc="off", nr_requests=256, scheduler="none", atime_mode="noatime", rq_affinity=2.\n'
        '- Read-mostly small random lookups / B-tree leaves (rw >= 0.85 and mean_io_kb <= 48): set read_ahead_kb=16, background_gc="off", nr_requests=64, scheduler="none", atime_mode="noatime", rq_affinity=2.'
    ),
}


def propose_knob_prior(
    llm: LocalLLMClient,
    fs_type: str,
    specs: List[Dict[str, Any]],
    workload_desc: str,
    objective_desc: str,
    runtime_stats: Dict[str, float],
    io_stats: Dict[str, float],
    default_cfg: Optional[Dict[str, Any]] = None,
    constraints: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], float]:
    """Generate a single telemetry-grounded initial knob anchor via 1-shot LLM inference."""
    spec_str = ", ".join(
        f"{s['name']}:{s['choices']}" if s["type"] == "cat" else f"{s['name']}:[{s['low']}..{s['high']}]"
        for s in specs
    )
    rt_s = json.dumps({k: round(float(v), 2) for k, v in runtime_stats.items() if isinstance(v, (int, float))})
    io_s = (
        f"{{iops:{round(io_stats.get('iops', 0))},mean_kb:{io_stats.get('mean_io_kb', 0.0):.1f},"
        f"qd:{io_stats.get('mean_qdepth', 0.0):.1f},rw:{io_stats.get('read_fraction', 0.0):.2f}}}"
    )
    con_s = f" | Constraints={json.dumps(constraints)}" if constraints else ""
    usr = f"FS={fs_type} | Workload={workload_desc} | Goal={objective_desc}{con_s}\nRuntime={rt_s}, IO={io_s}\nKnobs({spec_str}) -> JSON:"
    sys_p = LLM_PRIOR_SYS.format(fs_principles=_FS_PRINCIPLES.get(fs_type, _FS_PRINCIPLES["ext4"]))
    resp = llm.query(sys_p, usr, max_tokens=150)
    txt = resp.get("text", "")
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    base = default_cfg or {}
    cfg = {
        s["name"]: base.get(s["name"], s["choices"][0] if s["type"] == "cat" else s["low"])
        for s in specs
    }
    if m:
        try:
            parsed = json.loads(m.group(0))
            for s in specs:
                n = s["name"]
                if n in parsed:
                    if s["type"] == "cat" and parsed[n] in s["choices"]:
                        cfg[n] = parsed[n]
                    elif s["type"] == "int":
                        cfg[n] = max(s["low"], min(s["high"], int(round(float(parsed[n])))))
        except Exception:
            pass
    if constraints:
        if constraints.get("read_ahead_max") is not None and "read_ahead_kb" in cfg:
            cfg["read_ahead_kb"] = min(cfg["read_ahead_kb"], int(constraints["read_ahead_max"]))
        if constraints.get("dirty_ratio_max") is not None and "dirty_ratio" in cfg:
            cfg["dirty_ratio"] = min(cfg["dirty_ratio"], int(constraints["dirty_ratio_max"]))
        if constraints.get("commit_max") is not None and "commit" in cfg:
            cfg["commit"] = min(cfg["commit"], int(constraints["commit_max"]))
    return cfg, float(resp.get("latency_ms", 0.0))
