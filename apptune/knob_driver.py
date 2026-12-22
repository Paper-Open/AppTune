"""Linux Kernel Knob Driver & Telemetry Collector for ext4, XFS, and F2FS."""
from pathlib import Path
import subprocess as sp
import time
from typing import Any, Dict, List, Optional, Tuple


EXT4_KNOB_SPECS = [
    {"name": "commit", "type": "int", "low": 1, "high": 5},
    {"name": "atime_mode", "type": "cat", "choices": ["noatime", "relatime"]},
    {"name": "dirty_background_ratio", "type": "int", "low": 1, "high": 10},
    {"name": "dirty_ratio", "type": "int", "low": 5, "high": 20},
    {"name": "dirty_expire_centisecs", "type": "int", "low": 100, "high": 3000},
    {"name": "dirty_writeback_centisecs", "type": "int", "low": 100, "high": 500},
    {"name": "read_ahead_kb", "type": "int", "low": 8, "high": 1024, "scale": "log2"},
    {"name": "scheduler", "type": "cat", "choices": ["mq-deadline", "none"]},
    {"name": "nr_requests", "type": "int", "low": 32, "high": 256},
    {"name": "rq_affinity", "type": "cat", "choices": [0, 1, 2]},
]

XFS_KNOB_SPECS = [
    {"name": "atime_mode", "type": "cat", "choices": ["noatime", "relatime"]},
    {"name": "allocsize", "type": "cat", "choices": ["64k", "1m", "16m"]},
    {"name": "dirty_background_ratio", "type": "int", "low": 1, "high": 10},
    {"name": "dirty_ratio", "type": "int", "low": 5, "high": 20},
    {"name": "dirty_expire_centisecs", "type": "int", "low": 100, "high": 3000},
    {"name": "dirty_writeback_centisecs", "type": "int", "low": 100, "high": 500},
    {"name": "read_ahead_kb", "type": "int", "low": 8, "high": 1024, "scale": "log2"},
    {"name": "scheduler", "type": "cat", "choices": ["mq-deadline", "none"]},
    {"name": "nr_requests", "type": "int", "low": 32, "high": 256},
    {"name": "rq_affinity", "type": "cat", "choices": [0, 1, 2]},
]

F2FS_KNOB_SPECS = [
    {"name": "atime_mode", "type": "cat", "choices": ["noatime", "relatime"]},
    {"name": "background_gc", "type": "cat", "choices": ["on", "sync", "off"]},
    {"name": "dirty_background_ratio", "type": "int", "low": 1, "high": 10},
    {"name": "dirty_ratio", "type": "int", "low": 5, "high": 20},
    {"name": "dirty_expire_centisecs", "type": "int", "low": 100, "high": 3000},
    {"name": "dirty_writeback_centisecs", "type": "int", "low": 100, "high": 500},
    {"name": "read_ahead_kb", "type": "int", "low": 8, "high": 1024, "scale": "log2"},
    {"name": "scheduler", "type": "cat", "choices": ["mq-deadline", "none"]},
    {"name": "nr_requests", "type": "int", "low": 32, "high": 256},
    {"name": "rq_affinity", "type": "cat", "choices": [0, 1, 2]},
]

DEFAULT_EXT4_CFG = {
    "commit": 5,
    "atime_mode": "relatime",
    "dirty_background_ratio": 10,
    "dirty_ratio": 20,
    "dirty_expire_centisecs": 3000,
    "dirty_writeback_centisecs": 500,
    "read_ahead_kb": 128,
    "scheduler": "none",
    "nr_requests": 128,
    "rq_affinity": 1,
}


class KnobDriver:
    """Applies mount, vm.*, and block-queue knobs cleanly and collects /sys/block stats."""

    def __init__(self, block_dev: str, mount_point: Optional[str] = None, fs_type: str = "ext4"):
        self.block_dev = block_dev
        self.mount_point = mount_point
        self.fs_type = fs_type
        self.queue_dir = Path("/sys/block") / block_dev / "queue"
        self.stat_path = Path("/sys/block") / block_dev / "stat"

    def _write_nr_requests(self, val: int) -> None:
        nr_path = self.queue_dir / "nr_requests"
        for candidate in [int(val), min(int(val), 128), min(int(val), 64), 32]:
            try:
                nr_path.write_text(str(candidate))
                return
            except OSError:
                continue

    def apply(self, cfg: Dict[str, Any]) -> None:
        sp.run([
            "sysctl", "-q", "-w",
            f"vm.dirty_background_ratio={int(cfg['dirty_background_ratio'])}",
            f"vm.dirty_ratio={int(cfg['dirty_ratio'])}",
            f"vm.dirty_expire_centisecs={int(cfg['dirty_expire_centisecs'])}",
            f"vm.dirty_writeback_centisecs={int(cfg['dirty_writeback_centisecs'])}",
        ], check=True)

        sched = str(cfg.get("scheduler", "none"))
        avail = (self.queue_dir / "scheduler").read_text()
        if sched in avail:
            (self.queue_dir / "scheduler").write_text(sched)
        (self.queue_dir / "read_ahead_kb").write_text(str(int(cfg["read_ahead_kb"])))
        self._write_nr_requests(int(cfg["nr_requests"]))
        (self.queue_dir / "rq_affinity").write_text(str(int(cfg["rq_affinity"])))

        if self.mount_point:
            opts = [str(cfg.get("atime_mode", "relatime"))]
            if self.fs_type == "ext4":
                opts.append(f"commit={int(cfg.get('commit', 5))}")
                if cfg.get("barrier", 1) == 0:
                    opts.append("nobarrier")
                else:
                    opts.append("barrier=1")
                if cfg.get("journal_async_commit", 0) == 1:
                    opts.append("journal_async_commit")
            elif self.fs_type == "xfs":
                if "allocsize" in cfg:
                    opts.append(f"allocsize={cfg['allocsize']}")
            elif self.fs_type == "f2fs":
                if "background_gc" in cfg:
                    opts.append(f"background_gc={cfg['background_gc']}")
            sp.run(["mount", "-o", "remount," + ",".join(opts), str(self.mount_point)], check=True)

    def read_block_stat(self) -> Tuple[float, List[int]]:
        vals = [int(x) for x in self.stat_path.read_text().split()]
        return time.monotonic(), vals

    @staticmethod
    def summarize_io(t0: float, s0: List[int], t1: float, s1: List[int]) -> Dict[str, float]:
        dt = max(1e-6, t1 - t0)
        d = [b - a for a, b in zip(s0, s1)]
        r_ios, r_sects, r_ms = d[0], d[2], d[3]
        w_ios, w_sects, w_ms = d[4], d[6], d[7]
        total_ios = r_ios + w_ios
        total_sects = r_sects + w_sects
        inflight_ms = d[10] if len(d) > 10 else (r_ms + w_ms)
        return {
            "iops": total_ios / dt,
            "read_iops": r_ios / dt,
            "write_iops": w_ios / dt,
            "bw_mib_s": (total_sects * 512.0 / (1024.0 * 1024.0)) / dt,
            "read_fraction": (r_ios / total_ios) if total_ios > 0 else 0.0,
            "mean_io_kb": ((total_sects * 0.5) / total_ios) if total_ios > 0 else 0.0,
            "mean_qdepth": (inflight_ms / 1000.0) / dt,
            "mean_io_ms": ((r_ms + w_ms) / total_ios) if total_ios > 0 else 0.0,
        }
