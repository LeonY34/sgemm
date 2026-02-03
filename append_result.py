import argparse
import os
from datetime import datetime

import pandas as pd

from config_loader import load_config, resolve_config_path
from sqlite_fetch import first_duration_ns


def append_result(args):
    os.makedirs(args.results_dir, exist_ok=True)
    # summary_path = os.path.join(args.results_dir, "summary.csv")
    summary_path = os.path.join(args.results_dir, f"{args.kernel}_summary.csv")

    duration_ns = first_duration_ns(args.sqlite)
    if duration_ns is None:
        raise RuntimeError("No kernel records found in sqlite export.")

    row = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "kernel": args.kernel,
        "MM": args.MM,
        "MN": args.MN,
        "MK": args.MK,
        "BlockX": args.BlockX,
        "BlockY": args.BlockY,
        "BM": args.BM,
        "BK": args.BK,
        "BN": args.BN,
        "TM": args.TM,
        "TN": args.TN,
        "WM": args.WM,
        "WN": args.WN,
        "WMITER": args.WMITER,
        "ALPHA": args.ALPHA,
        "BETA": args.BETA,
        "duration_ns": duration_ns,
    }

    df = pd.DataFrame([row])
    header = not os.path.exists(summary_path)
    df.to_csv(summary_path, mode="a", header=header, index=False)
    print(f"Appended result to {summary_path}")


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", help="Path to global config (default: config.env)")
    known, _ = pre.parse_known_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = resolve_config_path(known.config, base_dir)
    cfg = load_config(config_path)

    def cfg_int(name):
        return int(cfg[name]) if name in cfg else None

    def cfg_float(name):
        return float(cfg[name]) if name in cfg else None

    def cfg_str(name):
        return cfg.get(name)

    p = argparse.ArgumentParser(description="Append profiling result to summary.csv")
    p.add_argument("--config", help="Path to global config (default: config.env)")
    p.add_argument("--sqlite", default=cfg_str("SQLITE") or "report.sqlite", help="Path to sqlite export")
    p.add_argument(
        "--results-dir",
        default=cfg_str("RESULTS_DIR") or "results",
        help="Directory to store summary.csv",
    )
    p.add_argument("--kernel", default=cfg_str("KERNEL") or cfg_str("DEFAULT_KERNEL"), help="Kernel name used at runtime")
    p.add_argument("--MM", type=int, default=cfg_int("MM"))
    p.add_argument("--MN", type=int, default=cfg_int("MN"))
    p.add_argument("--MK", type=int, default=cfg_int("MK"))
    p.add_argument("--BlockX", type=int, default=cfg_int("BlockX"))
    p.add_argument("--BlockY", type=int, default=cfg_int("BlockY"))
    p.add_argument("--BM", type=int, default=cfg_int("BM"))
    p.add_argument("--BK", type=int, default=cfg_int("BK"))
    p.add_argument("--BN", type=int, default=cfg_int("BN"))
    p.add_argument("--TM", type=int, default=cfg_int("TM"))
    p.add_argument("--TN", type=int, default=cfg_int("TN"))
    p.add_argument("--WM", type=int, default=cfg_int("WM"))
    p.add_argument("--WN", type=int, default=cfg_int("WN"))
    p.add_argument("--WMITER", type=int, default=cfg_int("WMITER"))
    p.add_argument("--ALPHA", type=float, default=cfg_float("ALPHA"))
    p.add_argument("--BETA", type=float, default=cfg_float("BETA"))
    args = p.parse_args()

    required_fields = [
        "kernel",
        "MM",
        "MN",
        "MK",
        "BlockX",
        "BlockY",
        "BM",
        "BK",
        "BN",
        "TM",
        "TN",
        "WM",
        "WN",
        "WMITER",
        "ALPHA",
        "BETA",
    ]
    missing = [name for name in required_fields if getattr(args, name) is None]
    if missing:
        p.error(
            "Missing required values (provide args or set in config.env): " + ", ".join(missing)
        )

    append_result(args)


if __name__ == "__main__":
    main()
