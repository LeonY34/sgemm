import argparse
import csv
import os
import subprocess
from typing import Dict, List, Optional, Tuple

from config_loader import load_config, resolve_config_path
from sqlite_fetch import first_duration_ns


def is_valid_config_gemm6(BM: int, BK: int, BN: int, TM: int, TN: int) -> bool:
    # TM/TN divides BM/BN
    if BM % TM != 0 or BN % TN != 0:
        return False
    blockX = BM // TM
    blockY = BN // TN
    numThreads = blockX * blockY
    if numThreads == 0 or numThreads > 1024:
        return False

    # numLoadsA / numLoadsB calculations
    if (BK * BM) % numThreads != 0 or (BK * BN) % numThreads != 0:
        return False
    numLoadsA = (BK * BM) // numThreads
    numLoadsB = (BK * BN) // numThreads

    # numLoads ranges
    if not (4 <= numLoadsA <= BK) or not (4 <= numLoadsB <= BN):
        return False
    if BK % numLoadsA != 0 or BN % numLoadsB != 0:
        return False

    # TN must be multiple of 4 for float4 writes
    if TN % 4 != 0:
        return False

    # Alignment for vectorized load/store safety
    if (BM * BK) % 4 != 0 or (BK * BN) % 4 != 0:
        return False

    # Basic bounds
    if TN > BN or TM > BM:
        return False

    return True


def is_valid_config_gemm7(
    MM: int,
    MN: int,
    MK: int,
    BM: int,
    BK: int,
    BN: int,
    TM: int,
    TN: int,
    WM: int,
    WN: int,
    WMITER: int,
) -> bool:
    WARPSIZE = 32

    if min(MM, MN, MK, BM, BK, BN, TM, TN, WM, WN, WMITER) <= 0:
        return False

    if MM % BM != 0 or MN % BN != 0 or MK % BK != 0:
        return False
    if BM % WM != 0 or BN % WN != 0:
        return False
    if WM % WMITER != 0:
        return False
    if WM % (WMITER * TM) != 0:
        return False
    if WN % TN != 0:
        return False

    denom = TM * TN * WMITER * WARPSIZE
    if denom == 0 or (WM * WN) % denom != 0:
        return False
    WNITER = (WM * WN) // denom
    if WNITER == 0:
        return False

    if BM % (WMITER * TM) != 0:
        return False
    if BN % (WNITER * TN) != 0:
        return False

    blockX = BM // (WMITER * TM)
    blockY = BN // (WNITER * TN)
    if blockX == 0 or blockY == 0:
        return False

    threads_mul4 = blockX * blockY * 4
    if threads_mul4 == 0:
        return False
    if (BM * BK) % threads_mul4 != 0 or (BN * BK) % threads_mul4 != 0:
        return False
    numloadsA = (BM * BK) // threads_mul4
    numloadsB = (BN * BK) // threads_mul4
    if numloadsA == 0 or numloadsB == 0:
        return False
    if BM % numloadsA != 0 or BK % numloadsB != 0:
        return False
    if threads_mul4 % BN != 0 or threads_mul4 % BK != 0:
        return False
    if BN % 4 != 0 or BK % 4 != 0:
        return False
    if TN % 4 != 0:
        return False

    return True


def is_valid_config_gemm7_2(
    MM: int,
    MN: int,
    MK: int,
    BM: int,
    BK: int,
    BN: int,
    TM: int,
    TN: int,
    WM: int,
    WN: int,
    WMITER: int,
) -> bool:
    WARPSIZE = 32

    if min(MM, MN, MK, BM, BK, BN, TM, TN, WM, WN, WMITER) <= 0:
        return False

    if MM % BM != 0 or MN % BN != 0 or MK % BK != 0:
        return False
    if BM % WM != 0 or BN % WN != 0:
        return False
    if WM % WMITER != 0:
        return False
    if WM % (WMITER * TM) != 0:
        return False
    if WN % TN != 0:
        return False

    denom = TM * TN * WMITER * WARPSIZE
    if denom == 0 or (WM * WN) % denom != 0:
        return False
    WNITER = (WM * WN) // denom
    if WNITER == 0:
        return False

    if BM % (WMITER * TM) != 0:
        return False
    if BN % (WNITER * TN) != 0:
        return False

    blockX = BM // (WMITER * TM)
    blockY = BN // (WNITER * TN)
    if blockX == 0 or blockY == 0:
        return False

    threads_mul2 = blockX * blockY * 2
    if threads_mul2 == 0:
        return False
    if (BM * BK) % threads_mul2 != 0 or (BN * BK) % threads_mul2 != 0:
        return False
    numloadsA = (BM * BK) // threads_mul2
    numloadsB = (BN * BK) // threads_mul2
    if numloadsA == 0 or numloadsB == 0:
        return False
    if BM % numloadsA != 0 or BK % numloadsB != 0:
        return False
    if threads_mul2 % BN != 0 or threads_mul2 % BK != 0:
        return False
    if BN % 2 != 0 or BK % 2 != 0:
        return False
    if TN % 2 != 0:
        return False

    return True


def is_valid_config_gemm7_vec(
    MM: int,
    MN: int,
    MK: int,
    BM: int,
    BK: int,
    BN: int,
    TM: int,
    TN: int,
    WM: int,
    WN: int,
    WMITER: int,
) -> bool:
    WARPSIZE = 32

    if min(MM, MN, MK, BM, BK, BN, TM, TN, WM, WN, WMITER) <= 0:
        return False

    if MM % BM != 0 or MN % BN != 0 or MK % BK != 0:
        return False
    if BM % WM != 0 or BN % WN != 0:
        return False
    if WM % WMITER != 0:
        return False
    if WM % (WMITER * TM) != 0:
        return False
    if WN % TN != 0:
        return False

    denom = TM * TN * WMITER * WARPSIZE
    if denom == 0 or (WM * WN) % denom != 0:
        return False
    WNITER = (WM * WN) // denom
    if WNITER == 0:
        return False

    if BM % (WMITER * TM) != 0:
        return False
    if BN % (WNITER * TN) != 0:
        return False

    blockX = BM // (WMITER * TM)
    blockY = BN // (WNITER * TN)
    if blockX == 0 or blockY == 0:
        return False

    threads_mul4 = blockX * blockY * 4
    if threads_mul4 == 0:
        return False
    if (BM * BK) % threads_mul4 != 0 or (BN * BK) % threads_mul4 != 0:
        return False
    numloadsA = (BM * BK) // threads_mul4
    numloadsB = (BN * BK) // threads_mul4
    if numloadsA == 0 or numloadsB == 0:
        return False
    if BM % numloadsA != 0 or BK % numloadsB != 0:
        return False
    if threads_mul4 % BN != 0 or threads_mul4 % BK != 0:
        return False
    if BN % 4 != 0 or BK % 4 != 0:
        return False
    if TN % 4 != 0:
        return False
    if TM % 4 != 0:
        return False

    return True


def already_tested(summary_path: str, fields: Tuple[str, ...]) -> Dict[Tuple[int, ...], int]:
    tested: Dict[Tuple[int, ...], int] = {}
    if not os.path.exists(summary_path):
        return tested
    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                key = tuple(int(row[name]) for name in fields)
                tested[key] = int(row["duration_ns"])
            except (KeyError, ValueError):
                continue
    return tested


def run_once(env: dict, workdir: str) -> Optional[int]:
    res = subprocess.run(["./run.sh"], cwd=workdir, env=env)
    if res.returncode != 0:
        return None
    return first_duration_ns(os.path.join(workdir, "report.sqlite"))


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", help="Path to global config (default: config.env)")
    known, _ = pre.parse_known_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = resolve_config_path(known.config, base_dir)
    cfg = load_config(config_path)

    def cfg_int(name, fallback):
        return int(cfg[name]) if name in cfg else fallback

    def cfg_str(name, fallback=None):
        return cfg.get(name, fallback)

    def parse_int_list(value: Optional[str], fallback: List[int]) -> List[int]:
        if value is None:
            return fallback
        parts = [p for p in value.replace(",", " ").split() if p]
        if not parts:
            return fallback
        return [int(p) for p in parts]

    parser = argparse.ArgumentParser(description="Autotune gemm6 parameters using run.sh")
    parser.add_argument("--config", help="Path to global config (default: config.env)")
    parser.add_argument("--mm", type=int, default=cfg_int("MM", 4096))
    parser.add_argument("--mn", type=int, default=cfg_int("MN", 4096))
    parser.add_argument("--mk", type=int, default=cfg_int("MK", 4096))
    parser.add_argument("--bm", nargs="*", type=int, default=parse_int_list(cfg.get("BM_LIST"), [64, 128, 256]))
    parser.add_argument("--bk", nargs="*", type=int, default=parse_int_list(cfg.get("BK_LIST"), [1, 2, 4, 8, 16]))
    parser.add_argument("--bn", nargs="*", type=int, default=parse_int_list(cfg.get("BN_LIST"), [64, 128, 256]))
    parser.add_argument("--tm", nargs="*", type=int, default=parse_int_list(cfg.get("TM_LIST"), [1, 2, 4, 8, 16]))
    parser.add_argument("--tn", nargs="*", type=int, default=parse_int_list(cfg.get("TN_LIST"), [1, 2, 4, 8, 16]))
    parser.add_argument(
        "--blockx",
        type=int,
        default=cfg_int("BlockX", 8),
        help="BlockX passed to run.sh (not used by gemm6 kernel)",
    )
    parser.add_argument(
        "--blocky",
        type=int,
        default=cfg_int("BlockY", 8),
        help="BlockY passed to run.sh (not used by gemm6 kernel)",
    )
    parser.add_argument(
        "--wm",
        nargs="*",
        type=int,
        default=parse_int_list(cfg.get("WM_LIST"), [32]),
        help="WM passed through to run.sh/Makefile",
    )
    parser.add_argument(
        "--wn",
        nargs="*",
        type=int,
        default=parse_int_list(cfg.get("WN_LIST"), [64]),
        help="WN passed through to run.sh/Makefile",
    )
    parser.add_argument(
        "--wmiter",
        nargs="*",
        type=int,
        default=parse_int_list(cfg.get("WMITER_LIST"), [2]),
        help="WMITER passed through to run.sh/Makefile",
    )
    parser.add_argument(
        "--kernel",
        choices=["gemm6", "gemm7", "gemm7_2", "gemm7_vec"],
        default=cfg_str("KERNEL", cfg_str("DEFAULT_KERNEL", "gemm6")),
        help="Kernel to autotune",
    )
    parser.add_argument(
        "--out",
        default=cfg_str("AUTOTUNE_OUT", "results/summary_gemm6_autotune.csv"),
        help="CSV to append autotune results",
    )
    parser.add_argument(
        "--workdir",
        default=cfg_str("WORKDIR", base_dir),
        help="Workspace directory (where run.sh resides)",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    kernel = args.kernel
    if kernel == "gemm6":
        fields = ("BM", "BK", "BN", "TM", "TN")
    else:
        fields = ("BM", "BK", "BN", "TM", "TN", "WM", "WN", "WMITER")

    tested = already_tested(args.out, fields)
    best_time = min(tested.values()) if tested else float("inf")
    best_cfg = None

    file_has_content = os.path.exists(args.out) and os.path.getsize(args.out) > 0
    with open(args.out, "a", newline="") as f_out:
        writer = None
        writer_fields = list(fields) + ["duration_ns"]
        writer = csv.DictWriter(f_out, fieldnames=writer_fields)
        if not file_has_content:
            writer.writeheader()

        # gemm 6 autotuning
        if kernel == "gemm6":
            for BM in args.bm:
                for BK in args.bk:
                    for BN in args.bn:
                        for TM in args.tm:
                            for TN in args.tn:
                                cfg = (BM, BK, BN, TM, TN)
                                if cfg in tested:
                                    print(f"Skip known cfg: {cfg}")
                                    continue
                                if not is_valid_config_gemm6(BM, BK, BN, TM, TN):
                                    continue

                                env = os.environ.copy()
                                env.update({
                                    "MM": str(args.mm),
                                    "MN": str(args.mn),
                                    "MK": str(args.mk),
                                    "BM": str(BM),
                                    "BK": str(BK),
                                    "BN": str(BN),
                                    "TM": str(TM),
                                    "TN": str(TN),
                                    "BlockX": str(args.blockx),
                                    "BlockY": str(args.blocky),
                                    "WM": str(args.wm[0]),
                                    "WN": str(args.wn[0]),
                                    "WMITER": str(args.wmiter[0]),
                                    "DEFAULT_KERNEL": kernel,
                                    "KERNEL": kernel,
                                })

                                print(f"[run] BM={BM} BK={BK} BN={BN} TM={TM} TN={TN}")
                                dur = run_once(env, args.workdir)
                                if dur is None:
                                    print("  -> failed (see run.sh output)")
                                    continue

                                tested[cfg] = dur
                                writer.writerow({
                                    "BM": BM,
                                    "BK": BK,
                                    "BN": BN,
                                    "TM": TM,
                                    "TN": TN,
                                    "duration_ns": dur,
                                })
                                f_out.flush()
                                if dur < best_time:
                                    best_time = dur
                                    best_cfg = cfg
                                print(f"  -> duration {dur} ns")
        elif kernel in ("gemm7", "gemm7_2", "gemm7_vec"):
            for BM in args.bm:
                for BK in args.bk:
                    for BN in args.bn:
                        for TM in args.tm:
                            for TN in args.tn:
                                for WM in args.wm:
                                    for WN in args.wn:
                                        for WMITER in args.wmiter:
                                            cfg = (BM, BK, BN, TM, TN, WM, WN, WMITER)
                                            if cfg in tested:
                                                print(f"Skip known cfg: {cfg}")
                                                continue
                                            if kernel == "gemm7":
                                                if not is_valid_config_gemm7(
                                                    args.mm,
                                                    args.mn,
                                                    args.mk,
                                                    BM,
                                                    BK,
                                                    BN,
                                                    TM,
                                                    TN,
                                                    WM,
                                                    WN,
                                                    WMITER,
                                                ):
                                                    continue
                                            elif kernel == "gemm7_2":
                                                if not is_valid_config_gemm7_2(
                                                    args.mm,
                                                    args.mn,
                                                    args.mk,
                                                    BM,
                                                    BK,
                                                    BN,
                                                    TM,
                                                    TN,
                                                    WM,
                                                    WN,
                                                    WMITER,
                                                ):
                                                    continue
                                            else:
                                                if not is_valid_config_gemm7_vec(
                                                    args.mm,
                                                    args.mn,
                                                    args.mk,
                                                    BM,
                                                    BK,
                                                    BN,
                                                    TM,
                                                    TN,
                                                    WM,
                                                    WN,
                                                    WMITER,
                                                ):
                                                    continue

                                            env = os.environ.copy()
                                            env.update({
                                                "MM": str(args.mm),
                                                "MN": str(args.mn),
                                                "MK": str(args.mk),
                                                "BM": str(BM),
                                                "BK": str(BK),
                                                "BN": str(BN),
                                                "TM": str(TM),
                                                "TN": str(TN),
                                                "BlockX": str(args.blockx),
                                                "BlockY": str(args.blocky),
                                                "WM": str(WM),
                                                "WN": str(WN),
                                                "WMITER": str(WMITER),
                                                "DEFAULT_KERNEL": kernel,
                                                "KERNEL": kernel,
                                            })

                                            print(
                                                f"[run] BM={BM} BK={BK} BN={BN} TM={TM} TN={TN} WM={WM} WN={WN} WMITER={WMITER}"
                                            )
                                            dur = run_once(env, args.workdir)
                                            if dur is None:
                                                print("  -> failed (see run.sh output)")
                                                continue

                                            tested[cfg] = dur
                                            writer.writerow({
                                                "BM": BM,
                                                "BK": BK,
                                                "BN": BN,
                                                "TM": TM,
                                                "TN": TN,
                                                "WM": WM,
                                                "WN": WN,
                                                "WMITER": WMITER,
                                                "duration_ns": dur,
                                            })
                                            f_out.flush()
                                            if dur < best_time:
                                                best_time = dur
                                                best_cfg = cfg
                                            print(f"  -> duration {dur} ns")
        else:
            raise ValueError(f"Unknown kernel: {kernel}")

    if best_cfg:
        if kernel == "gemm6":
            print(
                f"Best: BM={best_cfg[0]} BK={best_cfg[1]} BN={best_cfg[2]} TM={best_cfg[3]} TN={best_cfg[4]} ({best_time} ns)"
            )
        else:
            print(
                "Best: BM={0} BK={1} BN={2} TM={3} TN={4} WM={5} WN={6} WMITER={7} ({8} ns)".format(
                    best_cfg[0],
                    best_cfg[1],
                    best_cfg[2],
                    best_cfg[3],
                    best_cfg[4],
                    best_cfg[5],
                    best_cfg[6],
                    best_cfg[7],
                    best_time,
                )
            )
    else:
        print("No valid configs were executed.")


if __name__ == "__main__":
    main()