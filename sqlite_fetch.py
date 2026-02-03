import sqlite3
import pandas as pd
from typing import Optional


def fetch_kernel_durations(db_path: str = "report.sqlite") -> pd.DataFrame:
    """Return kernel timeline from Nsight Systems export (CUPTI table)."""
    conn = sqlite3.connect(db_path)
    query = """
    SELECT 
        demangledName AS kernel_name,
        start,
        end,
        (end - start) AS duration_ns,
        streamId
    FROM CUPTI_ACTIVITY_KIND_KERNEL
    ORDER BY start;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def first_duration_ns(db_path: str = "report.sqlite") -> Optional[int]:
    df = fetch_kernel_durations(db_path)
    if df.empty:
        return None
    return int(df["duration_ns"].sum())  # total duration of all kernels


if __name__ == "__main__":
    dur = first_duration_ns()
    if dur is None:
        print("No kernel records found.")
    else:
        print(f"Kernel duration: {dur} ns")