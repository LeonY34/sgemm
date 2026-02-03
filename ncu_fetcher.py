import pandas as pd

df = pd.read_csv("gemm_profile.csv")


def _to_number(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        value = value.replace(",", "").strip()
        if value == "" or value.lower() in {"nan", "no data"}:
            return None
    return pd.to_numeric(value, errors="coerce")


def _get_wide(df_wide, names):
    if not isinstance(names, (list, tuple)):
        names = [names]
    data_rows = df_wide[df_wide["ID"].notna() & (df_wide["ID"].astype(str).str.len() > 0)]
    if data_rows.empty:
        return None
    row = data_rows.iloc[0]
    for name in names:
        if name in row.index:
            return _to_number(row[name])
    return None


def _get_long(df_long, name):
    row = df_long[df_long["Metric Name"] == name]
    if row.empty:
        return None
    return _to_number(row["Metric Value"].values[0])


def get(name_or_names):
    if "Metric Name" in df.columns and "Metric Value" in df.columns:
        if isinstance(name_or_names, (list, tuple)):
            for n in name_or_names:
                value = _get_long(df, n)
                if value is not None:
                    return value
            return None
        return _get_long(df, name_or_names)
    return _get_wide(df, name_or_names)


metrics = {
    "SM Throughput %": [
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    ],
    "DRAM Throughput %": [
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
        "pmsampling:dram__throughput.avg.pct_of_peak_sustained_elapsed",
    ],
    "Achieved Occupancy %": [
        "sm__warps_active.avg.pct_of_peak_sustained_active",
    ],
    "Registers / Thread": [
        "launch__registers_per_thread",
    ],
}

for k, v in metrics.items():
    print(f"{k:25s}: {get(v)}")
