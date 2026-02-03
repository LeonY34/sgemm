import os
import pandas as pd

def calc_gemm7(df: pd.DataFrame) -> pd.DataFrame:
    # WNITER = WM * WN / (TM * TN * WMITER * WARPSIZE)
    # WARPSIZE is assumed to be 32
    WARPSIZE = 32
    df['WNITER'] = (df['WM'] * df['WN']) // (df['TM'] * df['TN'] * df['WMITER'] * WARPSIZE)
    return df

def sort_configs(dirname: str, filename: str, sort_keys: list):
    if not os.path.exists(f"{dirname}/{filename}.csv"):
        raise FileNotFoundError(f"{dirname}/{filename}.csv does not exist.")

    df = pd.read_csv(os.path.join(dirname, f"{filename}.csv"))
    df_sorted = df.sort_values(by=sort_keys)
    
    # 自动计算新的一列
    df_sorted = calc_gemm7(df_sorted)
    print("added WNITER column based on existing columns.")
    
    df_sorted.to_csv(f"{dirname}/{filename}_sorted.csv", index=False)
    print(f"Sorted {filename} by {sort_keys}")

if __name__ == "__main__":
    
    kernel = "gemm7"
    filename = f"{kernel}_summary"
    dirname = "results"
    
    sort_keys = ["duration_ns"]
    
    sort_configs(dirname, filename, sort_keys)