import os
import pandas as pd

if __name__ == "__main__":
    df = pd.read_csv("results/summary_gemm_6_2.csv")
    df['BM/TM'] = df['BM'] // df['TM']
    df['BN/TN'] = df['BN'] // df['TN']
    df['numThreads'] = df['BM/TM'] * df['BN/TN']
    df['numLoadsA'] = (df['BK'] * df['BM']) // df['numThreads']
    df['numLoadsB'] = (df['BK'] * df['BN']) // df['numThreads']
    df = df[['BM', 'BK', 'BN', 'TM', 'TN', 'Time(ns)', 'BM/TM', 'BN/TN', 'numThreads', 'numLoadsA', 'numLoadsB']]
    df.sort_values(by='Time(ns)', inplace=True)
    print(df)
    df.to_csv("results/processed_summary_gemm_6.csv", index=False)
    print("Processed summary saved to results/processed_summary_gemm_6.csv")
    print("Run completed successfully")
    