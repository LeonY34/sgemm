import os
import pandas as pd

if __name__ == "__main__":
    best_time = float('inf')
    best_config = None
    filenames = os.listdir("results")
    # print(filenames)
    with open("results/summary_gemm_6", "w") as summary_file:
        summary_file.write("BM,BK,BN,TM,TN,Time(ns)\n")
        for filename in filenames:
            temp = filename.split("_")[1:]
            temp[-1] = temp[-1].split(".")[0]
            config = tuple(map(int, temp))
            with open(os.path.join("results", filename), "r") as f:
                time = float(f.read().strip())
                if time < best_time:
                    best_time = time
                    best_config = config
            summary_file.write(f"{config[0]},{config[1]},{config[2]},{config[3]},{config[4]},{time}\n")
        
    print("Best config:", best_config, "with time:", best_time)