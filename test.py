

if __name__ == "__main__":
    x = 4096 * 4096 * 4096 * 2 + 4096 * 4096
    G = 1024 * 1024 * 1024
    time1 = 144556322 * 1e-9 # 144,531,107
    time2 = 22902371 * 1e-9 # 22,919,291
    time3 = 14644664 * 1e-9 # 14,644,664
    time4 = 22035956 * 1e-9 # 22,035,956(gemm_4 the first one, 128, 8)
    time5 = 10135768 * 1e-9 # 10,135,768(gemm_4 the first one, 64, 8)
    time6 = 6466232 * 1e-9 # 6,466,232(gemm_4 the first one, 32, 8)
    time7 = 9434003 * 1e-9 # 9,434,003(gemm_4 the first one, 16, 8)
    time8 = 7244885 * 1e-9 # 7,244,885(gemm_4 the first one, 64, 16)
    time9 = 7240693 * 1e-9 # 7,240,693(gemm_4 the first one, 32, 16)
    time10 = 4877904 * 1e-9 # 4,877,904(gemm_4 the second one, 64, 8)
    time11 = 4937163 * 1e-9 # 4,937,163(gemm_4 the second one, 128, 8)
    time12 = 6754137 * 1e-9 # 6,754,137(gemm_4 the second one, 64, 16)
    time13 = 6017896 * 1e-9 # 6,017,896(gemm_4 the second one, 32, 8)
    time14 = 14700639 * 1e-9 # 14,700,639(gemm_4 the second one, 32, 32)
    time15 = 14670702 * 1e-9 # 14,670,702(gemm_4 the first one, 32, 32) // why???
    time16 = 3797551 * 1e-9 # 3,797,551(gemm_5_1, 64, 8, 64)
    time17 = 3479890 * 1e-9 # 3,479,890(gemm_5_1, 128, 16, 128)
    time18 = 4290527 * 1e-9 # 4,290,527(gemm_5_2, 64, 8, 64) which is the author's implementation
    time19 = 3565864 * 1e-9 # 3,565,864(gemm_5_1, 64, 8, 64, fast B load)
    
    time20 = 7215080 * 1e-9 # 7,215,080(gemm_5_1, the second trial, but even worse, 128, 128, 8, 8, 8)
    time21 = 7104949 * 1e-9 # 7,104,949(gemm_5_2, the second trial(author), but even worse, 128, 128, 8, 8, 8)
    time22 = 3503128 * 1e-9 # 3,503,128(gemm_5_2, author's trial, 1d version, 128, 128, 8, 8, 8)
    time23 = 3458135 * 1e-9 # 3,458,135(gemm_5_2, purely author's version, 128, 128, 8, 8, 8)
    time24 = 3717807 * 1e-9 # 3,717,807(gemm_5_1, my implementation with 1d blocks, 128, 128, 8, 8, 8)
    time25 = 3098673 * 1e-9 # 3,098,673(gemm_5_origin, my first implementation with 1d blocks, 64, 64, 8)
    time26 = 3120491 * 1e-9 # 3,120,491(gemm_5_1, my implementation with 1d blocks, 64, 64, 8, 8, 8)
    
    time27 = 3028654 * 1e-9 # 3,028,654(gemm_6, vectorization, 128, 128, 8, 8, 8)
    time28 = 2942454 * 1e-9 # 2,942,454(gemm_6, vectorization, 64, 64, 8, 8, 8)
    time29 = 2978040 * 1e-9 # 2,978,040(gemm_6, vectorization(author), 32, 32, 8, 8, 8)
    time30 = 3156824 * 1e-9 # 3,156,824(gemm_6, vectorization, 64, 64, 16, 8, 8)
    time31 = 2930202 * 1e-9 # 2,930,202(gemm_6, vectorization, 128, 128, 16, 8, 8)
    time32 = 2963289 * 1e-9 # 2,963,289(gemm_6, vectorization, with old writing, 64, 64, 8, 8, 8)
    # 以上都是BM, BN, BK, TM, TN
    # 以下是BM, BK, BN, TM, TN
    time33 = 2542133 * 1e-9 # 2,542,133(gemm_6(auto_tuned), 64, 8, 128, 16, 4)
    time_official = 2008727 * 1e-9 # 2,008,727
    
    
    print(f"GFLOPS official: {x / time_official / G:.2f}")
    print(f"GFLOPS1: {x / time1 / G:.2f}, performance ratio: {time_official / time1 * 100:.2f}%")
    print(f"GFLOPS2: {x / time2 / G:.2f}, performance ratio: {time_official / time2 * 100:.2f}%")
    print(f"GFLOPS3: {x / time3 / G:.2f}, performance ratio: {time_official / time3 * 100:.2f}%")
    print(f"GFLOPS4: {x / time4 / G:.2f}, performance ratio: {time_official / time4 * 100:.2f}%")
    print(f"GFLOPS5: {x / time5 / G:.2f}, performance ratio: {time_official / time5 * 100:.2f}%")
    print(f"GFLOPS6: {x / time6 / G:.2f}, performance ratio: {time_official / time6 * 100:.2f}%")
    print(f"GFLOPS7: {x / time7 / G:.2f}, performance ratio: {time_official / time7 * 100:.2f}%")
    print(f"GFLOPS8: {x / time8 / G:.2f}, performance ratio: {time_official / time8 * 100:.2f}%")
    print(f"GFLOPS9: {x / time9 / G:.2f}, performance ratio: {time_official / time9 * 100:.2f}%")
    print(f"GFLOPS10: {x / time10 / G:.2f}, performance ratio: {time_official / time10 * 100:.2f}%")
    print(f"GFLOPS11: {x / time11 / G:.2f}, performance ratio: {time_official / time11 * 100:.2f}%")
    print(f"GFLOPS12: {x / time12 / G:.2f}, performance ratio: {time_official / time12 * 100:.2f}%")
    print(f"GFLOPS13: {x / time13 / G:.2f}, performance ratio: {time_official / time13 * 100:.2f}%")
    print(f"GFLOPS14: {x / time14 / G:.2f}, performance ratio: {time_official / time14 * 100:.2f}%")
    print(f"GFLOPS15: {x / time15 / G:.2f}, performance ratio: {time_official / time15 * 100:.2f}%")
    print(f"GFLOPS16: {x / time16 / G:.2f}, performance ratio: {time_official / time16 * 100:.2f}%")
    print(f"GFLOPS17: {x / time17 / G:.2f}, performance ratio: {time_official / time17 * 100:.2f}%")
    print(f"GFLOPS18: {x / time18 / G:.2f}, performance ratio: {time_official / time18 * 100:.2f}%")
    print(f"GFLOPS19: {x / time19 / G:.2f}, performance ratio: {time_official / time19 * 100:.2f}%")
    print(f"GFLOPS20: {x / time20 / G:.2f}, performance ratio: {time_official / time20 * 100:.2f}%")
    print(f"GFLOPS21: {x / time21 / G:.2f}, performance ratio: {time_official / time21 * 100:.2f}%")
    print(f"GFLOPS22: {x / time22 / G:.2f}, performance ratio: {time_official / time22 * 100:.2f}%")
    print(f"GFLOPS23: {x / time23 / G:.2f}, performance ratio: {time_official / time23 * 100:.2f}%")
    print(f"GFLOPS24: {x / time24 / G:.2f}, performance ratio: {time_official / time24 * 100:.2f}%")
    print(f"GFLOPS25: {x / time25 / G:.2f}, performance ratio: {time_official / time25 * 100:.2f}%")
    print(f"GFLOPS26: {x / time26 / G:.2f}, performance ratio: {time_official / time26 * 100:.2f}%")
    print(f"GFLOPS27: {x / time27 / G:.2f}, performance ratio: {time_official / time27 * 100:.2f}%")
    print(f"GFLOPS28: {x / time28 / G:.2f}, performance ratio: {time_official / time28 * 100:.2f}%")
    print(f"GFLOPS29: {x / time29 / G:.2f}, performance ratio: {time_official / time29 * 100:.2f}%")
    print(f"GFLOPS30: {x / time30 / G:.2f}, performance ratio: {time_official / time30 * 100:.2f}%")
    print(f"GFLOPS31: {x / time31 / G:.2f}, performance ratio: {time_official / time31 * 100:.2f}%")
    print(f"GFLOPS32: {x / time32 / G:.2f}, performance ratio: {time_official / time32 * 100:.2f}%")
    print(f"GFLOPS33: {x / time33 / G:.2f}, performance ratio: {time_official / time33 * 100:.2f}%")
    
    print(f"shared memory size: {48 * 1024} bytes")
    print(f"32 * 32 * 4 * 3 = {32 * 32 * 4 * 3} bytes per block")