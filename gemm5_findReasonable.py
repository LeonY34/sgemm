def gemm5pd(MM, MN, MK, BM, BN, BK, TM, TN):
    # assert(MM % BM == 0);
    # assert(MN % BN == 0);
    # assert(MK % BK == 0);
    # assert(BM % TM == 0);
    # assert(BN % TN == 0);
    # const uint blockX = BM / TM;
    # const uint blockY = BN / TN;
    # assert((BM * BK) % (blockX * blockY) == 0);
    # assert((BN * BK) % (blockX * blockY) == 0);
    # assert(blockX * blockY % BN == 0);
    # assert(blockX * blockY % BK == 0);
    if MM % BM != 0:
        return False
    if MN % BN != 0:
        return False
    if MK % BK != 0:
        return False
    if BM % TM != 0:
        return False
    if BN % TN != 0:
        return False
    blockX = BM // TM
    blockY = BN // TN
    if (BM * BK) % (blockX * blockY) != 0:
        return False
    if (BN * BK) % (blockX * blockY) != 0:
        return False
    if (blockX * blockY) % BN != 0:
        return False
    if (blockX * blockY) % BK != 0:
        return False
    if (blockX * blockY) > 1024:
        return False
    return True

if __name__ == "__main__":
    ls = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    MM = 4096
    MN = 4096
    MK = 4096
    goods = []
    for BM in ls:
        for BN in ls:
            for BK in ls:
                for TM in ls:
                    for TN in ls:
                        if gemm5pd(MM, MN, MK, BM, BN, BK, TM, TN):
                            print(f"Valid config: BM={BM}, BN={BN}, BK={BK}, TM={TM}, TN={TN}")
                            goods.append((BM, BN, BK, TM, TN))
    print(f"Total valid configs: {len(goods)}")