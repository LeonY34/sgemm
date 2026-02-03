# GEMM KERNELS

## gemm0

官方库实现

```bash
=== Running ncu_fetcher to get crucial metrics ===
SM Throughput %          : 36.393422
DRAM Throughput %        : 77.259261
Achieved Occupancy %     : 92.236155
Registers / Thread       : 40
```

绕了一圈天塌了，这对吗？

## gemm1

朴素实现，C中的每一个元素都用一个线程计算

## gemm2

发现内存访问不对齐；为了使同一个warp中的线程尽可能访问连续的内存，将thread的编号顺序改为按列优先。

## gemm3

发现内存读取的消耗非常大，可以进一步优化：

每个thread会进行$K$次乘加运算，所以会读取$K$次，这样使非常浪费的，因为不同的thread完全可能用到同样的数据；

所以可以对$K$做tiling：把$K$分成多个大小为$BK$的块（$M$和$N$也是，块的大小$BK^2$刚好等于一个块中的线程数量），每次使用让一个块中的线程同时加载$A$和$B$的相应数据到shared memory中，然后让每个thread使用这些数据进行$BK$次乘加运算。

## gemm4

gemm3的方法中，每一个线程只会加载一个数据到shared memory中，也只计算$C$中的一个元素，这样的计算密度较低；

所以我们改变之前正方形tiling的构造，使用长方形的tiling方式：$M$和$N$的块大小分别为$BM$和$BN$，为了保持每个线程加载一个数据，有$BM * BK = BN * BK$，即$BM = BN$；

这样每个线程块就会计算$BM * BN$个$C$中的元素，所以每个thread都会计算$BM * BN / (BM * BK) = BM / BK$个元素，计算密度增加。

gemm4_2是让每个thread按列连续计算，理论上coalesce效果更好；gemm4是按行。但是实际表现没有太大差别，可能因为不会是$32$的整数倍。

## gemm5

gemm4方法中是每个thread计算连续的几个数，gemm5改成了每个thread计算一个tile（$TM$行，$TN$列），这样可以进一步提升计算密度。同时gemm5让每个thread加载多个数据到shared memory中。

## gemm6

gemm6在加载和储存数据时，使用了向量化的方法，进一步提升加载效率

## gemm7

在之前的blocktiling和threadtiling的中间夹一层warptiling，使得每个warp计算一个tile，从而提升shared memory的复用率（每个warp内的线程访问的数据更有可能是相同的）。

siboehm的实现（`sgemm_warp`）能够做到：

```bash
=== Running ncu_fetcher to get crucial metrics ===
SM Throughput %          : 65.505201
DRAM Throughput %        : 5.938136
Achieved Occupancy %     : 36.933396
Registers / Thread       : 96
```

但是`gemm7`只有

```bash
=== Running ncu_fetcher to get crucial metrics ===
SM Throughput %          : 53.268079
DRAM Throughput %        : 5.1094
Achieved Occupancy %     : 36.310681
Registers / Thread       : 96
```

进行了一下常数优化（把某些`const`换成`constexpr`，把`threadNum`换成`threadIdx.x`，把`blockX * blockY`计算的`numThreads`换成用常量计算等），效果出奇的好：

```bash
=== Running ncu_fetcher to get crucial metrics ===
SM Throughput %          : 67.909086
DRAM Throughput %        : 5.554023
Achieved Occupancy %     : 37.158453
Registers / Thread       : 96
```

经过细致研究，发现相对于其他优化，起主要作用的是把`blockX * blockY`计算的`numThreads`换成用常量计算，主要是`blockX`和`blockY`是运行时参数，比较呆（以后还是要尽量用编译期参数）。

`const`来修饰的参数如果是可以转化为编译期参数或者替代解决的，编译器应该会计算，但是像`blockDim.x * blockDim.y`这种竟然会变得比较慢，很奇怪。

总结，能不要用Dim就不用Dim。

> upd. 我发现了真相

```cpp
for (uint offsetA = 0; offsetA < BM; offsetA += rowsPerLoadA)
```

这个语句依赖于`rowsPerLoadA`的取值，如果它是常数，则可以编译期展开！

新总结：注意利用编译期常数，提升编译器优化质量！

