# 可微 BEM 入流角方程高阶迭代快速求解器

**Differentiable High-Order Iterative Solver for the BEM Inflow-Angle Equation**

> 论文《气动翼型非线性叶素方程簇的高阶迭代快速求解及应用》(系统仿真学报, 2026, 作者 孙凯 / Sun Kai) 的配套代码与实验归档。
>
> **第三方来源声明**:本仓库代码为作者原创实现,遵循根目录 `LICENSE`(Apache-2.0)。残差实现与 [OpenFAST](https://github.com/OpenFAST/openfast)(Apache-2.0)的 `BEMTU_InductionWithResidual` 逐位一致以便交叉验证;实验采用 [NREL 5MW 参考风机](https://www.nrel.gov/)的公开几何、运行工况与翼型极曲线数据。外部参考数据/软件遵循各自上游许可证。

一句话:把风力机叶素动量理论(BEM)里那条含 `1/sinφ`、在 `φ→0` 附近病态的入流角超越方程,做成一个**可微、可批量、GPU 上千倍加速**的求解算子,并在真实 NREL 5MW 数据上与 OpenFAST 逐位对齐。

---

## 方法:三步可微求解算子

1. **物理热启动** — 用极轻的学习核(int8 + dp4a,`D=32`)从工况特征直接预测一个靠近真解的初值,把迭代步数从源头压下来。
2. **去奇异残差重构 + 高阶迭代** — 残差乘 `sinφ` 消掉 `1/sinφ` 奇异,裸 Newton/Halley 不再需要括号护栏(**无分支**);配合 Householder 高阶迭代(Newton / Halley / 护栏割线)与 **Smale α-认证**(阈值 `0.157671`)逐点分流,绝大多数样本走无护栏快路径。
3. **隐式微分梯度** — 由隐函数定理在解点直接给出 `∂φ*/∂θ`,反向代价与前向迭代步数无关,可嵌入端到端可微优化。

外加两把工程锁:**翼型极曲线 O(1) 等距查表**(替代二分,无分支+合并访存)与 **GPU 量化 df32**(double-single 双单精度补偿,零 fp64 又保精度)。方法为何"天生适合 SIMT"详见 [`docs/CUDA实现_底层技术与优化要点.md`](docs/CUDA实现_底层技术与优化要点.md)。

---

## 头条实测(RTX 5090,真实 OpenFAST 5MW 数据)

数据真实性:本文解 vs OpenFAST 入流角 φ 误差 **4.9e-7**;Cp 与 OpenFAST 一致到 ~1e-11。

| 场景 | 方法 | 单步耗时 | 相对基线 |
|---|---|---:|---|
| CPU 单核(57 解/步) | Brent(病态原残差) | 38.7 µs | 1.0× |
| CPU 单核(57 解/步) | **本文割线** | **33.2 µs** | **1.16× 快于 Brent** |
| CPU 单核 | Fortran OpenFAST 原版 | 521 µs | 本文快 ~16× |
| GPU 批量 N=3.34M | fp64 | — | **82×**(饱和) |
| GPU 批量 N=3.34M | **df32 量化** | — | **661×**(100% 精度 <1e-6) |
| GPU 批量 | fp32 | — | 快但病态,仅 24% 精度,**不可用** |

关键洞察:单机 57 解时 GPU 反比 CPU 慢 5×(线程填不满、延迟暴露),约 16 台跨临界反超;数量级提速靠**批量(场级 / IEC 工况集)+ df32 量化**,单机最优是在 CPU 上跑本文算子。完整数据见 [`results/RESULTS.txt`](results/RESULTS.txt)。

---

## 目录结构

```
code/     求解器与实验源码
  GPU (CUDA):  final_bem.cu        三档终测(T1 fp64 / T2 fp32 / T3 df32,共享 int8 热启动核)
               bem5mw{,T,_df}.cu   NREL 5MW 查表 BEMT(19 节点×3 叶片,fp64/fp32/df32)
               sim600{,_df}.cu     600 s 时域仿真(48000 步)
  CPU:         bem_cpu.f90         Fortran Brent(含 1/sinφ 病态原残差,对标 OpenFAST)
               cpu57.c / cpu57_base.c   C Brent vs 本文割线(57 解基准)
               cpu5mw.c / sim600_full.c CPU 5MW 与时域对照
  验证/数据:   verify5mw.c         收敛阶 + 隐式微分 vs 有限差分核对
               gen5mw.py           数据生成(与 openfast_python 逐位一致)
               exp2_driver.py      Cp/Ct 一致性 + 吞吐驱动
  绘图:        fig_*.py            论文图生成(含 *_cn 中文版)
results/  实验原始产物(RESULTS*.txt / *_result.json / exp2_*.log)
docs/     CUDA 实现要点.md + 方法讲解 HTML(中/英)
LICENSE   Apache-2.0
```

---

## 编译与复现

实验硬件为 **NVIDIA RTX 5090**(`sm_120`),CUDA 双精度/量化;CPU 基线用 gcc/gfortran。

```bash
# GPU 三档终测
nvcc -O3 -arch=sm_120 -use_fast_math code/final_bem.cu -o final_bem && ./final_bem

# GPU 真实 5MW 查表 BEMT
nvcc -O3 -arch=sm_120 -use_fast_math code/bem5mw.cu -o bem5mw && ./bem5mw

# CPU 基线(本文割线 vs Brent)
gcc -O3 code/cpu57.c -lm -o cpu57 && ./cpu57
gfortran -O3 code/bem_cpu.f90 -o bem_cpu && ./bem_cpu

# 数据生成(需 openfast_python 环境)
python code/gen5mw.py
```

> 其它架构把 `-arch=sm_120` 换成对应计算能力即可。df32 量化档在无原生 fp64 优势的消费级卡上收益最大。

---

## 引用

```bibtex
@article{sun2026bem,
  title   = {气动翼型非线性叶素方程簇的高阶迭代快速求解及应用},
  author  = {孙凯 (Sun, Kai)},
  journal = {系统仿真学报 (Journal of System Simulation)},
  year    = {2026}
}
```

亦见 [`CITATION.cff`](CITATION.cff)。

## 许可证

代码遵循 [Apache License 2.0](LICENSE)。第三方参考(OpenFAST、NREL 5MW 数据)遵循各自上游许可证,详见 [`NOTICE`](NOTICE)。

Copyright 2026 孙凯 (Sun Kai).
