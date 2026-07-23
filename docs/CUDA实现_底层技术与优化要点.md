# BEM 求解器 CUDA 实现:底层技术与性能优化要点

> 从本目录 `final_bem.cu / bem5mw.cu / bem5mwT.cu / bem5mw_df.cu / sim600.cu` 及 CPU 基线
> `bem_cpu.f90 / cpu5mw.c / cpu57.c / verify5mw.c` 提炼。论文方法如何落到 GPU 的每一处细节。

## 0. 总纲:为什么这套算法"天生适合 SIMT"

论文方法不是"先有算法再硬塞 GPU",而是**每一步都按 SIMT 约束设计**。GPU 的命门是
warp divergence(束内 32 线程分支不一致就串行化)+ 访存不合并 + 中间数据进出显存。
对应四把锁:

1. **去奇异残差重构**(乘 sinφ)→ 消掉 1/sinφ,裸 Newton/Halley 不再需要括号护栏 → 无分支。
2. **定步数迭代**(Halley unroll 2 / 割线定上限)→ 全 batch 步数一致 → warp 不发散。
3. **O(1) 等距查表** → 翼型极曲线查找从"二分(O(log n)+分支)"变"直接定址" → 无分支 + 合并访存。
4. **α-认证逐点分流** → 绝大多数样本走无护栏快路径,极少数才回退 → divergence 概率→0。

一句话:**论文里的"无分支、定步数、O(1)"全是 GPU 性能语言,不是数学修辞。**

---

## 1. 无分支化(branch-free)——消除 warp divergence

### 1.1 去奇异让"裸迭代"可行
原始 OpenFAST 残差含 `1/sinφ`(见 `bem_cpu.f90` 的 `fres`:`s - c/s - co/l + d/(l*s)`),
φ→0 近奇异,裸 Newton 会发散,工程上只能用 Brent 括号法(大量数据相关分支)。
重构残差 `g = sinφ·f`(`final_bem.cu` 全程用 `g = ½(1-cos2φ) - C - sin2φ/(2λ) + D/λ`),
解析、导数有界 → 裸 Halley 直接收敛,**根上无 if**。

### 1.2 定步数 + #pragma unroll
```cuda
#pragma unroll
for (int it = 0; it < 2; ++it){   // Halley 固定 2 步,编译期完全展开
    float d = -2.f*g*gp*__frcp_rn(2.f*gp*gp - g*gpp);
    rot32(s2, c2, 2.f*d); p += d;
    ...
}
```
固定步数 = 全 batch 线程同节奏,无"有的样本多迭代几次"导致的 divergence。
展开后省循环判断、利于寄存器分配和指令级并行(ILP)。

### 1.3 护栏割线:把分支降到"偶发二分"
真实查表版(`bem5mw.cu` 的 `k_solve`)极曲线节点处不光滑、无解析导数,改用护栏割线:
```cuda
double x2 = (fabs(df)>1e-300) ? x1 - ff1*(x1-x0)/df : 0.5*(lo+hi);
if(!(x2>lo && x2<hi)) x2 = 0.5*(lo+hi);   // 越界才回退二分(罕见)
```
维护变号区间 `[lo,hi]` 作护栏,正常走割线(超线性≈1.6),只有越界才二分。
实测平均 9.3 次残差求值、最多 36(vs Brent 11.1/最多 14 且步步带分支)。

---

## 2. O(1) 等距查表——把"二分查找"变"直接定址"

翼型极曲线 Cl/Cd(α) 实验数据是非等距散点,逐元素二分查找 = O(log n) + 数据相关分支
+ 随机访存(warp 发散与非合并之源)。做法:**启动时一次性重采样到等距 α 网格**
(`gen5mw.py`:NG=7201 @ 0.05°),其后每次查表只需:
```cuda
double x = (ald - A0) * INVDA;   // INVDA = 1/Δα
int i = (int)x; i = i<0?0:(i>NG-2?NG-2:i);   // 钳位(无分支风格)
double f = x - i;
return g[i] + (g[i+1]-g[i]) * f;   // 线性插值
```
含分支的 O(log n) → 无分支 O(1) 定址插值,访存规整可合并。**同时惠及 CPU(免分支预测
失败)与 GPU(消除发散)**——这是"一次性内存换时间"的典范预处理。

---

## 3. 算子融合(单 GPU 物理核)——中间量不落显存

借 FlashAttention 的"算子融合"思想:热启动 + 迭代 + 梯度三层全在**一个 kernel、寄存器内**
完成,中间量绝不写回 global memory(论文的"物理核")。配合 **grid-stride loop**:
```cuda
for (long i = blockIdx.x*(long)blockDim.x + threadIdx.x; i < N;
     i += (long)gridDim.x*blockDim.x){ ... }
```
好处:① 一次 launch 处理任意 N(GRID 固定 4096/8192,不随 N 涨);② 同一线程复用寄存器
处理多个样本,提高 ILP、摊薄启动开销;③ 注意 `(long)` 强转防大 N 整型溢出。

---

## 4. 混合精度 / 量化三档——绕开消费级 GPU fp64 仅 1/64 的劣势

核心洞察:**迭代会逐步吸收初值/中间步误差,只有"决定收敛点的末级残差"需要高精度。**
据此设三档(`final_bem.cu` 的 `k_T1/k_T2/k_T3`):

### 4.1 T1 精确档:fp32 起步 + fp64 末级抛光
fp32 Halley 算出接近解的 p,再转 fp64 做一步 Halley + 末级割线抛光。
fp64 倒数不用昂贵的 `/`,而用**牛顿迭代倒数** `fast_rcp64`:
```cuda
double r = (double)__frcp_rn((float)x);   // fp32 倒数当种子
r = r*(2.0 - x*r); r = r*(2.0 - x*r);     // 两步牛顿 → fp64 精度
```

### 4.2 T2 量化档:全 fp32 + 旋转抛光(rot32)
关键技巧:迭代里 φ 变化量 d 很小,**用旋转公式增量更新 sin/cos,而非重新调 sincos**:
```cuda
__device__ void rot32(float& s2, float& c2, float t2){  // t2 = 2*d (小量)
    float q = t2*t2;
    float sd = t2*(1.f - q/6.f), cd = 1.f - q*0.5f + q*q/24.f;  // sin/cos 泰勒
    float sn = s2*cd + c2*sd, cn = c2*cd - s2*sd;  // 角度和公式旋转
    s2 = sn; c2 = cn;
}
```
省掉每步重算超越函数。坑:**全 fp32 在诱导因子病态坎处会塌**,实测根<1e-6 只 24~68%,
**不可用**——这正是需要 df32 的原因。

### 4.3 T3 df32 双单精度(double-single,零 fp64)
用两个 fp32 拼出近 fp64 精度(`struct df{float h,l;}`),核心是无误差变换:
```cuda
two_sum(a,b):  s=a+b; bb=s-a; e=(a-(s-bb))+(b-bb);   // 和的舍入误差进 e
two_prod(a,b): p=a*b; e=fmaf(a,b,-p);                // 积的舍入误差(靠 FMA)
```
在此之上实现 `df_add/df_mul/df_div/df_sqrt` 和 **df 泰勒 sin/cos**(区间小、无需约减)。
φ 链路(sin/cos、感应因子、残差差)走 df,翼型查表/叶尖损失走 fp32(网格本就 ~1e-7 地板)。
效果:**精度对齐 fp64(根<1e-9 达 100%),吞吐却接近 fp32**,绕开消费级 GPU fp64 算力劣势。

### 4.4 锚点查表 + δ 展开(T3 进一步加速)
预存 NA=256 个等距锚点的 (φ, sin2φ, cos2φ) 的 df 值,迭代时只在锚点邻域用小量 δ 展开旋转,
进一步减少 df 三角函数的开销。锚点表放 `__constant__` 并在 kernel 入口搬进 shared memory。

---

## 5. int8 + dp4a 热启动——把"线性读出"做到硬件极致

论文热启动 `φ0 = wᵀψ(θ)`(7 维特征点积)。`final_bem.cu` 把它量化成 int8 dp4a:
```cuda
__device__ float warmstart(int2 xq){   // xq: 7 维特征打包成 8×int8
    float acc = 0.f;
    for (int k = 0; k < DF; ++k){   // DF=32 个核
        int s = __dp4a(xq.x, cWq[k].x, 0);   // 4 路 int8 点积累加(一条指令)
        s = __dp4a(xq.y, cWq[k].y, s);
        acc = fmaf(cV[k], __cosf(fmaf((float)s, cSXW, cB[k])), acc);
    }
    return acc * 0.25f;
}
```
- 量化标度:`sx = max|特征|/127`、`sw = max|权重|/127`(per-tensor 对称量化)。
- `__dp4a` = 4×int8 → int32 点积融合,一条指令顶 4 次乘加,吞吐远高于 fp32。
- 热启动误差只需 ~1e-3(后续高阶迭代吸收),所以 int8 足够。

---

## 6. 内存层级的正确使用

- **`__constant__`**:只读小数据(叶片几何 `c_r/c_tw/c_ch/c_af`、量化权重 `cWq/cB/cV`、
  锚点表 `aP_h...`)。所有线程读同一地址走 constant cache 广播,零 bank 冲突。
- **shared memory**:T3 入口把 6×NA 锚点表搬进 `extern __shared__`,`__syncthreads()` 后
  block 内复用,避免反复读 constant/global。
- **合并访存**:输入按样本连续布局(`Xq[i]`、`C[i]`),线程 i 取 a[i] 天然合并。
- **寄存器驻留**:整条求解链路中间量全在寄存器,警惕寄存器溢出(spill 到 local memory 即 HBM)。

---

## 7. 计时与正确性方法论(科研复现该这么测)

`final_bem.cu` 的 main 是一套可直接复用的 GPU 实验骨架:

- **计时**:`cudaEvent` 记录,**先预热一次**再测,`REPS=20` 取均值±方差+min/max
  (排除首次 launch 的 JIT/上下文开销)。换算 ns/样本、亿/s。
- **正确率多阈值**:vs 主机 fp64 参考根(从标签 Newton 精化 8 步),统计 <1e-6/1e-9/1e-12 占比。
- **确定性**:跑两遍逐位比对(`xv2[i]!=xv[i]` 即非确定),证明"运行间逐位一致"。
- **梯度校验**:GPU 输出的 `1/g'` vs 主机 fp64 解析梯度,相对误差多阈值;`verify5mw.c` 里
  还用"整体重解中心差分"独立校核隐式微分(`dφ/dV = -R_V/R_φ`)。
- **双卡聚合**:`cudaSetDevice(0/1)` 各持一半数据,各 launch 各 `cudaDeviceSynchronize`,
  以 dev0 的 event 包住两卡聚合计时。注意双卡只 ~1.9× 单卡(核短、启动同步占比升)。

---

## 8. 公平对照基线(CPU 侧)

- `bem_cpu.f90`:Fortran zbrent(Numerical Recipes 结构),**故意用原始病态残差**(含 1/sin),
  串行 + OpenMP 两版计时,统计 Brent 函数求值次数(均值/最多)——量化"变步数+分支"代价。
- `cpu5mw.c / cpu57.c`:C 版 zbrent vs 本文割线,**同残差、同数据**,只换求解策略,保证公平;
  `cpu57.c` 用真实 OpenFAST 5MW 单机一步 57 节点纯计算时间对比。
- 公平性铁律:对照只允许变"求解策略"这一个变量,残差/数据/精度全一致。

---

## 9. 性能经验与坑(实测结论,见 RESULTS*.txt)

- **小规模 GPU 没用**:单机 57 解填不满 GPU,延迟暴露,GPU 比 CPU 慢 ~5×;~16 台跨临界;
  场级/工况集(每步 10³~10⁴ 解)才有数量级优势。**单机最优 = CPU 上跑本文割线(33µs,1.16×Brent)。**
- **数量级提速靠 批量 + df32 量化**:真实查表 N=3.99e6,fp64 单/双卡 81×/165×,
  df32 1003×/2017×(97% 精度);fp32 病态不可用。
- **量化的价值是"精度不变下换速度"**:df32 饱和吞吐 ≈ fp64 的 8 倍且 100% 精度;
  不是"以精度换吞吐"。
- **判优别只看一个数**:速度、根正确率(多阈值)、梯度精度、确定性、α认证率要一起看。

---

## 10. 可迁移到其它工作的范式(对 DCU/HIP 同样成立)

- 任何"含近奇异项的迭代求解"都可套:去奇异重构 → 裸高阶迭代 → 定步无分支 → α认证分流。
- double-single(df32)是消费级/国产卡 fp64 弱时的通用利器(DCU 同理),核心是 two_sum/two_prod。
- int8+dp4a 思路可推广到任何"低精度够用的预测/热启动"环节。
- 旋转抛光(增量更新三角函数)适用于任何"自变量小步变化 + 反复算 sin/cos"的迭代。
- 计时/确定性/多阈值正确率这套实验骨架,是所有 GPU kernel 论文级复现的标准动作。

> 配套课程知识见 `..\..\..\高性能计算课程\_知识库总结.md`(GPU/CUDA、FlashAttention、CUTLASS 等)。
