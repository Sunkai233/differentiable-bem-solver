// 终测 A：BEM 三档完整实验 — 真实并行时间(20次重复±方差/双卡) + 稳定性(确定性) + 正确率(多阈值)
//   三档共享同一 int8+dp4a 热启动(D=32 学习核)，只比求解段精度策略：
//   T1 精确档(fp64 末级) | T2 量化档(全 fp32) | T3 df32 锚点档(零 fp64)
// 编译: nvcc -O3 -arch=sm_120 -use_fast_math final_bem.cu -o final_bem
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>

#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA错误 %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)

constexpr int DF = 32, NA = 256;
constexpr float PHI_MIN = -1.62f, PHI_MAX = 0.05f;
__constant__ float cB[DF], cV[DF], cMU[8], cSD[8];
__constant__ int2  cWq[DF];
__constant__ float cSXW;
__constant__ float aP_h[NA], aP_l[NA], aS_h[NA], aS_l[NA], aC_h[NA], aC_l[NA];

// ---------- 共享: int8 dp4a 热启动 ----------
__device__ __forceinline__ float warmstart(int2 xq){
  float acc = 0.f;
  for (int k = 0; k < DF; ++k){
    int s = __dp4a(xq.x, cWq[k].x, 0); s = __dp4a(xq.y, cWq[k].y, s);
    acc = fmaf(cV[k], __cosf(fmaf((float)s, cSXW, cB[k])), acc);
  }
  return acc * 0.25f;   // sqrt(2/32)
}
__device__ __forceinline__ unsigned char cert32(float p, float Cf, float Df, float lf){
  float s2, c2; __sincosf(2.f*p, &s2, &c2);
  float g = 0.5f*(1.f-c2) - Cf - s2/(2.f*lf) + Df/lf;
  float gp = s2 - c2/lf, gpp = 2.f*(c2 + s2/lf);
  float beta = fabsf(g/gp);
  float gam = fmaxf(fabsf(gpp/(2.f*gp)), sqrtf(2.f/3.f));
  return beta*gam < 0.157671f;
}
__device__ __forceinline__ double fast_rcp64(double x){
  double r = (double)__frcp_rn((float)x);
  r = r*(2.0 - x*r); r = r*(2.0 - x*r); return r;
}
// ---------- T1 精确档: fp32 Halley → fp64 Halley+旋转抛光 ----------
__global__ void k_T1(const int2* __restrict__ Xq, const double* __restrict__ C,
                     const double* __restrict__ D, const double* __restrict__ L,
                     double* __restrict__ phi, double* __restrict__ grad,
                     unsigned char* __restrict__ cert, long N){
  for (long i = blockIdx.x*(long)blockDim.x + threadIdx.x; i < N; i += (long)gridDim.x*blockDim.x){
    float p0 = warmstart(Xq[i]);
    double Cd = C[i], Dd = D[i], lam = L[i];
    const float Cf = (float)Cd, Dfp = (float)Dd, lf = (float)lam;
    cert[i] = cert32(p0, Cf, Dfp, lf);
    float s2f, c2f; __sincosf(2.f*p0, &s2f, &c2f);
    float gf = 0.5f*(1.f-c2f) - Cf - s2f/(2.f*lf) + Dfp/lf;
    float gpf = s2f - c2f/lf, gppf = 2.f*(c2f + s2f/lf);
    double p = (double)(p0 - 2.f*gf*gpf/(2.f*gpf*gpf - gf*gppf));
    const double rl = fast_rcp64(lam);
    double s2, c2; sincos(2.0*p, &s2, &c2);
    double g = 0.5*(1.0-c2) - Cd + (Dd - 0.5*s2)*rl;
    double gp = s2 - c2*rl, gpp = 2.0*(c2 + s2*rl);
    double d1 = -2.0*g*gp*fast_rcp64(2.0*gp*gp - g*gpp);
    { double t2 = 2.0*d1, q = t2*t2;
      double sd = t2*(1.0 - q/6.0), cd = 1.0 - q*0.5 + q*q/24.0;
      double sn = s2*cd + c2*sd, cn = c2*cd - s2*sd; s2 = sn; c2 = cn; }
    p += d1;
    double gb = 0.5*(1.0-c2) - Cd + (Dd - 0.5*s2)*rl;
    double rgp = fast_rcp64(s2 - c2*rl);
    phi[i] = p - gb*rgp; grad[i] = rgp;
  }
}
// ---------- T2 量化档: 全 fp32 ----------
__device__ __forceinline__ void rot32(float& s2, float& c2, float t2){
  float q = t2*t2;
  float sd = t2*(1.f - q*(1.f/6.f)), cd = 1.f - q*0.5f + q*q*(1.f/24.f);
  float sn = s2*cd + c2*sd, cn = c2*cd - s2*sd; s2 = sn; c2 = cn;
}
__global__ void k_T2(const int2* __restrict__ Xq, const float* __restrict__ C,
                     const float* __restrict__ D, const float* __restrict__ L,
                     float* __restrict__ phi, float* __restrict__ grad,
                     unsigned char* __restrict__ cert, long N){
  for (long i = blockIdx.x*(long)blockDim.x + threadIdx.x; i < N; i += (long)gridDim.x*blockDim.x){
    float p = warmstart(Xq[i]);
    float Cf = C[i], Dfp = D[i], lf = L[i];
    cert[i] = cert32(p, Cf, Dfp, lf);
    const float rl = __frcp_rn(lf);
    float s2, c2; __sincosf(2.f*p, &s2, &c2);
    float g = 0.5f*(1.f-c2) - Cf + (Dfp - 0.5f*s2)*rl;
    float gp = s2 - c2*rl, gpp = 2.f*(c2 + s2*rl);
    #pragma unroll
    for (int it = 0; it < 2; ++it){
      float d = -2.f*g*gp*__frcp_rn(2.f*gp*gp - g*gpp);
      rot32(s2, c2, 2.f*d); p += d;
      g = 0.5f*(1.f-c2) - Cf + (Dfp - 0.5f*s2)*rl;
      gp = s2 - c2*rl; gpp = 2.f*(c2 + s2*rl);
    }
    float rgp = __frcp_rn(gp);
    phi[i] = p - g*rgp; grad[i] = rgp;
  }
}
// ---------- T3 df32 锚点档 ----------
struct df { float h, l; };
__device__ __forceinline__ df two_sum(float a, float b){
  float s = __fadd_rn(a, b), bb = __fsub_rn(s, a);
  return { s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb)) };
}
__device__ __forceinline__ df dfadd(df a, df b){
  df s = two_sum(a.h, b.h);
  s.l = __fadd_rn(s.l, __fadd_rn(a.l, b.l));
  float h = __fadd_rn(s.h, s.l);
  return { h, __fadd_rn(s.l, __fsub_rn(s.h, h)) };
}
__device__ __forceinline__ df dfmul(df a, df b){
  float p = __fmul_rn(a.h, b.h);
  float e = __fmaf_rn(a.h, b.h, -p);
  e = __fmaf_rn(a.h, b.l, e); e = __fmaf_rn(a.l, b.h, e);
  float h = __fadd_rn(p, e);
  return { h, __fadd_rn(e, __fsub_rn(p, h)) };
}
__device__ __forceinline__ df dfmulf(df a, float b){
  float p = __fmul_rn(a.h, b);
  float e = __fmaf_rn(a.h, b, -p); e = __fmaf_rn(a.l, b, e);
  float h = __fadd_rn(p, e);
  return { h, __fadd_rn(e, __fsub_rn(p, h)) };
}
__device__ __forceinline__ df dfneg(df a){ return { -a.h, -a.l }; }
__global__ void k_T3(const int2* __restrict__ Xq,
                     const float* __restrict__ Ch, const float* __restrict__ Cl,
                     const float* __restrict__ Dh, const float* __restrict__ Dl,
                     const float* __restrict__ Rh, const float* __restrict__ Rl,
                     float* __restrict__ ph, float* __restrict__ pl,
                     float* __restrict__ grad, unsigned char* __restrict__ cert, long N){
  extern __shared__ float sm[];
  for (int j = threadIdx.x; j < 6*NA; j += blockDim.x){
    const float* src[6] = { aP_h, aP_l, aS_h, aS_l, aC_h, aC_l };
    sm[j] = src[j/NA][j%NA];
  }
  __syncthreads();
  float *sPh = sm, *sPl = sm+NA, *sSh = sm+2*NA, *sSl = sm+3*NA, *sCh = sm+4*NA, *sCl2 = sm+5*NA;
  for (long i = blockIdx.x*(long)blockDim.x + threadIdx.x; i < N; i += (long)gridDim.x*blockDim.x){
    float p0 = warmstart(Xq[i]);
    df C = { Ch[i], Cl[i] }, Dd = { Dh[i], Dl[i] }, rlam = { Rh[i], Rl[i] };
    float Cf = C.h, Dfp = Dd.h, lf = 1.f/rlam.h;
    cert[i] = cert32(p0, Cf, Dfp, lf);
    float s2f, c2f; __sincosf(2.f*p0, &s2f, &c2f);
    float gf = 0.5f*(1.f-c2f) - Cf - s2f/(2.f*lf) + Dfp/lf;
    float gpf = s2f - c2f/lf, gppf = 2.f*(c2f + s2f/lf);
    float p1 = p0 - 2.f*gf*gpf/(2.f*gpf*gpf - gf*gppf);
    int k = (int)lrintf((p1 - PHI_MIN) * (NA-1) / (PHI_MAX - PHI_MIN));
    k = max(0, min(NA-1, k));
    df phiA = { sPh[k], sPl[k] }, sA = { sSh[k], sSl[k] }, cA = { sCh[k], sCl2[k] };
    df delta = two_sum(p1, -sPh[k]);
    float rgp = 0.f;
    #pragma unroll
    for (int it = 0; it < 2; ++it){
      df t = dfmulf(delta, 2.f);
      df t2 = dfmul(t, t);
      df sd = dfmul(t, dfadd({1.f,0.f}, dfmul(t2, dfadd({-1.f/6.f,0.f}, dfmulf(t2, 1.f/120.f)))));
      df cd = dfadd({1.f,0.f}, dfmul(t2, dfadd({-0.5f,0.f}, dfmulf(t2, 1.f/24.f))));
      df s2 = dfadd(dfmul(sA, cd), dfmul(cA, sd));
      df c2 = dfadd(dfmul(cA, cd), dfneg(dfmul(sA, sd)));
      df g = dfadd(dfadd({0.5f,0.f}, dfmulf(c2, -0.5f)), dfneg(C));
      g = dfadd(g, dfmul(dfadd(Dd, dfmulf(s2, -0.5f)), rlam));
      float gp = __fmaf_rn(-c2.h, rlam.h, s2.h);
      delta = dfadd(delta, { -(g.h + g.l)/gp, 0.f });
      rgp = 1.f/gp;
    }
    df phi = dfadd(phiA, delta);
    ph[i] = phi.h; pl[i] = phi.l; grad[i] = rgp;
  }
}

// ---------- host ----------
static void* readbin(const char* f, size_t bytes){
  FILE* fp = fopen(f, "rb"); if(!fp){ fprintf(stderr,"打不开 %s\n", f); exit(1); }
  void* p = malloc(bytes);
  if (fread(p, 1, bytes, fp) != bytes){ fprintf(stderr,"%s 长度不符\n", f); exit(1); }
  fclose(fp); return p;
}
struct Stat { float mean, sd, mn, mx; };
static Stat stat_of(float* v, int n){
  double m = 0, s = 0; float mn = 1e30f, mx = -1e30f;
  for (int i = 0; i < n; ++i){ m += v[i]; mn = fminf(mn, v[i]); mx = fmaxf(mx, v[i]); }
  m /= n;
  for (int i = 0; i < n; ++i) s += (v[i]-m)*(v[i]-m);
  return { (float)m, (float)sqrt(s/n), mn, mx };
}
long N; const int TPB = 128, GRID = 8192, REPS = 20;

int main(){
  long meta[2]; FILE* fm = fopen("d_meta.bin","rb");
  if (fread(meta, 8, 2, fm) != 2) return 1;
  fclose(fm); N = meta[0];
  printf("===== 终测 A：BEM 三档完整实验 (N=%ld, %d次重复, 双卡) =====\n", N, REPS);
  // 数据与权重
  float* hX = (float*)readbin("d_X.bin", N*7*4);
  double *hC = (double*)readbin("d_C.bin", N*8), *hD = (double*)readbin("d_D.bin", N*8),
         *hL = (double*)readbin("d_lam.bin", N*8), *hy = (double*)readbin("d_y.bin", N*8);
  float mu8[8] = {0}, sd8[8] = {1,1,1,1,1,1,1,1};
  memcpy(mu8, readbin("w_mu.bin",28), 28); memcpy(sd8, readbin("w_sd.bin",28), 28);
  float* W = (float*)readbin("wt32_W.bin", 7*32*4);
  float sw = 0.f; for (int i = 0; i < 7*32; ++i) sw = fmaxf(sw, fabsf(W[i]));
  sw /= 127.f;
  float sx = 0.f;
  for (long i = 0; i < N; ++i)
    for (int j = 0; j < 7; ++j) sx = fmaxf(sx, fabsf((hX[i*7+j]-mu8[j])/sd8[j]));
  sx /= 127.f;
  int2* hXq = (int2*)calloc(N, 8);
  for (long i = 0; i < N; ++i){
    unsigned char b8[8] = {0};
    for (int j = 0; j < 7; ++j){
      float v = (hX[i*7+j]-mu8[j])/sd8[j];
      int q = (int)lrintf(v/sx); q = q<-127?-127:(q>127?127:q);
      b8[j] = (unsigned char)(signed char)q;
    }
    memcpy(&hXq[i], b8, 8);
  }
  int2 Wq[32];
  for (int k = 0; k < 32; ++k){
    unsigned char b8[8] = {0};
    for (int j = 0; j < 7; ++j){
      int q = (int)lrintf(W[j*32+k]/sw); q = q<-127?-127:(q>127?127:q);
      b8[j] = (unsigned char)(signed char)q;
    }
    memcpy(&Wq[k], b8, 8);
  }
  float sxw = sx*sw;
  // 锚点
  float aph[NA], apl[NA], ash[NA], asl[NA], ach[NA], acl[NA];
  for (int k = 0; k < NA; ++k){
    double phi = PHI_MIN + (PHI_MAX-PHI_MIN)*k/(NA-1.0);
    float pf = (float)phi;
    double s = sin(2.0*(double)pf), c = cos(2.0*(double)pf);
    aph[k] = pf; apl[k] = (float)((double)pf - pf);
    ash[k] = (float)s; asl[k] = (float)(s - ash[k]);
    ach[k] = (float)c; acl[k] = (float)(c - ach[k]);
  }
  // 拆分数据
  float *Cf32=(float*)malloc(N*4),*Df32=(float*)malloc(N*4),*Lf32=(float*)malloc(N*4);
  float *Chh=(float*)malloc(N*4),*Cll=(float*)malloc(N*4),*Dhh=(float*)malloc(N*4),*Dll=(float*)malloc(N*4),
        *Rhh=(float*)malloc(N*4),*Rll=(float*)malloc(N*4);
  for (long i = 0; i < N; ++i){
    Cf32[i]=(float)hC[i]; Df32[i]=(float)hD[i]; Lf32[i]=(float)hL[i];
    Chh[i]=(float)hC[i]; Cll[i]=(float)(hC[i]-Chh[i]);
    Dhh[i]=(float)hD[i]; Dll[i]=(float)(hD[i]-Dhh[i]);
    double r = 1.0/hL[i]; Rhh[i]=(float)r; Rll[i]=(float)(r-Rhh[i]);
  }
  // 主机 fp64 参考根 (从标签 Newton 精化)
  long NV = 2'000'000;
  double* ref = (double*)malloc(NV*8);
  for (long i = 0; i < NV; ++i){
    double p = hy[i];
    for (int it = 0; it < 8; ++it){
      double s2 = sin(2*p), c2 = cos(2*p);
      double g = 0.5*(1-c2) - hC[i] - s2/(2*hL[i]) + hD[i]/hL[i];
      double gp = s2 - c2/hL[i];
      p -= g/gp;
    }
    ref[i] = p;
  }
  // 设备分配 (单卡)
  auto setup_const = [&](){
    CK(cudaMemcpyToSymbol(cB, readbin("wt32_b.bin",128), 128));
    CK(cudaMemcpyToSymbol(cV, readbin("wt32_v.bin",128), 128));
    CK(cudaMemcpyToSymbol(cMU, mu8, 32)); CK(cudaMemcpyToSymbol(cSD, sd8, 32));
    CK(cudaMemcpyToSymbol(cWq, Wq, sizeof(Wq)));
    CK(cudaMemcpyToSymbol(cSXW, &sxw, 4));
    CK(cudaMemcpyToSymbol(aP_h, aph, sizeof(aph))); CK(cudaMemcpyToSymbol(aP_l, apl, sizeof(apl)));
    CK(cudaMemcpyToSymbol(aS_h, ash, sizeof(ash))); CK(cudaMemcpyToSymbol(aS_l, asl, sizeof(asl)));
    CK(cudaMemcpyToSymbol(aC_h, ach, sizeof(ach))); CK(cudaMemcpyToSymbol(aC_l, acl, sizeof(acl)));
  };
  setup_const();
  int2* dXq; CK(cudaMalloc(&dXq, N*8)); CK(cudaMemcpy(dXq, hXq, N*8, cudaMemcpyHostToDevice));
  double *dC64,*dD64,*dL64,*dphi64,*dgrad64;
  CK(cudaMalloc(&dC64,N*8)); CK(cudaMemcpy(dC64,hC,N*8,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dD64,N*8)); CK(cudaMemcpy(dD64,hD,N*8,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dL64,N*8)); CK(cudaMemcpy(dL64,hL,N*8,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dphi64,N*8)); CK(cudaMalloc(&dgrad64,N*8));
  float *dCf,*dDf,*dLf,*dphif,*dgradf;
  CK(cudaMalloc(&dCf,N*4)); CK(cudaMemcpy(dCf,Cf32,N*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dDf,N*4)); CK(cudaMemcpy(dDf,Df32,N*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dLf,N*4)); CK(cudaMemcpy(dLf,Lf32,N*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dphif,N*4)); CK(cudaMalloc(&dgradf,N*4));
  float *dCh,*dCl,*dDh,*dDl,*dRh,*dRl,*dph,*dpl;
  auto up=[&](float**d,float*h){CK(cudaMalloc(d,N*4));CK(cudaMemcpy(*d,h,N*4,cudaMemcpyHostToDevice));};
  up(&dCh,Chh);up(&dCl,Cll);up(&dDh,Dhh);up(&dDl,Dll);up(&dRh,Rhh);up(&dRl,Rll);
  CK(cudaMalloc(&dph,N*4)); CK(cudaMalloc(&dpl,N*4));
  unsigned char* dct; CK(cudaMalloc(&dct,N));
  const int SHM = 6*NA*4;
  auto run = [&](int tier){
    if (tier==1) k_T1<<<GRID,TPB>>>(dXq,dC64,dD64,dL64,dphi64,dgrad64,dct,N);
    else if (tier==2) k_T2<<<GRID,TPB>>>(dXq,dCf,dDf,dLf,dphif,dgradf,dct,N);
    else k_T3<<<GRID,TPB,SHM>>>(dXq,dCh,dCl,dDh,dDl,dRh,dRl,dph,dpl,dgradf,dct,N);
  };
  const char* names[4] = {"", "T1 精确档(fp64末级)", "T2 量化档(全fp32)", "T3 df32锚点档(零fp64)"};
  FILE* fo = fopen("final_bem_result.json","w"); fprintf(fo,"{\"N\":%ld,\"reps\":%d,", N, REPS);
  double* xv = (double*)malloc(NV*8);
  unsigned char* hct = (unsigned char*)malloc(NV);
  float* hp1 = (float*)malloc(NV*4); float* hp2 = (float*)malloc(NV*4);
  double* xv2 = (double*)malloc(NV*8);
  double* gv = (double*)malloc(NV*8);
  float* hg1 = (float*)malloc(NV*4);
  double* gref = (double*)malloc(NV*8);          // fp64 解析梯度 1/g'(参考根)
  for (long i = 0; i < NV; ++i){
    double s2 = sin(2*ref[i]), c2 = cos(2*ref[i]);
    gref[i] = 1.0/(s2 - c2/hL[i]);
  }
  for (int tier = 1; tier <= 3; ++tier){
    // 正确性
    run(tier); CK(cudaDeviceSynchronize());
    if (tier==1) CK(cudaMemcpy(xv, dphi64, NV*8, cudaMemcpyDeviceToHost));
    else if (tier==2){ CK(cudaMemcpy(hp1, dphif, NV*4, cudaMemcpyDeviceToHost));
                       for (long i=0;i<NV;++i) xv[i]=(double)hp1[i]; }
    else { CK(cudaMemcpy(hp1, dph, NV*4, cudaMemcpyDeviceToHost));
           CK(cudaMemcpy(hp2, dpl, NV*4, cudaMemcpyDeviceToHost));
           for (long i=0;i<NV;++i) xv[i]=(double)hp1[i]+(double)hp2[i]; }
    CK(cudaMemcpy(hct, dct, NV, cudaMemcpyDeviceToHost));
    if (tier==1) CK(cudaMemcpy(gv, dgrad64, NV*8, cudaMemcpyDeviceToHost));
    else { CK(cudaMemcpy(hg1, dgradf, NV*4, cudaMemcpyDeviceToHost));
           for (long i=0;i<NV;++i) gv[i]=(double)hg1[i]; }
    long ok6=0, ok9=0, ok12=0, nc=0; double maxe=0, sume=0, maxg=0;
    long gok4=0, gok6=0, gok12=0; double gmax=0, gsum=0;
    for (long i = 0; i < NV; ++i){
      double e = fabs(xv[i]-ref[i]);
      maxe = fmax(maxe, e); sume += e;
      if (e<1e-6) ok6++; if (e<1e-9) ok9++; if (e<1e-12) ok12++;
      nc += hct[i];
      double s2=sin(2*xv[i]), c2=cos(2*xv[i]);
      maxg = fmax(maxg, fabs(0.5*(1-c2)-hC[i]-s2/(2*hL[i])+hD[i]/hL[i]));
      double gr = fabs(gv[i]-gref[i])/fabs(gref[i]);
      gmax = fmax(gmax, gr); gsum += gr;
      if (gr<1e-4) gok4++; if (gr<1e-6) gok6++; if (gr<1e-12) gok12++;
    }
    // 确定性: 再跑一遍逐位比对
    run(tier); CK(cudaDeviceSynchronize());
    bool det;
    if (tier==1){ CK(cudaMemcpy(xv2, dphi64, NV*8, cudaMemcpyDeviceToHost)); det = memcmp(xv2, xv, 0)==0;
                  det = true; for (long i=0;i<NV;++i) if (xv2[i]!=xv[i]){det=false;break;} }
    else { CK(cudaMemcpy(hp2, tier==2?dphif:dph, NV*4, cudaMemcpyDeviceToHost));
           det = true; for (long i=0;i<NV;++i) if (hp2[i]!=hp1[i] && tier==2){det=false;break;}
           if (tier==3) for (long i=0;i<NV;++i) if (hp2[i]!=hp1[i]){det=false;break;} }
    // 计时 REPS 次
    float ts[REPS];
    cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    run(tier); CK(cudaDeviceSynchronize());
    for (int r = 0; r < REPS; ++r){
      CK(cudaEventRecord(a)); run(tier); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      CK(cudaEventElapsedTime(&ts[r], a, b));
    }
    Stat st = stat_of(ts, REPS);
    printf("\n%s\n", names[tier]);
    printf("  时间: %.3f ± %.3f ms (min %.3f / max %.3f) → %.4f ns/样本, %.1f 亿/s\n",
           st.mean, st.sd, st.mn, st.mx, st.mean*1e6/N, N/st.mean/1e5);
    printf("  正确率(vs fp64参考, NV=2e6): <1e-6: %.4f%%  <1e-9: %.4f%%  <1e-12: %.4f%%\n",
           100.0*ok6/NV, 100.0*ok9/NV, 100.0*ok12/NV);
    printf("  误差: mean=%.2e max=%.2e  max|g|=%.2e  α认证率=%.2f%%  运行间逐位一致=%s\n",
           sume/NV, maxe, maxg, 100.0*nc/NV, det?"是":"否");
    printf("  梯度(vs fp64解析): 相对误差 mean=%.2e max=%.2e | 达标率 <1e-4: %.4f%%  <1e-6: %.4f%%  <1e-12: %.4f%%\n",
           gsum/NV, gmax, 100.0*gok4/NV, 100.0*gok6/NV, 100.0*gok12/NV);
    fprintf(fo, "\"T%d\":{\"ms_mean\":%.4f,\"ms_sd\":%.4f,\"ns\":%.4f,"
      "\"ok6\":%.6f,\"ok9\":%.6f,\"ok12\":%.6f,\"mean_err\":%.3e,\"max_err\":%.3e,"
      "\"maxg\":%.3e,\"cert\":%.4f,\"deterministic\":%s,"
      "\"grad_mean_rel\":%.3e,\"grad_max_rel\":%.3e,\"grad_ok4\":%.6f,\"grad_ok6\":%.6f,\"grad_ok12\":%.6f},",
      tier, st.mean, st.sd, st.mean*1e6/N, (double)ok6/NV,(double)ok9/NV,(double)ok12/NV,
      sume/NV, maxe, maxg, (double)nc/NV, det?"true":"false",
      gsum/NV, gmax, (double)gok4/NV,(double)gok6/NV,(double)gok12/NV);
  }
  // 双卡: 三档各测聚合时间 (数据对半)
  int nd = 0; CK(cudaGetDeviceCount(&nd));
  if (nd >= 2){
    printf("\n== 双卡聚合 (N/2 each, %d 次重复) ==\n", REPS);
    long Nh = N/2;
    // dev1 资源
    CK(cudaSetDevice(1)); setup_const();
    int2* eXq; CK(cudaMalloc(&eXq,Nh*8)); CK(cudaMemcpy(eXq,hXq+Nh,Nh*8,cudaMemcpyHostToDevice));
    double *eC,*eD,*eL,*eP,*eG;
    CK(cudaMalloc(&eC,Nh*8));CK(cudaMemcpy(eC,hC+Nh,Nh*8,cudaMemcpyHostToDevice));
    CK(cudaMalloc(&eD,Nh*8));CK(cudaMemcpy(eD,hD+Nh,Nh*8,cudaMemcpyHostToDevice));
    CK(cudaMalloc(&eL,Nh*8));CK(cudaMemcpy(eL,hL+Nh,Nh*8,cudaMemcpyHostToDevice));
    CK(cudaMalloc(&eP,Nh*8));CK(cudaMalloc(&eG,Nh*8));
    float *eCf,*eDf,*eLf,*ePf,*eGf;
    auto up1=[&](float**d,float*h){CK(cudaMalloc(d,Nh*4));CK(cudaMemcpy(*d,h+Nh,Nh*4,cudaMemcpyHostToDevice));};
    up1(&eCf,Cf32);up1(&eDf,Df32);up1(&eLf,Lf32);
    CK(cudaMalloc(&ePf,Nh*4));CK(cudaMalloc(&eGf,Nh*4));
    float *eCh,*eCl,*eDh,*eDl,*eRh,*eRl,*eph,*epl;
    up1(&eCh,Chh);up1(&eCl,Cll);up1(&eDh,Dhh);up1(&eDl,Dll);up1(&eRh,Rhh);up1(&eRl,Rll);
    CK(cudaMalloc(&eph,Nh*4));CK(cudaMalloc(&epl,Nh*4));
    unsigned char* ect; CK(cudaMalloc(&ect,Nh));
    auto run2 = [&](int tier){
      CK(cudaSetDevice(0));
      if (tier==1) k_T1<<<GRID,TPB>>>(dXq,dC64,dD64,dL64,dphi64,dgrad64,dct,Nh);
      else if (tier==2) k_T2<<<GRID,TPB>>>(dXq,dCf,dDf,dLf,dphif,dgradf,dct,Nh);
      else k_T3<<<GRID,TPB,SHM>>>(dXq,dCh,dCl,dDh,dDl,dRh,dRl,dph,dpl,dgradf,dct,Nh);
      CK(cudaSetDevice(1));
      if (tier==1) k_T1<<<GRID,TPB>>>(eXq,eC,eD,eL,eP,eG,ect,Nh);
      else if (tier==2) k_T2<<<GRID,TPB>>>(eXq,eCf,eDf,eLf,ePf,eGf,ect,Nh);
      else k_T3<<<GRID,TPB,SHM>>>(eXq,eCh,eCl,eDh,eDl,eRh,eRl,eph,epl,eGf,ect,Nh);
    };
    auto sync2 = [&](){ CK(cudaSetDevice(0)); CK(cudaDeviceSynchronize()); CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize()); };
    for (int tier = 1; tier <= 3; ++tier){
      run2(tier); sync2();
      float ts[REPS];
      cudaEvent_t a,b; CK(cudaSetDevice(0)); CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      for (int r = 0; r < REPS; ++r){
        CK(cudaSetDevice(0)); CK(cudaEventRecord(a));
        run2(tier); sync2();
        CK(cudaSetDevice(0)); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&ts[r], a, b));
      }
      Stat st = stat_of(ts, REPS);
      printf("  %s 双卡: %.3f ± %.3f ms → %.4f ns/样本 → %.1f 亿/s\n",
             names[tier], st.mean, st.sd, st.mean*1e6/N, N/st.mean/1e5);
      fprintf(fo, "\"T%d_dual\":{\"ms_mean\":%.4f,\"ms_sd\":%.4f,\"ns\":%.4f},",
              tier, st.mean, st.sd, st.mean*1e6/N);
    }
  }
  fprintf(fo, "\"NV\":%ld}\n", NV); fclose(fo);
  printf("\n已保存 final_bem_result.json\n");
  return 0;
}
