// 5MW 真实查表 BEMT 入流角批量求解 (精度可切换 fp64/fp32) —— 本文算子(热启动+护栏割线)
// 编译: nvcc -O3 -arch=sm_89 bem5mwT.cu -o bem5mw64
//       nvcc -O3 -arch=sm_89 -use_fast_math -DUSE_FP32 bem5mwT.cu -o bem5mw32
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){printf("CUDA err %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

#ifdef USE_FP32
typedef float real;
__device__ __forceinline__ float r_sin(float x){return sinf(x);}
__device__ __forceinline__ float r_cos(float x){return cosf(x);}
__device__ __forceinline__ float r_acos(float x){return acosf(x);}
__device__ __forceinline__ float r_exp(float x){return expf(x);}
__device__ __forceinline__ float r_sqrt(float x){return sqrtf(x);}
__device__ __forceinline__ float r_abs(float x){return fabsf(x);}
__device__ __forceinline__ float r_min(float a,float b){return fminf(a,b);}
__device__ __forceinline__ float r_max(float a,float b){return fmaxf(a,b);}
__device__ __forceinline__ float r_atan2(float a,float b){return atan2f(a,b);}
#define RTOL 1e-5f
const char* TIER="fp32(工程档)";
#else
typedef double real;
__device__ __forceinline__ double r_sin(double x){return sin(x);}
__device__ __forceinline__ double r_cos(double x){return cos(x);}
__device__ __forceinline__ double r_acos(double x){return acos(x);}
__device__ __forceinline__ double r_exp(double x){return exp(x);}
__device__ __forceinline__ double r_sqrt(double x){return sqrt(x);}
__device__ __forceinline__ double r_abs(double x){return fabs(x);}
__device__ __forceinline__ double r_min(double a,double b){return fmin(a,b);}
__device__ __forceinline__ double r_max(double a,double b){return fmax(a,b);}
__device__ __forceinline__ double r_atan2(double a,double b){return atan2(a,b);}
#define RTOL 1e-12
const char* TIER="fp64(保真档)";
#endif

constexpr int NNODE=19;
__constant__ real c_r[NNODE], c_tw[NNODE], c_ch[NNODE];
__constant__ int  c_af[NNODE];
__device__ const real Bb=(real)3.0, Rhub=(real)1.5, Rtip=(real)63.0;
__device__ const real DEG=(real)57.29577951308232, TBP=(real)0.6366197723675814;

__device__ __forceinline__ real aflk(const float* G,int af,real ald,real A0,real INVDA,int NG){
  real x=(ald-A0)*INVDA; int i=(int)x; i=i<0?0:(i>NG-2?NG-2:i); real f=x-(real)i;
  const float* g=G+(af-1)*NG; return (real)g[i]+((real)g[i+1]-(real)g[i])*f;
}
__device__ __forceinline__ real resid(real phi,real ch,real r,real th,int af,
    real Vx,real Vy,real tipC,real hubC,const float* ClG,const float* CdG,real A0,real INVDA,int NG){
  real sphi=r_sin(phi),cphi=r_cos(phi); if(r_abs(sphi)<(real)1e-12) sphi=(real)1e-12;
  real ald=(phi-th)*DEG;
  real Cl=aflk(ClG,af,ald,A0,INVDA,NG), Cd=aflk(CdG,af,ald,A0,INVDA,NG);
  real Cx=Cl*cphi+Cd*sphi, Cy=Cl*sphi-Cd*cphi;
  real sn=r_abs(sphi);
  real Ft=TBP*r_acos(r_min((real)1.0,r_exp(-tipC/sn)));
  real Fh=TBP*r_acos(r_min((real)1.0,r_exp(-hubC/sn)));
  real F=r_max(Ft*Fh,(real)1e-6);
  real sig=Bb*ch/((real)6.283185307179586*r);
  real k=sig*Cx/((real)4.0*F*sphi*sphi); real a;
  if(k<=(real)(2.0/3.0)) a=k/((real)1.0+k);
  else{ real t=(real)2.0*F*k, g1=t-((real)(10.0/9.0)-F), g2=t-((real)(4.0/3.0)-F)*F, g3=t-((real)(25.0/9.0)-(real)2.0*F);
        a=r_abs(g3)<(real)1e-6? (real)1.0-(real)0.5/r_sqrt(r_abs(g2)) : (g1-r_sqrt(r_abs(g2)))/g3; }
  real lam=Vy/Vx;
  real kp= r_abs(cphi)<(real)1e-12?(real)0.0: sig*Cy/((real)4.0*F*sphi*cphi);
  return sphi/((real)1.0-a) - cphi/lam*((real)1.0-kp);
}
__global__ void k_solve(const float* Vop,const float* rpmop,const float* ClG,const float* CdG,
                        double* phi,long N,long M,real A0,real INVDA,int NG){
  for(long i=blockIdx.x*(long)blockDim.x+threadIdx.x; i<N; i+=(long)gridDim.x*blockDim.x){
    int j=i%NNODE; long m=i/NNODE;
    real r=c_r[j],th=c_tw[j],ch=c_ch[j]; int af=c_af[j];
    real V=(real)Vop[m], om=(real)rpmop[m]*(real)0.10471975511965977;
    real Vx=V, Vy=om*r;
    real tipC=Bb*(Rtip-r)/((real)2.0*r), hubC=Bb*(r-Rhub)/((real)2.0*Rhub);
    real lo=(real)1.490116e-8, hi=(real)1.5707963118;
    real fa=resid(lo,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    real fb=resid(hi,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    real p0=r_atan2(Vx,Vy); p0=r_min(r_max(p0,lo),hi);
    real f0=resid(p0,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    if(fa*f0<(real)0){hi=p0;fb=f0;} else if(fb*f0<(real)0){lo=p0;fa=f0;}
    real x0=p0, x1=r_min(r_max(p0-(real)1e-3,lo),hi);
    real ff0=f0, ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    for(int it=0;it<60;++it){
      if(r_abs(ff1)<RTOL || (hi-lo)<(real)1e-13) break;
      if(fa*ff1<(real)0){hi=x1;fb=ff1;} else if(fb*ff1<(real)0){lo=x1;fa=ff1;}
      real df=ff1-ff0; real x2=(r_abs(df)>(real)1e-30)? x1-ff1*(x1-x0)/df : (real)0.5*(lo+hi);
      if(!(x2>lo && x2<hi)) x2=(real)0.5*(lo+hi);
      x0=x1; ff0=ff1; x1=x2;
      ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    }
    phi[i]=(double)x1;
  }
}
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");if(!p){printf("open %s\n",f);exit(1);}void*q=malloc(b);size_t g=fread(q,1,b,p);(void)g;fclose(p);return q;}
int main(){
  FILE*fm=fopen("g5/meta.bin","rb"); long meta[3]; int mi[2]; float mf[4];
  size_t g; g=fread(meta,8,3,fm);(void)g; g=fread(mi,4,2,fm); g=fread(mf,4,4,fm); fclose(fm);
  long N=meta[0],M=meta[1],nn=meta[2]; int NG=mi[0]; real A0=(real)mf[0]; real INVDA=(real)(1.0/mf[1]);
  float* r=(float*)rd("g5/r.bin",nn*4),*tw=(float*)rd("g5/tw.bin",nn*4),*ch=(float*)rd("g5/ch.bin",nn*4); int* af=(int*)rd("g5/af.bin",nn*4);
  float* Vop=(float*)rd("g5/V.bin",M*4),*rpmop=(float*)rd("g5/rpm.bin",M*4);
  float* ClG=(float*)rd("g5/ClG.bin",8L*NG*4),*CdG=(float*)rd("g5/CdG.bin",8L*NG*4);
  real rr[NNODE],tt[NNODE],cc[NNODE]; for(int i=0;i<nn;++i){rr[i]=(real)r[i];tt[i]=(real)tw[i];cc[i]=(real)ch[i];}
  CK(cudaMemcpyToSymbol(c_r,rr,nn*sizeof(real))); CK(cudaMemcpyToSymbol(c_tw,tt,nn*sizeof(real)));
  CK(cudaMemcpyToSymbol(c_ch,cc,nn*sizeof(real))); CK(cudaMemcpyToSymbol(c_af,af,nn*4));
  float *dV,*dR,*dCl,*dCd; double* dphi;
  CK(cudaMalloc(&dV,M*4)); CK(cudaMemcpy(dV,Vop,M*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dR,M*4)); CK(cudaMemcpy(dR,rpmop,M*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dCl,8L*NG*4)); CK(cudaMemcpy(dCl,ClG,8L*NG*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dCd,8L*NG*4)); CK(cudaMemcpy(dCd,CdG,8L*NG*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dphi,N*8));
  int TPB=128, GRID=4096;
  k_solve<<<GRID,TPB>>>(dV,dR,dCl,dCd,dphi,N,M,A0,INVDA,NG); CK(cudaDeviceSynchronize());
  long NV=20000; double* ref=(double*)rd("g5/refphi.bin",NV*8);
  double* hphi=(double*)malloc(N*8); CK(cudaMemcpy(hphi,dphi,N*8,cudaMemcpyDeviceToHost));
  double maxe=0,sume=0; long o3=0,o4=0,o6=0;
  for(long i=0;i<NV;++i){double e=fabs(hphi[i]-ref[i]); maxe=fmax(maxe,e); sume+=e; if(e<1e-3)o3++; if(e<1e-4)o4++; if(e<1e-6)o6++;}
  printf("[%s] 校验 vs fp64参考(NV=%ld): max=%.2e mean=%.2e  <1e-3:%.2f%% <1e-4:%.2f%% <1e-6:%.2f%%\n",
         TIER,NV,maxe,sume/NV,100.0*o3/NV,100.0*o4/NV,100.0*o6/NV);
  int REPS=100; cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); float best=1e30f,sum=0;
  for(int rr2=0;rr2<REPS;++rr2){ CK(cudaEventRecord(a)); k_solve<<<GRID,TPB>>>(dV,dR,dCl,dCd,dphi,N,M,A0,INVDA,NG);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms,a,b)); best=fminf(best,ms); sum+=ms;}
  float mean=sum/REPS;
  printf("[%s] GPU RTX4090 N=%ld: %.3f ms → %.4f ns/解, %.3e 解/s, 对CPU单核(9.3e5)=%.0f×\n",
         TIER,N,mean,mean*1e6/N,N/(mean/1e3),(N/(mean/1e3))/9.3e5);
  return 0;
}
