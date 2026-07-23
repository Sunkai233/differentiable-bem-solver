// 600s 时域仿真的 BEMT 入流角求解耗时对比 (RTX 4090, fp64)
//   T 个时间步串行; 每步对 K 台风机×19节点×3叶片 = K*57 个入流角并行求解(本文算子)
//   计入每步 kernel 启动开销; 对照 CPU 单核(编译Brent 9.3e5 解/s)
// 编译: nvcc -O3 -arch=sm_89 sim600.cu -o sim600 ; 运行: ./sim600 <K台数>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){printf("CUDA err %d\n",e);exit(1);}}while(0)
typedef double real;
constexpr int NNODE=19;
__constant__ real c_r[NNODE],c_tw[NNODE],c_ch[NNODE]; __constant__ int c_af[NNODE];
__device__ const real Bb=3.0,Rhub=1.5,Rtip=63.0,DEG=57.29577951308232,TBP=0.6366197723675814;
__device__ __forceinline__ real aflk(const float*G,int af,real ald,real A0,real INVDA,int NG){
  real x=(ald-A0)*INVDA; int i=(int)x; i=i<0?0:(i>NG-2?NG-2:i); real f=x-(real)i;
  const float*g=G+(af-1)*NG; return (real)g[i]+((real)g[i+1]-(real)g[i])*f;}
__device__ __forceinline__ real resid(real phi,real ch,real r,real th,int af,real Vx,real Vy,real tipC,real hubC,const float*ClG,const float*CdG,real A0,real INVDA,int NG){
  real sphi=sin(phi),cphi=cos(phi); if(fabs(sphi)<1e-12)sphi=1e-12;
  real ald=(phi-th)*DEG; real Cl=aflk(ClG,af,ald,A0,INVDA,NG),Cd=aflk(CdG,af,ald,A0,INVDA,NG);
  real Cx=Cl*cphi+Cd*sphi,Cy=Cl*sphi-Cd*cphi; real sn=fabs(sphi);
  real Ft=TBP*acos(fmin(1.0,exp(-tipC/sn))),Fh=TBP*acos(fmin(1.0,exp(-hubC/sn))); real F=fmax(Ft*Fh,1e-6);
  real sig=Bb*ch/(6.283185307179586*r); real k=sig*Cx/(4.0*F*sphi*sphi),a;
  if(k<=2.0/3.0)a=k/(1.0+k); else{real t=2.0*F*k,g1=t-(10.0/9.0-F),g2=t-(4.0/3.0-F)*F,g3=t-(25.0/9.0-2.0*F);a=fabs(g3)<1e-6?1.0-0.5/sqrt(fabs(g2)):(g1-sqrt(fabs(g2)))/g3;}
  real lam=Vy/Vx,kp=fabs(cphi)<1e-12?0.0:sig*Cy/(4.0*F*sphi*cphi);
  return sphi/(1.0-a)-cphi/lam*(1.0-kp);}
__global__ void k_solve(const float*Vop,const float*rpmop,const float*ClG,const float*CdG,double*phi,long NB,long M,real A0,real INVDA,int NG){
  for(long i=blockIdx.x*(long)blockDim.x+threadIdx.x;i<NB;i+=(long)gridDim.x*blockDim.x){
    int j=i%NNODE; long m=(i/NNODE)%M;
    real r=c_r[j],th=c_tw[j],ch=c_ch[j]; int af=c_af[j];
    real V=(real)Vop[m],om=(real)rpmop[m]*0.10471975511965977; real Vx=V,Vy=om*r;
    real tipC=Bb*(Rtip-r)/(2.0*r),hubC=Bb*(r-Rhub)/(2.0*Rhub);
    real lo=1.490116e-8,hi=1.5707963118;
    real fa=resid(lo,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG),fb=resid(hi,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    real p0=atan2(Vx,Vy);p0=fmin(fmax(p0,lo),hi); real f0=resid(p0,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    if(fa*f0<0){hi=p0;fb=f0;}else if(fb*f0<0){lo=p0;fa=f0;}
    real x0=p0,x1=fmin(fmax(p0-1e-3,lo),hi),ff0=f0,ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    for(int it=0;it<60;++it){ if(fabs(ff1)<1e-12||(hi-lo)<1e-13)break;
      if(fa*ff1<0){hi=x1;fb=ff1;}else if(fb*ff1<0){lo=x1;fa=ff1;}
      real df=ff1-ff0,x2=(fabs(df)>1e-30)?x1-ff1*(x1-x0)/df:0.5*(lo+hi); if(!(x2>lo&&x2<hi))x2=0.5*(lo+hi);
      x0=x1;ff0=ff1;x1=x2;ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);}
    phi[i]=(double)x1;}}
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");void*q=malloc(b);size_t g=fread(q,1,b,p);(void)g;fclose(p);return q;}
int main(int argc,char**argv){
  int K = argc>1?atoi(argv[1]):128;          // 风机/工况台数
  double dt=0.0125, Tsim=600.0; long T=(long)(Tsim/dt);   // 48000 步
  FILE*fm=fopen("g5/meta.bin","rb"); long meta[3];int mi[2];float mf[4]; size_t g;
  g=fread(meta,8,3,fm);g=fread(mi,4,2,fm);g=fread(mf,4,4,fm);fclose(fm);
  long M=meta[1]; int NG=mi[0]; real A0=mf[0],INVDA=1.0/mf[1];
  float*r=(float*)rd("g5/r.bin",19*4),*tw=(float*)rd("g5/tw.bin",19*4),*ch=(float*)rd("g5/ch.bin",19*4);int*af=(int*)rd("g5/af.bin",19*4);
  float*Vop=(float*)rd("g5/V.bin",M*4),*rpmop=(float*)rd("g5/rpm.bin",M*4),*ClG=(float*)rd("g5/ClG.bin",8L*NG*4),*CdG=(float*)rd("g5/CdG.bin",8L*NG*4);
  real r2[19],t2[19],c2[19];for(int i=0;i<19;i++){r2[i]=r[i];t2[i]=tw[i];c2[i]=ch[i];}
  CK(cudaMemcpyToSymbol(c_r,r2,19*8));CK(cudaMemcpyToSymbol(c_tw,t2,19*8));CK(cudaMemcpyToSymbol(c_ch,c2,19*8));CK(cudaMemcpyToSymbol(c_af,af,19*4));
  float*dV,*dR,*dCl,*dCd;double*dphi; long NB=(long)K*57;   // 每步 K台×19节点×3叶片
  CK(cudaMalloc(&dV,M*4));CK(cudaMemcpy(dV,Vop,M*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dR,M*4));CK(cudaMemcpy(dR,rpmop,M*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dCl,8L*NG*4));CK(cudaMemcpy(dCl,ClG,8L*NG*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dCd,8L*NG*4));CK(cudaMemcpy(dCd,CdG,8L*NG*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dphi,NB*8));
  int TPB=128,GRID=(NB+TPB-1)/TPB; if(GRID>4096)GRID=4096;
  // 预热
  k_solve<<<GRID,TPB>>>(dV,dR,dCl,dCd,dphi,NB,M,A0,INVDA,NG); CK(cudaDeviceSynchronize());
  // 真实 600s 时域: T 步串行, 每步一次 kernel(步内 NB 并行)
  cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a));
  for(long s=0;s<T;++s) k_solve<<<GRID,TPB>>>(dV,dR,dCl,dCd,dphi,NB,M,A0,INVDA,NG);
  CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));
  float ms;CK(cudaEventElapsedTime(&ms,a,b)); double gpu_s=ms/1e3;
  long tot=(long)NB*T;
  double cpu_s=(double)tot/9.3e5;   // CPU 单核编译Brent 实测率
  printf("=== 600s 时域仿真 BEMT 入流角求解 (K=%d 台风机, dt=%.4fs, T=%ld 步) ===\n",K,dt,T);
  printf("  每步并行求解 NB=%ld 个; 全程 %ld 个入流角求解\n",NB,tot);
  printf("  GPU(本文算子 fp64, RTX4090, T步串行+步内并行): %.3f s  (%.1f us/步)\n",gpu_s,ms*1000.0/T);
  printf("  CPU 单核(编译Brent 9.3e5解/s, 串行):           %.1f s\n",cpu_s);
  printf("  加速比 = %.0f×   (仿真600s物理时间, GPU墙钟 %.2fs vs CPU单核 %.1fs)\n",cpu_s/gpu_s,gpu_s,cpu_s);
  return 0;
}
