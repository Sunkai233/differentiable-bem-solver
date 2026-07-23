// 5MW 真实查表 BEMT 入流角批量求解 (GPU, fp64) —— 本文算子(热启动+护栏割线)
// 残差与 openfast_python 逐位一致; 对比 CPU 单核(同残差,编译版)
// 编译: nvcc -O3 -arch=sm_89 bem5mw.cu -o bem5mw
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){printf("CUDA err %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

constexpr int NNODE=19;
__constant__ double c_r[NNODE], c_tw[NNODE], c_ch[NNODE];
__constant__ int    c_af[NNODE];
constexpr double Bb=3.0, Rhub=1.5, Rtip=63.0;
constexpr double DEG=57.29577951308232, TBP=0.6366197723675814;

__device__ __forceinline__ double aflk(const float* G,int af,double ald,double A0,double INVDA,int NG){
  double x=(ald-A0)*INVDA; int i=(int)x; i=i<0?0:(i>NG-2?NG-2:i); double f=x-i;
  const float* g=G+(af-1)*NG; return (double)g[i]+((double)g[i+1]-(double)g[i])*f;
}
__device__ __forceinline__ double resid(double phi,double ch,double r,double th,int af,
    double Vx,double Vy,double tipC,double hubC,const float* ClG,const float* CdG,double A0,double INVDA,int NG){
  double sphi=sin(phi),cphi=cos(phi); if(fabs(sphi)<1e-12) sphi=copysign(1e-12,sphi==0?1.0:sphi);
  double ald=(phi-th)*DEG;
  double Cl=aflk(ClG,af,ald,A0,INVDA,NG), Cd=aflk(CdG,af,ald,A0,INVDA,NG);
  double Cx=Cl*cphi+Cd*sphi, Cy=Cl*sphi-Cd*cphi;
  double sn=fabs(sphi);
  double Ft=TBP*acos(fmin(1.0,exp(-tipC/sn)));
  double Fh=TBP*acos(fmin(1.0,exp(-hubC/sn)));
  double F=fmax(Ft*Fh,1e-6);
  double sig=Bb*ch/(6.283185307179586*r);
  double k=sig*Cx/(4.0*F*sphi*sphi);
  double a;
  if(k<=2.0/3.0) a=k/(1.0+k);
  else{ double t=2.0*F*k, g1=t-(10.0/9.0-F), g2=t-(4.0/3.0-F)*F, g3=t-(25.0/9.0-2.0*F);
        a=fabs(g3)<1e-6? 1.0-0.5/sqrt(fabs(g2)) : (g1-sqrt(fabs(g2)))/g3; }
  double lam=Vy/Vx;
  double kp= fabs(cphi)<1e-12?0.0: sig*Cy/(4.0*F*sphi*cphi);
  return sphi/(1.0-a) - cphi/lam*(1.0-kp);
}
// 本文算子: 物理热启动 + 维护变号区间的护栏割线(超线性, 无导数)
__global__ void k_solve(const float* Vop,const float* rpmop,const float* ClG,const float* CdG,
                        double* phi,long N,long M,double A0,double INVDA,int NG){
  for(long i=blockIdx.x*(long)blockDim.x+threadIdx.x; i<N; i+=(long)gridDim.x*blockDim.x){
    int j=i%NNODE; long m=i/NNODE;
    double r=c_r[j],th=c_tw[j],ch=c_ch[j]; int af=c_af[j];
    double V=(double)Vop[m], om=(double)rpmop[m]*0.10471975511965977;
    double Vx=V, Vy=om*r;
    double tipC=Bb*(Rtip-r)/(2.0*r), hubC=Bb*(r-Rhub)/(2.0*Rhub);
    double lo=1.490116e-8, hi=1.5707963118; // [sqrt(eps), pi/2-eps]
    double fa=resid(lo,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    double fb=resid(hi,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    double p0=atan2(Vx,Vy); p0=fmin(fmax(p0,lo),hi);
    double f0=resid(p0,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    if(fa*f0<0){hi=p0;fb=f0;} else if(fb*f0<0){lo=p0;fa=f0;}
    double x0=p0, x1=fmin(fmax(p0-1e-3,lo),hi);
    double ff0=f0, ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    for(int it=0;it<60;++it){
      if(fabs(ff1)<1e-12 || (hi-lo)<1e-13) break;
      if(fa*ff1<0){hi=x1;fb=ff1;} else if(fb*ff1<0){lo=x1;fa=ff1;}
      double df=ff1-ff0; double x2=(fabs(df)>1e-300)? x1-ff1*(x1-x0)/df : 0.5*(lo+hi);
      if(!(x2>lo && x2<hi)) x2=0.5*(lo+hi);   // 越界→二分护栏
      x0=x1; ff0=ff1; x1=x2;
      ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    }
    phi[i]=x1;
  }
}
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");if(!p){printf("open %s fail\n",f);exit(1);}void*q=malloc(b);size_t got=fread(q,1,b,p);(void)got;fclose(p);return q;}
int main(){
  FILE*fm=fopen("g5/meta.bin","rb"); long meta[3]; int mi[2]; float mf[4];
  size_t g; g=fread(meta,8,3,fm);(void)g; g=fread(mi,4,2,fm); g=fread(mf,4,4,fm); fclose(fm);
  long N=meta[0],M=meta[1],nn=meta[2]; int NG=mi[0]; double A0=mf[0],DA=mf[1]; double INVDA=1.0/DA;
  printf("N=%ld M=%ld nn=%ld NG=%d (fp64)\n",N,M,nn,NG);
  float* r=(float*)rd("g5/r.bin",nn*4); float* tw=(float*)rd("g5/tw.bin",nn*4);
  float* ch=(float*)rd("g5/ch.bin",nn*4); int* af=(int*)rd("g5/af.bin",nn*4);
  float* Vop=(float*)rd("g5/V.bin",M*4); float* rpmop=(float*)rd("g5/rpm.bin",M*4);
  float* ClG=(float*)rd("g5/ClG.bin",8L*NG*4); float* CdG=(float*)rd("g5/CdG.bin",8L*NG*4);
  double rd2[NNODE],tw2[NNODE],ch2[NNODE];
  for(int i=0;i<nn;++i){rd2[i]=r[i];tw2[i]=tw[i];ch2[i]=ch[i];}
  CK(cudaMemcpyToSymbol(c_r,rd2,nn*8)); CK(cudaMemcpyToSymbol(c_tw,tw2,nn*8));
  CK(cudaMemcpyToSymbol(c_ch,ch2,nn*8)); CK(cudaMemcpyToSymbol(c_af,af,nn*4));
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
  double maxe=0,sume=0; long ok6=0,ok9=0,ok12=0;
  for(long i=0;i<NV;++i){double e=fabs(hphi[i]-ref[i]); maxe=fmax(maxe,e); sume+=e; if(e<1e-6)ok6++; if(e<1e-9)ok9++; if(e<1e-12)ok12++;}
  printf("校验(vs CPU Brent fp64, NV=%ld): max_err=%.2e mean=%.2e  <1e-6:%.3f%% <1e-9:%.3f%% <1e-12:%.3f%%\n",
         NV,maxe,sume/NV,100.0*ok6/NV,100.0*ok9/NV,100.0*ok12/NV);
  int REPS=50; cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  float best=1e30f,sum=0;
  for(int rr=0;rr<REPS;++rr){ CK(cudaEventRecord(a)); k_solve<<<GRID,TPB>>>(dV,dR,dCl,dCd,dphi,N,M,A0,INVDA,NG);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms,a,b)); best=fminf(best,ms); sum+=ms; }
  float mean=sum/REPS;
  printf("GPU(本文算子 fp64, RTX4090) N=%ld: %.3f ms(均)/%.3f(最优) → %.4f ns/解, %.3e 解/s\n",
         N,mean,best,mean*1e6/N,N/(mean/1e3));
  return 0;
}
