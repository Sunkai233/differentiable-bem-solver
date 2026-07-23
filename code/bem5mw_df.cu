// 5MW 查表 BEMT 入流角批量求解 —— df32(双单精度)档: 近 fp64 精度, fp32 速度
//   phi 链(sin/cos/感应因子/残差差)用 double-float; 翼型查表与叶尖损失用 fp32(网格本就fp32限~1e-7)
// 编译: nvcc -O3 -arch=sm_89 bem5mw_df.cu -o bem5mwdf
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){printf("CUDA err %d\n",e);exit(1);}}while(0)

struct df { float h,l; };
__device__ __forceinline__ df mkdf(float a){return {a,0.f};}
__device__ __forceinline__ df two_sum(float a,float b){float s=__fadd_rn(a,b);float bb=__fsub_rn(s,a);float e=__fadd_rn(__fsub_rn(a,__fsub_rn(s,bb)),__fsub_rn(b,bb));return {s,e};}
__device__ __forceinline__ df two_prod(float a,float b){float p=__fmul_rn(a,b);float e=__fmaf_rn(a,b,-p);return {p,e};}
__device__ __forceinline__ df df_add(df a,df b){df s=two_sum(a.h,b.h);float e=__fadd_rn(s.l,__fadd_rn(a.l,b.l));float h=__fadd_rn(s.h,e);return {h,__fadd_rn(e,__fsub_rn(s.h,h))};}
__device__ __forceinline__ df df_sub(df a,df b){return df_add(a,df{-b.h,-b.l});}
__device__ __forceinline__ df df_mul(df a,df b){df p=two_prod(a.h,b.h);float e=__fadd_rn(p.l,__fadd_rn(__fmul_rn(a.h,b.l),__fmul_rn(a.l,b.h)));float h=__fadd_rn(p.h,e);return {h,__fadd_rn(e,__fsub_rn(p.h,h))};}
__device__ __forceinline__ df df_mulf(df a,float b){return df_mul(a,mkdf(b));}
__device__ __forceinline__ df df_div(df a,df b){float q=a.h/b.h; df r=df_sub(a,df_mul(mkdf(q),b)); float q2=(r.h+r.l)/b.h; return df_add(mkdf(q),mkdf(q2));}
__device__ __forceinline__ df df_sqrt(df a){ if(a.h<=0.f) return mkdf(0.f); float q=sqrtf(a.h); df r=df_sub(a,df_mul(mkdf(q),mkdf(q))); float c=(r.h+r.l)/(2.f*q); return df_add(mkdf(q),mkdf(c)); }
__device__ __forceinline__ float df_v(df a){return a.h+a.l;}
// sin/cos on [0,pi/2] via df Taylor (range small, no reduction)
__device__ void df_sincos(df x, df* s, df* c){
  df x2=df_mul(x,x);
  // sin = x*(1 + x2*(c1 + x2*(c2 + ...)))  c_k = (-1)^k/(2k+1)!
  const float sc[]={-1.f/6,1.f/120,-1.f/5040,1.f/362880,-1.f/39916800,1.f/6227020800.f,-1.f/1307674368000.f};
  df p=mkdf(sc[6]);
  #pragma unroll
  for(int k=5;k>=0;--k) p=df_add(mkdf(sc[k]),df_mul(x2,p));
  *s=df_mul(x,df_add(mkdf(1.f),df_mul(x2,p)));
  // cos = 1 + x2*(d0 + x2*(d1 + ...)) d_k=(-1)^(k+1)/(2k+2)!
  const float cc[]={-1.f/2,1.f/24,-1.f/720,1.f/40320,-1.f/3628800,1.f/479001600.f,-1.f/87178291200.f};
  df q=mkdf(cc[6]);
  #pragma unroll
  for(int k=5;k>=0;--k) q=df_add(mkdf(cc[k]),df_mul(x2,q));
  *c=df_add(mkdf(1.f),df_mul(x2,q));
}
constexpr int NNODE=19;
__constant__ float c_r[NNODE],c_tw[NNODE],c_ch[NNODE]; __constant__ int c_af[NNODE];
__device__ const float Bb=3.f,Rhub=1.5f,Rtip=63.f,DEG=57.295779513f,TBP=0.636619772f;
__device__ __forceinline__ float aflk(const float*G,int af,float ald,float A0,float INVDA,int NG){
  float x=(ald-A0)*INVDA; int i=(int)x; i=i<0?0:(i>NG-2?NG-2:i); float f=x-i;
  const float*g=G+(af-1)*NG; return g[i]+(g[i+1]-g[i])*f;}
// df 残差
__device__ df resid(df phi,float ch,float r,float th,int af,float Vx,float Vy,float tipC,float hubC,const float*ClG,const float*CdG,float A0,float INVDA,int NG){
  df sphi,cphi; df_sincos(phi,&sphi,&cphi);
  float sh=sphi.h; if(fabsf(sh)<1e-12f) sh=1e-12f;
  float ald=(df_v(phi)-th)*DEG;
  float Cl=aflk(ClG,af,ald,A0,INVDA,NG),Cd=aflk(CdG,af,ald,A0,INVDA,NG);
  df Cx=df_add(df_mulf(cphi,Cl),df_mulf(sphi,Cd));   // Cl*cos+Cd*sin
  df Cy=df_sub(df_mulf(sphi,Cl),df_mulf(cphi,Cd));   // Cl*sin-Cd*cos
  float sn=fabsf(sh);
  float Ft=TBP*acosf(fminf(1.f,expf(-tipC/sn))), Fh=TBP*acosf(fminf(1.f,expf(-hubC/sn)));
  float F=fmaxf(Ft*Fh,1e-6f);
  float sig=Bb*ch/(6.2831853f*r);
  df s2=df_mul(sphi,sphi);                            // sin^2 (df, 关键!)
  df k=df_div(df_mulf(Cx,sig),df_mulf(s2,4.f*F));
  df a;
  float kh=df_v(k);
  if(kh<=2.f/3.f) a=df_div(k,df_add(mkdf(1.f),k));    // a=k/(1+k) (df)
  else{ float t=2.f*F*kh,g1=t-(10.f/9.f-F),g2=t-(4.f/3.f-F)*F,g3=t-(25.f/9.f-2.f*F);
        a=mkdf(fabsf(g3)<1e-6f?1.f-0.5f/sqrtf(fabsf(g2)):(g1-sqrtf(fabsf(g2)))/g3); } // 高推力段 fp32(占比小)
  float lam=Vy/Vx;
  df kp = fabsf(cphi.h)<1e-12f? mkdf(0.f): df_div(df_mulf(Cy,sig),df_mulf(df_mul(sphi,cphi),4.f*F));
  // R = sphi/(1-a) - cphi/lam*(1-kp)
  df T1=df_div(sphi,df_sub(mkdf(1.f),a));
  df T2=df_mulf(df_mul(cphi,df_sub(mkdf(1.f),kp)),1.f/lam);
  return df_sub(T1,T2);
}
__global__ void k_solve(const float*Vop,const float*rpmop,const float*ClG,const float*CdG,double*phi,long N,long M,float A0,float INVDA,int NG){
  for(long i=blockIdx.x*(long)blockDim.x+threadIdx.x;i<N;i+=(long)gridDim.x*blockDim.x){
    int j=i%NNODE; long m=i/NNODE;
    float r=c_r[j],th=c_tw[j],ch=c_ch[j]; int af=c_af[j];
    float V=Vop[m],om=rpmop[m]*0.10471975512f,Vx=V,Vy=om*r;
    float tipC=Bb*(Rtip-r)/(2.f*r),hubC=Bb*(r-Rhub)/(2.f*Rhub);
    df lo=mkdf(1.49e-8f),hi=mkdf(1.5707963f);
    df fa=resid(lo,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    df fb=resid(hi,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    df p0=mkdf(fminf(fmaxf(atan2f(Vx,Vy),lo.h),hi.h));
    df f0=resid(p0,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    if(fa.h*f0.h<0){hi=p0;fb=f0;} else if(fb.h*f0.h<0){lo=p0;fa=f0;}
    df x0=p0,x1=df_add(p0,mkdf(-1e-3f)); if(x1.h<lo.h)x1=lo; if(x1.h>hi.h)x1=hi;
    df ff0=f0,ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    for(int it=0;it<40;++it){
      if(fabsf(df_v(ff1))<1e-11f||(hi.h-lo.h)<1e-9f) break;
      if(fa.h*ff1.h<0){hi=x1;fb=ff1;} else if(fb.h*ff1.h<0){lo=x1;fa=ff1;}
      df dfd=df_sub(ff1,ff0); df x2;
      if(fabsf(dfd.h)>1e-30f) x2=df_sub(x1,df_div(df_mul(ff1,df_sub(x1,x0)),dfd));
      else x2=df_mulf(df_add(lo,hi),0.5f);
      if(!(x2.h>lo.h&&x2.h<hi.h)) x2=df_mulf(df_add(lo,hi),0.5f);
      x0=x1;ff0=ff1;x1=x2; ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC,ClG,CdG,A0,INVDA,NG);
    }
    phi[i]=(double)x1.h+(double)x1.l;
  }
}
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");void*q=malloc(b);size_t g=fread(q,1,b,p);(void)g;fclose(p);return q;}
int main(){
  FILE*fm=fopen("g5/meta.bin","rb");long meta[3];int mi[2];float mf[4];size_t g;
  g=fread(meta,8,3,fm);g=fread(mi,4,2,fm);g=fread(mf,4,4,fm);fclose(fm);
  long N=meta[0],M=meta[1],nn=meta[2];int NG=mi[0];float A0=mf[0],INVDA=1.f/mf[1];
  float*r=(float*)rd("g5/r.bin",nn*4),*tw=(float*)rd("g5/tw.bin",nn*4),*ch=(float*)rd("g5/ch.bin",nn*4);int*af=(int*)rd("g5/af.bin",nn*4);
  float*Vop=(float*)rd("g5/V.bin",M*4),*rpmop=(float*)rd("g5/rpm.bin",M*4),*ClG=(float*)rd("g5/ClG.bin",8L*NG*4),*CdG=(float*)rd("g5/CdG.bin",8L*NG*4);
  CK(cudaMemcpyToSymbol(c_r,r,nn*4));CK(cudaMemcpyToSymbol(c_tw,tw,nn*4));CK(cudaMemcpyToSymbol(c_ch,ch,nn*4));CK(cudaMemcpyToSymbol(c_af,af,nn*4));
  float*dV,*dR,*dCl,*dCd;double*dphi;
  CK(cudaMalloc(&dV,M*4));CK(cudaMemcpy(dV,Vop,M*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dR,M*4));CK(cudaMemcpy(dR,rpmop,M*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dCl,8L*NG*4));CK(cudaMemcpy(dCl,ClG,8L*NG*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dCd,8L*NG*4));CK(cudaMemcpy(dCd,CdG,8L*NG*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dphi,N*8));
  int TPB=128,GRID=4096;
  k_solve<<<GRID,TPB>>>(dV,dR,dCl,dCd,dphi,N,M,A0,INVDA,NG);CK(cudaDeviceSynchronize());
  long NV=20000;double*ref=(double*)rd("g5/refphi.bin",NV*8);
  double*hphi=(double*)malloc(N*8);CK(cudaMemcpy(hphi,dphi,N*8,cudaMemcpyDeviceToHost));
  double maxe=0,sume=0;long o6=0,o7=0,o9=0;
  for(long i=0;i<NV;++i){double e=fabs(hphi[i]-ref[i]);maxe=fmax(maxe,e);sume+=e;if(e<1e-6)o6++;if(e<1e-7)o7++;if(e<1e-9)o9++;}
  printf("[df32] 校验 vs fp64参考: max=%.2e mean=%.2e  <1e-6:%.2f%% <1e-7:%.2f%% <1e-9:%.2f%%\n",maxe,sume/NV,100.0*o6/NV,100.0*o7/NV,100.0*o9/NV);
  int REPS=100;cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));float best=1e30f,sum=0;
  for(int rr=0;rr<REPS;++rr){CK(cudaEventRecord(a));k_solve<<<GRID,TPB>>>(dV,dR,dCl,dCd,dphi,N,M,A0,INVDA,NG);CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));best=fminf(best,ms);sum+=ms;}
  float mean=sum/REPS;
  printf("[df32] GPU RTX4090 N=%ld: %.3f ms → %.4f ns/解, %.3e 解/s, 对CPU单核(9.3e5)=%.0f×\n",N,mean,mean*1e6/N,N/(mean/1e3),(N/(mean/1e3))/9.3e5);
  return 0;
}
