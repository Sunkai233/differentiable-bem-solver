// 真实5MW查表BEMT上, 本文算子的验证指标: 迭代/求值次数, 收敛阶轨迹, 隐式微分梯度 vs 有限差分
// gcc -O3 -march=native verify5mw.c -lm -o verify5mw
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define NNODE 19
static double Rhub=1.5,Rtip=63.0,Bb=3.0,DEG=57.29577951308232,TBP=0.6366197723675814;
static float *ClG,*CdG; static int NG; static double A0,INVDA;
static long g_evals=0;
static double aflk(const float*G,int af,double ald){
  double x=(ald-A0)*INVDA;int i=(int)x;i=i<0?0:(i>NG-2?NG-2:i);double f=x-i;
  const float*g=G+(af-1)*NG;return (double)g[i]+((double)g[i+1]-(double)g[i])*f;}
// 残差以风速V为可微参数显式传入(Vy=om*r 固定, Vx=V)
static double resid(double phi,double ch,double r,double th,int af,double Vx,double Vy,double tipC,double hubC){
  g_evals++;
  double sphi=sin(phi),cphi=cos(phi); if(fabs(sphi)<1e-12)sphi=1e-12;
  double ald=(phi-th)*DEG; double Cl=aflk(ClG,af,ald),Cd=aflk(CdG,af,ald);
  double Cx=Cl*cphi+Cd*sphi,Cy=Cl*sphi-Cd*cphi; double sn=fabs(sphi);
  double Ft=TBP*acos(fmin(1.0,exp(-tipC/sn))),Fh=TBP*acos(fmin(1.0,exp(-hubC/sn)));
  double F=fmax(Ft*Fh,1e-6); double sig=Bb*ch/(6.283185307179586*r);
  double k=sig*Cx/(4.0*F*sphi*sphi); double a;
  if(k<=2.0/3.0)a=k/(1.0+k);
  else{double t=2.0*F*k,g1=t-(10.0/9.0-F),g2=t-(4.0/3.0-F)*F,g3=t-(25.0/9.0-2.0*F);
       a=fabs(g3)<1e-6?1.0-0.5/sqrt(fabs(g2)):(g1-sqrt(fabs(g2)))/g3;}
  double lam=Vy/Vx; double kp=fabs(cphi)<1e-12?0.0:sig*Cy/(4.0*F*sphi*cphi);
  return sphi/(1.0-a)-cphi/lam*(1.0-kp);
}
// 本文算子: 物理热启动(atan2) + 维护变号区间的护栏割线(超线性,无导数), 定步上限
static double solve(double ch,double r,double th,int af,double Vx,double Vy,double tipC,double hubC,int*iters,double*trace,double root_true){
  double lo=1.490116e-8,hi=1.5707963118;
  double fa=resid(lo,ch,r,th,af,Vx,Vy,tipC,hubC),fb=resid(hi,ch,r,th,af,Vx,Vy,tipC,hubC);
  double p0=fmin(fmax(atan2(Vx,Vy),lo),hi),f0=resid(p0,ch,r,th,af,Vx,Vy,tipC,hubC);
  if(fa*f0<0){hi=p0;fb=f0;}else if(fb*f0<0){lo=p0;fa=f0;}
  double x0=p0,x1=fmin(fmax(p0-1e-3,lo),hi),ff0=f0,ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC);
  int it; for(it=0;it<60;++it){
    if(trace)trace[it]=fabs(x1-root_true);
    if(fabs(ff1)<1e-12||(hi-lo)<1e-13)break;
    if(fa*ff1<0){hi=x1;fb=ff1;}else if(fb*ff1<0){lo=x1;fa=ff1;}
    double df=ff1-ff0,x2=(fabs(df)>1e-300)?x1-ff1*(x1-x0)/df:0.5*(lo+hi);
    if(!(x2>lo&&x2<hi))x2=0.5*(lo+hi);
    x0=x1;ff0=ff1;x1=x2;ff1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC);
  }
  if(iters)*iters=it+1; return x1;
}
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");if(!p){printf("open %s\n",f);exit(1);}void*q=malloc(b);size_t g=fread(q,1,b,p);(void)g;fclose(p);return q;}
int main(){
  FILE*fm=fopen("g5/meta.bin","rb");long meta[3];int mi[2];float mf[4];size_t g;
  g=fread(meta,8,3,fm);(void)g;g=fread(mi,4,2,fm);g=fread(mf,4,4,fm);fclose(fm);
  long N=meta[0],M=meta[1],nn=meta[2];NG=mi[0];A0=mf[0];INVDA=1.0/mf[1];
  float*r=rd("g5/r.bin",nn*4),*tw=rd("g5/tw.bin",nn*4),*ch=rd("g5/ch.bin",nn*4);int*af=rd("g5/af.bin",nn*4);
  float*Vop=rd("g5/V.bin",M*4),*rpmop=rd("g5/rpm.bin",M*4);
  ClG=rd("g5/ClG.bin",8L*NG*4);CdG=rd("g5/CdG.bin",8L*NG*4);
  long NV=20000; double*ref=rd("g5/refphi.bin",NV*8);
  // (1) 迭代/求值次数 + 根精度
  long it_sum=0,it_max=0,ev_sum=0,ev_max=0,ok6=0; double maxe=0;
  for(long i=0;i<NV;i++){int j=i%nn;long m=i/nn;double rr=r[j];
    double Vx=Vop[m],Vy=rpmop[m]*0.10471975512*rr,tc=Bb*(Rtip-rr)/(2*rr),hc=Bb*(rr-Rhub)/(2*Rhub);
    int it; g_evals=0; double p=solve(ch[j],rr,tw[j],af[j],Vx,Vy,tc,hc,&it,NULL,0);
    double e=fabs(p-ref[i]); if(e>maxe)maxe=e; if(e<1e-6)ok6++;
    it_sum+=it; if(it>it_max)it_max=it; ev_sum+=g_evals; if(g_evals>ev_max)ev_max=g_evals;}
  printf("[本文算子] 迭代次数 均值%.1f 最多%ld | 残差求值 均值%.1f 最多%ld | 根<1e-6=%.2f%% max_err=%.2e\n",
         (double)it_sum/NV,it_max,(double)ev_sum/NV,ev_max,100.0*ok6/NV,maxe);
  // (2) 收敛阶轨迹 (取一典型样本, 先用高精度求真根)
  long is=12345;{int j=is%nn;long m=is/nn;double rr=r[j];
    double Vx=Vop[m],Vy=rpmop[m]*0.10471975512*rr,tc=Bb*(Rtip-rr)/(2*rr),hc=Bb*(rr-Rhub)/(2*Rhub);
    double rt=solve(ch[j],rr,tw[j],af[j],Vx,Vy,tc,hc,NULL,NULL,0); // 充分收敛=真根
    double tr[60]; int it; solve(ch[j],rr,tw[j],af[j],Vx,Vy,tc,hc,&it,tr,rt);
    printf("[收敛阶@样本%ld] 逐步根误差:",is);
    for(int k=0;k<it&&k<10;k++)printf(" %.1e",tr[k]); printf("\n");}
  // (3) 隐式微分梯度 dphi/dV vs 中心有限差分 (全样本)
  double gmax=0,gsum=0; long gok=0;
  for(long i=0;i<NV;i++){int j=i%nn;long m=i/nn;double rr=r[j];
    double Vx=Vop[m],Vy=rpmop[m]*0.10471975512*rr,tc=Bb*(Rtip-rr)/(2*rr),hc=Bb*(rr-Rhub)/(2*Rhub);
    double p=solve(ch[j],rr,tw[j],af[j],Vx,Vy,tc,hc,NULL,NULL,0);
    double hphi=1e-6,hV=Vx*1e-6;
    double dRdphi=(resid(p+hphi,ch[j],rr,tw[j],af[j],Vx,Vy,tc,hc)-resid(p-hphi,ch[j],rr,tw[j],af[j],Vx,Vy,tc,hc))/(2*hphi);
    double dRdV  =(resid(p,ch[j],rr,tw[j],af[j],Vx+hV,Vy,tc,hc)-resid(p,ch[j],rr,tw[j],af[j],Vx-hV,Vy,tc,hc))/(2*hV);
    double dphidV_ift = -dRdV/dRdphi;                          // 隐式微分(闭式)
    double pp=solve(ch[j],rr,tw[j],af[j],Vx+hV,Vy,tc,hc,NULL,NULL,0);
    double pm=solve(ch[j],rr,tw[j],af[j],Vx-hV,Vy,tc,hc,NULL,NULL,0);
    double dphidV_fd=(pp-pm)/(2*hV);                            // 整体重解有限差分(独立校核)
    double rel=fabs(dphidV_ift-dphidV_fd)/(fabs(dphidV_fd)+1e-12);
    gsum+=rel; if(rel>gmax)gmax=rel; if(rel<1e-6)gok++;}
  printf("[梯度 dphi/dV] 隐式微分 vs 有限差分: 相对误差 均值%.2e max%.2e | <1e-6=%.2f%%\n",
         gsum/NV,gmax,100.0*gok/NV);
  return 0;
}
