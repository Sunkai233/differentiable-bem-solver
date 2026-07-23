// 5MW BEMT 入流角 CPU 单核基线 (编译版, OpenFAST 的 Brent 括号法, 同残差) —— 公平对照 GPU
// 编译: gcc -O3 -march=native -funroll-loops cpu5mw.c -lm -o cpu5mw
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#define NNODE 19
static double Rhub=1.5, Rtip=63.0, Bb=3.0;
static double DEG=57.29577951308232, TBP=0.6366197723675814;
static float *ClG,*CdG; static int NG; static double A0,INVDA;
static long g_evals=0;

static double aflk(const float*G,int af,double ald){
  double x=(ald-A0)*INVDA; int i=(int)x; i=i<0?0:(i>NG-2?NG-2:i); double f=x-i;
  const float*g=G+(af-1)*NG; return (double)g[i]+((double)g[i+1]-(double)g[i])*f;
}
static double resid(double phi,double ch,double r,double th,int af,double Vx,double Vy,double tipC,double hubC){
  g_evals++;
  double sphi=sin(phi),cphi=cos(phi); if(fabs(sphi)<1e-12) sphi=1e-12;
  double ald=(phi-th)*DEG;
  double Cl=aflk(ClG,af,ald), Cd=aflk(CdG,af,ald);
  double Cx=Cl*cphi+Cd*sphi, Cy=Cl*sphi-Cd*cphi;
  double sn=fabs(sphi);
  double Ft=TBP*acos(fmin(1.0,exp(-tipC/sn))), Fh=TBP*acos(fmin(1.0,exp(-hubC/sn)));
  double F=fmax(Ft*Fh,1e-6);
  double sig=Bb*ch/(6.283185307179586*r);
  double k=sig*Cx/(4.0*F*sphi*sphi); double a;
  if(k<=2.0/3.0) a=k/(1.0+k);
  else{double t=2.0*F*k,g1=t-(10.0/9.0-F),g2=t-(4.0/3.0-F)*F,g3=t-(25.0/9.0-2.0*F);
       a=fabs(g3)<1e-6?1.0-0.5/sqrt(fabs(g2)):(g1-sqrt(fabs(g2)))/g3;}
  double lam=Vy/Vx; double kp=fabs(cphi)<1e-12?0.0:sig*Cy/(4.0*F*sphi*cphi);
  return sphi/(1.0-a)-cphi/lam*(1.0-kp);
}
// zbrent (Brent 1973), 同 OpenFAST/scipy
static double brent(double ch,double r,double th,int af,double Vx,double Vy,double tipC,double hubC){
  double a=1.490116e-8,b=1.5707963118,c,fa,fb,fc,d=0,e=0,p,q,rr,s,tol1,xm; int it;
  const double EPS=3e-16,tol=1e-12;
  fa=resid(a,ch,r,th,af,Vx,Vy,tipC,hubC); fb=resid(b,ch,r,th,af,Vx,Vy,tipC,hubC); c=b; fc=fb;
  for(it=0;it<100;it++){
    if((fb>0&&fc>0)||(fb<0&&fc<0)){c=a;fc=fa;d=b-a;e=d;}
    if(fabs(fc)<fabs(fb)){a=b;b=c;c=a;fa=fb;fb=fc;fc=fa;}
    tol1=2*EPS*fabs(b)+0.5*tol; xm=0.5*(c-b);
    if(fabs(xm)<=tol1||fb==0) return b;
    if(fabs(e)>=tol1&&fabs(fa)>fabs(fb)){
      s=fb/fa;
      if(a==c){p=2*xm*s;q=1-s;} else{q=fa/fc;rr=fb/fc;p=s*(2*xm*q*(q-rr)-(b-a)*(rr-1));q=(q-1)*(rr-1)*(s-1);}
      if(p>0)q=-q; p=fabs(p);
      if(2*p<fmin(3*xm*q-fabs(tol1*q),fabs(e*q))){e=d;d=p/q;} else{d=xm;e=d;}
    } else {d=xm;e=d;}
    a=b;fa=fb;
    b+= (fabs(d)>tol1)? d : (xm>0?tol1:-tol1);
    fb=resid(b,ch,r,th,af,Vx,Vy,tipC,hubC);
  }
  return b;
}
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");if(!p){printf("open %s\n",f);exit(1);}void*q=malloc(b);size_t g=fread(q,1,b,p);(void)g;fclose(p);return q;}
int main(int argc,char**argv){
  FILE*fm=fopen("g5/meta.bin","rb"); long meta[3]; int mi[2]; float mf[4];
  size_t g; g=fread(meta,8,3,fm);(void)g; g=fread(mi,4,2,fm); g=fread(mf,4,4,fm); fclose(fm);
  long N=meta[0],M=meta[1],nn=meta[2]; NG=mi[0]; A0=mf[0]; INVDA=1.0/mf[1];
  float*r=rd("g5/r.bin",nn*4),*tw=rd("g5/tw.bin",nn*4),*ch=rd("g5/ch.bin",nn*4); int*af=rd("g5/af.bin",nn*4);
  float*Vop=rd("g5/V.bin",M*4),*rpmop=rd("g5/rpm.bin",M*4);
  ClG=rd("g5/ClG.bin",8L*NG*4); CdG=rd("g5/CdG.bin",8L*NG*4);
  long NV=20000; double*ref=rd("g5/refphi.bin",NV*8);
  // 校验
  double maxe=0; long ev_sum=0,ev_max=0; long ok12=0;
  for(long i=0;i<NV;i++){int j=i%nn;long m=i/nn;double rr=Rhub+0;rr=r[j];
    double Vx=Vop[m],Vy=rpmop[m]*0.10471975512*rr,tc=Bb*(Rtip-rr)/(2*rr),hc=Bb*(rr-Rhub)/(2*Rhub);
    g_evals=0;
    double p=brent(ch[j],rr,tw[j],af[j],Vx,Vy,tc,hc); double e=fabs(p-ref[i]); if(e>maxe)maxe=e;
    if(e<1e-12)ok12++;
    ev_sum+=g_evals; if(g_evals>ev_max)ev_max=g_evals;}
  printf("CPU校验 max_err=%.2e  根正确率<1e-12=%.2f%%  Brent残差求值: 均值%.1f 最多%ld\n",
         maxe,100.0*ok12/NV,(double)ev_sum/NV,ev_max);
  // 计时 (单核, 全 N 或 子集)
  long NT = (N<2000000)?N:2000000;   // 计时子集(够稳定)
  struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
  volatile double acc=0;
  for(long i=0;i<NT;i++){int j=i%nn;long m=i/nn; double rr=r[j];
    double Vx=Vop[m],Vy=rpmop[m]*0.10471975512*rr,tc=Bb*(Rtip-rr)/(2*rr),hc=Bb*(rr-Rhub)/(2*Rhub);
    acc+=brent(ch[j],rr,tw[j],af[j],Vx,Vy,tc,hc);}
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double dt=(t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9;
  printf("CPU 单核 Brent(编译版, 同残差) %ld 解 用 %.3f s → %.0f 解/s, %.1f ns/解  (acc=%.3f)\n",
         NT,dt,NT/dt,dt*1e9/NT,acc);
  return 0;
}
