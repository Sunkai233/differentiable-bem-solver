// 单机一步 57 入流角求解 (真实OpenFAST 5MW数据) CPU单核基准: Brent(OpenFAST法) 与 本文割线
// gcc -O3 -march=native -funroll-loops cpu57.c -lm -o cpu57
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
static int N,nAF,NG,nB; static double A0,DA,INVDA;
static double *ClG,*CdG,*Vx,*Vy,*r,*chord,*theta,*tipC,*hubC,*phiref;
static int *af,*active;
static const double Pi=3.14159265358979324, TBP=0.63661977236758134;
static double aflk(const double*G,int a,double ald){
  double x=(ald-A0)*INVDA; int i=(int)x; i=i<0?0:(i>NG-2?NG-2:i); double f=x-i;
  const double*g=G+a*NG; return g[i]+(g[i+1]-g[i])*f;
}
static double resid(double phi,int idx){
  double th=theta[idx],vx=Vx[idx],vy=Vy[idx],rr=r[idx],ch=chord[idx],tc=tipC[idx],hc=hubC[idx];
  int a_f=af[idx];
  double sphi=sin(phi),cphi=cos(phi); if(fabs(sphi)<1e-10)return 1e10;
  double ald=(phi-th)*180.0/Pi; double al=fmod(ald+180.0,360.0)-180.0;
  double Cl=aflk(ClG,a_f,al),Cd=aflk(CdG,a_f,al);
  double Cx=Cl*cphi, Cy=Cl*sphi;           // AIDrag=False,TIDrag=False(本算例)
  double sn=fabs(sphi),F=1.0;
  if(sn>1.11e-14){ F*=TBP*acos(fmin(1.0,exp(-tc/sn))); F*=TBP*acos(fmin(1.0,exp(-hc/sn))); }
  if(F<1e-4)F=1e-4;
  double sig=nB*ch/(2.0*Pi*rr); double k=sig*Cx/(4.0*F*sphi*sphi); double a;
  if(k<=2.0/3.0)a=k/(1.0+k);
  else{double g1=2*F*k-(10.0/9-F),g2=2*F*k-F*(4.0/3-F),g3=2*F*k-(25.0/9-2*F);
       a=fabs(g3)>1e-6?(g1-sqrt(fabs(g2)))/g3:1.0-0.5/sqrt(fabs(g2));}
  double lam=vy/vx; double kp=0.0; if(fabs(sphi*cphi)>1e-10)kp=sig*Cy/(4.0*F*sphi*cphi);
  return sphi/(1.0-a)-cphi/lam*(1.0-kp);
}
static double brent(int idx){
  double a=1.490116e-8,b=1.5707963118,c,fa,fb,fc,d=0,e=0,p,q,rr,s,tol1,xm;int it;
  const double EPS=3e-16,tol=1e-12; fa=resid(a,idx);fb=resid(b,idx);c=b;fc=fb;
  for(it=0;it<100;it++){
    if((fb>0&&fc>0)||(fb<0&&fc<0)){c=a;fc=fa;d=b-a;e=d;}
    if(fabs(fc)<fabs(fb)){a=b;b=c;c=a;fa=fb;fb=fc;fc=fa;}
    tol1=2*EPS*fabs(b)+0.5*tol;xm=0.5*(c-b);
    if(fabs(xm)<=tol1||fb==0)return b;
    if(fabs(e)>=tol1&&fabs(fa)>fabs(fb)){s=fb/fa;
      if(a==c){p=2*xm*s;q=1-s;}else{q=fa/fc;rr=fb/fc;p=s*(2*xm*q*(q-rr)-(b-a)*(rr-1));q=(q-1)*(rr-1)*(s-1);}
      if(p>0)q=-q;p=fabs(p);
      if(2*p<fmin(3*xm*q-fabs(tol1*q),fabs(e*q))){e=d;d=p/q;}else{d=xm;e=d;}
    }else{d=xm;e=d;}
    a=b;fa=fb;b+=(fabs(d)>tol1)?d:(xm>0?tol1:-tol1);fb=resid(b,idx);
  } return b;
}
static double ours(int idx){
  double lo=1.49e-8,hi=1.5707963118;
  double fa=resid(lo,idx),fb=resid(hi,idx);
  double x0=atan2(Vx[idx],Vy[idx]); if(!(x0>lo&&x0<hi))x0=0.5*(lo+hi);
  double f0=resid(x0,idx);
  if(fa*f0<0){hi=x0;fb=f0;}else if(fb*f0<0){lo=x0;fa=f0;}
  double x1=x0-1e-3; if(!(x1>lo&&x1<hi))x1=0.5*(lo+hi);
  double ff0=f0,ff1=resid(x1,idx);
  for(int it=0;it<40;it++){
    if(fabs(ff1)<1e-12||(hi-lo)<1e-13)break;
    if(fa*ff1<0){hi=x1;fb=ff1;}else if(fb*ff1<0){lo=x1;fa=ff1;}
    double df=ff1-ff0,x2=(fabs(df)>1e-300)?x1-ff1*(x1-x0)/df:0.5*(lo+hi);
    if(!(x2>lo&&x2<hi))x2=0.5*(lo+hi);
    x0=x1;ff0=ff1;x1=x2;ff1=resid(x1,idx);
  } return x1;
}
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");if(!p){printf("open %s\n",f);exit(1);}void*q=malloc(b);size_t g=fread(q,1,b,p);(void)g;fclose(p);return q;}
int main(){
  int*meta=rd("/tmp/bem57/meta.i32",16); N=meta[0];nAF=meta[1];NG=meta[2];nB=meta[3];
  double*ag=rd("/tmp/bem57/agrid.f64",16); A0=ag[0];DA=ag[1];INVDA=1.0/DA;
  Vx=rd("/tmp/bem57/Vx.f64",N*8);Vy=rd("/tmp/bem57/Vy.f64",N*8);r=rd("/tmp/bem57/r.f64",N*8);
  chord=rd("/tmp/bem57/chord.f64",N*8);theta=rd("/tmp/bem57/theta.f64",N*8);
  tipC=rd("/tmp/bem57/tipC.f64",N*8);hubC=rd("/tmp/bem57/hubC.f64",N*8);phiref=rd("/tmp/bem57/phiref.f64",N*8);
  af=rd("/tmp/bem57/af.i32",N*4);active=rd("/tmp/bem57/active.i32",N*4);
  ClG=rd("/tmp/bem57/ClG.f64",(long)nAF*NG*8);CdG=rd("/tmp/bem57/CdG.f64",(long)nAF*NG*8);
  int nact=0; for(int i=0;i<N;i++)nact+=active[i];
  printf("真实OpenFAST 5MW单机一步: N=%d 节点(3叶片x19), 非固定求解=%d\n",N,nact);
  // 校验
  double meb=0,meo=0;
  for(int i=0;i<N;i++) if(active[i]){double pb=brent(i),po=ours(i);
    if(fabs(pb-phiref[i])>meb)meb=fabs(pb-phiref[i]); if(fabs(po-phiref[i])>meo)meo=fabs(po-phiref[i]);}
  printf("校验vs OpenFAST phi: Brent max=%.2e  本文 max=%.2e\n",meb,meo);
  long R=200000; struct timespec t0,t1; volatile double acc;
  // Brent 一步(57个)纯计算
  acc=0; clock_gettime(CLOCK_MONOTONIC,&t0);
  for(long rep=0;rep<R;rep++){double s=0; for(int i=0;i<N;i++) if(active[i]) s+=brent(i); acc+=s;}
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double tb=((t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9)/R;
  // 本文 一步纯计算
  acc=0; clock_gettime(CLOCK_MONOTONIC,&t0);
  for(long rep=0;rep<R;rep++){double s=0; for(int i=0;i<N;i++) if(active[i]) s+=ours(i); acc+=s;}
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double to=((t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9)/R;
  printf("CPU单核 一步57解 纯计算时间: Brent %.2f us  本文 %.2f us  (R=%ld次平均, acc=%.1f)\n",tb*1e6,to*1e6,R,(double)acc);
  return 0;
}
