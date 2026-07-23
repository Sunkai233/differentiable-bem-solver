// 完整整机 600s 时域气动仿真: 5MW 转子, 3叶片×19节点(含方位角风切变)=57入流角/步, 时间步进
//   每步: 解57入流角 → 诱导/载荷 → 沿展积分推力扭矩 → 功率; 推进 T 步
//   对比 OpenFAST 原版 Brent  vs  本文算子(热启动+护栏割线): 整机仿真总墙钟 + 载荷时序一致性
// 编译: gcc -O3 -march=native sim600_full.c -lm -o sim600_full
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#define NB 19
static double Rhub=1.5,Rtip=63.0,Bb=3.0,Hub=90.0,rho=1.225;
static double DEG=57.29577951308232,TBP=0.6366197723675814;
static float *ClG,*CdG; static int NG; static double A0,INVDA;
static double r_n[NB],tw_n[NB],ch_n[NB]; static int af_n[NB];

static double aflk(const float*G,int af,double ald){
  double x=(ald-A0)*INVDA; int i=(int)x; i=i<0?0:(i>NG-2?NG-2:i); double f=x-i;
  const float*g=G+(af-1)*NG; return (double)g[i]+((double)g[i+1]-(double)g[i])*f;}
static double resid(double phi,double ch,double r,double th,int af,double Vx,double Vy,double tipC,double hubC){
  double sphi=sin(phi),cphi=cos(phi); if(fabs(sphi)<1e-12)sphi=1e-12;
  double ald=(phi-th)*DEG; double Cl=aflk(ClG,af,ald),Cd=aflk(CdG,af,ald);
  double Cx=Cl*cphi+Cd*sphi,Cy=Cl*sphi-Cd*cphi; double sn=fabs(sphi);
  double Ft=TBP*acos(fmin(1.0,exp(-tipC/sn))),Fh=TBP*acos(fmin(1.0,exp(-hubC/sn))); double F=fmax(Ft*Fh,1e-6);
  double sig=Bb*ch/(6.283185307179586*r); double k=sig*Cx/(4.0*F*sphi*sphi),a;
  if(k<=2.0/3.0)a=k/(1.0+k); else{double t=2.0*F*k,g1=t-(10.0/9.0-F),g2=t-(4.0/3.0-F)*F,g3=t-(25.0/9.0-2.0*F);a=fabs(g3)<1e-6?1.0-0.5/sqrt(fabs(g2)):(g1-sqrt(fabs(g2)))/g3;}
  double lam=Vy/Vx; double kp=fabs(cphi)<1e-12?0.0:sig*Cy/(4.0*F*sphi*cphi);
  return sphi/(1.0-a)-cphi/lam*(1.0-kp);}
// 收敛点取 a,Cx,Cy → 载荷
static void loads(double phi,double ch,double r,double th,int af,double Vx,double Vy,double tipC,double hubC,double*dT,double*dQ){
  double sphi=sin(phi),cphi=cos(phi); if(fabs(sphi)<1e-12)sphi=1e-12;
  double ald=(phi-th)*DEG; double Cl=aflk(ClG,af,ald),Cd=aflk(CdG,af,ald);
  double Cx=Cl*cphi+Cd*sphi,Cy=Cl*sphi-Cd*cphi; double sn=fabs(sphi);
  double Ft=TBP*acos(fmin(1.0,exp(-tipC/sn))),Fh=TBP*acos(fmin(1.0,exp(-hubC/sn))); double F=fmax(Ft*Fh,1e-6);
  double sig=Bb*ch/(6.283185307179586*r); double k=sig*Cx/(4.0*F*sphi*sphi),a;
  if(k<=2.0/3.0)a=k/(1.0+k); else{double t=2.0*F*k,g1=t-(10.0/9.0-F),g2=t-(4.0/3.0-F)*F,g3=t-(25.0/9.0-2.0*F);a=fabs(g3)<1e-6?1.0-0.5/sqrt(fabs(g2)):(g1-sqrt(fabs(g2)))/g3;}
  double kp=fabs(cphi)<1e-12?0.0:sig*Cy/(4.0*F*sphi*cphi); double ap=kp/(1.0-kp);
  double Vrel2=(Vx*(1-a))*(Vx*(1-a))+(Vy*(1+ap))*(Vy*(1+ap));
  *dT=0.5*rho*Vrel2*ch*Cx; *dQ=0.5*rho*Vrel2*ch*Cy*r;}
static double brent(double ch,double r,double th,int af,double Vx,double Vy,double tipC,double hubC,long*nev){
  double a=1.490116e-8,b=1.5707963118,c,fa,fb,fc,d=0,e=0,p,q,rr,s,tol1,xm; int it; const double EPS=3e-16,tol=1e-12;
  fa=resid(a,ch,r,th,af,Vx,Vy,tipC,hubC); fb=resid(b,ch,r,th,af,Vx,Vy,tipC,hubC);(*nev)+=2; c=b;fc=fb;
  for(it=0;it<100;it++){ if((fb>0&&fc>0)||(fb<0&&fc<0)){c=a;fc=fa;d=b-a;e=d;}
    if(fabs(fc)<fabs(fb)){a=b;b=c;c=a;fa=fb;fb=fc;fc=fa;}
    tol1=2*EPS*fabs(b)+0.5*tol; xm=0.5*(c-b); if(fabs(xm)<=tol1||fb==0)return b;
    if(fabs(e)>=tol1&&fabs(fa)>fabs(fb)){ s=fb/fa; if(a==c){p=2*xm*s;q=1-s;}else{q=fa/fc;rr=fb/fc;p=s*(2*xm*q*(q-rr)-(b-a)*(rr-1));q=(q-1)*(rr-1)*(s-1);} if(p>0)q=-q;p=fabs(p); if(2*p<fmin(3*xm*q-fabs(tol1*q),fabs(e*q))){e=d;d=p/q;}else{d=xm;e=d;}}else{d=xm;e=d;}
    a=b;fa=fb; b+=(fabs(d)>tol1)?d:(xm>0?tol1:-tol1); fb=resid(b,ch,r,th,af,Vx,Vy,tipC,hubC);(*nev)++; }
  return b;}
// 本文算子: 物理热启动 + 护栏割线
static double ours(double ch,double r,double th,int af,double Vx,double Vy,double tipC,double hubC,double p0,long*nev){
  double lo=1.490116e-8,hi=1.5707963118; double fa=resid(lo,ch,r,th,af,Vx,Vy,tipC,hubC),fb=resid(hi,ch,r,th,af,Vx,Vy,tipC,hubC);(*nev)+=2;
  double x0=p0<lo?lo:(p0>hi?hi:p0),f0=resid(x0,ch,r,th,af,Vx,Vy,tipC,hubC);(*nev)++;
  if(fa*f0<0){hi=x0;fb=f0;}else if(fb*f0<0){lo=x0;fa=f0;}
  double x1=x0-1e-3; if(x1<lo)x1=lo; double f1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC);(*nev)++;
  for(int it=0;it<40;it++){ if(fabs(f1)<1e-11||(hi-lo)<1e-13)break;
    if(fa*f1<0){hi=x1;fb=f1;}else if(fb*f1<0){lo=x1;fa=f1;}
    double df=f1-f0,x2=(fabs(df)>1e-300)?x1-f1*(x1-x0)/df:0.5*(lo+hi); if(!(x2>lo&&x2<hi))x2=0.5*(lo+hi);
    x0=x1;f0=f1;x1=x2;f1=resid(x1,ch,r,th,af,Vx,Vy,tipC,hubC);(*nev)++; }
  return x1;}
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");void*q=malloc(b);size_t g=fread(q,1,b,p);(void)g;fclose(p);return q;}
// 完整整机时域: 推进 T 步, 每步 57 入流角(3叶片×19节点,含方位+风切变)
static double run_sim(int method,double dt,long T,double*Pacc,double*Tacc,long*nev){
  double Vsch[5]={3,5,7,9,11.4},Rsch[5]={6.97,7.51,8.47,10.30,12.10};
  struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
  double Psum=0,Tsum=0; *nev=0; double omega=0,psi=0;
  for(long s=0;s<T;s++){
    double t=s*dt;
    double Vmean=8.0+2.0*sin(2*M_PI*t/60.0)+1.0*sin(2*M_PI*t/13.0); if(Vmean<4)Vmean=4; if(Vmean>11.4)Vmean=11.4;
    double rpm; { double v=Vmean; int i=0; while(i<3&&v>Vsch[i+1])i++; double f=(v-Vsch[i])/(Vsch[i+1]-Vsch[i]); rpm=Rsch[i]+f*(Rsch[i+1]-Rsch[i]); }
    omega=rpm*M_PI/30.0; psi+=omega*dt;
    double Ttot=0,Qtot=0;
    for(int b=0;b<3;b++){ double psib=psi+b*2.0*M_PI/3.0;
      for(int j=0;j<NB;j++){ double r=r_n[j],ch=ch_n[j],th=tw_n[j]; int af=af_n[j];
        double z=Hub+r*cos(psib); double Vsh=Vmean*pow(fmax(z,1.0)/Hub,0.2);  // 幂律风切变
        double Vx=Vsh,Vy=omega*r,tipC=Bb*(Rtip-r)/(2*r),hubC=Bb*(r-Rhub)/(2*Rhub);
        double phi; if(method==0) phi=brent(ch,r,th,af,Vx,Vy,tipC,hubC,nev);
                    else phi=ours(ch,r,th,af,Vx,Vy,tipC,hubC,atan2(Vx,Vy),nev);
        double dT,dQ; loads(phi,ch,r,th,af,Vx,Vy,tipC,hubC,&dT,&dQ);
        // 节点积分权重(梯形, 沿展)
        double dr = (j==0)?(r_n[1]-r_n[0])*0.5 : (j==NB-1)?(r_n[NB-1]-r_n[NB-2])*0.5 : (r_n[j+1]-r_n[j-1])*0.5;
        Ttot+=dT*dr; Qtot+=dQ*dr;
      } }
    Psum+=omega*Qtot*dt; Tsum+=Ttot*dt;   // 时间积分(用于一致性校验)
  }
  clock_gettime(CLOCK_MONOTONIC,&t1);
  *Pacc=Psum; *Tacc=Tsum;
  return (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9;
}
int main(int argc,char**argv){
  FILE*fm=fopen("g5/meta.bin","rb");long meta[3];int mi[2];float mf[4];size_t g;
  g=fread(meta,8,3,fm);g=fread(mi,4,2,fm);g=fread(mf,4,4,fm);fclose(fm);
  long nn=meta[2]; NG=mi[0]; A0=mf[0]; INVDA=1.0/mf[1];
  float*r=rd("g5/r.bin",nn*4),*tw=rd("g5/tw.bin",nn*4),*ch=rd("g5/ch.bin",nn*4);int*af=rd("g5/af.bin",nn*4);
  for(int i=0;i<NB;i++){r_n[i]=r[i];tw_n[i]=tw[i];ch_n[i]=ch[i];af_n[i]=af[i];}
  ClG=rd("g5/ClG.bin",8L*NG*4); CdG=rd("g5/CdG.bin",8L*NG*4);
  double dt=0.0125, Tsim=600.0; long T=(long)(Tsim/dt);
  printf("=== 完整整机 600s 时域气动仿真 (5MW, dt=%.4fs, T=%ld 步, 每步57入流角) ===\n",dt,T);
  double Pb,Tb,Po,To; long nb,no;
  double tb=run_sim(0,dt,T,&Pb,&Tb,&nb);
  double to=run_sim(1,dt,T,&Po,&To,&no);
  long tot=(long)T*57;
  printf("OpenFAST 原版 Brent: 整机600s仿真 %.3f s, %ld 入流角求解(%.1f次求值/解), 功率积分=%.6e\n",tb,tot,(double)nb/tot,Pb);
  printf("本文算子(热启动+割线): 整机600s仿真 %.3f s, %ld 入流角求解(%.1f次求值/解), 功率积分=%.6e\n",to,tot,(double)no/tot,Po);
  printf("载荷一致性: 功率相对差=%.2e, 推力相对差=%.2e\n",fabs(Pb-Po)/fabs(Pb),fabs(Tb-To)/fabs(Tb));
  printf("整机仿真总加速(本文/原版)= %.2f×  (求值数 %.1f→%.1f)\n",tb/to,(double)nb/tot,(double)no/tot);
  return 0;
}
