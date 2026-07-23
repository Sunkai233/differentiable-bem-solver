// CPU基线: OpenFAST原样, 不用本文任何优化 = Brent括号法 + 翼型表二分查找(非等距原始极曲线)
// 对照: cpu57.c 用了本文优化(割线热启动 + O(1)等距查表)
// gcc -O3 -march=native -funroll-loops cpu57_base.c -lm -o cpu57_base
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
static int N,nAF,NG,nB;
static double *Vx,*Vy,*r,*chord,*theta,*tipC,*hubC,*phiref;
static int *af,*active;
// 原始非等距极曲线
static double *rawA,*rawCl,*rawCd; static int *rawOff,*rawLen;
static const double Pi=3.14159265358979324, TBP=0.63661977236758134;

// OpenFAST 风格: 二分查找 + 线性插值 (未优化路径)
static double interp1d(const double*X,const double*Y,int off,int n,double xq){
  if(n<2) return n==1?Y[off]:0.0;
  const double*x=X+off; const double*y=Y+off;
  if(xq<=x[0]) return y[0];
  if(xq>=x[n-1]) return y[n-1];
  int lo=0,hi=n-1;
  while(hi-lo>1){ int mid=(lo+hi)/2; if(x[mid]<=xq) lo=mid; else hi=mid; }
  double dx=x[lo+1]-x[lo]; if(fabs(dx)<1e-30) return y[lo];
  double t=(xq-x[lo])/dx; return y[lo]+t*(y[lo+1]-y[lo]);
}
static double resid(double phi,int idx){
  double th=theta[idx],vx=Vx[idx],vy=Vy[idx],rr=r[idx],ch=chord[idx],tc=tipC[idx],hc=hubC[idx];
  int a_f=af[idx]; int off=rawOff[a_f],ln=rawLen[a_f];
  double sphi=sin(phi),cphi=cos(phi); if(fabs(sphi)<1e-10)return 1e10;
  double ald=(phi-th)*180.0/Pi; double al=fmod(ald+180.0,360.0)-180.0;
  double Cl=interp1d(rawA,rawCl,off,ln,al),Cd=interp1d(rawA,rawCd,off,ln,al);
  double Cx=Cl*cphi, Cy=Cl*sphi;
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
static void* rd(const char*f,size_t b){FILE*p=fopen(f,"rb");if(!p){printf("open %s\n",f);exit(1);}void*q=malloc(b);size_t g=fread(q,1,b,p);(void)g;fclose(p);return q;}
int main(){
  int*meta=rd("/tmp/bem57/meta.i32",16); N=meta[0];nAF=meta[1];NG=meta[2];nB=meta[3];
  Vx=rd("/tmp/bem57/Vx.f64",N*8);Vy=rd("/tmp/bem57/Vy.f64",N*8);r=rd("/tmp/bem57/r.f64",N*8);
  chord=rd("/tmp/bem57/chord.f64",N*8);theta=rd("/tmp/bem57/theta.f64",N*8);
  tipC=rd("/tmp/bem57/tipC.f64",N*8);hubC=rd("/tmp/bem57/hubC.f64",N*8);phiref=rd("/tmp/bem57/phiref.f64",N*8);
  af=rd("/tmp/bem57/af.i32",N*4);active=rd("/tmp/bem57/active.i32",N*4);
  // 原始极曲线 (按总点数读)
  FILE*fp=fopen("/tmp/bem57/raw_alpha.f64","rb"); fseek(fp,0,SEEK_END); long tot=ftell(fp)/8; fclose(fp);
  rawA=rd("/tmp/bem57/raw_alpha.f64",tot*8); rawCl=rd("/tmp/bem57/raw_Cl.f64",tot*8); rawCd=rd("/tmp/bem57/raw_Cd.f64",tot*8);
  rawOff=rd("/tmp/bem57/raw_off.i32",(nAF)*4); rawLen=rd("/tmp/bem57/raw_len.i32",(nAF)*4);
  int nact=0; for(int i=0;i<N;i++)nact+=active[i];
  printf("CPU基线(无本文优化): Brent括号法 + 原始非等距翼型表二分查找(共%ld点)\n",tot);
  double me=0; for(int i=0;i<N;i++) if(active[i]){double pb=brent(i); if(fabs(pb-phiref[i])>me)me=fabs(pb-phiref[i]);}
  printf("校验vs OpenFAST phi: max=%.2e (%d个非固定解)\n",me,nact);
  long R=200000; struct timespec t0,t1; volatile double acc=0;
  clock_gettime(CLOCK_MONOTONIC,&t0);
  for(long rep=0;rep<R;rep++){double s=0; for(int i=0;i<N;i++) if(active[i]) s+=brent(i); acc+=s;}
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double t=((t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9)/R;
  printf("CPU单核 一步%d解 纯计算时间(无优化基线): %.2f us  (R=%ld平均, acc=%.1f)\n",nact,t*1e6,R,(double)acc);
  return 0;
}
