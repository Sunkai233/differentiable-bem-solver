# 实验2: NREL 5MW 稳态 BEMT —— OpenFAST 原版 Brent vs 我们的算子
#   使用 openfast_python 真实 BEM 物理(BEMTU_InductionWithResidual)+真实几何+真实翼型极曲线
#   两种 phi 求解器: A=OpenFAST 原版 Brent(phi_solver) ; B=我们的(物理热启动+高阶 Halley 定步)
import sys, time, numpy as np
sys.path.insert(0, '/tmp/ofp_src')
from openfast_python.modules.aerodyn.L2_BEMTUNCOUPLED.bemtuncoupled import (
    BEMTU_Context, BEMTU_InductionWithResidual, BEMMod_2D)
from openfast_python.modules.aerodyn.L2_PHISOLVER.phi_solver import PhiSolver

# --- 真实 5MW 翼型极曲线 ---
exec(open('/tmp/exp2_loadaf.py').read())   # airfoils[1..8]: alpha_deg/Cl/Cd (已验证)

# 启动时把每套极曲线预计算到等距α网格(O(1)、无分支查找; 同时存段斜率→局部解析导数)
USE_FAST_AF = True
A0, A1, DA = -180.0, 180.0, 0.05            # 0.05° 分辨率
AG = np.arange(A0, A1+DA, DA); NG = len(AG); INVDA = 1.0/DA
_grid = {}   # afid -> (Cl_grid, Cd_grid, Cl_slope, Cd_slope)
for k in range(1,9):
    af=airfoils[k]
    clg=np.interp(AG, af.alpha_deg, af.Cl); cdg=np.interp(AG, af.alpha_deg, af.Cd)
    cls=np.empty(NG); cds=np.empty(NG)
    cls[:-1]=(clg[1:]-clg[:-1])*INVDA; cls[-1]=cls[-2]
    cds[:-1]=(cdg[1:]-cdg[:-1])*INVDA; cds[-1]=cds[-2]
    _grid[k]=(clg,cdg,cls,cds)

def af_interp(afid, alpha_deg):
    if not USE_FAST_AF:
        af=airfoils[afid]
        return (np.interp(alpha_deg, af.alpha_deg, af.Cl),
                np.interp(alpha_deg, af.alpha_deg, af.Cd))
    clg,cdg,cls,cds=_grid[afid]
    x=(alpha_deg-A0)*INVDA
    i=int(x);  i=0 if i<0 else (NG-2 if i>NG-2 else i)   # 钳位, 无分支风格
    f=x-i
    return clg[i]+cls[i]*(f*DA), cdg[i]+cds[i]*(f*DA)

# --- NREL 5MW 叶片几何 (BlSpn从叶根, 实际半径=Rhub+BlSpn) ---
blade = np.array([
 [0.0000,13.308,3.542,1],[1.3667,13.308,3.542,1],[4.1000,13.308,3.854,1],
 [6.8333,13.308,4.167,2],[10.250,13.308,4.557,3],[14.350,11.480,4.652,4],
 [18.450,10.162,4.458,4],[22.550,9.011,4.249,5],[26.650,7.795,4.007,6],
 [30.750,6.544,3.748,6],[34.850,5.361,3.502,7],[38.950,4.188,3.256,7],
 [43.050,3.125,3.010,8],[47.150,2.319,2.764,8],[51.250,1.526,2.518,8],
 [54.6667,0.863,2.313,8],[57.400,0.370,2.086,8],[60.1333,0.106,1.419,8],
 [61.4999,0.106,1.419,8]])
B=3; Rhub=1.5; Rtip=63.0; rho=1.225; A=np.pi*Rtip**2
rloc = Rhub + blade[:,0]              # 实际半径
twist = np.deg2rad(blade[:,1]); chord=blade[:,2]; afid=blade[:,3].astype(int)
n=len(rloc)

def make_ctx(i, Vx, Vy):
    c=BEMTU_Context(); c.BEM_Mod=BEMMod_2D; c.numBlades=B
    c.useAIDrag=True; c.useTIDrag=True; c.useHubLoss=True; c.useTipLoss=True; c.useTanInd=True
    c.chord=chord[i]; c.rlocal=rloc[i]; c.Vx=Vx; c.Vy=Vy
    c.tipLossConst=B*(Rtip-rloc[i])/(2.0*rloc[i])
    c.hubLossConst=B*(rloc[i]-Rhub)/(2.0*Rhub)
    return c

def solve_point(V, rpm, pitch_deg, solver):
    omega=rpm*np.pi/30.0; pitch=np.deg2rad(pitch_deg)
    T=0.0; Q=0.0; nev_tot=0; phis=np.zeros(n); aaxis=np.zeros(n)
    for i in range(n):
        Vx=V; Vy=omega*rloc[i]
        ctx=make_ctx(i,Vx,Vy); th=twist[i]+pitch
        cnt=[0]
        def resid(phi):
            cnt[0]+=1
            al=np.rad2deg(phi-th); Cl,Cd=af_interp(afid[i],al)
            return BEMTU_InductionWithResidual(ctx,phi,Cl,Cd)[0]
        eps=np.sqrt(np.finfo(float).eps)
        phi0=np.arctan2(Vx,Vy)
        if solver=='brent':
            root,fr,conv,ni=PhiSolver.brent_solve(eps, np.pi/2-eps, 1e-10,1e-10,50, resid)
        else:
            root=our_solve(resid, eps, np.pi/2-eps, phi0)
        phis[i]=root; nev_tot+=cnt[0]
        # 收敛点物理量
        al=np.rad2deg(root-th); Cl,Cd=af_interp(afid[i],al)
        fz,valid,o=BEMTU_InductionWithResidual(ctx,root,Cl,Cd)
        a=o['a']; ap=o['ap']; Cx=o['Cx']; Cy=o['Cy']; aaxis[i]=a
        Vrel2=(Vx*(1-a))**2+(Vy*(1+ap))**2
        dT=0.5*rho*Vrel2*chord[i]*Cx           # 每叶片每米法向力
        dQ=0.5*rho*Vrel2*chord[i]*Cy*rloc[i]   # 每叶片每米扭矩
        if i>0:
            dr=rloc[i]-rloc[i-1]
            T+=B*0.5*(dT+dT_prev)*dr; Q+=B*0.5*(dQ+dQ_prev)*dr
        dT_prev=dT; dQ_prev=dQ
    P=omega*Q
    Cp=P/(0.5*rho*A*V**3); Ct=T/(0.5*rho*A*V**2)
    return dict(Cp=Cp,Ct=Ct,P=P/1e3,T=T/1e3,nev=nev_tot,phi=phis,a=aaxis)

# --- 我们的求解器: 物理热启动 + 护栏割线法(无导数/超线性) ---
#   查表翼型无解析导数, 故用割线(每步仅1次新求值); 热启动靠近真根 → 远少于 Brent 的从零括号
#   维护变号区间作护栏, 保证收敛到与 Brent 同一根
def our_solve(resid, lo, hi, phi0, maxit=30, tol=1e-11):
    a,b=lo,hi; fa=resid(a); fb=resid(b)
    x0=min(max(phi0,a+1e-6),b-1e-6); f0=resid(x0)
    if fa*f0<0: b,fb=x0,f0
    elif fb*f0<0: a,fa=x0,f0
    x1=0.5*(a+b) if (x0-1e-3<lo or x0+1e-3>hi) else x0-1e-3
    f1=resid(x1)
    for it in range(maxit):
        if abs(f1)<tol: break
        if fa*f1<0: b,fb=x1,f1
        elif fb*f1<0: a,fa=x1,f1
        df=f1-f0
        x2 = x1-f1*(x1-x0)/df if abs(df)>1e-300 else 0.5*(a+b)   # 割线
        if not (a<x2<b): x2=0.5*(a+b)                            # 越界→护栏二分
        x0,f0=x1,f1; x1=x2; f1=resid(x1)
    return x1

pts=[(5.0,7.51,0.0),(7.0,8.47,0.0),(8.0,9.16,0.0),(9.0,10.30,0.0),(10.0,11.43,0.0),(11.4,12.10,0.0)]
print("="*82)
print("NREL 5MW 稳态 BEMT: OpenFAST 原版 Brent  vs  本文算子(热启动+割线护栏)")
print("="*82)
print(f"{'V':>5}{'RPM':>7}{'TSR':>6} || {'Cp(Brent)':>10}{'Cp(本文)':>10}{'ΔCp':>9} | {'Ct(本文)':>9} | {'evals Brent/本文':>16}")
for V,rpm,p in pts:
    rb=solve_point(V,rpm,p,'brent'); ro=solve_point(V,rpm,p,'ours')
    omega=rpm*np.pi/30.0; tsr=omega*Rtip/V
    dphi=np.max(np.abs(rb['phi']-ro['phi']))
    print(f"{V:5.1f}{rpm:7.2f}{tsr:6.2f} || {rb['Cp']:10.4f}{ro['Cp']:10.4f}{rb['Cp']-ro['Cp']:+9.1e} | {ro['Ct']:9.4f} | {rb['nev']/n:5.1f} /{ro['nev']/n:5.1f}  Δφ={dphi:.0e}")

# ---------- 吞吐对比: 大批量(整个变速段精细扫描, 模拟载荷工况规模) ----------
print("\n"+"="*82)
print("吞吐对比 (CPU 单线程, openfast_python 同一流程内逐叶素求解)")
print("="*82)
# 构造大批量工况: 风速 4..11.4 m/s 细扫 + 对应转速(线性插值schedule)
Vsched=np.array([3,5,7,9,11.4]); Rsched=np.array([6.97,7.51,8.47,10.30,12.10])
Vgrid=np.linspace(4.0,11.4,400)
Rgrid=np.interp(Vgrid,Vsched,Rsched)
import time as _t
def bench(name):
    t0=_t.perf_counter(); tot_ev=0; nsolve=0
    for V,rpm in zip(Vgrid,Rgrid):
        r=solve_point(V,rpm,0.0,name); tot_ev+=r['nev']; nsolve+=n
    dt=_t.perf_counter()-t0
    return nsolve, dt, tot_ev/nsolve
for mode,fast in [('np.interp 原始查表',False),('预计算等距网格 O(1)',True)]:
    globals()['USE_FAST_AF']=fast
    bench('brent'); bench('ours')   # 预热
    print(f"\n  [{mode}]")
    for name in ['brent','ours']:
        ns,dt,ev=bench(name)
        print(f"    {('OpenFAST Brent' if name=='brent' else '本文算子      ')}: "
              f"{ns/dt:,.0f} 解/s, {ev:.1f} 次求值/解")

