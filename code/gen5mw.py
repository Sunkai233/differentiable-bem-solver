# 生成 5MW BEMT 大批量算例(GPU用) + 校验我移植的动量区残差是否与 openfast_python 一致
import sys, numpy as np
sys.path.insert(0,'/tmp/ofp_src')
from openfast_python.modules.aerodyn.L2_BEMTUNCOUPLED.bemtuncoupled import (
    BEMTU_Context, BEMTU_InductionWithResidual, BEMMod_2D)
exec(open('/tmp/exp2_loadaf.py').read())   # airfoils[1..8]

A0,A1,DA=-180.0,180.0,0.05; AG=np.arange(A0,A1+DA,DA); NG=len(AG); INVDA=1.0/DA
ClG=np.zeros((8,NG),np.float32); CdG=np.zeros((8,NG),np.float32)
for k in range(1,9):
    ClG[k-1]=np.interp(AG,airfoils[k].alpha_deg,airfoils[k].Cl)
    CdG[k-1]=np.interp(AG,airfoils[k].alpha_deg,airfoils[k].Cd)
def af(afid,aldeg):   # 与CUDA一致的O(1)等距查找
    x=(aldeg-A0)*INVDA; i=int(x); i=0 if i<0 else (NG-2 if i>NG-2 else i); f=x-i
    return ClG[afid-1,i]+(ClG[afid-1,i+1]-ClG[afid-1,i])*f, CdG[afid-1,i]+(CdG[afid-1,i+1]-CdG[afid-1,i])*f

B=3; Rhub=1.5; Rtip=63.0
TwoByPi=2.0/np.pi; IL=10.0
def residual_mine(phi, chord, r, theta, afid, Vx, Vy, tipC, hubC):
    sphi=np.sin(phi); cphi=np.cos(phi)
    if sphi<1e-8: sphi=1e-8
    al=np.degrees(phi-theta); Cl,Cd=af(afid,al)
    Cx=Cl*cphi+Cd*sphi; Cy=Cl*sphi-Cd*cphi          # cn, ct
    sn=abs(sphi)
    Ftip=TwoByPi*np.arccos(min(1.0,np.exp(-tipC/sn)))
    Fhub=TwoByPi*np.arccos(min(1.0,np.exp(-hubC/sn)))
    F=max(Ftip*Fhub,1e-6)
    sigma=B*chord/(2*np.pi*r)
    k=sigma*Cx/(4.0*F*sphi*sphi)
    if k<=2.0/3.0:
        a=k/(1.0+k)
    else:
        t=2.0*F*k; g1=t-(10.0/9.0-F); g2=t-(4.0/3.0-F)*F; g3=t-(25.0/9.0-2.0*F)
        a=1.0-0.5/np.sqrt(abs(g2)) if abs(g3)<1e-6 else (g1-np.sqrt(abs(g2)))/g3
    lam=Vy/Vx
    if abs(cphi)<1e-8: kp=0.0
    else: kp=sigma*Cy/(4.0*F*sphi*cphi)
    return sphi/(1.0-a) - cphi/lam*(1.0-kp)

# --- 校验: 我的残差 vs openfast_python 官方残差(动量区) ---
blade=np.array([[10.250,13.308,4.557,3],[22.550,9.011,4.249,5],[34.850,5.361,3.502,7],
 [47.150,2.319,2.764,8],[60.1333,0.106,1.419,8]])
print("=== 残差移植校验 (我的 vs openfast_python 官方) ===")
maxd=0
for r0,tw,ch,afid in blade:
    afid=int(afid); r=Rhub+r0; theta=np.radians(tw); Vx=8.0; Vy=(9.16*np.pi/30)*r
    tipC=B*(Rtip-r)/(2*r); hubC=B*(r-Rhub)/(2*Rhub)
    for phi in [0.1,0.2,0.3,0.5]:
        fm=residual_mine(phi,ch,r,theta,afid,Vx,Vy,tipC,hubC)
        ctx=BEMTU_Context(); ctx.BEM_Mod=BEMMod_2D; ctx.numBlades=B
        ctx.useAIDrag=True;ctx.useTIDrag=True;ctx.useHubLoss=True;ctx.useTipLoss=True;ctx.useTanInd=True
        ctx.chord=ch;ctx.rlocal=r;ctx.Vx=Vx;ctx.Vy=Vy
        ctx.tipLossConst=tipC;ctx.hubLossConst=hubC
        al=np.degrees(phi-theta); Cl,Cd=af(afid,al)
        fo=BEMTU_InductionWithResidual(ctx,phi,Cl,Cd)[0]
        maxd=max(maxd,abs(fm-fo))
print(f"  最大残差差异: {maxd:.3e}  ({'一致✓' if maxd<1e-9 else '不一致✗'})")

# ===== 生成大批量 + 导出(紧凑: 19节点几何 + M工况, 核内展开) =====
import struct
node = np.array([
 [0.0,13.308,3.542,1],[1.3667,13.308,3.542,1],[4.1,13.308,3.854,1],[6.8333,13.308,4.167,2],
 [10.25,13.308,4.557,3],[14.35,11.48,4.652,4],[18.45,10.162,4.458,4],[22.55,9.011,4.249,5],
 [26.65,7.795,4.007,6],[30.75,6.544,3.748,6],[34.85,5.361,3.502,7],[38.95,4.188,3.256,7],
 [43.05,3.125,3.01,8],[47.15,2.319,2.764,8],[51.25,1.526,2.518,8],[54.6667,0.863,2.313,8],
 [57.4,0.37,2.086,8],[60.1333,0.106,1.419,8],[61.4999,0.106,1.419,8]])
nn=len(node)
r_n=(Rhub+node[:,0]).astype(np.float32); tw_n=np.radians(node[:,1]).astype(np.float32)
ch_n=node[:,2].astype(np.float32); af_n=node[:,3].astype(np.int32)
# 工况: 变速段 V∈[4,11.4], rpm 按 schedule
Vs=np.array([3,5,7,9,11.4]); Rs=np.array([6.97,7.51,8.47,10.30,12.10])
M=210000
rng=np.random.default_rng(0)
Vop=rng.uniform(4.0,11.4,M).astype(np.float32)
rpmop=np.interp(Vop,Vs,Rs).astype(np.float32)
N=nn*M
print(f"\n生成 N={N} 个入流角方程 (19节点 × {M}工况)")
import os; os.makedirs('/tmp/g5',exist_ok=True)
r_n.tofile('/tmp/g5/r.bin'); tw_n.tofile('/tmp/g5/tw.bin'); ch_n.tofile('/tmp/g5/ch.bin'); af_n.tofile('/tmp/g5/af.bin')
Vop.tofile('/tmp/g5/V.bin'); rpmop.tofile('/tmp/g5/rpm.bin')
ClG.tofile('/tmp/g5/ClG.bin'); CdG.tofile('/tmp/g5/CdG.bin')
with open('/tmp/g5/meta.bin','wb') as f:
    f.write(struct.pack('qqqii',N,M,nn,NG,0))   # N,M,nn,NG,pad
    f.write(struct.pack('ffff',A0,DA,Rhub,Rtip))
# CPU 参考根(Brent) 前 NV 个 + 计时
from scipy.optimize import brentq
NV=20000
refphi=np.zeros(NV,np.float64); eps=np.sqrt(np.finfo(float).eps)
import time as _t; t0=_t.perf_counter()
for i in range(NV):
    j=i%nn; m=i//nn
    r=r_n[j]; ch=ch_n[j]; th=tw_n[j]; afid=int(af_n[j])
    V=Vop[m]; om=rpmop[m]*np.pi/30; Vx=V; Vy=om*r
    tipC=B*(Rtip-r)/(2*r); hubC=B*(r-Rhub)/(2*Rhub)
    refphi[i]=brentq(residual_mine,eps,np.pi/2-eps,args=(ch,r,th,afid,Vx,Vy,tipC,hubC),xtol=1e-12)
cpu_dt=_t.perf_counter()-t0
refphi.astype(np.float64).tofile('/tmp/g5/refphi.bin')
print(f"CPU 单核 Brent: {NV} 解 用 {cpu_dt:.3f}s → {NV/cpu_dt:,.0f} 解/s (scipy.brentq, 同 openfast 残差)")
print("导出完成 /tmp/g5/")
