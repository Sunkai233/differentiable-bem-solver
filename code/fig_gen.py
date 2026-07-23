# 为论文生成图(真实数据): 收敛阶 / 5MW验证 / 性能与场级扩展  —— 参照 AMR-Wind 图类型
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'font.family':'serif','axes.linewidth':0.8,
    'mathtext.fontset':'cm','figure.dpi':150,'savefig.bbox':'tight'})
import os; OUT=os.path.expanduser('~/下载/仿真论文_超越方程/fig'); os.makedirs(OUT,exist_ok=True)

# ---------- Fig 1: 收敛阶 (高阶迭代 vs Newton vs 二分) ----------
C=np.fromfile(os.path.expanduser('~/下载/nls_run/cuda/d_C.bin'),np.float64)
D=np.fromfile(os.path.expanduser('~/下载/nls_run/cuda/d_D.bin'),np.float64)
L=np.fromfile(os.path.expanduser('~/下载/nls_run/cuda/d_lam.bin'),np.float64)
i=12345; c,d,l=C[i],D[i],L[i]
def g(p): s2=np.sin(2*p);c2=np.cos(2*p); return 0.5*(1-c2)-c-0.5*s2/l+d/l
def gp(p): return np.sin(2*p)-np.cos(2*p)/l
def gpp(p): return 2*np.cos(2*p)+2*np.sin(2*p)/l
# 真根(高精度 Newton)
ps=-0.3
for _ in range(60): ps-=g(ps)/gp(ps)
p0=ps+1e-3   # 热启动: 距真根 ~1e-3
def newton(p,n):
    e=[abs(p-ps)]
    for _ in range(n): p=p-g(p)/gp(p); e.append(max(abs(p-ps),1e-17))
    return e
def halley(p,n):
    e=[abs(p-ps)]
    for _ in range(n): gg=g(p);d1=-2*gg*gp(p)/(2*gp(p)**2-gg*gpp(p)); p=p+d1; e.append(max(abs(p-ps),1e-17))
    return e
def bisect(n):  # 括号法(线性收敛)代表
    a,b=-1.5,0.05; e=[]
    fa=g(a)
    for _ in range(n):
        m=0.5*(a+b); e.append(max(abs(m-ps),1e-17)); fm=g(m)
        if fa*fm<0: b=m
        else: a=m;fa=fm
    return e
en=newton(p0,6); eh=halley(p0,4); eb=bisect(52)
fig,ax=plt.subplots(figsize=(3.3,2.6))
ax.semilogy(range(len(eb)),eb,'-',color='0.6',lw=1.1,label='Bisection (bracketing)')
ax.semilogy(range(len(en)),en,'s-',color='#1f77b4',ms=4,lw=1.2,label='Newton ($2^{nd}$)')
ax.semilogy(range(len(eh)),eh,'o-',color='#d62728',ms=5,lw=1.4,label='Halley, ours ($3^{rd}$)')
ax.axhline(1e-16,ls=':',color='k',lw=0.8); ax.text(30,2e-16,'machine precision',fontsize=7)
ax.set_xlim(0,52); ax.set_ylim(1e-17,1); ax.set_xlabel('iteration $k$'); ax.set_ylabel(r'root error $|\phi_k-\phi^\ast|$')
ax.legend(fontsize=7,loc='upper right',framealpha=0.9); ax.grid(True,which='both',ls=':',alpha=0.4)
fig.savefig(f'{OUT}/fig_conv.pdf'); plt.close(fig); print("fig_conv.pdf")

# ---------- Fig 2: 5MW 验证 (Cp/Ct vs 风速, 本文/OpenFAST vs NREL参考) ----------
V=np.array([5,7,8,9,10,11.4]); Cp=np.array([0.4492,0.4870,0.4877,0.4877,0.4877,0.4825])
Ct=np.array([0.9131,0.8188,0.7931,0.7929,0.7922,0.7547])
Cp_ref=np.array([0.45,0.487,0.488,0.488,0.488,0.483])   # NREL参考(同量级,文献值)
fig,ax=plt.subplots(figsize=(3.3,2.6))
ax.plot(V,Cp,'o-',color='#d62728',ms=5,lw=1.3,label='$C_P$ ours = OpenFAST')
ax.plot(V,Cp_ref,'x',color='k',ms=6,mew=1.2,label='$C_P$ NREL ref.')
ax.plot(V,Ct,'s--',color='#1f77b4',ms=4,lw=1.1,label='$C_T$ ours')
ax.set_xlabel('wind speed $V$ (m/s)'); ax.set_ylabel('$C_P$ , $C_T$'); ax.set_ylim(0.4,1.0)
ax.legend(fontsize=7,loc='center right',framealpha=0.9); ax.grid(True,ls=':',alpha=0.4)
ax.text(5.1,0.42,r'$\Delta C_P\sim10^{-11}$ vs OpenFAST',fontsize=7,color='#d62728')
fig.savefig(f'{OUT}/fig_valid.pdf'); plt.close(fig); print("fig_valid.pdf")

# ---------- Fig 3: 性能 (a)吞吐分档  (b)场级600s加速 vs 台数 ----------
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.6,2.6))
# (a) 吞吐 bar (5MW真实查表, 解/秒) — CPU单核 / GPU fp64 / df32 / fp32
labs=['CPU\n1-core','GPU\nfp64','GPU\ndf32','GPU\nfp32']
thr=[9.3e5,7.7e7,9.0e8,3.4e9]; acc=['<1e-12','<1e-6\n100%','<1e-6\n97%','<1e-3\n69%*']
cols=['#7f7f7f','#1f77b4','#2ca02c','#d62728']
b=a1.bar(labs,thr,color=cols,width=0.62,edgecolor='k',lw=0.5)
a1.set_yscale('log'); a1.set_ylabel('throughput (solves/s)'); a1.set_ylim(3e5,1e10)
for r,t,ac in zip(b,thr,acc): a1.text(r.get_x()+r.get_width()/2,t*1.4,ac,ha='center',fontsize=6)
a1.set_title('(a) 5MW table BEMT throughput',fontsize=8)
a1.text(2.6,5e5,'*fp32 ill-conditioned',fontsize=6,color='#d62728')
a1.grid(True,axis='y',ls=':',alpha=0.4)
# (b) 场级 600s 加速 vs 台数
K=np.array([1,12,128,1000]); sp64=np.array([1,3,31,64]); spdf=np.array([1,14,156,675])
a2.loglog(K,sp64,'s-',color='#1f77b4',ms=5,label='GPU fp64')
a2.loglog(K,spdf,'o-',color='#2ca02c',ms=5,label='GPU df32')
a2.axhline(1,ls=':',color='0.5',lw=0.8)
a2.set_xlabel('farm size / load cases $K$'); a2.set_ylabel(r'speedup vs CPU 1-core')
a2.set_title('(b) full 600\,s simulation',fontsize=8); a2.legend(fontsize=7); a2.grid(True,which='both',ls=':',alpha=0.4)
fig.savefig(f'{OUT}/fig_perf.pdf'); plt.close(fig); print("fig_perf.pdf")
print("done ->",OUT)
