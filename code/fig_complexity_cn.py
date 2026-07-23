# -*- coding: utf-8 -*-
# 中文版：计算复杂度理论标度图（图3）。原英文脚本在 abc66；据论文式与英文图复刻。
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'font.family':'sans-serif',
    'font.sans-serif':['SimHei','Microsoft YaHei','DejaVu Sans'],
    'axes.unicode_minus':False,'axes.linewidth':0.8,
    'mathtext.fontset':'cm','figure.dpi':150,'savefig.bbox':'tight'})
import os; OUT=r'D:\paper2docx\fig_out'; os.makedirs(OUT,exist_ok=True)
from matplotlib.ticker import FuncFormatter
def _logfmt(v,_):
    e=int(round(np.log10(v))); return r'$10^{%d}$'%e
LF=FuncFormatter(_logfmt)

N=np.logspace(0,7,500)
P=1e4; floor=np.log2(P)          # O(log P) 平台 ≈13.3
serial=N                         # 串行 O(N)
parallel=floor+N/P               # 并行 O(log P) 平台 → O(N/P)

fig,ax=plt.subplots(figsize=(4.0,3.3))
ax.loglog(N,serial,'-',color='0.5',lw=2.0,label=r'串行：$T\sim O(N)$')
ax.loglog(N,parallel,'-',color='#d62728',lw=2.0,label=r'并行：$O(N/P)+O(\log P)$')
ax.axvline(P,ls='--',color='0.5',lw=0.8)
ax.axhline(floor,ls=':',color='#d62728',lw=0.9)
ax.text(1.5,floor*1.25,r'$O(\log P)$ 平台',fontsize=7.5,color='#d62728')
ax.text(P*1.3,1.4,r'$N\approx P$',fontsize=7.5,color='#555')
ax.text(6e5,3.2e5,r'相差 $\sim P$ 倍',fontsize=7.5,color='#555',rotation=0)
ax.set_xlim(1,3e7); ax.set_ylim(1,1e7)
ax.set_xlabel('批量规模 $N$（方程个数）'); ax.set_ylabel('归一化时间（复杂度单位）')
ax.xaxis.set_major_formatter(LF); ax.yaxis.set_major_formatter(LF)
ax.legend(fontsize=7.5,loc='upper left',framealpha=0.9)
ax.grid(True,which='both',ls=':',alpha=0.35)
fig.savefig(f'{OUT}/fig_complexity.pdf'); print('fig_complexity.pdf')
