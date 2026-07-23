import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
plt.rcParams.update({'font.size':9,'font.family':'serif','mathtext.fontset':'cm','savefig.bbox':'tight','figure.dpi':150})
import os; OUT=os.path.expanduser('~/下载/仿真论文_超越方程/fig')
fig,ax=plt.subplots(figsize=(6.6,1.95)); ax.set_xlim(0,15.2); ax.set_ylim(0,4.2); ax.axis('off')
def box(x,y,w,h,t,sub,col):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.12',fc=col,ec='k',lw=1.0))
    ax.text(x+w/2,y+h*0.62,t,ha='center',va='center',fontsize=8.5)
    ax.text(x+w/2,y+h*0.22,sub,ha='center',va='center',fontsize=6.5,color='#333',style='italic')
def arr(x0,x1,y):
    ax.add_patch(FancyArrowPatch((x0,y),(x1,y),arrowstyle='-|>',mutation_scale=12,lw=1.2,color='k'))
# 融合外框(物理核)
ax.add_patch(FancyBboxPatch((1.05,0.55),12.0,2.55,boxstyle='round,pad=0.05,rounding_size=0.15',fc='none',ec='#d62728',lw=1.3,ls='--'))
ax.text(7.05,3.32,'Fused single GPU "physics core" — branch-free, fixed-step',ha='center',fontsize=7.5,color='#d62728')
ax.text(0.5,2.0,r'$\theta$',ha='center',fontsize=12); ax.text(0.5,1.45,'params',ha='center',fontsize=6.5,color='#333')
box(1.4,1.1,3.3,1.55,'Warm start',r'$\phi_0=w^{T}\psi(\theta)$',  '#cfe2f3')
box(5.3,1.1,3.3,1.55,'High-order iter.',r'Halley $\times k$ (de-sing.)','#d9ead3')
box(9.2,1.1,3.45,1.55,'Implicit diff.',r'$\partial\phi^*/\partial\theta=-f_\theta/f_\phi$','#fff2cc')
ax.text(3.05,0.78,'init-sensitivity',ha='center',fontsize=6,color='#555')
ax.text(6.95,0.78,'convergence',ha='center',fontsize=6,color='#555')
ax.text(10.9,0.78,'differentiability',ha='center',fontsize=6,color='#555')
arr(0.78,1.38,1.88); arr(4.72,5.28,1.88); arr(8.62,9.18,1.88); arr(12.67,13.95,1.88)
ax.text(14.55,2.05,r'$\phi^*,$',ha='center',fontsize=10); ax.text(14.62,1.5,r'$\partial\phi^*/\partial\theta$',ha='center',fontsize=9)
fig.savefig(f'{OUT}/fig_method.pdf'); print('fig_method.pdf')
