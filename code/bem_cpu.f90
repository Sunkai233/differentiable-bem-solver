! ============================================================
!  BEMT 入流角方程 CPU 基线 (传统串行括号法, 仿 OpenFAST)
!  解与 GPU 实验完全相同的物理问题与同一份数据(原始未重构残差):
!     f(phi) = sin(phi) - C/sin(phi) - cos(phi)/lam + D/(lam sin(phi)) = 0  (含 1/sin 病态项)
!  方法: Brent 括号法 (zbrent), 物理括号 [-1.5, -1e-9] (负入流区, 100% 端点变号)
!  输出: 串行/多核墙钟时间, 吞吐, 函数求值次数, 残差与根误差, 收敛率
!  编译: gfortran -O3 -march=native -funroll-loops -fopenmp bem_cpu.f90 -o bem_cpu
! ============================================================
module bemmod
  use iso_fortran_env, only: dp=>real64
  implicit none
contains
  ! 物理(平滑)残差 g(phi) — 仅用于真值参考与残差核验, 与 GPU 数据一致
  pure real(dp) function gres(phi,c,d,l) result(g)
    real(dp), intent(in) :: phi,c,d,l
    real(dp) :: s2,c2
    s2 = sin(2.0_dp*phi); c2 = cos(2.0_dp*phi)
    g = 0.5_dp*(1.0_dp-c2) - c - s2/(2.0_dp*l) + d/l
  end function gres

  ! 纯 OpenFAST BEMT 求解的原始残差 (未做去奇异重构, 含 1/sin(phi) 病态项):
  !   f(phi) = sin(phi) - C/sin(phi) - cos(phi)/lam + D/(lam*sin(phi)) = g/sin(phi)
  pure real(dp) function fres(phi,c,d,l) result(f)
    real(dp), intent(in) :: phi,c,d,l
    real(dp) :: s,co
    s = sin(phi); co = cos(phi)
    f = s - c/s - co/l + d/(l*s)
  end function fres

  ! Brent 括号求根 (Numerical Recipes zbrent 结构), 返回根与函数求值次数
  subroutine brent(c,d,l,xa,xb,tol,root,nev)
    real(dp), intent(in)  :: c,d,l,xa,xb,tol
    real(dp), intent(out) :: root
    integer,  intent(out) :: nev
    integer, parameter :: ITMAX=100
    real(dp), parameter :: EPS=3.0e-16_dp
    real(dp) :: a,b,cc,fa,fb,fc,dd,e,p,q,r,s,tol1,xm
    integer :: it
    a=xa; b=xb
    fa=fres(a,c,d,l); fb=fres(b,c,d,l); nev=2
    cc=b; fc=fb
    do it=1,ITMAX
      if ((fb>0.0_dp .and. fc>0.0_dp) .or. (fb<0.0_dp .and. fc<0.0_dp)) then
        cc=a; fc=fa; dd=b-a; e=dd
      end if
      if (abs(fc)<abs(fb)) then
        a=b; b=cc; cc=a; fa=fb; fb=fc; fc=fa
      end if
      tol1=2.0_dp*EPS*abs(b)+0.5_dp*tol
      xm=0.5_dp*(cc-b)
      if (abs(xm)<=tol1 .or. fb==0.0_dp) then
        root=b; return
      end if
      if (abs(e)>=tol1 .and. abs(fa)>abs(fb)) then
        s=fb/fa
        if (a==cc) then
          p=2.0_dp*xm*s; q=1.0_dp-s
        else
          q=fa/fc; r=fb/fc
          p=s*(2.0_dp*xm*q*(q-r)-(b-a)*(r-1.0_dp))
          q=(q-1.0_dp)*(r-1.0_dp)*(s-1.0_dp)
        end if
        if (p>0.0_dp) q=-q
        p=abs(p)
        if (2.0_dp*p < min(3.0_dp*xm*q-abs(tol1*q), abs(e*q))) then
          e=dd; dd=p/q
        else
          dd=xm; e=dd
        end if
      else
        dd=xm; e=dd
      end if
      a=b; fa=fb
      if (abs(dd)>tol1) then
        b=b+dd
      else
        b=b+sign(tol1,xm)
      end if
      fb=fres(b,c,d,l); nev=nev+1
    end do
    root=b
  end subroutine brent
end module bemmod

program bem_cpu
  use iso_fortran_env, only: dp=>real64, i8=>int64
  use bemmod
  !$ use omp_lib
  implicit none
  integer(i8) :: N, i, meta(2), NV
  real(dp), allocatable :: Cc(:),Dd(:),Ll(:),yy(:),phi(:),phiP(:),ref(:)
  integer, allocatable :: nev(:)
  integer(i8) :: c0,c1,cr
  real(dp) :: wt_ser, wt_omp, tol, PHILO, PHIHI
  integer :: u, nth, it
  real(dp) :: p, s2, c2, g, gp, e
  real(dp) :: maxres, sumres, maxerr, sumerr
  integer(i8) :: ok6,ok9,ok12,ncv, nevsum, nevmax
  PHILO=-1.5_dp; PHIHI=-1.0e-9_dp; tol=1.0e-13_dp

  open(newunit=u,file='d_meta.bin',access='stream',form='unformatted',status='old')
  read(u) meta; close(u); N=meta(1)
  NV=2000000_i8
  write(*,'(A,I0,A)') '===== BEMT CPU 基线 (Fortran, Brent 括号法, N=',N,') ====='
  allocate(Cc(N),Dd(N),Ll(N),yy(N),phi(N),phiP(N),nev(N))
  call rd('d_C.bin',Cc,N); call rd('d_D.bin',Dd,N)
  call rd('d_lam.bin',Ll,N); call rd('d_y.bin',yy,N)

  ! ---------- 单线程串行计时 (传统 Fortran/CPU 逐个求解) ----------
  call system_clock(c0,cr)
  do i=1,N
    call brent(Cc(i),Dd(i),Ll(i),PHILO,PHIHI,tol,phi(i),nev(i))
  end do
  call system_clock(c1)
  wt_ser = real(c1-c0,dp)/real(cr,dp)

  ! ---------- OpenMP 全核计时 ----------
  nth=1
  !$omp parallel
  !$omp master
  !$ nth = omp_get_num_threads()
  !$omp end master
  !$omp end parallel
  call system_clock(c0,cr)
  !$omp parallel do schedule(static) private(i)
  do i=1,N
    call brent(Cc(i),Dd(i),Ll(i),PHILO,PHIHI,tol,phiP(i),nev(i))
  end do
  !$omp end parallel do
  call system_clock(c1)
  wt_omp = real(c1-c0,dp)/real(cr,dp)

  ! ---------- 高精度 fp64 参考根 (从标签 Newton 精化, 与 GPU 同法), 前 NV 个 ----------
  allocate(ref(NV))
  do i=1,NV
    p=yy(i)
    do it=1,8
      s2=sin(2.0_dp*p); c2=cos(2.0_dp*p)
      g=0.5_dp*(1.0_dp-c2)-Cc(i)-s2/(2.0_dp*Ll(i))+Dd(i)/Ll(i)
      gp=s2-c2/Ll(i)
      p=p-g/gp
    end do
    ref(i)=p
  end do

  ! ---------- 正确率 / 残差 / 收敛 / 求值次数 ----------
  maxres=0; sumres=0; ncv=0; nevsum=0; nevmax=0
  do i=1,N
    g=abs(gres(phi(i),Cc(i),Dd(i),Ll(i)))
    if (g>maxres) maxres=g
    sumres=sumres+g
    if (g<1.0e-10_dp) ncv=ncv+1
    nevsum=nevsum+nev(i); if (nev(i)>nevmax) nevmax=nev(i)
  end do
  maxerr=0; sumerr=0; ok6=0; ok9=0; ok12=0
  do i=1,NV
    e=abs(phi(i)-ref(i))
    if (e>maxerr) maxerr=e
    sumerr=sumerr+e
    if (e<1.0e-6_dp) ok6=ok6+1
    if (e<1.0e-9_dp) ok9=ok9+1
    if (e<1.0e-12_dp) ok12=ok12+1
  end do

  write(*,'(A,I0,A,I0,A)') 'CPU 核数(OpenMP 可见): ',nth,'   ; 物理括号 [-1.5, -1e-9]'
  write(*,'(A)') '------------------------------------------------------------'
  write(*,'(A,F10.4,A,F8.3,A,F8.2,A)') ' 串行(1 线程): ', wt_ser,' s  → ', &
       wt_ser*1.0e9_dp/real(N,dp),' ns/样本, ', real(N,dp)/wt_ser/1.0e6_dp,' M 方程/s'
  write(*,'(A,I0,A,F10.4,A,F8.3,A,F8.2,A)') ' 多核(',nth,' 线程): ', wt_omp,' s  → ', &
       wt_omp*1.0e9_dp/real(N,dp),' ns/样本, ', real(N,dp)/wt_omp/1.0e6_dp,' M 方程/s'
  write(*,'(A)') '------------------------------------------------------------'
  write(*,'(A,F6.2,A,I0,A)') ' Brent 函数求值: 平均 ', real(nevsum,dp)/real(N,dp), &
       ' 次/样本, 最多 ', nevmax,' 次 (变步数/含分支)'
  write(*,'(A,F10.6,A)') ' 收敛率(|g|<1e-10): ', 100.0_dp*real(ncv,dp)/real(N,dp),' %'
  write(*,'(A,ES10.3,A,ES10.3)') ' 残差(全 N): mean=',sumres/real(N,dp),' max=',maxres
  write(*,'(A,F10.6,A,F10.6,A,F10.6,A)') ' 根正确率(vs fp64参考, NV=2e6): <1e-6: ', &
       100.0_dp*real(ok6,dp)/real(NV,dp),'%  <1e-9: ',100.0_dp*real(ok9,dp)/real(NV,dp), &
       '%  <1e-12: ',100.0_dp*real(ok12,dp)/real(NV,dp),'%'
  write(*,'(A,ES10.3,A,ES10.3)') ' 根误差: mean=',sumerr/real(NV,dp),' max=',maxerr

  open(newunit=u,file='bem_cpu_result.json',status='replace')
  write(u,'(A,I0,A,I0,A)',advance='no') '{"N":',N,',"threads":',nth,','
  write(u,'(A,F0.5,A,F0.5,A)',advance='no') '"serial_s":',wt_ser,',"omp_s":',wt_omp,','
  write(u,'(A,F0.4,A,F0.4,A)',advance='no') '"serial_ns":',wt_ser*1.0e9_dp/real(N,dp), &
       ',"omp_ns":',wt_omp*1.0e9_dp/real(N,dp),','
  write(u,'(A,F0.3,A,F0.3,A)',advance='no') '"serial_Meqs":',real(N,dp)/wt_ser/1.0e6_dp, &
       ',"omp_Meqs":',real(N,dp)/wt_omp/1.0e6_dp,','
  write(u,'(A,F0.3,A,I0,A)',advance='no') '"nev_mean":',real(nevsum,dp)/real(N,dp), &
       ',"nev_max":',nevmax,','
  write(u,'(A,ES0.3,A,ES0.3,A)',advance='no') '"res_mean":',sumres/real(N,dp),',"res_max":',maxres,','
  write(u,'(A,F0.6,A,F0.6,A,F0.6,A)',advance='no') '"ok6":',100.0_dp*real(ok6,dp)/real(NV,dp), &
       ',"ok9":',100.0_dp*real(ok9,dp)/real(NV,dp),',"ok12":',100.0_dp*real(ok12,dp)/real(NV,dp),','
  write(u,'(A,ES0.3,A,ES0.3,A)') '"err_mean":',sumerr/real(NV,dp),',"err_max":',maxerr,'}'
  close(u)
  write(*,'(A)') '已保存 bem_cpu_result.json'
contains
  subroutine rd(fn, arr, n)
    character(*), intent(in) :: fn
    integer(i8), intent(in) :: n
    real(dp), intent(out) :: arr(n)
    integer :: uu
    open(newunit=uu,file=fn,access='stream',form='unformatted',status='old')
    read(uu) arr; close(uu)
  end subroutine rd
end program bem_cpu
