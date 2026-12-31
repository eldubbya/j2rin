!DEC$ FREEFORM
! Set `nb` (the number of back stresses) in `globVarz`

! compatible with models CM, CMA, CMB, CV in the standalone
!
! mechanical properties
!    quantity:
!        nprops_required = 8 + 6*nb (20 for nb=2)
!    order:
!        youngs, poiss, props(3), afc(nb), afgo(nb), aex(nb), D0(nb), Dinf(nb),
!        cinf(nb), Qo, Qinf, biso, ciso, eta
!
!    props(3) is the initial uniaxial yield stress; kapo = alpha*props(3).
!    alpha = sqrt(2/3) converts uniaxial stress to tensor yield radius.
!
! state variables (SDV—solution-dependent variables—in output, if saved):
!    quantity:
!        nsv = 16 + bsnsv; bsnsv = 6*nb (28 for nb=2)
!    order:
!        epsp(6), y(6), xs(nb,6), p, radius, Q, R
!
! user output variables (UVARM):
!    quantity: 2
!    [ PEMAG, PEEQ ]
!
! some quality of life features:
!     scalar residual
!     endpoint projection and staggered state functions for R and gamma
!     guarded Newton
!     transactional cutbacks and
!     admissible-residual diagnostics.
!
! gamma_inf(i) = Dinf(i) - (Dinf(i)-D0(i))*exp(-cinf(i)*radius)

module globVarz
    ! eta is exclusively the memory-surface stabilization rate parameter.
    ! Backstress recovery uses the explicit product alpha*gamma(i).
    use iso_fortran_env
    implicit none
    integer, parameter :: dp = real64

    !* region USER CAN MODIFY
    integer, parameter  :: nb=2
    integer, parameter  :: count_max=555
    real(dp), parameter :: tol_res=1d-9
    real(dp), parameter :: tol_surf=1d-9
    logical, parameter  :: log_init_vars=.true.
    ! Failures always have a compact record; enable full input dumps selectively.
    logical, parameter  :: log_nr_verbose=.false.
    real(dp), parameter :: verbose_log_time_range(2)=[0.0_dp,huge(1.0_dp)]
    integer, parameter :: verbose_log_elements(*)=[integer ::]
    !* end region USER CAN MODIFY

    ! Material properties and packed constitutive state; two UVARM outputs.
    integer, parameter :: nprops_required = 8 + 6*nb
    integer, parameter :: bsnsv = 6*nb  ! SDVs associated with back stresses
    integer, parameter :: nsv = 16 + bsnsv
    integer, parameter :: peeq_idx = 13 + bsnsv

    ! file unit numbers
    integer, parameter :: unit_flagNR = 81
    integer, parameter :: unit_log = 91
    logical, save :: init_vars_logged=.false.
    type :: scalar_diagnostics
        integer :: evaluations=0, iterations=0, best_id=0, rejected=0
        real(dp) :: residual=-1.0_dp, best_res=-1.0_dp, best_lam=0.0_dp
        real(dp) :: seed=0.0_dp, lo=0.0_dp, hi=0.0_dp, derivative=0.0_dp
        character(len=160) :: detail='not evaluated'
    end type scalar_diagnostics
contains
    pure real(dp) function tensor_norm(value) result(norm)
        real(dp), intent(in) :: value(6)
        real(dp), parameter :: weights(6)=[1.0_dp,1.0_dp,1.0_dp,2.0_dp,2.0_dp,2.0_dp]
        real(dp) :: scale
        scale=maxval(abs(value))
        norm=0.0_dp
        if (scale > 0.0_dp) norm=scale*sqrt(sum((value/scale)**2*weights))
    end function tensor_norm

    pure real(dp) function decay_factor(rate,increment) result(value)
        real(dp), intent(in) :: rate,increment
        ! Inputs are nonnegative. Avoid overflowing their product in exp(-rate*increment).
        value=1.0_dp
        if (rate == 0.0_dp .or. increment == 0.0_dp) return
        value=0.0_dp
        if (increment > (-log(tiny(1.0_dp)))/rate) return
        value=exp(-rate*increment)
    end function decay_factor

    pure real(dp) function exponential_blend(initial,target,rate,increment) result(value)
        real(dp), intent(in) :: initial,target,rate,increment
        real(dp) :: factor
        ! Convex form preserves nonnegative endpoints without cancellation.
        factor=decay_factor(rate,increment)
        value=initial*factor+target*(1.0_dp-factor)
    end function exponential_blend
end module


subroutine delete_empty_log(filename, file_unit)
    implicit none
    character(len=256), intent(in)  :: filename
    integer, intent(in)             :: file_unit
    integer                         :: file_size, ierror
    logical                         :: file_exists

    ! check if the file exists and get its size
    inquire(file=filename, exist=file_exists, size=file_size, iostat=ierror)
    if (ierror .ne. 0) return
    if (.not. file_exists) return
    if (file_size .eq. 0) then
        open(unit=file_unit, file=filename, status='old', iostat=ierror)
        if (ierror .eq. 0) close(unit=file_unit, status='delete', iostat=ierror)
    end if
    ! A single failure is substantive; retain every nonempty log.
    return
end subroutine delete_empty_log


subroutine uexternaldb(lop,lrestart,time,dtime,kstep,kinc)

    use globVarz, only: dp, unit_flagNR, unit_log, init_vars_logged

    implicit none
    external             :: getoutdir, getjobname
    external             :: delete_empty_log
    integer, intent(in)  :: lop, lrestart, kstep, kinc
    real(dp), intent(in) :: dtime, time(2)
    integer              :: foplen, lenjobname
    character(len=256)   :: fop, fip, jobname
    character(len=15), parameter   :: name_flagNR = "_umatFlagNR.dat"
    character(len=12), parameter   :: name_log = "_umatLog.dat"

    call getjobname(jobname, lenjobname)

    if (lop == 0) then
        init_vars_logged=.false.
        call getoutdir(fop, foplen)

        ! OPEN FILES FOR LOGGING (info, errors, newton-raphson convergence failures)

        fip = trim(fop) // "\" // trim(jobname) // name_log
        open(unit_log, file=trim(fip), status="replace", action="write")

        fip = trim(fop) // "\" // trim(jobname) //  name_flagNR
        open(unit_flagNR, file=trim(fip), status="replace", action="write")
        write(unit_flagNR,'(A)') &
            'total_time kstep kinc noel npt iterations evaluations best_id rejected ' // &
            'residual best_res seed best_lam lo hi derivative detail'

    else if (lop == 3) then
        close(unit_log)
        close(unit_flagNR)
        call getoutdir(fop, foplen)

        fip = trim(fop) // "\" // trim(jobname) // name_flagNR
        call delete_empty_log(fip, unit_flagNR)

        fip = trim(fop) // "\" // trim(jobname) // name_log
        call delete_empty_log(fip, unit_log)

    end if
    return
end subroutine uexternaldb


subroutine uvarm(uvar,direct,t,time,dtime,cmname,orname,nuvarm,noel,npt,layer, &
                 kspt,kstep,kinc,ndi,nshr,coord,jmac,jmatyp,matlayo,laccfla)
    use globVarz, only: dp,nsv,peeq_idx,tensor_norm
    implicit none
    integer, intent(in) :: nuvarm,noel,npt,layer,kspt,kstep,kinc,ndi,nshr,matlayo,laccfla,jmac(*),jmatyp(*)
    real(dp), intent(in) :: direct(3,3),t(3,3),time(2),dtime,coord(*)
    character(len=80) :: cmname,orname
    real(dp) :: uvar(nuvarm),values(nsv)
    integer :: integers(nsv),jrcd
    character(len=3) :: flags(nsv)
    external :: getvrm
    values=0.0_dp
    uvar=0.0_dp
    call getvrm('SDV',values,integers,flags,jrcd,jmac,jmatyp,matlayo,laccfla)
    ! GETVRM can report nonzero when every requested state value is zero.
    if (nuvarm>=1) uvar(1)=sqrt(2.0_dp/3.0_dp)*tensor_norm(values(1:6))
    if (nuvarm>=2) uvar(2)=values(peeq_idx)
end subroutine uvarm


! Scalar frozen-memory return with packed tensor/history SDVs.
subroutine umat(stress,statev,ddsdde,sse,spd,scd,rpl,ddsddt,drplde,drpldt,stran,dstran,time,dtime, &
                temp,dtemp,predef,dpred,cmname,ndi,nshr,ntens,nstatv,props,nprops,coords,drot,     &
                pnewdt,celent,dfgrd0,dfgrd1,noel,npt,layer,kspt,jstep,kinc)
    use globVarz, only: nb, dp, bsnsv, nsv, nprops_required, tol_surf, log_init_vars, init_vars_logged, &
        scalar_diagnostics, tensor_norm, decay_factor, exponential_blend, unit_log
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    character(len=80), intent(in) :: cmname
    integer, intent(in) :: ndi,nshr,ntens,nstatv,nprops,noel,npt,layer,kspt,jstep(4),kinc
    real(dp), intent(in) :: dtime,temp,dtemp,celent
    real(dp) :: stress(ntens),statev(nstatv),ddsdde(ntens,ntens),sse,spd,scd,rpl, &
                ddsddt(ntens),drplde(ntens),drpldt,stran(ntens),dstran(ntens), &
                time(2),predef(1),dpred(1),props(nprops),coords(3),drot(3,3), &
                pnewdt,dfgrd0(3,3),dfgrd1(3,3)
    real(dp), parameter :: alpha=sqrt(2.0_dp/3.0_dp)
    real(dp), parameter :: weights(6)=[1.0_dp,1.0_dp,1.0_dp,2.0_dp,2.0_dp,2.0_dp]
    real(dp) :: youngs,poiss,mu,bulk,kapo,Qo,Qinf,biso,ciso,eta, &
                old_p,old_radius,old_Q,old_R,p,radius,Q,R,Rstar,lam,d,excess,trial_norm, &
                sse_candidate,spd_candidate
    real(dp) :: afc(nb),afgo(nb),aex(nb),D0(nb),Dinf(nb),cinf(nb), &
                old_gamma(nb),old_gamma_inf(nb),gamma_star(nb),gamma(nb),gamma_inf(nb),theta(nb)
    real(dp) :: old_epsp(6),old_y(6),old_xs(nb,6),epsp(6),y(6),xs(nb,6), &
                sig_old(6),sig_tri(6),s_tri(6),sig(6),deps_eng(6),depsp(6), &
                n(6),nmem(6),effective(6),tmp(6),ce(6,6),tangent(6,6)
    integer :: i,offset
    logical :: ok,opened
    type(scalar_diagnostics) :: diag
    character(len=160) :: reason
    external :: rotsig,scalar_return_map_diagnostic,log_umat_rejection

    ! Supported solid/axisymmetric layouts have all three direct components.
    ! No stress or state is committed on an unsupported or failed increment.
    diag=scalar_diagnostics()
    ddsdde=0.0_dp
    ddsddt=0.0_dp
    drplde=0.0_dp
    drpldt=0.0_dp
    rpl=0.0_dp
    material_update: block
        if (ndi /= 3 .or. nshr /= ntens-3 .or. (ntens /= 4 .and. ntens /= 6)) then
            reason='INVALID_LAYOUT: require NDI=3, NSHR=NTENS-3 and NTENS=4/6'
            exit material_update
        end if
        if (nprops /= nprops_required) then
            write(reason,'(A,I0,A,I0)') 'INVALID_PROPERTIES: expected NPROPS=',nprops_required,', received ',nprops
            exit material_update
        end if
        if (nstatv < nsv) then
            write(reason,'(A,I0,A,I0)') 'INVALID_LAYOUT: require NSTATV>=',nsv,', received ',nstatv
            exit material_update
        end if
        youngs=props(1)
        poiss=props(2)
        if (.not.all(ieee_is_finite([youngs,poiss]))) then
            reason='INVALID_ELASTICITY: nonfinite Young modulus or Poisson ratio'
            exit material_update
        end if
        if (youngs <= 0.0_dp .or. poiss <= -1.0_dp .or. poiss >= 0.5_dp) then
            reason='INVALID_ELASTICITY: require youngs>0 and -1<poiss<0.5'
            exit material_update
        end if
        mu=youngs/(2.0_dp*(1.0_dp+poiss))
        bulk=youngs/(3.0_dp*(1.0_dp-2.0_dp*poiss))
        ce=0.0_dp
        ce(1:3,1:3)=bulk-2.0_dp*mu/3.0_dp
        do i=1,3
            ce(i,i)=ce(i,i)+2.0_dp*mu
            ce(i+3,i+3)=mu
        end do
        if (.not.all(ieee_is_finite(ce))) then
            reason='INVALID_ELASTICITY: nonfinite elastic stiffness'
            exit material_update
        end if
        ! Retain a physical elastic fallback even if later hardening checks fail.
        ddsdde=ce(1:ntens,1:ntens)
        if (.not.all(ieee_is_finite(props))) then
            reason='INVALID_PROPERTIES: nonfinite material parameter'
            exit material_update
        end if
        kapo=alpha*props(3)
        afc=props(4:3+nb)
        afgo=props(4+nb:3+2*nb)
        aex=props(4+2*nb:3+3*nb)
        D0=props(4+3*nb:3+4*nb)
        Dinf=props(4+4*nb:3+5*nb)
        cinf=props(4+5*nb:3+6*nb)
        offset=4+6*nb
        Qo=props(offset)
        Qinf=props(offset+1)
        biso=props(offset+2)
        ciso=props(offset+3)
        eta=props(offset+4)
        if (youngs <= 0.0_dp .or. &
            poiss <= -1.0_dp .or. poiss >= 0.5_dp .or. kapo <= 0.0_dp .or. &
            any(afc < 0.0_dp) .or. any(afgo < 0.0_dp) .or. any(aex < 0.0_dp) .or. &
            any(cinf < 0.0_dp) .or. biso < 0.0_dp .or. ciso < 0.0_dp .or. &
            eta < 0.0_dp .or. eta > 1.0_dp .or. &
            any(D0 < 0.0_dp) .or. any(Dinf < 0.0_dp) .or. &
            kapo+min(Qo,Qinf) <= 0.0_dp) then
            reason='INVALID_PROPERTIES: elasticity, rates, memory weight, gamma endpoints or limiting yield radius'
            exit material_update
        end if
        !$omp critical (cm_initialization_logging)
        inquire(unit=unit_log,opened=opened)
        if (log_init_vars .and. .not.init_vars_logged .and. opened) then
            write(unit_log,'(A,3(I0,1X))') 'CM ntens/nstatv/nprops=',ntens,nstatv,nprops
            write(unit_log,'(A)') 'Scalar frozen-memory return; one staggered memory correction of R and gamma.'
            write(unit_log,'(A)') 'Seed: actual trial overstress divided by initial consistency slope; bracket safeguarded.'
            write(unit_log,'(A)') 'best_id/best_res: first smallest admissible |residual| across all candidate evaluations.'
            write(unit_log,'(A)') 'best_id=0 and best_res=-1: no admissible residual; invalid evaluations are excluded.'
            flush(unit_log)
            init_vars_logged=.true.
        end if
        !$omp end critical (cm_initialization_logging)
        ! KINC=0 is a preprocessing Jacobian query, not a material update.
        if (kinc == 0) return
        if (.not.all(ieee_is_finite(stress)) .or. .not.all(ieee_is_finite(dstran)) .or. &
            .not.all(ieee_is_finite(drot)) .or. .not.all(ieee_is_finite([sse,spd,scd]))) then
            reason='INVALID_INPUT: nonfinite stress, strain increment, rotation or energy'
            exit material_update
        end if

        old_epsp=statev(1:6)
        old_y=statev(7:12)
        old_xs=reshape(statev(13:12+bsnsv),shape(old_xs),order=[2,1])
        old_p=statev(13+bsnsv)
        old_radius=statev(14+bsnsv)
        old_Q=statev(15+bsnsv)
        old_R=statev(16+bsnsv)
        if (.not.all(ieee_is_finite(statev(1:nsv)))) then
            reason='INVALID_SAVED_STATE: nonfinite constitutive SDV; restart from valid history'
            exit material_update
        end if
        if (jstep(1) == 1 .and. kinc == 1 .and. old_p == 0.0_dp) then
            old_Q=Qo
        end if
        if (old_p < 0.0_dp .or. old_radius < 0.0_dp .or. kapo+min(old_R,old_Q) <= 0.0_dp) then
            reason='INVALID_SAVED_STATE: p/radius or yield-radius domain; restart from valid history'
            exit material_update
        end if
        ! The exact p-stage and memory correction preserve these state functions.
        do i=1,nb
            old_gamma_inf(i)=exponential_blend(D0(i),Dinf(i),cinf(i),old_radius)
            old_gamma(i)=exponential_blend(afgo(i),old_gamma_inf(i),aex(i),old_p)
        end do
        if (.not.all(ieee_is_finite(old_gamma)) .or. .not.all(ieee_is_finite(old_gamma_inf)) .or. &
            any(old_gamma < 0.0_dp) .or. any(old_gamma_inf < 0.0_dp)) then
            reason='INVALID_SAVED_STATE: p/radius, gamma/gamma_inf or yield-radius domain; restart from valid history'
            exit material_update
        end if
        if (jstep(3) == 1) then
            ! Stored strain-like tensors use tensor shear, hence stress convention.
            tmp=old_epsp
            call rotsig(tmp,drot,old_epsp,1,3,3)
            tmp=old_y
            call rotsig(tmp,drot,old_y,1,3,3)
            do i=1,nb
                tmp=old_xs(i,:)
                call rotsig(tmp,drot,old_xs(i,:),1,3,3)
            end do
        end if
        if (.not.all(ieee_is_finite(old_epsp)) .or. .not.all(ieee_is_finite(old_y)) .or. &
            .not.all(ieee_is_finite(old_xs))) then
            reason='INVALID_ROTATION: rotated tensor state is nonfinite'
            exit material_update
        end if
        deps_eng=0.0_dp
        deps_eng(1:ntens)=dstran
        sig_old=0.0_dp
        sig_old(1:ntens)=stress
        sig_tri=sig_old+matmul(ce,deps_eng)
        s_tri=sig_tri
        s_tri(1:3)=s_tri(1:3)-sum(sig_tri(1:3))/3.0_dp
        effective=s_tri-sum(old_xs,dim=1)
        trial_norm=tensor_norm(effective)
        if (.not.all(ieee_is_finite(sig_tri)) .or. .not.ieee_is_finite(trial_norm)) then
            reason='INVALID_TRIAL: nonfinite elastic trial stress or effective norm'
            exit material_update
        end if

        p=old_p
        radius=old_radius
        Q=old_Q
        R=old_R
        y=old_y
        epsp=old_epsp
        xs=old_xs
        gamma=old_gamma
        gamma_inf=old_gamma_inf
        depsp=0.0_dp
        sig=sig_tri
        tangent=ce
        if (trial_norm-(kapo+old_R) > tol_surf) then
            call scalar_return_map_diagnostic(mu,kapo,biso,afc,aex,old_R,old_Q,old_gamma, &
                old_gamma_inf,s_tri,old_xs,ce,lam,Rstar,gamma_star,theta,n,tangent,ok,diag)
            if (.not.ok) then
                reason='SCALAR_SOLVE_FAILED: '//trim(diag%detail)
                exit material_update
            end if
            depsp=lam*n
            epsp=old_epsp+depsp
            p=old_p+alpha*lam
            sig=sig_tri-2.0_dp*mu*depsp
            do i=1,nb
                xs(i,:)=theta(i)*(old_xs(i,:)+(2.0_dp/3.0_dp)*afc(i)*depsp)
            end do
            ! Finite-step radial endpoint projection. For noncoaxial paths this
            ! defines the discrete memory rule; it is not exact path integration.
            tmp=epsp-old_y
            d=tensor_norm(tmp)
            if (.not.ieee_is_finite(d)) then
                reason='INVALID_MEMORY: nonfinite endpoint distance'
                exit material_update
            end if
            excess=max(d-old_radius,0.0_dp)
            if (excess > 0.0_dp) then
                nmem=tmp/d
                radius=old_radius+eta*excess
                y=old_y+(1.0_dp-eta)*excess*nmem
            end if
            Q=Qinf-(Qinf-Qo)*decay_factor(ciso,radius)*decay_factor(ciso,radius)
            do i=1,nb
                gamma_inf(i)=exponential_blend(D0(i),Dinf(i),cinf(i),radius)
            end do
            ! Continue from converged p-stage, holding the updated p fixed.
            R=Rstar+(1.0_dp-decay_factor(biso,p))*(Q-old_Q)
            do i=1,nb
                gamma(i)=gamma_star(i)+(1.0_dp-decay_factor(aex(i),p))*(gamma_inf(i)-old_gamma_inf(i))
            end do
            ! Stress/backstress retain the p-stage solution. The resulting
            ! post-memory yield gap is -(R-Rstar), as in the Python split.
        end if

        if (.not.all(ieee_is_finite(sig)) .or. .not.all(ieee_is_finite(gamma)) .or. &
            .not.all(ieee_is_finite(xs)) .or. .not.all(ieee_is_finite(epsp)) .or. &
            .not.all(ieee_is_finite(gamma_inf)) .or. .not.all(ieee_is_finite(y)) .or. &
            .not.all(ieee_is_finite([p,radius,Q,R])) .or. &
            .not.all(ieee_is_finite(tangent)) .or. p < old_p .or. radius < old_radius .or. &
            kapo+R <= 0.0_dp .or. any(gamma < 0.0_dp) .or. any(gamma_inf < 0.0_dp)) then
            reason='INVALID_CANDIDATE: stress/state/tangent is nonfinite or outside constitutive domain'
            exit material_update
        end if
        tmp=sig
        tmp(1:3)=tmp(1:3)-sum(sig(1:3))/3.0_dp
        sse_candidate=(tensor_norm(tmp)/(2.0_dp*sqrt(mu)))**2+ &
            ((sum(sig(1:3))/3.0_dp)/sqrt(2.0_dp*bulk))**2
        effective=sig-sum(xs,dim=1)
        effective(1:3)=effective(1:3)-sum(sig(1:3))/3.0_dp
        spd_candidate=spd+dot_product(effective*weights,depsp)
        if (.not.all(ieee_is_finite([sse_candidate,spd_candidate]))) then
            reason='INVALID_ENERGY: candidate energy is nonfinite'
            exit material_update
        end if
        ! Commit only a successful candidate. Slots above nsv remain unchanged.
        statev(1:6)=epsp
        statev(7:12)=y
        statev(13:12+bsnsv)=reshape(transpose(xs),[bsnsv])
        statev(13+bsnsv:nsv)=[p,radius,Q,R]
        stress=sig(1:ntens)
        ddsdde=tangent(1:ntens,1:ntens)
        sse=sse_candidate
        spd=spd_candidate
        scd=0.0_dp
        return
    end block material_update
    pnewdt=min(pnewdt,0.25_dp)
    call log_umat_rejection(time(2),jstep(1),kinc,noel,npt,reason,diag,pnewdt, &
        ntens,nstatv,nprops,stress,statev,dstran,props)
end subroutine umat


subroutine log_umat_rejection(total_time,kstep,kinc,noel,npt,reason,diag,cutback_ratio, &
                              ntens,nstatv,nprops,stress,statev,dstran,props)
    use globVarz, only: dp,scalar_diagnostics,unit_log,unit_flagNR,log_nr_verbose, &
        verbose_log_time_range,verbose_log_elements
    implicit none
    integer, intent(in) :: kstep,kinc,noel,npt,ntens,nstatv,nprops
    real(dp), intent(in) :: total_time,cutback_ratio,stress(ntens),statev(nstatv),dstran(ntens),props(nprops)
    character(len=*), intent(in) :: reason
    type(scalar_diagnostics), intent(in) :: diag
    logical :: opened,selected
    integer :: destination
    ! Standalone calls without UEXTERNALDB use Abaqus's message unit. A real
    ! analysis writes its job log; never silently create fort.81/fort.91 files.
    !$omp critical (scalar_rejection_logging)
    inquire(unit=unit_log,opened=opened)
    destination=unit_log
    if (.not.opened) destination=7
    write(destination,'(A,ES20.11,4(1X,I0),A,ES12.4,1X,A)') &
        'UMAT_REJECT ',total_time,kstep,kinc,noel,npt,' cutback_ratio=',cutback_ratio,trim(reason)
    write(destination,'(A,4(I0,1X),A,2ES23.15E3)') 'iterations/evaluations/best_id/rejected=', &
        diag%iterations,diag%evaluations,diag%best_id,diag%rejected, &
        ' residual/best_res=',diag%residual,diag%best_res
    write(destination,'(A,5ES23.15E3)') 'seed/best_lam/lo/hi/derivative=', &
        diag%seed,diag%best_lam,diag%lo,diag%hi,diag%derivative
    selected=log_nr_verbose .and. total_time>=verbose_log_time_range(1) .and. &
        total_time<=verbose_log_time_range(2) .and. &
        (size(verbose_log_elements)==0 .or. any(verbose_log_elements==noel))
    if (selected) then
        write(destination,'(A,*(ES23.15E3,1X))') 'incoming stress=',stress
        write(destination,'(A,*(ES23.15E3,1X))') 'incoming statev=',statev
        write(destination,'(A,*(ES23.15E3,1X))') 'dstran=',dstran
        write(destination,'(A,*(ES23.15E3,1X))') 'props=',props
    end if
    flush(destination)
    inquire(unit=unit_flagNR,opened=opened)
    if (opened .and. diag%evaluations > 0) then
        write(unit_flagNR,'(ES20.11,8(1X,I0),7(1X,ES23.15E3),1X,A)') total_time,kstep,kinc,noel,npt, &
            diag%iterations,diag%evaluations,diag%best_id,diag%rejected, &
            diag%residual,diag%best_res,diag%seed,diag%best_lam,diag%lo,diag%hi,diag%derivative,trim(diag%detail)
        flush(unit_flagNR)
    end if
    !$omp end critical (scalar_rejection_logging)
end subroutine log_umat_rejection


subroutine scalar_values(lam,mu,kapo,biso,ho,aex,old_R,old_Q,old_gamma, &
                         old_gamma_inf,s_tri,old_xs,R,gamma,theta,n,vnorm,res,deriv,w,ok)
    use globVarz, only: dp,nb,tensor_norm,decay_factor
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    real(dp), intent(in) :: lam,mu,kapo,biso,ho(nb),aex(nb),old_R,old_Q, &
                           old_gamma(nb),old_gamma_inf(nb),s_tri(6),old_xs(nb,6)
    real(dp), intent(out) :: R,gamma(nb),theta(nb),n(6),vnorm,res,deriv,w(6)
    logical, intent(out) :: ok
    real(dp), parameter :: alpha=sqrt(2.0_dp/3.0_dp)
    real(dp), parameter :: weights(6)=[1.0_dp,1.0_dp,1.0_dp,2.0_dp,2.0_dp,2.0_dp]
    real(dp) :: gamma_prime(nb),theta_prime(nb),v(6),A,Rprime,denom(nb),increment,factor
    integer :: i
    ok=.false.
    R=old_R; gamma=old_gamma; theta=1.0_dp
    n=0.0_dp; w=0.0_dp; vnorm=0.0_dp
    res=huge(1.0_dp); deriv=0.0_dp
    if (.not.ieee_is_finite(lam) .or. lam < 0.0_dp) return
    increment=alpha*lam
    factor=decay_factor(biso,increment)
    R=old_Q-(old_Q-old_R)*factor
    do i=1,nb
        gamma(i)=old_gamma_inf(i)+(old_gamma(i)-old_gamma_inf(i))*decay_factor(aex(i),increment)
    end do
    if (.not.ieee_is_finite(R) .or. .not.all(ieee_is_finite(gamma))) return
    if (kapo+R <= 0.0_dp .or. any(gamma < 0.0_dp)) return
    denom=1.0_dp+increment*gamma
    if (.not.all(ieee_is_finite(denom)) .or. any(denom <= 0.0_dp)) return
    theta=1.0_dp/denom
    gamma_prime=alpha*aex*(old_gamma_inf-gamma)
    theta_prime=-alpha*theta*theta*(gamma+lam*gamma_prime)
    v=s_tri-matmul(theta,old_xs)
    if (.not.all(ieee_is_finite(v))) return
    vnorm=tensor_norm(v)
    if (.not.ieee_is_finite(vnorm) .or. vnorm <= tiny(1.0_dp)) return
    n=v/vnorm
    A=2.0_dp*mu+dot_product(ho,theta)
    res=lam*A-vnorm+kapo+R
    w=matmul(theta_prime,old_xs)
    Rprime=alpha*biso*(old_Q-R)
    deriv=A+Rprime
    do i=1,nb
        deriv=deriv+(lam*ho(i)+dot_product(n,old_xs(i,:)*weights))*theta_prime(i)
    end do
    ok=ieee_is_finite(res) .and. ieee_is_finite(deriv) .and. &
       all(ieee_is_finite(theta)) .and. all(ieee_is_finite(w))
end subroutine scalar_values


! Public compatibility wrapper retained for existing standalone callers.
subroutine scalar_return_map(mu,kapo,biso,afc,aex,old_R,old_Q,old_gamma, &
                           old_gamma_inf,s_tri,old_xs,ce,lam,R,gamma,theta,n,tangent,ok)
    use globVarz, only: dp,nb,scalar_diagnostics
    implicit none
    real(dp), intent(in) :: mu,kapo,biso,afc(nb),aex(nb),old_R,old_Q, &
                           old_gamma(nb),old_gamma_inf(nb),s_tri(6),old_xs(nb,6),ce(6,6)
    real(dp), intent(out) :: lam,R,gamma(nb),theta(nb),n(6),tangent(6,6)
    logical, intent(out) :: ok
    type(scalar_diagnostics) :: diag
    external :: scalar_return_map_diagnostic
    call scalar_return_map_diagnostic(mu,kapo,biso,afc,aex,old_R,old_Q,old_gamma, &
        old_gamma_inf,s_tri,old_xs,ce,lam,R,gamma,theta,n,tangent,ok,diag)
end subroutine scalar_return_map


subroutine scalar_return_map_diagnostic(mu,kapo,biso,afc,aex,old_R,old_Q,old_gamma, &
                           old_gamma_inf,s_tri,old_xs,ce,lam,R,gamma,theta,n,tangent,ok,diag)
    use globVarz, only: dp,nb,count_max,tol_res,scalar_diagnostics
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    real(dp), intent(in) :: mu,kapo,biso,afc(nb),aex(nb),old_R,old_Q, &
                           old_gamma(nb),old_gamma_inf(nb),s_tri(6),old_xs(nb,6),ce(6,6)
    real(dp), intent(out) :: lam,R,gamma(nb),theta(nb),n(6),tangent(6,6)
    logical, intent(out) :: ok
    type(scalar_diagnostics), intent(out) :: diag
    real(dp), parameter :: weights(6)=[1.0_dp,1.0_dp,1.0_dp,2.0_dp,2.0_dp,2.0_dp]
    real(dp) :: ho(nb),lo,hi,next_lam,res,deriv,vnorm,w(6),pw(6), &
                isd(6,6),tolerance,c1,c2,c3,seed,invalid_hi
    integer :: i,j,count
    logical :: valid,bracketed,converged,limited
    external :: scalar_values
    diag=scalar_diagnostics()
    ok=.false.
    tangent=ce
    lam=0.0_dp; R=old_R; gamma=old_gamma; theta=1.0_dp; n=0.0_dp
    diag%detail='invalid scalar-solver inputs'
    if (.not.all(ieee_is_finite([mu,kapo,biso,old_R,old_Q])) .or. &
        .not.all(ieee_is_finite(afc)) .or. .not.all(ieee_is_finite(aex)) .or. &
        .not.all(ieee_is_finite(old_gamma)) .or. .not.all(ieee_is_finite(old_gamma_inf)) .or. &
        .not.all(ieee_is_finite(s_tri)) .or. .not.all(ieee_is_finite(old_xs)) .or. &
        .not.all(ieee_is_finite(ce))) return
    if (mu <= 0.0_dp .or. kapo <= 0.0_dp .or. biso < 0.0_dp .or. &
        any(afc < 0.0_dp) .or. any(aex < 0.0_dp) .or. any(old_gamma < 0.0_dp) .or. &
        any(old_gamma_inf < 0.0_dp) .or. kapo+old_R <= 0.0_dp) return
    ho=(2.0_dp/3.0_dp)*afc
    lo=0.0_dp
    call evaluate(0.0_dp)
    if (.not.valid) then
        diag%detail='inadmissible zero-increment consistency evaluation'
        return
    end if
    if (res >= 0.0_dp) then
        diag%detail='scalar plastic solver requires positive trial overstress'
        return
    end if
    ! Newton predictor uses the actual noncoaxial consistency slope, including
    ! isotropic and dynamic-recovery derivatives. Use elastic scale only when
    ! that slope is nonpositive/too small; every seed remains bracket protected.
    seed=-res/(2.0_dp*mu)
    if (deriv > epsilon(1.0_dp)*mu) seed=-res/deriv
    if (.not.ieee_is_finite(seed) .or. seed <= 0.0_dp) seed=-res/(2.0_dp*mu)
    diag%seed=seed
    hi=max(-res/(2.0_dp*mu),tiny(1.0_dp))
    bracketed=.false.; limited=.false.; invalid_hi=huge(1.0_dp)
    do count=1,100
        call evaluate(hi)
        if (valid) then
            if (res >= 0.0_dp) then
                bracketed=.true.
                exit
            end if
            lo=hi
        else
            ! Invalid points do not become physical bracket endpoints or count
            ! toward best_res. Approach the domain boundary from the valid side.
            invalid_hi=hi; limited=.true.
        end if
        if (limited) then
            next_lam=lo+0.5_dp*(invalid_hi-lo)
        else
            if (hi > huge(1.0_dp)/2.0_dp) exit
            next_lam=2.0_dp*hi
        end if
        if (next_lam <= lo .or. next_lam == hi) exit
        hi=next_lam
    end do
    diag%lo=lo; diag%hi=hi
    if (.not.bracketed) then
        diag%detail='no admissible positive-residual bracket endpoint'
        return
    end if
    ! The upper endpoint can itself be an exact root (e.g. perfect plasticity).
    tolerance=max(tol_res,64.0_dp*epsilon(1.0_dp)*max(1.0_dp,vnorm,kapo+R))
    converged=abs(res) <= tolerance
    lam=hi
    if (.not.converged) then
        lam=seed
        if (lam <= lo .or. lam >= hi) lam=lo+0.5_dp*(hi-lo)
    end if
    do count=1,count_max
        if (converged) exit
        diag%iterations=count
        call evaluate(lam)
        if (.not.valid) then
            diag%detail='inadmissible candidate inside consistency bracket'
            return
        end if
        tolerance=max(tol_res,64.0_dp*epsilon(1.0_dp)*max(1.0_dp,vnorm,kapo+R))
        if (abs(res) <= tolerance) then
            converged=.true.
            exit
        end if
        if (res < 0.0_dp) then
            lo=lam
        else
            hi=lam
        end if
        diag%lo=lo; diag%hi=hi
        next_lam=lo+0.5_dp*(hi-lo)
        if (deriv > epsilon(1.0_dp)*mu) then
            if (ieee_is_finite(lam-res/deriv)) then
                if (lam-res/deriv > lo .and. lam-res/deriv < hi) next_lam=lam-res/deriv
            end if
        end if
        if (next_lam == lam .or. next_lam <= lo .or. next_lam >= hi) exit
        lam=next_lam
    end do
    if (.not.converged) then
        diag%detail='iteration limit or machine-resolution stagnation before residual convergence'
        return
    end if
    if (vnorm <= tiny(1.0_dp) .or. deriv <= epsilon(1.0_dp)*mu) then
        diag%detail='converged root has singular/nonpositive consistency slope'
        return
    end if
    ! Engineering-strain Jacobian retains the nonsymmetric noncoaxial term.
    isd=0.0_dp
    isd(1:3,1:3)=-1.0_dp/3.0_dp
    do i=1,6
        isd(i,i)=isd(i,i)+1.0_dp/weights(i)
    end do
    pw=w-n*dot_product(n,w*weights)
    c1=4.0_dp*mu*mu*lam/vnorm
    c2=4.0_dp*mu*mu*(lam/vnorm-1.0_dp/deriv)
    c3=4.0_dp*mu*mu*lam/(vnorm*deriv)
    do i=1,6
        do j=1,6
            tangent(i,j)=ce(i,j)-c1*isd(i,j)+c2*n(i)*n(j)+c3*pw(i)*n(j)
        end do
    end do
    ok=all(ieee_is_finite(tangent))
    diag%detail='converged admissible scalar return'
    if (.not.ok) diag%detail='nonfinite algorithmic tangent'
contains
    subroutine evaluate(value)
        real(dp), intent(in) :: value
        call scalar_values(value,mu,kapo,biso,ho,aex,old_R,old_Q,old_gamma, &
            old_gamma_inf,s_tri,old_xs,R,gamma,theta,n,vnorm,res,deriv,w,valid)
        diag%evaluations=diag%evaluations+1
        if (.not.valid) then
            diag%rejected=diag%rejected+1
            diag%residual=-1.0_dp
            return
        end if
        diag%residual=abs(res)
        diag%derivative=deriv
        if (diag%best_id == 0 .or. abs(res) < diag%best_res) then
            diag%best_id=diag%evaluations
            diag%best_res=abs(res)
            diag%best_lam=value
        end if
    end subroutine evaluate
end subroutine scalar_return_map_diagnostic
