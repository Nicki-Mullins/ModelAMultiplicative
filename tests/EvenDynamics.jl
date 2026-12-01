# Equilibrium dynamics at the critical point with the even relaxation rate
# Gamma = g0 + g2 phi^2 (default 1 + 0.2 phi^2): dynamic critical exponent z and
# the decay of higher-order autocorrelation functions, following Figs. 2, 5 and
# 6 (left) of Schaefer and Skokov, arXiv:2204.02433.
#
# Definitions. M = (1/V) sum_x phi_x is the magnetization. For n = 1..4 and
# X_n = M^n, the normalized connected autocorrelation function is
#     G_n(t) / G_n(0),   G_n(t) = < dX_n(t) dX_n(0) >,   dX_n = X_n - <X_n>,
# where the average is over all pairs of samples a time t apart and <X_n> is
# the mean over all samples (recomputed in each jackknife sample). G_1(0) is
# the variance chi = <M^2> - <M>^2, so G_1(t)/G_1(0) = G_1(t)/chi. Two
# estimators of the decay time tau_n are computed:
#   1/e time:  the time at which G_n(t)/G_n(0) first falls below 1/e (linear
#              interpolation between samples);
#   tail fit:  -1/slope of a straight-line fit of ln[G_n(t)/G_n(0)] against t
#              over the window where it falls from tail_hi to tail_lo (fixed
#              from the full data), i.e. the slowest relaxation rate.
# The dynamic exponent z comes from a weighted least-squares fit of
# ln tau_1 = ln A + z ln L, for each estimator. Errors are jackknife errors,
# leaving out either one block or one whole chain at a time; the chain version
# includes slow drifts within a chain. Both are printed; error_by selects the
# one used for fits, ratios and error bands.
# Static-corrected z: tau_slope = V chi / (a_dt <Gamma>) is the lower bound on
# the 1/e time set by statics; R(L) = tau_1/tau_slope ~ L^(z - gamma/nu), so a
# fit of ln R against ln L gives z - gamma/nu, and z = gamma/nu + that slope
# with the exact gamma/nu = 1.9637. Dividing by tau_slope removes the
# corrections to scaling of chi and most of the dependence on how close m2 is
# to m2_c.
#
# What the script does:
#   1. For each L in L_values with no data yet in EvenDynamics.csv (or every
#      L if always_run = true), runs n_chains chains concurrently on the GPU
#      at m2 = m2_c, h = 0: thermalization for n_therm_tau tau_est(L) from
#      phi = 0, then n_meas_tau tau_est(L) of measurement, recording M and
#      P2 = (1/V) sum_x phi_x^2 every tau_est(L)/n_per_tau. tau_est(L) =
#      50 (L/8)^2 is a rough estimate of tau_1 used only to choose these times.
#   2. Appends all samples to the single file EvenDynamics.csv (one row per
#      sample; L, m2, dt, Gamma and spacing on every row).
#   3. Analyzes every L in the file for the current m2, dt and Gamma, prints
#      tau_1(L), the fit for z, effective exponents between neighbouring L, and
#      tau_n and tau_n/tau_1 at L_fixed, with jackknife errors over blocks.
#   4. Makes two figures:
#        EvenG1Scaling.png  G_1(t)/chi against t (left) and t/L^z (right)
#        EvenGn.png         G_n(t)/G_n(0), n = 1..4, at L_fixed, linear (left)
#                           and logarithmic (right) scale; on the log scale
#                           each curve stops where its lower error band
#                           reaches zero.
#
# Run from the tests/ folder with:
#     julia --threads=4 --heap-size-hint=3G EvenDynamics.jl
# To redo only the analysis and figures:  julia EvenDynamics.jl analyze

using CUDA
using Plots
using Printf
using Random
using Statistics

module GPUCode
include(joinpath(@__DIR__, "..", "src", "ModelA_gpu.jl"))
end

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

const FloatType = Float32
const L_values  = [8, 16, 20, 24, 32]
const L_fixed   = 16                # system size for the G_n figure
const m2        = -2.28680          # critical point
const dt        = 0.02
const Gamma     = GPUCode.QuadraticGamma(1.0, 0.2)

const n_chains    = 8               # chains per L, run concurrently
tau_est(L)        = 50.0 * (L / 8)^2
const n_therm_tau = 10              # thermalization time, in units of tau_est(L)
const n_meas_tau  = 500             # measurement time per chain, in units of tau_est(L)
const n_per_tau   = 50              # samples per tau_est(L)
const always_run  = false           # true: add data even for L already in the file

# Analysis
const n_blocks    = 20              # jackknife blocks per chain
const t_max_tau   = 6.0             # correlators computed up to t_max_tau * tau_est(L)
const z_plot      = 2.026           # z for the collapse; nothing = use the fitted value
const z_source    = :e              # fitted z used for the collapse: :e (1/e time) or :tail
const tail_hi     = 0.3             # tail-fit window 1: from where G/G(0) falls below tail_hi
const tail_lo     = 0.05            # ... to where it falls below tail_lo
const tail2_hi    = 0.4             # tail-fit window 2 (a second, earlier window)
const tail2_lo    = 0.1
const gamma_nu    = 1.9637          # gamma/nu = 2 - eta of the 3D Ising class
const a_dt        = 0.63            # measured finite-dt factor a_even at dt = 0.02 (notes,
                                    # Sec. 1.9): the drift is reproduced as a_dt times its
                                    # continuum value, so time runs slower by this factor
const error_by    = :chain          # errors used for fits, ratios and bands: :block or :chain

const csv_file    = "EvenDynamics.csv"
const file_G1     = "EvenG1Scaling.png"
const file_Gn     = "EvenGn.png"
const csv_header  = "run_id,L,m2,dt,Gamma,precision,spacing,sample,M,phi2"

function gamma_label(G)
    T = typeof(G)
    fields = join(["$(f)=$(getfield(G, f))" for f in fieldnames(T)], ";")
    return "$(nameof(T))($fields)"
end
spacing_of(L) = max(1, round(Int, tau_est(L) / n_per_tau / dt))   # sweeps between samples

# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------

function simulate_chain(seed::UInt32, L::Int)
    Random.seed!(seed)
    V   = L^3
    phi = CUDA.zeros(FloatType, L, L, L)
    update!(p) = GPUCode.ModelA_update_hastings(p, 0.0, dt, L, m2; Gamma = Gamma)
    sp  = spacing_of(L)
    for _ in 1:round(Int, n_therm_tau * tau_est(L) / dt)
        update!(phi)
    end
    n_meas = n_meas_tau * n_per_tau
    M  = zeros(n_meas)
    P2 = zeros(n_meas)
    for i in 1:n_meas
        for _ in 1:sp
            update!(phi)
        end
        M[i]  = mapreduce(Float64, +, phi) / V
        P2[i] = mapreduce(x -> Float64(x)^2, +, phi) / V
    end
    all(isfinite, M) || error("non-finite M (seed $seed)")
    return M, P2
end

# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------

# Runs for the current m2, dt and Gamma, keyed by L: run_id => (spacing, M).
function read_runs()
    runs = Dict{Int,Dict{String,Any}}()
    isfile(csv_file) || return runs
    label = gamma_label(Gamma)
    col = Dict{String,Int}()
    for line in eachline(csv_file)
        isempty(line) && continue
        if startswith(line, "run_id")
            col = Dict(name => i for (i, name) in enumerate(split(line, ',')))
            continue
        end
        f = split(line, ',')
        f[col["Gamma"]] == label || continue
        parse(Float64, f[col["m2"]]) ≈ m2 || continue
        parse(Float64, f[col["dt"]]) ≈ dt || continue
        L  = parse(Int, f[col["L"]])
        id = String(f[col["run_id"]])
        r = get!(get!(runs, L, Dict{String,Any}()), id) do
            (spacing = parse(Int, f[col["spacing"]]), n = Int[], M = Float64[], P2 = Float64[])
        end
        push!(r.n, parse(Int, f[col["sample"]]))
        push!(r.M, parse(Float64, f[col["M"]]))
        push!(r.P2, parse(Float64, f[col["phi2"]]))
    end
    for (L, rs) in runs, (id, r) in rs
        p = sortperm(r.n)
        rs[id] = (spacing = r.spacing, M = r.M[p], P2 = r.P2[p])
    end
    return runs
end

# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------

jackknife_error(x) = sqrt((length(x) - 1) / length(x) * sum(abs2, x .- mean(x)))

# For each block, each n = 1..4 and each lag k (in common steps): sums over
# pairs (i + lag, i) of X(i+lag) X(i), X(i+lag), X(i), and the pair count.
# Each block also records the run (chain) it came from.
function block_sums(rs, max_k)
    step   = reduce(lcm, [r.spacing for r in values(rs)])
    blocks = []
    for (id, r) in rs
        st  = step ÷ r.spacing
        len = div(length(r.M), n_blocks)
        len > 2 * max_k * st || error("run $id too short for t_max")
        for b in 1:n_blocks
            M = r.M[(b - 1) * len + 1 : b * len]
            P = r.P2[(b - 1) * len + 1 : b * len]
            sab = zeros(4, max_k + 1); sa = zeros(4, max_k + 1); sb = zeros(4, max_k + 1)
            np  = zeros(max_k + 1)
            for k in 0:max_k
                lag = k * st
                for i in 1:len - lag
                    a, c = M[i + lag], M[i]
                    pa, pc = a, c
                    for n in 1:4
                        sab[n, k + 1] += pa * pc
                        sa[n, k + 1]  += pa
                        sb[n, k + 1]  += pc
                        pa *= a; pc *= c
                    end
                end
                np[k + 1] = len - lag
            end
            push!(blocks, (id = id, sab = sab, sa = sa, sb = sb, np = np, len = len,
                           sX = [sum(M .^ n) for n in 1:4], sP = sum(P)))
        end
    end
    return blocks, step
end

# Normalized connected correlators G_n(t)/G_n(0), n = 1..4, as rows of a matrix.
function correlators(blocks)
    np  = sum(b.np for b in blocks)
    N   = sum(b.len for b in blocks)
    m   = sum(b.sX for b in blocks) ./ N                # <X_n>
    sab = sum(b.sab for b in blocks) ./ np'
    sa  = sum(b.sa for b in blocks) ./ np'
    sb  = sum(b.sb for b in blocks) ./ np'
    C = sab .- m .* sb .- m .* sa .+ m .^ 2
    return C ./ C[:, 1]
end

# Estimator 1: first time at which g falls below 1/e (linear interpolation).
function tau_e(g, t)
    j = findfirst(<(exp(-1)), g)
    (j === nothing || j == 1) && return NaN
    return t[j - 1] + (exp(-1) - g[j - 1]) / (g[j] - g[j - 1]) * (t[j] - t[j - 1])
end

# Estimator 2: exponential fit to the tail. The window is the contiguous range
# of samples from where the full-data curve first falls below tail_hi to where
# it first falls below tail_lo; it is fixed from the full data and reused for
# every jackknife sample. ln g is fitted by an unweighted straight line in t,
# and tau = -1/slope.
function tail_window(g, hi, lo)
    j1 = findfirst(<(hi), g)
    j2 = findfirst(<(lo), g)
    (j1 === nothing || j2 === nothing || j2 - j1 < 3) && return nothing
    return j1:j2 - 1
end
function tau_tail(g, t, w)
    w === nothing && return NaN
    any(g[w] .<= 0) && return NaN
    x = t[w]; y = log.(g[w])
    s = sum((x .- mean(x)) .* (y .- mean(y))) / sum(abs2, x .- mean(x))
    return s < 0 ? -1 / s : NaN
end

# Jackknife samples of the correlator matrix, leaving out one group at a time:
# each block (:block) or each chain (:chain).
function jk_subsets(blocks, by)
    groups = by === :block ? [[i] for i in eachindex(blocks)] :
             [findall(b -> b.id == id, blocks) for id in unique(b.id for b in blocks)]
    return [blocks[setdiff(eachindex(blocks), g)] for g in groups]
end
jk_correlators(blocks, by) = [correlators(bl) for bl in jk_subsets(blocks, by)]

# Static quantities from all samples of a set of blocks: chi = <M^2> - <M>^2,
# the Binder cumulant U = 1 - <M^4> / (3 <M^2>^2), <P2> = <phi^2>, and
# <Gamma> = g0 + g2 <phi^2> (QuadraticGamma).
function statics(blocks, L)
    N  = sum(b.len for b in blocks)
    m  = sum(b.sX for b in blocks) ./ N
    P  = sum(b.sP for b in blocks) / N
    chi = m[2] - m[1]^2
    U   = 1 - m[4] / (3 * m[2]^2)
    Gbar = Gamma.g0 + Gamma.g2 * P
    Vchi = L^3 * chi
    # Lower bound on the 1/e time from the initial slope of G_1/chi:
    # tau_slope = V chi / (a_dt <Gamma>).
    return (chi = chi, Vchi = Vchi, U = U, P2 = P, Gbar = Gbar, tau_slope = Vchi / (a_dt * Gbar))
end

function analyze_L(rs, L)
    step = reduce(lcm, [r.spacing for r in values(rs)])
    t_step = step * dt
    max_k = round(Int, t_max_tau * tau_est(L) / t_step)
    blocks, _ = block_sums(rs, max_k)
    t = collect(0:max_k) .* t_step
    G = correlators(blocks)
    windows  = [tail_window(G[n, :], tail_hi, tail_lo) for n in 1:4]
    windows2 = [tail_window(G[n, :], tail2_hi, tail2_lo) for n in 1:4]
    est = Dict(:e     => Gm -> [tau_e(Gm[n, :], t) for n in 1:4],
               :tail  => Gm -> [tau_tail(Gm[n, :], t, windows[n]) for n in 1:4],
               :tail2 => Gm -> [tau_tail(Gm[n, :], t, windows2[n]) for n in 1:4])
    jk = Dict(by => jk_correlators(blocks, by) for by in (:block, :chain))
    Ge = [jackknife_error([e[n, k] for e in jk[error_by]]) for n in 1:4, k in 1:max_k + 1]
    tau = Dict(s => est[s](G) for s in keys(est))
    # tau_err[(estimator, grouping)][n], ratio and its error
    tau_err = Dict((s, by) => [jackknife_error([est[s](e)[n] for e in jk[by]]) for n in 1:4]
                   for s in keys(est), by in (:block, :chain))
    ratio = Dict(s => tau[s] ./ tau[s][1] for s in keys(est))
    ratio_err = Dict((s, by) => (sam = [est[s](e) for e in jk[by]];
                                 [jackknife_error([v[n] / v[1] for v in sam]) for n in 1:4])
                     for s in keys(est), by in (:block, :chain))
    nsamp = sum(length(r.M) for r in values(rs))

    # Statics, and the ratio of the 1/e time to its lower bound, with the same
    # jackknife subsets (error_by) as the correlators.
    st  = statics(blocks, L)
    sub = jk_subsets(blocks, error_by)
    stj = [statics(bl, L) for bl in sub]
    st_err = Dict(f => jackknife_error([getfield(x, f) for x in stj])
                  for f in (:chi, :Vchi, :U, :P2, :Gbar, :tau_slope))
    bound  = tau[:e][1] / st.tau_slope
    bound_err = jackknife_error([tau_e(c[1, :], t) / x.tau_slope
                                 for (c, x) in zip(jk[error_by], stj)])
    # tau_1 / tau_slope for every estimator, with paired jackknife samples
    # (the same chains or blocks left out of the correlator and the statics).
    rslope = Dict(s => tau[s][1] / st.tau_slope for s in keys(est))
    rslope_err = Dict(s => jackknife_error([est[s](c)[1] / x.tau_slope
                                            for (c, x) in zip(jk[error_by], stj)])
                      for s in keys(est))
    # Measured initial decay rate: tau_0 = -dt_s / ln[G_1(dt_s)/G_1(0)], first lag dt_s.
    tau0 = -t[2] / log(G[1, 2])
    tau0_err = jackknife_error([-t[2] / log(c[1, 2]) for c in jk[error_by]])

    return (t = t, G = G, Ge = Ge, tau = tau, tau_err = tau_err, ratio = ratio,
            ratio_err = ratio_err, windows = windows, nruns = length(rs), nsamp = nsamp,
            t_step = t_step, st = st, st_err = st_err, bound = bound, bound_err = bound_err,
            rslope = rslope, rslope_err = rslope_err,
            tau0 = tau0, tau0_err = tau0_err)
end

# Weighted least-squares fit of ln tau = ln A + z ln L.
function fit_z(Ls, taus, errs)
    ok = [i for i in eachindex(Ls) if isfinite(taus[i]) && errs[i] > 0]
    length(ok) < 2 && return nothing
    x = log.(Float64.(Ls[ok])); y = log.(taus[ok]); w = (taus[ok] ./ errs[ok]) .^ 2
    S, Sx, Sy = sum(w), sum(w .* x), sum(w .* y)
    Sxx, Sxy = sum(w .* x .^ 2), sum(w .* x .* y)
    D = S * Sxx - Sx^2
    z = (S * Sxy - Sx * Sy) / D
    lnA = (Sxx * Sy - Sx * Sxy) / D
    chi2 = sum(w .* (y .- lnA .- z .* x) .^ 2)
    return (z = z, z_e = sqrt(S / D), lnA = lnA, lnA_e = sqrt(Sxx / D), chi2 = chi2,
            dof = length(ok) - 2, Ls = Ls[ok])
end

const est_name = Dict(:e => "1/e time", :tail => "tail fit 1", :tail2 => "tail fit 2")

function analyze_and_plot()
    runs = read_runs()
    isempty(runs) && error("no data in $csv_file for m2 = $m2, dt = $dt, Gamma = $(gamma_label(Gamma))")
    Ls = sort(collect(keys(runs)))
    res = Dict(L => analyze_L(runs[L], L) for L in Ls)

    println("\nm2 = $m2, dt = $dt, Gamma = $(gamma_label(Gamma))")
    @printf("tail-fit windows: G(t)/G(0) from %g down to %g (1) and from %g down to %g (2);\n",
            tail_hi, tail_lo, tail2_hi, tail2_lo)
    println("errors: (block) and (chain) jackknife")
    println("   L  runs  samples  time step   tau_1, 1/e time                tau_1, tail fit 1              tau_1, tail fit 2")
    for L in Ls
        r = res[L]
        @printf("  %2d  %4d  %7d  %9g   %8.2f +- %6.2f (%6.2f)   %8.2f +- %6.2f (%6.2f)   %8.2f +- %6.2f (%6.2f)\n",
                L, r.nruns, r.nsamp, r.t_step,
                r.tau[:e][1], r.tau_err[(:e, :block)][1], r.tau_err[(:e, :chain)][1],
                r.tau[:tail][1], r.tau_err[(:tail, :block)][1], r.tau_err[(:tail, :chain)][1],
                r.tau[:tail2][1], r.tau_err[(:tail2, :block)][1], r.tau_err[(:tail2, :chain)][1])
    end

    # Statics and the lower bound on the 1/e time.
    println("\nStatics ($(error_by) jackknife errors). U: Binder cumulant (about 0.465 at m2_c for")
    println("all L); tau_slope = V chi / (a_dt <Gamma>), with a_dt = $a_dt, a lower bound on the")
    println("1/e time; tau_0 = initial decay time of G_1/chi from its first lag.")
    println("   L      chi                 V chi           U                 <P2>       tau_slope        tau_e/tau_slope   tau_0")
    for L in Ls
        r = res[L]; s = r.st; e = r.st_err
        @printf("  %2d  %.5f +- %.5f  %8.2f +- %5.2f  %.4f +- %.4f  %.5f  %8.2f +- %5.2f  %.3f +- %.3f   %8.2f +- %5.2f\n",
                L, s.chi, e[:chi], s.Vchi, e[:Vchi], s.U, e[:U], s.P2, s.tau_slope, e[:tau_slope],
                r.bound, r.bound_err, r.tau0, r.tau0_err)
    end
    for i in 1:length(Ls) - 1
        L1, L2 = Ls[i], Ls[i + 1]
        a1, a2 = res[L1].st, res[L2].st
        e1, e2 = res[L1].st_err[:Vchi], res[L2].st_err[:Vchi]
        @printf("  effective exponent of V chi between L = %d and %d: %.4f +- %.4f (gamma/nu = 1.964)\n",
                L1, L2, log(a2.Vchi / a1.Vchi) / log(L2 / L1),
                hypot(e1 / a1.Vchi, e2 / a2.Vchi) / log(L2 / L1))
    end
    println()

    zfit = Dict{Symbol,Float64}()
    for s in (:e, :tail, :tail2), by in (:block, :chain)
        f = fit_z(Ls, [res[L].tau[s][1] for L in Ls], [res[L].tau_err[(s, by)][1] for L in Ls])
        f === nothing && continue
        @printf("  z from %-10s with %-5s errors: z = %.4f +- %.4f, ln A = %.3f +- %.3f, chi^2 = %.2f for %d dof\n",
                est_name[s], by, f.z, f.z_e, f.lnA, f.lnA_e, f.chi2, f.dof)
        by === error_by && (zfit[s] = f.z)
    end
    for s in (:e, :tail, :tail2)
        for i in 1:length(Ls) - 1
            L1, L2 = Ls[i], Ls[i + 1]
            t1, t2 = res[L1].tau[s][1], res[L2].tau[s][1]
            e1, e2 = res[L1].tau_err[(s, error_by)][1], res[L2].tau_err[(s, error_by)][1]
            @printf("  effective z (%s) between L = %d and %d: %.4f +- %.4f\n", est_name[s], L1, L2,
                    log(t2 / t1) / log(L2 / L1), hypot(e1 / t1, e2 / t2) / log(L2 / L1))
        end
    end

    # z with the static part divided out. tau_slope = V chi / (a_dt <Gamma>)
    # carries the static scaling of tau_1, including the corrections to
    # scaling of chi and most of the sensitivity to the distance from m2_c,
    # so R(L) = tau_1 / tau_slope scales as L^(z - gamma/nu). A weighted fit of
    # ln R = c + dz ln L gives dz, and z = gamma/nu + dz with the exact
    # 3D Ising gamma/nu. (a_dt is a constant and drops out of dz.)
    println("\nz from R(L) = tau_1 / tau_slope ~ L^(z - gamma/nu), gamma/nu = $gamma_nu, $(error_by) errors")
    for s in (:e, :tail, :tail2)
        Rs = [res[L].rslope[s] for L in Ls]
        Re = [res[L].rslope_err[s] for L in Ls]
        @printf("  %-10s R(L):", est_name[s])
        for (L, R, e) in zip(Ls, Rs, Re)
            @printf("  L=%d %.3f+-%.3f", L, R, e)
        end
        println()
        f = fit_z(Ls, Rs, Re)
        if f === nothing
            println("    (fewer than two usable sizes)")
            continue
        end
        @printf("    z - gamma/nu = %.4f +- %.4f  =>  z = %.4f +- %.4f   (chi^2 = %.2f for %d dof)\n",
                f.z, f.z_e, gamma_nu + f.z, f.z_e, f.chi2, f.dof)
        for i in 1:length(Ls) - 1
            L1, L2 = Ls[i], Ls[i + 1]
            (isfinite(Rs[i]) && isfinite(Rs[i + 1])) || continue
            @printf("    effective z between L = %d and %d: %.4f +- %.4f\n", L1, L2,
                    gamma_nu + log(Rs[i + 1] / Rs[i]) / log(L2 / L1),
                    hypot(Re[i] / Rs[i], Re[i + 1] / Rs[i + 1]) / log(L2 / L1))
        end
    end

    if haskey(res, L_fixed)
        r = res[L_fixed]
        println("\nL = $L_fixed: decay times of G_n(t)/G_n(0), $(error_by) jackknife errors")
        for s in (:e, :tail, :tail2), n in 1:4
            @printf("  %-10s n = %d: tau_n = %8.3f +- %.3f   tau_n / tau_1 = %.4f +- %.4f\n",
                    est_name[s], n, r.tau[s][n], r.tau_err[(s, error_by)][n],
                    r.ratio[s][n], r.ratio_err[(s, error_by)][n])
        end
    else
        @warn "no data at L_fixed = $L_fixed; EvenGn.png not made"
    end

    # Figure 1: G_1/chi against t and t/L^z.
    z = z_plot !== nothing ? z_plot : get(zfit, z_source, NaN)
    colors = palette(:tab10)
    common = (titlefontsize = 11, guidefontsize = 11, tickfontsize = 9, legendfontsize = 9)
    p1 = plot(; xlabel = "t", ylabel = "G_1(t) / chi", legend = :topright, common...)
    p2 = plot(; xlabel = isfinite(z) ? @sprintf("t / L^z,  z = %.3f", z) : "t / L^z",
              ylabel = "G_1(t) / chi", legend = :topright, common...)
    for (i, L) in enumerate(Ls)
        r = res[L]
        col = colors[mod1(i, length(colors))]
        plot!(p1, r.t, r.G[1, :]; ribbon = r.Ge[1, :], fillalpha = 0.2, color = col,
              linewidth = 2, label = "L = $L")
        isfinite(z) && plot!(p2, r.t ./ L^z, r.G[1, :]; ribbon = r.Ge[1, :], fillalpha = 0.2,
                             color = col, linewidth = 2, label = "L = $L")
    end
    hline!(p1, [0.0]; color = :black, linewidth = 0.5, label = "")
    hline!(p2, [0.0]; color = :black, linewidth = 0.5, label = "")
    fig1 = plot(p1, p2; layout = (1, 2), size = (1200, 480), margin = 6Plots.mm)
    savefig(fig1, file_G1)
    println("\nSaved $file_G1")

    # Figure 2: G_n(t)/G_n(0) at L_fixed, linear and log.
    if haskey(res, L_fixed)
        r = res[L_fixed]
        styles = [:solid, :dash, :dot, :dashdot]
        q1 = plot(; xlabel = "t", ylabel = "G_n(t) / G_n(0)", legend = :topright, common...)
        q2 = plot(; xlabel = "t", ylabel = "G_n(t) / G_n(0)", yscale = :log10,
                  legend = :topright, common...)
        for n in 1:4
            col = colors[n]
            plot!(q1, r.t, r.G[n, :]; ribbon = r.Ge[n, :], fillalpha = 0.2, color = col,
                  linestyle = styles[n], linewidth = 2, label = "n = $n")
            stop = findfirst(r.G[n, :] .- r.Ge[n, :] .<= 0)
            last = stop === nothing ? length(r.t) : stop - 1
            if last >= 2
                g = r.G[n, 1:last]; e = r.Ge[n, 1:last]
                plot!(q2, r.t[1:last], g; ribbon = (min.(e, 0.99 .* g), e), fillalpha = 0.2,
                      color = col, linestyle = styles[n], linewidth = 2, label = "n = $n")
            end
        end
        hline!(q1, [0.0]; color = :black, linewidth = 0.5, label = "")
        fig2 = plot(q1, q2; layout = (1, 2), size = (1200, 480), margin = 6Plots.mm,
                    plot_title = "L = $L_fixed", plot_titlefontsize = 11)
        savefig(fig2, file_Gn)
        println("Saved $file_Gn")
    end
end

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

function main()
    if "analyze" in ARGS
        analyze_and_plot()
        return nothing
    end
    CUDA.functional() || error("No working GPU found (CUDA.functional() = false)")
    if isfile(csv_file) && filesize(csv_file) > 0
        existing = readline(csv_file)
        existing == csv_header || error("$csv_file has header\n  $existing\nexpected\n  $csv_header")
    end
    have = keys(read_runs())
    label = gamma_label(Gamma)
    @printf("%d chains per L on %s, %s, %d Julia threads; Gamma = %s\n",
            n_chains, CUDA.name(CUDA.device()), FloatType, Threads.nthreads(), label)

    for L in L_values
        if !always_run && L in have
            println("\nL = $L: already in $csv_file, skipped (set always_run = true to add more)")
            continue
        end
        sp = spacing_of(L)
        @printf("\nL = %d: tau_est = %g, thermalization %g, %d samples every %d sweeps (t = %g) per chain\n",
                L, tau_est(L), n_therm_tau * tau_est(L), n_meas_tau * n_per_tau, sp, sp * dt)

        warm = CUDA.zeros(FloatType, L, L, L)                 # fill the kernel cache first
        GPUCode.ModelA_update_hastings(warm, 0.0, dt, L, m2; Gamma = Gamma)
        mapreduce(Float64, +, warm); mapreduce(x -> Float64(x)^2, +, warm)
        CUDA.synchronize()

        seeds = UInt32[]
        while length(seeds) < n_chains
            s = rand(RandomDevice(), UInt32)
            s in seeds || push!(seeds, s)
        end
        t = @elapsed results = fetch.([Threads.@spawn simulate_chain(sd, L) for sd in seeds])
        n_sweeps = n_chains * (round(Int, n_therm_tau * tau_est(L) / dt) + n_meas_tau * n_per_tau * sp)
        @printf("Simulation took %.1f s: %.2f microseconds per sweep overall\n", t, 1e6 * t / n_sweeps)

        new_file = !isfile(csv_file) || filesize(csv_file) == 0
        open(csv_file, "a") do io
            new_file && println(io, csv_header)
            for (sd, (M, P2)) in zip(seeds, results)
                for i in eachindex(M)
                    @printf(io, "%d,%d,%.6f,%.4f,%s,%s,%d,%d,%.9e,%.9e\n",
                            sd, L, m2, dt, label, FloatType, sp, i, M[i], P2[i])
                end
            end
        end
        println("Wrote $n_chains runs to $csv_file")
    end
    analyze_and_plot()
    return nothing
end

main()