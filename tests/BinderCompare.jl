# BinderCompare.jl
#
# Direct comparison of the Binder cumulant U = 1 - <M^4> / (3 <M^2>^2) for two
# relaxation rates, Gamma = Gamma0 + Gamma2 phi^2 with Gamma2 = 0 (constant) and
# Gamma2 = 0.2, from the data in BinderCumulant_v2.csv (written by
# BinderCumulant.jl). Analysis only.
#
# The statics are exactly independent of Gamma (the Hastings update samples
# exp(-H) for any Gamma and dt), so the two must agree. This script tests that
# and says how small a difference the current statistics could detect.
#
# For each L in L_values and each Gamma2 in gammas, all runs (any dt, pooled)
# are combined by multi-histogram reweighting in m2, exactly as in
# BinderReweight.jl, with jackknife errors (each chain cut into n_blocks blocks,
# the reweighting redone for every jackknife sample). The two Gamma2 data sets
# are independent, so errors of their difference add in quadrature.
#
# Printed, for each L:
#   - direct U at every m2 simulated with both Gamma2, the difference
#     dU = U(Gamma2 = 0.2) - U(Gamma2 = 0) and dU / error;
#   - chi^2 of these differences against zero, and their weighted mean;
#   - the slope dU/dm2 of the reweighted curve, and the weighted-mean dU
#     converted to an equivalent shift of m2, delta m2 = -dU / (dU/dm2), with
#     its error: the size of a Gamma-induced shift of m_c^2 that the data
#     could detect at this L;
# and, for each pair of L, the crossing m2 for each Gamma2 and their difference.
#
# Plot (BinderCompare.png):
#   top:    reweighted U_L(m2), solid for Gamma2 = 0.2 and dashed for Gamma2 = 0,
#           one colour per L, with error bands; direct points as markers
#   bottom: dU(m2) = U(0.2) - U(0) per L, reweighted with error band and direct
#           differences with error bars, with zero marked.
#
# Run from the folder that holds BinderCumulant_v2.csv with:
#     julia BinderCompare.jl

using Plots
using Printf
using Statistics

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

const csv_file  = "BinderCumulant_v2.csv"
const plot_file = "BinderCompare.png"
const L_values  = [16, 20, 24, 32]          # sizes to compare
const gammas    = (0.0, 0.2)        # (reference, compared) Gamma2
# m2 range for the curves and the plot; nothing = the range simulated with both
# Gamma2 at each L.
const m2_range  = nothing

const n_blocks = 20
const n_grid   = 101
const tol      = 1e-10
const max_iter = 100_000

# ----------------------------------------------------------------------
# Data (same format and reweighting as BinderReweight.jl, dt pooled)
# ----------------------------------------------------------------------

struct Group
    L::Int
    Gamma2::Float64
    m2s::Vector{Float64}
    S::Vector{Float64}
    M::Vector{Float64}
    sim::Vector{Int}
    blk::Vector{Int}
end

function read_groups(file::String)
    raw = Dict{Tuple{Int,Float64},Dict{Tuple{String,Float64},Vector{Tuple{Int,Float64,Float64}}}}()
    col = Dict{String,Int}()
    for line in eachline(file)
        isempty(line) && continue
        if startswith(line, "run_id")
            col = Dict(name => i for (i, name) in enumerate(split(line, ',')))
            continue
        end
        f = split(line, ',')
        L  = parse(Int, f[col["L"]])
        g2 = parse(Float64, f[col["Gamma2"]])
        (L in L_values && any(g -> g ≈ g2, gammas)) || continue
        ckey = (String(f[col["run_id"]]) * "_dt" * f[col["dt"]], parse(Float64, f[col["m2"]]))
        chains = get!(raw, (L, g2), Dict{Tuple{String,Float64},Vector{Tuple{Int,Float64,Float64}}}())
        push!(get!(chains, ckey, Tuple{Int,Float64,Float64}[]),
              (parse(Int, f[col["sample"]]), parse(Float64, f[col["M"]]), parse(Float64, f[col["phi2"]])))
    end
    groups = Dict{Tuple{Int,Float64},Group}()
    for ((L, g2), chains) in raw
        V = L^3
        m2s = sort(unique(k[2] for k in keys(chains)))
        S = Float64[]; M = Float64[]; sim = Int[]; blk = Int[]
        for ((_, m2), chain) in chains
            sort!(chain)
            len = div(length(chain), n_blocks)
            len == 0 && continue
            k = searchsortedfirst(m2s, m2)
            for (n, (_, m, p2)) in enumerate(chain[1:len * n_blocks])
                push!(S, V * p2); push!(M, m); push!(sim, k); push!(blk, div(n - 1, len) + 1)
            end
        end
        S .-= mean(S)
        groups[(L, g2)] = Group(L, g2, m2s, S, M, sim, blk)
    end
    return groups
end

function solve(g::Group, idx::Vector{Int}, f0::Vector{Float64})
    R = length(g.m2s); a = -g.m2s ./ 2
    logN = [log(max(count(i -> g.sim[i] == k, idx), 1)) for k in 1:R]
    f = copy(f0); logD = zeros(length(idx)); t = zeros(length(idx))
    for iter in 1:max_iter
        for (n, i) in enumerate(idx)
            mx = -Inf
            for k in 1:R; mx = max(mx, logN[k] + f[k] + a[k] * g.S[i]); end
            s = 0.0
            for k in 1:R; s += exp(logN[k] + f[k] + a[k] * g.S[i] - mx); end
            logD[n] = mx + log(s)
        end
        fnew = similar(f)
        for k in 1:R
            for (n, i) in enumerate(idx); t[n] = a[k] * g.S[i] - logD[n]; end
            mx = maximum(t)
            fnew[k] = -(mx + log(sum(x -> exp(x - mx), t)))
        end
        fnew .-= fnew[1]
        change = maximum(abs, fnew .- f)
        f = fnew
        change < tol && return f, logD
    end
    error("f_k did not converge (L = $(g.L), Gamma2 = $(g.Gamma2))")
end

function reweighted_U(g::Group, idx, logD, m2)
    lw = [-(m2 / 2) * g.S[i] - logD[n] for (n, i) in enumerate(idx)]
    mx = maximum(lw)
    W = 0.0; s2 = 0.0; s4 = 0.0
    for (n, i) in enumerate(idx)
        w = exp(lw[n] - mx); m = g.M[i]^2
        W += w; s2 += w * m; s4 += w * m^2
    end
    return 1 - (s4 / W) / (3 * (s2 / W)^2)
end

binder(M) = 1 - mean(x -> x^4, M) / (3 * mean(abs2, M)^2)
jackknife_error(x) = sqrt((length(x) - 1) / length(x) * sum(abs2, x .- mean(x)))

# Reweighted U on grid (full and jackknife).
function curves(g::Group, grid)
    all_idx = collect(eachindex(g.S))
    f, logD = solve(g, all_idx, zeros(length(g.m2s)))
    U = [reweighted_U(g, all_idx, logD, m) for m in grid]
    Ujk = zeros(n_blocks, length(grid))
    for b in 1:n_blocks
        idx = findall(!=(b), g.blk)
        _, lD = solve(g, idx, f)
        Ujk[b, :] = [reweighted_U(g, idx, lD, m) for m in grid]
    end
    return U, [jackknife_error(Ujk[:, j]) for j in eachindex(grid)], Ujk
end

# Direct U and jackknife error at simulated m2 index k.
function direct(g::Group, k)
    sel = g.sim .== k
    return binder(g.M[sel]), jackknife_error([binder(g.M[sel .& (g.blk .!= b)]) for b in 1:n_blocks])
end

function crossing(grid, y)
    for j in 1:length(grid) - 1
        y[j] * y[j + 1] < 0 && return grid[j] - y[j] * (grid[j + 1] - grid[j]) / (y[j + 1] - y[j])
    end
    return NaN
end

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

function main()
    groups = read_groups(csv_file)
    g_ref, g_cmp = gammas
    Ls = [L for L in L_values if haskey(groups, (L, g_ref)) && haskey(groups, (L, g_cmp))]
    isempty(Ls) && error("no L in $L_values has data for both Gamma2 = $g_ref and $g_cmp")
    for L in L_values
        L in Ls || @warn "L = $L lacks data for one of the Gamma2 values; skipped"
    end

    # Common m2 range: simulated with both Gamma2 at every L used.
    lo = maximum(max(groups[(L, g_ref)].m2s[1], groups[(L, g_cmp)].m2s[1]) for L in Ls)
    hi = minimum(min(groups[(L, g_ref)].m2s[end], groups[(L, g_cmp)].m2s[end]) for L in Ls)
    m2_range === nothing || ((lo, hi) = (max(lo, m2_range[1]), min(hi, m2_range[2])))
    grid = collect(range(lo, hi; length = n_grid))
    @printf("Comparing Gamma2 = %g (reference) and %g, %s; m2 from %.5f to %.5f\n",
            g_ref, g_cmp, csv_file, lo, hi)

    res = Dict{Tuple{Int,Float64},Any}()
    for L in Ls, g2 in gammas
        res[(L, g2)] = curves(groups[(L, g2)], grid)
    end

    for L in Ls
        gr, gc = groups[(L, g_ref)], groups[(L, g_cmp)]
        @printf("\nL = %d: %d samples (Gamma2 = %g), %d samples (Gamma2 = %g)\n",
                L, length(gr.S), g_ref, length(gc.S), g_cmp)
        @printf("  %10s %20s %20s %20s %7s\n", "m2", "U, Gamma2 = $g_ref", "U, Gamma2 = $g_cmp", "dU", "dU/err")
        d = Float64[]; e = Float64[]
        for (kr, m2) in enumerate(gr.m2s)
            kc = findfirst(x -> isapprox(x, m2; atol = 1e-7), gc.m2s)
            (kc === nothing || !(lo - 1e-9 <= m2 <= hi + 1e-9)) && continue
            Ur, Er = direct(gr, kr); Uc, Ec = direct(gc, kc)
            push!(d, Uc - Ur); push!(e, hypot(Er, Ec))
            @printf("  %10.5f %11.4f +- %.4f %11.4f +- %.4f %+10.4f +- %.4f %+7.2f\n",
                    m2, Ur, Er, Uc, Ec, Uc - Ur, hypot(Er, Ec), (Uc - Ur) / hypot(Er, Ec))
        end
        isempty(d) && (println("  no m2 simulated with both Gamma2 in range"); continue)
        w = 1 ./ e .^ 2
        dmean = sum(w .* d) / sum(w); dmean_e = 1 / sqrt(sum(w))
        chi2 = sum(abs2, d ./ e)
        # Slope of U at the centre of the range, from the Gamma2 = gammas[2] curve.
        Uc_curve = res[(L, g_cmp)][1]
        j = clamp(div(n_grid, 2), 2, n_grid - 1)
        slope = (Uc_curve[j + 1] - Uc_curve[j - 1]) / (grid[j + 1] - grid[j - 1])
        @printf("  chi^2 of dU against zero: %.2f for %d points;  weighted mean dU = %+.5f +- %.5f\n",
                chi2, length(d), dmean, dmean_e)
        @printf("  slope dU/dm2 = %.2f, so the equivalent shift of m2 is %+.5f +- %.5f\n",
                slope, -dmean / slope, dmean_e / abs(slope))
        @printf("  (a Gamma-induced shift of m_c^2 larger than about %.5f would show at 2 sigma)\n",
                2 * dmean_e / abs(slope))
    end

    if length(Ls) >= 2
        println("\nCrossings of the reweighted curves, each Gamma2 separately")
        for a in 1:length(Ls), b in a+1:length(Ls)
            L1, L2 = Ls[a], Ls[b]
            xs = Dict{Float64,Tuple{Float64,Float64}}()
            for g2 in gammas
                U1, _, J1 = res[(L1, g2)]; U2, _, J2 = res[(L2, g2)]
                x = crossing(grid, U1 .- U2)
                xj = filter(isfinite, [crossing(grid, J1[k, :] .- res[(L2, g2)][1]) for k in 1:n_blocks])
                xk = filter(isfinite, [crossing(grid, res[(L1, g2)][1] .- J2[k, :]) for k in 1:n_blocks])
                err = hypot(length(xj) > 1 ? jackknife_error(xj) : NaN, length(xk) > 1 ? jackknife_error(xk) : NaN)
                xs[g2] = (x, err)
                @printf("  L = %2d, %2d, Gamma2 = %g: m2 = %.5f +- %.5f\n", L1, L2, g2, x, err)
            end
            (x0, e0) = xs[g_ref]; (x1, e1) = xs[g_cmp]
            @printf("    difference (Gamma2 = %g minus %g): %+.5f +- %.5f\n", g_cmp, g_ref, x1 - x0, hypot(e0, e1))
        end
    end

    # Plot
    colors = palette(:tab10)
    common = (titlefontsize = 11, guidefontsize = 11, tickfontsize = 9, legendfontsize = 8)
    p1 = plot(; xlabel = "m2", ylabel = "U_L", legend = :topright,
              title = "Binder cumulant: Gamma = 1 (dashed) and 1 + 0.2 phi^2 (solid)", common...)
    p2 = plot(; xlabel = "m2", ylabel = "dU = U(1 + 0.2 phi^2) - U(1)", legend = :topright,
              title = "Difference", common...)
    for (i, L) in enumerate(Ls)
        c = colors[mod1(i, length(colors))]
        for (g2, ls, mk) in ((g_cmp, :solid, :circle), (g_ref, :dash, :square))
            U, E, _ = res[(L, g2)]
            plot!(p1, grid, U; ribbon = E, fillalpha = 0.15, color = c, linestyle = ls, linewidth = 1.5,
                  label = g2 == g_cmp ? "L = $L" : "")
            g = groups[(L, g2)]
            ks = [k for k in eachindex(g.m2s) if lo - 1e-9 <= g.m2s[k] <= hi + 1e-9]
            de = [direct(g, k) for k in ks]
            scatter!(p1, g.m2s[ks], first.(de); yerror = last.(de), color = c, marker = mk,
                     markersize = 3, markerstrokecolor = c, label = "")
        end
        Uc, Ec, _ = res[(L, g_cmp)]; Ur, Er, _ = res[(L, g_ref)]
        plot!(p2, grid, Uc .- Ur; ribbon = hypot.(Ec, Er), fillalpha = 0.2, color = c,
              linewidth = 1.5, label = "L = $L")
        gr, gc = groups[(L, g_ref)], groups[(L, g_cmp)]
        xs = Float64[]; ys = Float64[]; es = Float64[]
        for (kr, m2) in enumerate(gr.m2s)
            kc = findfirst(x -> isapprox(x, m2; atol = 1e-7), gc.m2s)
            (kc === nothing || !(lo - 1e-9 <= m2 <= hi + 1e-9)) && continue
            (a, ea), (b, eb) = direct(gr, kr), direct(gc, kc)
            push!(xs, m2); push!(ys, b - a); push!(es, hypot(ea, eb))
        end
        isempty(xs) || scatter!(p2, xs, ys; yerror = es, color = c, markersize = 3,
                                markerstrokecolor = c, label = "")
    end
    hline!(p2, [0.0]; color = :black, linewidth = 0.8, label = "")
    fig = plot(p1, p2; layout = (2, 1), size = (850, 850), margin = 5Plots.mm)
    savefig(fig, plot_file)
    println("\nPlot saved to $plot_file")
end

main()