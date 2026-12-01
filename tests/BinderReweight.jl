# BinderReweight.jl
#
# Multi-histogram (Ferrenberg-Swendsen) reweighting in m2 of the data in
# BinderCumulant_v2.csv, written by BinderCumulant.jl.
#
# H depends on m2 only through (m2/2) S, with S = sum_x phi_x^2 = V * phi2.
# For each (L, Gamma2, dt), all samples at all simulated m2_k are combined:
#
#   ln D_i   = logsumexp_k [ ln N_k + f_k - (m2_k/2) S_i ]
#   f_k      = -logsumexp_i [ -(m2_k/2) S_i - ln D_i ]        (f_1 = 0)
#   <O>(m2)  = sum_i O_i w_i / sum_i w_i,   ln w_i = -(m2/2) S_i - ln D_i
#
# The f_k are solved by iterating the second line to convergence. Runs at
# the same m2 are treated as one simulation.
#
# Errors: jackknife. Each chain is cut into n_blocks blocks; jackknife
# sample g removes block g of every chain, and the whole reweighting
# (including the f_k) is redone for it.
#
# Output (printed):
#   - per L: reweighted U at each simulated m2 next to the direct value,
#     and the smallest effective sample size along the curve;
#   - pairwise crossings of the reweighted curves, m2 and U;
#   - a consistency check: each simulation reweighted on its own to its
#     neighbours' m2, compared with what the neighbours measured.
# Plot: BinderReweight.png (reweighted curves with error bands, direct
# points with error bars). plot_m2_range limits the m2 range shown in the
# plot only; all data are used for the reweighting, crossings and checks.
#
# combine_dt = true pools runs with different dt for the same (L, Gamma2):
# the Hastings update samples exp(-H) exactly at any dt, so they sample the
# same distribution, and runs at the same m2 are treated as one simulation.
# Each L is reweighted over its own simulated m2 range (the curve is not
# drawn outside it), and crossings are found where both curves exist.
#
# Runs on the CPU; no GPU needed.
# Run from the tests/ folder with: julia BinderReweight.jl

using Plots
using Printf
using Statistics

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

const csv_file  = "BinderCumulant_v2.csv"
const plot_file = "BinderReweight_v2.png"

const n_blocks = 20         # jackknife blocks per chain
const n_grid   = 201        # m2 points along each reweighted curve
const tol      = 1e-10      # convergence of the f_k
const max_iter = 100_000

# m2 range shown in the plot, e.g. (-2.2905, -2.2855); nothing shows the
# whole reweighted range. Only the plot is affected.
const plot_m2_range = (-2.300, -2.275)

const combine_dt = true     # pool runs with different dt (see above)

# Direct (unreweighted) points drawn in the plot: :all, :none, or a list of
# m2 values (points at other simulated m2 are still used, just not drawn).
const direct_m2 = [-2.300, -2.295, -2.290, -2.285, -2.280, -2.275]

const m2_c    = -2.28587               # constant-Gamma critical point
const U_ising = 1 - 1.6036 / 3         # 3D Ising U*, for reference

# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

# All samples of one (L, Gamma2, dt).
struct Group
    L::Int
    Gamma2::Float64
    dt::Float64
    m2s::Vector{Float64}   # simulated m2 values, sorted
    S::Vector{Float64}     # V * phi2, minus its mean (a constant shift)
    M::Vector{Float64}
    sim::Vector{Int}       # index into m2s
    blk::Vector{Int}       # jackknife block, 1:n_blocks
end

function read_groups(file::String)
    # (L, Gamma2, dt) => (run_id, m2) => [(sample, M, phi2)]
    raw = Dict{Tuple{Int,Float64,Float64},
               Dict{Tuple{String,Float64},Vector{Tuple{Int,Float64,Float64}}}}()
    col = Dict{String,Int}()
    for line in eachline(file)
        isempty(line) && continue
        if startswith(line, "run_id")
            col = Dict(name => i for (i, name) in enumerate(split(line, ',')))
            haskey(col, "phi2") || error("$file has no phi2 column; it cannot be reweighted")
            continue
        end
        f = split(line, ',')
        gkey = (parse(Int, f[col["L"]]), parse(Float64, f[col["Gamma2"]]),
                combine_dt ? NaN : parse(Float64, f[col["dt"]]))
        ckey = (String(f[col["run_id"]]), parse(Float64, f[col["m2"]]))
        chains = get!(raw, gkey, Dict{Tuple{String,Float64},Vector{Tuple{Int,Float64,Float64}}}())
        push!(get!(chains, ckey, Tuple{Int,Float64,Float64}[]),
              (parse(Int, f[col["sample"]]), parse(Float64, f[col["M"]]),
               parse(Float64, f[col["phi2"]])))
    end

    groups = Group[]
    for ((L, g2, dtv), chains) in raw
        V   = L^3
        m2s = sort(unique(k[2] for k in keys(chains)))
        S = Float64[]; M = Float64[]; sim = Int[]; blk = Int[]
        for ((run_id, m2), chain) in chains
            sort!(chain)
            len = div(length(chain), n_blocks)
            len == 0 && continue
            k = searchsortedfirst(m2s, m2)
            for (n, (_, m, p2)) in enumerate(chain[1:len * n_blocks])
                push!(S, V * p2); push!(M, m); push!(sim, k)
                push!(blk, div(n - 1, len) + 1)
            end
        end
        S .-= mean(S)
        push!(groups, Group(L, g2, dtv, m2s, S, M, sim, blk))
    end
    sort!(groups; by = g -> (g.Gamma2, g.dt, g.L))
    return groups
end

# ----------------------------------------------------------------------
# Reweighting
# ----------------------------------------------------------------------

# Solves for the f_k using the samples in idx. Returns f and ln D_i (for idx).
function solve(g::Group, idx::Vector{Int}, f0::Vector{Float64})
    R    = length(g.m2s)
    a    = -g.m2s ./ 2
    logN = [log(count(i -> g.sim[i] == k, idx)) for k in 1:R]
    f    = copy(f0)
    logD = zeros(length(idx))
    t    = zeros(length(idx))

    for iter in 1:max_iter
        for (n, i) in enumerate(idx)
            mx = -Inf
            for k in 1:R
                mx = max(mx, logN[k] + f[k] + a[k] * g.S[i])
            end
            s = 0.0
            for k in 1:R
                s += exp(logN[k] + f[k] + a[k] * g.S[i] - mx)
            end
            logD[n] = mx + log(s)
        end
        fnew = similar(f)
        for k in 1:R
            for (n, i) in enumerate(idx)
                t[n] = a[k] * g.S[i] - logD[n]
            end
            mx = maximum(t)
            fnew[k] = -(mx + log(sum(x -> exp(x - mx), t)))
        end
        fnew .-= fnew[1]
        change = maximum(abs, fnew .- f)
        f = fnew
        change < tol && return f, logD, iter
    end
    error("f_k did not converge in $max_iter iterations (L = $(g.L))")
end

# Reweighted U at m2, and the effective number of samples.
function reweighted_U(g::Group, idx::Vector{Int}, logD::Vector{Float64}, m2::Float64)
    lw = [-(m2 / 2) * g.S[i] - logD[n] for (n, i) in enumerate(idx)]
    mx = maximum(lw)
    W = 0.0; W2 = 0.0; s2 = 0.0; s4 = 0.0
    for (n, i) in enumerate(idx)
        w = exp(lw[n] - mx)
        m = g.M[i]^2
        W += w; W2 += w^2; s2 += w * m; s4 += w * m^2
    end
    return 1 - (s4 / W) / (3 * (s2 / W)^2), W^2 / W2
end

binder(M) = 1 - mean(x -> x^4, M) / (3 * mean(abs2, M)^2)

jackknife_error(samples) =
    sqrt((length(samples) - 1) / length(samples) * sum(abs2, samples .- mean(samples)))

# Reweighted curves on the grid for the full data and each jackknife sample.
# Grid points outside this group's simulated m2 range are NaN.
function curves(g::Group, grid::Vector{Float64})
    R = length(g.m2s)
    all_idx = collect(eachindex(g.S))
    f, logD, iters = solve(g, all_idx, zeros(R))
    inside = [g.m2s[1] - 1e-12 <= m2 <= g.m2s[end] + 1e-12 for m2 in grid]

    U_full = fill(NaN, length(grid))
    neffs  = Float64[]
    for j in findall(inside)
        U, n = reweighted_U(g, all_idx, logD, grid[j])
        U_full[j] = U; push!(neffs, n)
    end
    neff_min  = minimum(neffs)
    at_points = [reweighted_U(g, all_idx, logD, m2)[1] for m2 in g.m2s]

    U_jk  = fill(NaN, n_blocks, length(grid))
    at_jk = zeros(n_blocks, R)
    for b in 1:n_blocks
        idx = findall(!=(b), g.blk)
        _, logD_b, _ = solve(g, idx, f)
        for j in findall(inside)
            U_jk[b, j] = reweighted_U(g, idx, logD_b, grid[j])[1]
        end
        at_jk[b, :] = [reweighted_U(g, idx, logD_b, m2)[1] for m2 in g.m2s]
    end
    U_err  = [inside[j] ? jackknife_error(U_jk[:, j]) : NaN for j in eachindex(grid)]
    at_err = [jackknife_error(at_jk[:, k]) for k in 1:R]

    return (U = U_full, U_err = U_err, U_jk = U_jk, at_points = at_points,
            at_err = at_err, neff_min = neff_min, iters = iters, f = f)
end

# Direct U at each simulated m2, with jackknife over the same blocks.
function direct(g::Group)
    R = length(g.m2s)
    U = zeros(R); E = zeros(R)
    for k in 1:R
        sel = g.sim .== k
        U[k] = binder(g.M[sel])
        E[k] = jackknife_error([binder(g.M[sel .& (g.blk .!= b)]) for b in 1:n_blocks])
    end
    return U, E
end

# Root of y (on grid) closest to x_near, by linear interpolation.
function crossing(grid, y, x_near)
    roots = Float64[]
    for j in 1:length(grid) - 1
        if y[j] == 0
            push!(roots, grid[j])
        elseif y[j] * y[j + 1] < 0
            push!(roots, grid[j] - y[j] * (grid[j + 1] - grid[j]) / (y[j + 1] - y[j]))
        end
    end
    isempty(roots) && return NaN, 0
    return roots[argmin(abs.(roots .- x_near))], length(roots)
end

interp(grid, y, x) = begin
    j = clamp(searchsortedlast(grid, x), 1, length(grid) - 1)
    y[j] + (y[j + 1] - y[j]) * (x - grid[j]) / (grid[j + 1] - grid[j])
end

# Simulation k alone, reweighted to m2 (single histogram), with jackknife.
function single_histogram(g::Group, k::Int, m2::Float64)
    function U_of(sel)
        lw = -((m2 - g.m2s[k]) / 2) .* g.S[sel]
        w  = exp.(lw .- maximum(lw))
        m  = g.M[sel] .^ 2
        return 1 - (sum(w .* m .^ 2) / sum(w)) / (3 * (sum(w .* m) / sum(w))^2)
    end
    sel = g.sim .== k
    U = U_of(sel)
    E = jackknife_error([U_of(sel .& (g.blk .!= b)) for b in 1:n_blocks])
    return U, E
end

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

function main()
    groups = read_groups(csv_file)
    isempty(groups) && error("no data in $csv_file")

    # One grid over the union of all simulated ranges; each L is evaluated
    # only inside its own range.
    m2_lo = minimum(minimum(g.m2s) for g in groups)
    m2_hi = maximum(maximum(g.m2s) for g in groups)
    grid  = collect(range(m2_lo, m2_hi; length = n_grid))
    dtlabel(g) = isnan(g.dt) ? "all dt" : @sprintf("dt = %g", g.dt)

    @printf("Reweighting %s: m2 from %.5f to %.5f, %d jackknife blocks per chain\n",
            csv_file, m2_lo, m2_hi, n_blocks)

    res = Dict{Int,Any}()
    dir = Dict{Int,Any}()
    for (ig, g) in enumerate(groups)
        t = @elapsed res[ig] = curves(g, grid)
        dir[ig] = direct(g)
        r = res[ig]
        @printf("\nL = %d, Gamma2 = %g, %s: %d samples at %d values of m2 (%.5f to %.5f), f_k converged in %d iterations, %.1f s\n",
                g.L, g.Gamma2, dtlabel(g), length(g.S), length(g.m2s), g.m2s[1], g.m2s[end], r.iters, t)
        @printf("  smallest effective sample size along the curve: %.0f\n", r.neff_min)
        @printf("  %10s %20s %20s\n", "m2", "U direct", "U reweighted")
        for k in eachindex(g.m2s)
            @printf("  %10.5f %10.4f +- %.4f %10.4f +- %.4f\n",
                    g.m2s[k], dir[ig][1][k], dir[ig][2][k], r.at_points[k], r.at_err[k])
        end
    end

    # Crossings between each pair of L with the same Gamma2 and dt.
    println("\nCrossings of the reweighted curves")
    @printf("  %8s %8s %20s %18s\n", "Gamma2", "L pair", "m2", "U")
    for a in eachindex(groups), b in a+1:length(groups)
        ga, gb = groups[a], groups[b]
        (ga.Gamma2 == gb.Gamma2 && isequal(ga.dt, gb.dt)) || continue
        ra, rb = res[a], res[b]
        x, nroots = crossing(grid, ra.U .- rb.U, m2_c)
        if isnan(x)
            @printf("  %8g %4d-%-3d   no crossing in range\n", ga.Gamma2, ga.L, gb.L)
            continue
        end
        u = interp(grid, ra.U, x)
        xs = Float64[]; us = Float64[]
        for j in 1:n_blocks
            xj, _ = crossing(grid, ra.U_jk[j, :] .- rb.U_jk[j, :], x)
            isnan(xj) && continue
            push!(xs, xj); push!(us, interp(grid, ra.U_jk[j, :], xj))
        end
        note = nroots > 1 ? @sprintf("  (%d crossings in range; nearest m2_c shown)", nroots) : ""
        @printf("  %8g %4d-%-3d %10.5f +- %.5f %8.4f +- %.4f%s\n",
                ga.Gamma2, ga.L, gb.L, x, jackknife_error(xs), u, jackknife_error(us), note)
    end

    # Consistency: each simulation alone, reweighted to its neighbours.
    println("\nConsistency check: simulation at m2_k reweighted alone to a neighbour's m2_j")
    @printf("  %4s %10s %10s %20s %20s %8s\n", "L", "from m2_k", "to m2_j", "U reweighted", "U direct at m2_j", "z")
    zs = Float64[]
    for (ig, g) in enumerate(groups)
        Ud, Ed = dir[ig]
        for k in eachindex(g.m2s), j in (k - 1, k + 1)
            1 <= j <= length(g.m2s) || continue
            U, E = single_histogram(g, k, g.m2s[j])
            z = (U - Ud[j]) / sqrt(E^2 + Ed[j]^2)
            push!(zs, z)
            @printf("  %4d %10.5f %10.5f %10.4f +- %.4f %10.4f +- %.4f %+8.2f\n",
                    g.L, g.m2s[k], g.m2s[j], U, E, Ud[j], Ed[j], z)
        end
    end
    @printf("  rms(z) = %.2f over %d comparisons; |z| > 2 in %d\n",
            sqrt(mean(abs2, zs)), length(zs), count(z -> abs(z) > 2, zs))
    println("  (neighbouring comparisons share data, so these z are not independent)")

    # Plot. Only points inside plot_m2_range are drawn, so the y axis is
    # scaled to the data that is shown.
    inr(x) = plot_m2_range === nothing || (plot_m2_range[1] <= x <= plot_m2_range[2])
    gsel = inr.(grid)
    any(gsel) || error("plot_m2_range $(plot_m2_range) does not overlap the reweighted range " *
                       @sprintf("%.5f to %.5f", m2_lo, m2_hi))
    show_direct(m2) = direct_m2 === :all ? true : direct_m2 === :none ? false :
                      any(x -> isapprox(x, m2; atol = 1e-7), direct_m2)
    colors = palette(:tab10)
    p = plot(; xlabel = "m2", ylabel = "U_L",
             title = "Binder cumulant, multi-histogram reweighting", legend = :topright,
             legendfontsize = 8, size = (800, 550), margin = 5Plots.mm)
    for (ig, g) in enumerate(groups)
        r = res[ig]
        c = colors[mod1(ig, length(colors))]
        sel = gsel .& isfinite.(r.U)
        lab = length(unique(x.Gamma2 for x in groups)) > 1 ?
              @sprintf("L = %d, Gamma2 = %g", g.L, g.Gamma2) : "L = $(g.L)"
        isnan(g.dt) || (lab *= @sprintf(", dt = %g", g.dt))
        plot!(p, grid[sel], r.U[sel]; ribbon = r.U_err[sel], color = c, fillalpha = 0.25,
              linewidth = 1.5, label = lab)
        psel = inr.(g.m2s) .& show_direct.(g.m2s)
        any(psel) && scatter!(p, g.m2s[psel], dir[ig][1][psel]; yerror = dir[ig][2][psel],
                              color = c, markerstrokecolor = c, markersize = 3, label = "")
    end
    # Reference lines after the data (see BinderCumulant.jl).
    hline!(p, [U_ising]; color = :gray, linestyle = :dot, label = "U* (3D Ising)")
    inr(m2_c) && vline!(p, [m2_c]; color = :gray, linestyle = :dash, label = "m2_c, arXiv:2204.02433")
    plot_m2_range === nothing || plot!(p; xlims = plot_m2_range)
    savefig(p, plot_file)
    println("\nPlot saved to $plot_file")
    return nothing
end

main()