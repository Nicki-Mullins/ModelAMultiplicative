# BinderCumulant.jl
#
# Binder cumulant U = 1 - <M^4> / (3 <M^2>^2) of Model A with the GPU
# Hastings update and Gamma = Gamma0 + Gamma2 phi^2, for several L and m2.
# The constant-Gamma (Gamma2 = 0) results are in arXiv:2204.02433.
#
# Each run:
#   1. For every (L, m2): thermalize from phi = 0, then every `spacing`
#      sweeps record
#          M    = (1/V) sum_x phi_x
#          phi2 = (1/V) sum_x phi_x^2
#      phi2 is the quantity conjugate to m2 (H contains (m2/2) V phi2), so
#      together with M it is what histogram reweighting in m2 needs.
#   2. Appends all samples to the single file BinderCumulant_v2.csv
#      (created with a header if it does not exist). Every run gets a
#      fresh random seed, so repeated runs add independent data.
#   3. Reads the data from all runs so far, computes U with jackknife
#      errors, prints a table, and saves the plot BinderCumulant_v2.png.
#      Data in the old-format file BinderCumulant.csv (M only, spacing 100)
#      is included in U if that file is present.
#
# Gamma2 and spacing are stored in the CSV, so runs with different values
# can share the file.
#
# Gamma0, Gamma2, h and dt are set below and passed to the kernel directly,
# so the GammaA0/GammaA2 constants in ModelA_gpu.jl are not used here.
#
# Run from the tests/ folder with: julia BinderCumulant.jl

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
const L_values  = [16, 20, 24]
const m2_values = [-2.30, -2.295, -2.29, -2.285, -2.28, -2.275]
const Gamma2    = 0.2
const Gamma0    = 1.0
const h         = 0.0
const dt        = 0.02

const n_therm  = 50_000    # thermalization sweeps (t = n_therm * dt)
const n_meas   = 5_000     # samples per (L, m2)
const spacing  = 1_000     # sweeps between samples (t = spacing * dt)
const n_blocks = 10        # jackknife blocks per chain

const csv_file      = "BinderCumulant_v2.csv"
const old_csv_files = ""
const plot_file     = "BinderCumulant_v2.png"
const csv_header    = "run_id,L,m2,Gamma0,Gamma2,dt,spacing,precision,sample,M,phi2"

# 3D Ising value of U at the critical point, from <M^4>/<M^2>^2 = 1.6036.
# Plotted for reference only: at these L and lambda = 4 corrections to
# scaling can move U away from it.
const U_ising = 1 - 1.6036 / 3

# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------

# One sweep (both checkerboard colours) with the kernel from ModelA_gpu.jl,
# taking Gamma0 and Gamma2 as arguments.
function sweep!(phi::CuArray{T,3}, L::Int, m2, g2) where {T}
    kernel, threads, blocks = GPUCode.get_kernel(phi, L)
    for parity in 0:1
        kernel(phi, parity, L, T(m2), T(h), T(GPUCode.lambd), T(dt), T(Gamma0), T(g2);
               threads = threads, blocks = blocks)
    end
    return phi
end

# Site averages accumulated in Float64.
magnetization(phi, L) = mapreduce(Float64, +, phi) / L^3
phi2_average(phi, L)  = mapreduce(x -> Float64(x)^2, +, phi) / L^3

function run_point(io, run_id::String, L::Int, m2::Float64, g2::Float64)
    phi = CUDA.zeros(FloatType, L, L, L)

    for _ in 1:n_therm
        sweep!(phi, L, m2, g2)
    end

    M  = zeros(Float64, n_meas)
    P2 = zeros(Float64, n_meas)
    for n in 1:n_meas
        for _ in 1:spacing
            sweep!(phi, L, m2, g2)
        end
        M[n]  = magnetization(phi, L)
        P2[n] = phi2_average(phi, L)
    end
    (all(isfinite, M) && all(isfinite, P2)) ||
        error("non-finite measurement at L = $L, m2 = $m2, Gamma2 = $g2")

    # Written only once the point is complete, so an interrupted run leaves
    # no partial chains in the file.
    for n in 1:n_meas
        @printf(io, "%s,%d,%.6f,%.4f,%.4f,%.4f,%d,%s,%d,%.9e,%.9e\n",
                run_id, L, m2, Gamma0, g2, dt, spacing, FloatType, n, M[n], P2[n])
    end
    flush(io)
    return M
end

# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------

# Reads M chains from a CSV in either format, using its header to find the
# columns. Chains are keyed by (run_id, L, m2, Gamma2, dt); each is a vector
# of (sample, M).
function read_chains!(chains, file::String)
    col = Dict{String,Int}()
    for line in eachline(file)
        isempty(line) && continue
        if startswith(line, "run_id")
            col = Dict(name => i for (i, name) in enumerate(split(line, ',')))
            continue
        end
        f = split(line, ',')
        key = (String(f[col["run_id"]]), parse(Int, f[col["L"]]), parse(Float64, f[col["m2"]]),
               parse(Float64, f[col["Gamma2"]]), parse(Float64, f[col["dt"]]))
        push!(get!(chains, key, Tuple{Int,Float64}[]),
              (parse(Int, f[col["sample"]]), parse(Float64, f[col["M"]])))
    end
    return chains
end

binder(s2, s4, n) = 1 - (s4 / n) / (3 * (s2 / n)^2)

# U and its jackknife error from all chains of one (L, m2, Gamma2, dt).
# Each chain is cut into n_blocks blocks; the jackknife runs over all blocks.
function binder_with_error(chain_list)
    b2 = Float64[]; b4 = Float64[]; bn = Int[]
    for chain in chain_list
        M = [m for (_, m) in sort(chain)]
        len = div(length(M), n_blocks)
        len == 0 && continue
        for b in 1:n_blocks
            block = view(M, (b - 1) * len + 1 : b * len)
            push!(b2, sum(abs2, block))
            push!(b4, sum(x -> x^4, block))
            push!(bn, len)
        end
    end
    S2, S4, N = sum(b2), sum(b4), sum(bn)
    U  = binder(S2, S4, N)
    nb = length(bn)
    Uj = [binder(S2 - b2[j], S4 - b4[j], N - bn[j]) for j in 1:nb]
    err = sqrt((nb - 1) / nb * sum(abs2, Uj .- mean(Uj)))
    return U, err, N
end

function analyze_and_plot()
    chains = Dict{Tuple{String,Int,Float64,Float64,Float64},Vector{Tuple{Int,Float64}}}()
    files = [f for f in vcat(csv_file, old_csv_files) if isfile(f)]
    for f in files
        read_chains!(chains, f)
    end

    groups = Dict{Tuple{Int,Float64,Float64,Float64},Vector{Vector{Tuple{Int,Float64}}}}()
    for ((run_id, L, m2, g2, dtv), chain) in chains
        push!(get!(groups, (L, m2, g2, dtv), Vector{Tuple{Int,Float64}}[]), chain)
    end

    results = Dict{Tuple{Int,Float64,Float64,Float64},Tuple{Float64,Float64,Int,Int}}()
    for (key, chain_list) in groups
        U, err, N = binder_with_error(chain_list)
        results[key] = (U, err, N, length(chain_list))
    end

    keys_sorted = sort(collect(keys(results)))
    println()
    println("Binder cumulant from ", join(files, " and "), " (all runs so far)")
    @printf("  %4s %10s %8s %7s %18s %6s %10s\n",
            "L", "m2", "Gamma2", "dt", "U", "runs", "samples")
    for (L, m2, g2, dtv) in keys_sorted
        U, err, N, runs = results[(L, m2, g2, dtv)]
        @printf("  %4d %10.5f %8.3f %7.3f %9.4f +- %.4f %6d %10d\n",
                L, m2, g2, dtv, U, err, runs, N)
    end

    # Plot: U against m2, one colour per L, line style per Gamma2.
    # Points are shifted slightly in m2 by Gamma2 so error bars do not overlap.
    Ls      = sort(unique(k[1] for k in keys_sorted))
    g2s     = sort(unique(k[3] for k in keys_sorted))
    colors  = palette(:tab10)
    styles  = [:solid, :dash, :dot, :dashdot]
    markers = [:circle, :square, :diamond, :utriangle]
    m2_all  = unique(k[2] for k in keys_sorted)
    shift   = length(m2_all) > 1 ? 0.01 * (maximum(m2_all) - minimum(m2_all)) : 0.0

    p = plot(; xlabel = "m2", ylabel = "U = 1 - <M^4> / (3 <M^2>^2)",
             title = "Binder cumulant, Hastings update", legend = :outerright,
             size = (900, 550), margin = 5Plots.mm)
    for (iL, L) in enumerate(Ls), (ig, g2) in enumerate(g2s)
        ks = sort([k for k in keys_sorted if k[1] == L && k[3] == g2]; by = k -> k[2])
        isempty(ks) && continue
        x = [k[2] + (ig - (length(g2s) + 1) / 2) * shift for k in ks]
        y = [results[k][1] for k in ks]
        e = [results[k][2] for k in ks]
        plot!(p, x, y; yerror = e, color = colors[iL], linestyle = styles[mod1(ig, 4)],
              marker = markers[mod1(ig, 4)], markersize = 4,
              label = @sprintf("L = %d, Gamma2 = %g", L, g2))
    end

    # Reference lines go after the data: added to an empty plot, hline!/vline!
    # get placeholder extents (1 to 2) that end up in the axis limits.
    hline!(p, [U_ising]; color = :gray, linestyle = :dot, label = "3D Ising U*")
    vline!(p, [-2.28587]; color = :gray, linestyle = :dash, label = "m2_c (constant Gamma)")

    savefig(p, plot_file)
    println("Plot saved to $plot_file")
    return nothing
end

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

function main()
    CUDA.functional() || error("No working GPU found (CUDA.functional() = false)")

    # Refuse to append to a file written in a different format.
    if isfile(csv_file) && filesize(csv_file) > 0
        existing = readline(csv_file)
        existing == csv_header ||
            error("$csv_file has header\n  $existing\nexpected\n  $csv_header\n" *
                  "Use a different csv_file for the new format.")
    end

    seed = rand(RandomDevice(), UInt32)
    Random.seed!(seed)
    CUDA.seed!(seed)
    run_id = string(seed)

    @printf("Run %s on %s, %s\n", run_id, CUDA.name(CUDA.device()), FloatType)
    @printf("lambd = %g, Gamma0 = %g, Gamma2 = %g, h = %g, dt = %g\n",
            GPUCode.lambd, Gamma0, Gamma2, h, dt)
    @printf("%d thermalization sweeps, %d samples every %d sweeps per point\n\n",
            n_therm, n_meas, spacing)

    new_file = !isfile(csv_file) || filesize(csv_file) == 0
    open(csv_file, "a") do io
        new_file && println(io, csv_header)
        for L in L_values, m2 in m2_values
            t = @elapsed M = run_point(io, run_id, L, m2, Gamma2)
            U = binder(sum(abs2, M), sum(x -> x^4, M), length(M))
            @printf("  L = %2d  m2 = %.5f   U (this run) = %.4f   %.1f s\n", L, m2, U, t)
        end
    end

    analyze_and_plot()
    return nothing
end

main()