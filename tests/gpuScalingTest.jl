# GPUScalingTest.jl
#
# Checks that the GPU Hastings update works on this machine and compares its
# speed with the CPU versions.
#
# Part 1, correctness (L = L_check, m2 = m2_check, away from criticality):
#   For each backend, thermalize from phi = 0, then measure the exact
#   Schwinger-Dyson identities of exp(-H):
#       S1 = <phi dH/dphi>                = 1
#       D3 = <phi^3 dH/dphi> - 3 <phi^2>  = 0
#   and <phi^2>, which must agree between backends.
#   Backends: GPU Float64, GPU Float32, threaded CPU (all from ModelA_gpu.jl).
#
# Part 2, scaling: wall-clock time per sweep against L for
#   - serial CPU   (ModelA_update_hastings from src/ModelA.jl)
#   - threaded CPU (ModelA_update_hastings from src/ModelA_gpu.jl on an Array)
#   - GPU Float64 and GPU Float32 (ModelA_gpu.jl on a CuArray)
#
# GammaA0, GammaA2 and lambd are taken from the source files.
# If no working GPU is found, the GPU parts are skipped.
#
# All results are printed and also written to the single file
# GPUScalingTest.txt in the current directory.
#
# Run with: julia --threads=<number of cores> GPUScalingTest.jl

using CUDA
using Printf
using Random
using Statistics

# Each source file goes in its own module, because both define
# ModelA_update_hastings, delta_H and relaxation.
module SerialCode
include(joinpath(@__DIR__, "..", "src", "ModelA.jl"))
end

module GPUCode
include(joinpath(@__DIR__, "..", "src", "ModelA_gpu.jl"))
end

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

const h_test  = 0.0
const dt_test = 0.02

# Part 1
const L_check  = 32
const m2_check = -1.0
const n_therm  = 2000     # sweeps
const n_meas   = 2000     # measurements
const every    = 5        # sweeps between measurements

# Part 2
const m2_scaling     = -2.28587
const L_scaling      = [16, 32, 64, 128, 256]
const L_serial_max   = 64     # the serial update is slow; skip larger L
const target_seconds = 3.0    # minimum timed duration per entry

const output_file = "GPUScalingTest.txt"

# ----------------------------------------------------------------------
# Output to screen and file
# ----------------------------------------------------------------------

const out_io = open(output_file, "w")

function say(s::AbstractString = "")
    println(s)
    println(out_io, s)
    flush(stdout)
    flush(out_io)
end

# ----------------------------------------------------------------------
# Measurements
# ----------------------------------------------------------------------

# Site averages of phi dH, phi^3 dH - 3 phi^2 and phi^2, in Float64.
# dH/dphi_x = (6 + m2) phi_x - (sum of 6 neighbors) + lambd phi_x^3 - h
function identities(phi::Array, L::Int, m2::Float64, h::Float64, lam::Float64)
    s1 = 0.0
    d3 = 0.0
    p2 = 0.0
    for k in 1:L, j in 1:L, i in 1:L
        p  = Float64(phi[i, j, k])
        nn = Float64(phi[mod1(i+1, L), j, k]) + phi[mod1(i-1, L), j, k] +
             phi[i, mod1(j+1, L), k] + phi[i, mod1(j-1, L), k] +
             phi[i, j, mod1(k+1, L)] + phi[i, j, mod1(k-1, L)]
        dH = (6 + m2) * p - nn + lam * p^3 - h
        s1 += p * dH
        d3 += p^3 * dH - 3 * p^2
        p2 += p^2
    end
    V = L^3
    return s1 / V, d3 / V, p2 / V
end

# Standard error from batch means.
function batch_err(v::Vector{Float64}, n_batches::Int = 20)
    n = div(length(v), n_batches)
    b = [mean(view(v, (i - 1) * n + 1 : i * n)) for i in 1:n_batches]
    return std(b) / sqrt(n_batches)
end

function check_backend(label, phi, update)
    for _ in 1:n_therm
        phi = update(phi)
    end

    S1 = zeros(n_meas)
    D3 = zeros(n_meas)
    P2 = zeros(n_meas)
    finite = true
    for n in 1:n_meas
        for _ in 1:every
            phi = update(phi)
        end
        host = Array(phi)
        finite &= all(isfinite, host)
        S1[n], D3[n], P2[n] = identities(host, L_check, m2_check, h_test, GPUCode.lambd)
    end

    r = (label = label, finite = finite,
         S1 = mean(S1), S1_err = batch_err(S1),
         D3 = mean(D3), D3_err = batch_err(D3),
         P2 = mean(P2), P2_err = batch_err(P2))

    ok = r.finite && abs(r.S1 - 1) <= 4 * r.S1_err && abs(r.D3) <= 4 * r.D3_err
    say(@sprintf("  %-14s S1 = %.5f +- %.5f   D3 = %+.5f +- %.5f   <phi^2> = %.5f +- %.5f   %s",
                 label, r.S1, r.S1_err, r.D3, r.D3_err, r.P2, r.P2_err,
                 ok ? "PASS" : (r.finite ? "FAIL" : "FAIL (non-finite field)")))
    return r, ok
end

# ----------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------

# Seconds per sweep. Repeats the update, doubling the count, until one
# timed batch lasts at least target_seconds. The first call compiles.
function seconds_per_sweep(update, phi, sync)
    phi = update(phi)
    sync()
    n = 1
    while true
        t0 = time_ns()
        for _ in 1:n
            phi = update(phi)
        end
        sync()
        t = (time_ns() - t0) / 1e9
        if t >= target_seconds
            return t / n, n
        end
        n = min(16 * n, max(2 * n, ceil(Int, 1.2 * n * target_seconds / max(t, 1e-9))))
    end
end

no_sync() = nothing
gpu_sync() = CUDA.synchronize()

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

function main()
    Random.seed!(20261117)

    gpu_ok = CUDA.functional()

    say("GPUScalingTest  " * string(Libc.strftime("%Y-%m-%d %H:%M:%S", time())))
    say(@sprintf("host %s, Julia %s, %d threads, CUDA.jl %s",
                 gethostname(), VERSION, Threads.nthreads(), pkgversion(CUDA)))
    if gpu_ok
        dev = CUDA.device()
        say(@sprintf("GPU: %s, %.1f GiB, driver %s, runtime %s",
                     CUDA.name(dev), CUDA.totalmem(dev) / 2^30,
                     CUDA.driver_version(), CUDA.runtime_version()))
    else
        say("No working GPU found (CUDA.functional() = false): GPU parts skipped.")
    end
    say(@sprintf("lambd = %g, GammaA0 = %g, GammaA2 = %g (ModelA_gpu.jl); GammaA2 = %g (ModelA.jl)",
                 GPUCode.lambd, GPUCode.GammaA0, GPUCode.GammaA2, SerialCode.GammaA2))
    say()

    # ------------------------------------------------------------------
    say(@sprintf("Part 1: correctness at L = %d, m2 = %g, h = %g, dt = %g", L_check, m2_check, h_test, dt_test))
    say(@sprintf("  %d thermalization sweeps, %d measurements every %d sweeps, cold start", n_therm, n_meas, every))
    say("  Exact: S1 = 1, D3 = 0. PASS means both within 4 sigma and a finite field.")

    L = L_check
    update_any = p -> GPUCode.ModelA_update_hastings(p, h_test, dt_test, L, m2_check)

    results = []
    all_ok  = true
    if gpu_ok
        r, ok = check_backend("GPU Float64", CUDA.zeros(Float64, L, L, L), update_any)
        push!(results, r); all_ok &= ok
        r, ok = check_backend("GPU Float32", CUDA.zeros(Float32, L, L, L), update_any)
        push!(results, r); all_ok &= ok
    end
    r, ok = check_backend("CPU threaded", zeros(Float64, L, L, L), update_any)
    push!(results, r); all_ok &= ok

    if length(results) > 1
        ref = results[end]
        say("  <phi^2> relative to CPU threaded:")
        for r in results[1:end-1]
            d = r.P2 - ref.P2
            e = sqrt(r.P2_err^2 + ref.P2_err^2)
            say(@sprintf("    %-14s %+.5f +- %.5f  (%.1f sigma)", r.label, d, e, abs(d) / e))
        end
    end
    say("  Part 1 overall: " * (all_ok ? "PASS" : "FAIL"))
    say()

    # ------------------------------------------------------------------
    say(@sprintf("Part 2: time per sweep at m2 = %g, h = %g, dt = %g", m2_scaling, h_test, dt_test))
    say(@sprintf("  each entry timed for at least %.1f s after one warm-up sweep", target_seconds))
    say(@sprintf("  %-14s %6s %12s %12s %10s %8s", "backend", "L", "ms/sweep", "ns/site", "sweeps", "vs CPU"))

    for L in L_scaling
        V = L^3
        update = p -> GPUCode.ModelA_update_hastings(p, h_test, dt_test, L, m2_scaling)

        cpu_time, n = seconds_per_sweep(update, randn(Float64, L, L, L), no_sync)
        rows = [("CPU threaded", cpu_time, n)]

        if L <= L_serial_max
            update_serial = p -> SerialCode.ModelA_update_hastings(p, h_test, dt_test, L, m2_scaling)
            t, n = seconds_per_sweep(update_serial, randn(Float64, L, L, L), no_sync)
            push!(rows, ("CPU serial", t, n))
        end

        if gpu_ok
            for T in (Float64, Float32)
                t, n = seconds_per_sweep(update, CuArray(randn(T, L, L, L)), gpu_sync)
                push!(rows, ("GPU " * string(T), t, n))
            end
        end

        for (label, t, n) in rows
            say(@sprintf("  %-14s %6d %12.4f %12.4f %10d %8.2f",
                         label, L, 1e3 * t, 1e9 * t / V, n, cpu_time / t))
        end
        gpu_ok && CUDA.reclaim()
    end
    say("  'vs CPU' is the speedup relative to CPU threaded at the same L.")

    close(out_io)
    return nothing
end

main()