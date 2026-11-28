# RelaxationRates.jl
#
# Field-dependent relaxation rates Gamma(phi) for ModelA_update_hastings,
# passed as the keyword argument `Gamma`. Included by ModelA.jl and
# ModelA_gpu.jl.
#
# Provided:
#   QuadraticGamma(g0, g2)   Gamma = g0 + g2 phi^2              (g0 > 0, g2 >= 0)
#   OddGamma(g0, c)          Gamma = g0 (1 + c phi / sqrt(1 + phi^2))   (g0 > 0, |c| < 1)
#
# Any other callable also works, e.g.
#     Gamma = phi -> 1 + 0.3 * tanh(phi)^2
# provided that
#   - Gamma(phi) > 0 for every phi. The Hastings ratio takes log(Gamma).
#     On the CPU a non-positive value raises an error; on the GPU it gives
#     NaN, the move is rejected, and nothing reports it.
#   - for the GPU: it allocates nothing and uses no non-constant globals.
#     Its constants are not converted to the field's type, so with a
#     Float32 field write them as Float32 (1f0, 0.3f0); otherwise the
#     kernel silently does Float64 arithmetic.
#
# To add a new form with parameters, define a struct, a call method, and a
# convert_gamma method, as below.

struct QuadraticGamma{T<:Real}
    g0::T
    g2::T
    function QuadraticGamma{T}(g0, g2) where {T<:Real}
        g0 > 0  || throw(ArgumentError("QuadraticGamma needs g0 > 0, got $g0"))
        g2 >= 0 || throw(ArgumentError("QuadraticGamma needs g2 >= 0 so that Gamma > 0, got $g2"))
        return new{T}(g0, g2)
    end
end
QuadraticGamma(g0::Real, g2::Real) = QuadraticGamma{Float64}(g0, g2)
@inline (G::QuadraticGamma)(phi) = G.g0 + G.g2 * phi^2

struct OddGamma{T<:Real}
    g0::T
    c::T
    function OddGamma{T}(g0, c) where {T<:Real}
        g0 > 0     || throw(ArgumentError("OddGamma needs g0 > 0, got $g0"))
        abs(c) < 1 || throw(ArgumentError("OddGamma needs |c| < 1 so that Gamma > 0, got $c"))
        return new{T}(g0, c)
    end
end
OddGamma(g0::Real, c::Real) = OddGamma{Float64}(g0, c)
@inline (G::OddGamma)(phi) = G.g0 * (1 + G.c * phi / sqrt(1 + phi^2))

# Converts the parameters to the field's floating-point type T.
# Callables without a method here are used unchanged.
convert_gamma(::Type{T}, G::QuadraticGamma) where {T} = QuadraticGamma{T}(G.g0, G.g2)
convert_gamma(::Type{T}, G::OddGamma) where {T}       = OddGamma{T}(G.g0, G.c)
convert_gamma(::Type, G) = G

# Default used when no Gamma is given.
const default_Gamma = QuadraticGamma(1.0, 0.2)