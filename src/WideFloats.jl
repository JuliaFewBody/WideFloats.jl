"""
Fixed-size high-precision floating-point numbers with integer digits, one at a time ([`WideFloat`](@ref)) or eight at a time
([`WideVec`](@ref), [`WideVector`](@ref), [`batchmap!`](@ref)).
"""
module WideFloats

using Printf: Printf
using Random: Random
using SIMD: Vec, bitmask, shufflevector, vgather, vifelse, vload, vstore

export WideFloat, Wide256, Wide512, Wide1024, widefloat
export WideVec, WideVector, batchmap!
public groups, loadgroup, storegroup!
public mulfixed, carryfixed, fromfixed
# The stored digits, for packages that compute on them (src/kernels.jl). A change of these needs a new minor version.
public Core, Core1, Core8, BITS, MASK, EZERO, VU, VI, VF, lane, join_lanes, add, negcore, resize, one_digit, pick
public carry, topdigits, shiftdown, shift_left, normalize_digits, negated, word_bits, to_words

include("cpu.jl")
include("kernels.jl")
include("single.jl")
include("longdivision.jl")
include("scalar.jl")
include("batch.jl")
include("fixed.jl")
include("series.jl")
include("elementary.jl")
include("derived.jl")

# `@printf` and `@sprintf` with all digits
Printf.tofloat(a::WideFloat) = exact_big(a)

include("precompile.jl")

end
