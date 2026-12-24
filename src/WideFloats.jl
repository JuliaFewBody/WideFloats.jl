"""
Fixed-size high-precision floating-point numbers with integer digits, one at a time ([`WideFloat`](@ref)) or eight at a time
([`WideVec`](@ref), [`WideVector`](@ref), [`batchmap!`](@ref)).
"""
module WideFloats

using Printf: Printf
using Random: Random
using SIMD: Vec, vgather, vifelse, vload, vstore

export WideFloat, Wide256, Wide512, Wide1024, widefloat
export WideVec, WideVector, batchmap!
public groups, loadgroup, storegroup!

include("kernels.jl")
include("longdivision.jl")
include("scalar.jl")
include("batch.jl")
include("series.jl")
include("elementary.jl")
include("derived.jl")

# `@printf` and `@sprintf` with all digits
Printf.tofloat(a::WideFloat) = exact_big(a)

end
