# Common calls with single numbers, run while the package is precompiled so that their native code is stored with it. (`batchmap!` is
# compiled for each function it is called with.)
function precompile_calls(::Type{T}) where {T<:WideFloat}
    a, b = T(2), T(3)
    a + b, a - b, a * b, a / b, sqrt(a), abs(a), -a, a < b, a == b, muladd(a, b, a), a + 1, 2a, a / 2, a + 0.5
    exp(a), log(b), sin(a), cos(b), tan(a), atan(a), tanh(a), a^b, a^3
    string(a / b), T("0.1"), T(1 // 3), Float64(a), T(BigFloat(a)), T(pi), T(0.1)
    return nothing
end

if ccall(:jl_generating_output, Cint, ()) == 1
    precompile_calls(Wide256)
    precompile_calls(Wide512)
end
