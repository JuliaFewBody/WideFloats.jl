# Conversions from and to the numbers of MultiFloats.jl (sums of N Float64 or Float32 numbers)
module WideFloatsMultiFloatsExt

using MultiFloats: MultiFloat
using WideFloats: WideFloats, WideFloat

# From the smallest part upwards; exact if the parts fit into the digits
function WideFloats.WideFloat{D}(x::MultiFloat{T,N}) where {D,T,N}
    isfinite(x._limbs[1]) || return WideFloat{D}(x._limbs[1])
    s = WideFloat{D}(x._limbs[N])
    for n in N-1:-1:1
        s = WideFloat{D}(x._limbs[n]) + s
    end
    return s
end
MultiFloat{T,N}(a::WideFloat) where {T<:Union{Float32,Float64},N} = _by_subtraction(MultiFloat{T,N}, a)
function _by_subtraction(::Type{MultiFloat{T,N}}, a::WideFloat) where {T,N}
    x = T(a)
    isfinite(x) || return MultiFloat{T,N}(x)
    return MultiFloat{T,N}(ntuple(Val(N)) do n
        n == 1 && return x
        a -= x
        x = T(a)
    end)
end
# Double precision: directly from the highest N + 2 digits (52 bits each, exact as Float64), added without rounding errors from the
# smallest upwards, one pass for each part of the result. Numbers whose parts could overflow or underflow take the method above.
function MultiFloat{Float64,N}(a::WideFloat{D}) where {N,D}
    (2 <= N <= 6 && isfinite(a) && !iszero(a) && -12 < a.c.e < 16) || return _by_subtraction(MultiFloat{Float64,N}, a)
    t = ldexp1(52 * (Int(a.c.e) - 1))                         # weight of the highest digit
    x = ntuple(i -> Float64(@inbounds a.c.d[D+1-i]) * (t * ldexp1(-52 * (i - 1))), Val(min(D, N + 2)))
    y = _parts(x, Val(N))
    return MultiFloat{Float64,N}(signbit(a) ? map(-, y) : y)
end
@inline ldexp1(k::Int) = reinterpret(Float64, UInt64(1023 + k) << 52)      # 2^k
@inline function _two_sum(a::Float64, b::Float64)
    s = a + b; z = s - a
    return s, (a - (s - z)) + (b - z)
end
# x[1] + x[2] + ... = s + e[1] + e[2] + ... exactly
@inline _pass(x::Tuple{Float64}) = x[1], ()
@inline function _pass(x::Tuple)
    s, e = _pass(Base.tail(x))
    s, r = _two_sum(x[1], s)
    return s, (r, e...)
end
@inline _parts(x::Tuple, ::Val{1}) = (foldr(+, x),)
@inline _parts(::Tuple{}, ::Val{N}) where {N} = ntuple(_ -> 0.0, Val(N))
@inline _parts(::Tuple{}, ::Val{1}) = (0.0,)
@inline function _parts(x::Tuple, ::Val{N}) where {N}
    s, e = _pass(x)
    return (s, _parts(e, Val(N - 1))...)
end
Base.promote_rule(::Type{WideFloat{D}}, ::Type{MultiFloat{T,N}}) where {D,T,N} = WideFloat{D}

end
