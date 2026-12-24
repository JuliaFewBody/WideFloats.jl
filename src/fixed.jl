# Long sums as integers: digits with an exponent common to all terms, added without carries.

"""
    mulfixed(x::WideVec{D}, y::WideVec{D}, top) -> NTuple{D+1,Vec{8,UInt64}}

The digits of `abs(x * y)` with the exponent `top` common to all eight, lowest first, cut below the last one: the value is
`sum(d[k] * B^(k - 1 - (D + 1)) for k in 1:D+1) * B^top` with `B = 2^52`. The digits are below `B`, so 2^12 such results can be
added as `UInt64` before [`carryfixed`](@ref). Every `abs(x * y)` must be below `B^(top - 1)`;
this is not checked. Zeros are allowed, `Inf` and `NaN` are not.
"""
@inline function mulfixed(x::WideVec{D}, y::WideVec{D}, top) where {D}
    t = muldigits(x.c.d, y.c.d)
    return shiftdown(ntuple(k -> (@inline; t[k+1]), Val(D + 1)), top - (x.c.e + y.c.e))
end

"""
    carryfixed(t)

Pass the carries on: from sums `t` of digits, lowest first (`Int64`, `Int128`, or eight `Int64` or `UInt64` at a time), to digits in `0:2^52-1`
and a signed top one of type `Int64`. Vectors get one more digit for what is left on top.
"""
@inline carryfixed(t::NTuple{L,Vec{8,T}}) where {L,T} = ((d, c) = carry(ntuple(k -> (@inline; reinterpret(VI, t[k])), Val(L)), VU); (signedint(d)..., c))
@inline carryfixed(t::NTuple{L,T}) where {L,T<:Union{Int64,Int128}} = carryfixed(t, zero(T))
@inline carryfixed(t::NTuple{1}, c) = (Int64(t[1] + c),)
@inline carryfixed(t::NTuple{L}, c) where {L} = (c += t[1]; ((c % Int64) & (MASK % Int64), carryfixed(Base.tail(t), c >> BITS)...))

"""
    fromfixed(WideFloat{D}, d::NTuple{L,Int64}, e)

The number `sum(d[k] * B^(k - 1 - L) for k in 1:L) * B^e` with `B = 2^52`, for digits `d` from [`carryfixed`](@ref) and `L > D`, cut to `D` digits.
"""
function fromfixed(::Type{WideFloat{D}}, d::NTuple{L,Int64}, e::Integer) where {D,L}
    neg = d[L] < 0
    p = neg ? carryfixed(ntuple(k -> (@inline; -d[k]), Val(L))) : d
    u, e1, s = normalize_digits(ntuple(k -> (@inline; reinterpret(UInt64, p[k])), Val(L)), Int64(e), neg ? -1 : 0)
    return WideFloat{D}(Core1{D}(topdigits(u, Val(D)), e1, s))
end
