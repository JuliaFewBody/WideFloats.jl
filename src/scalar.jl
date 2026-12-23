"""
    WideFloat{D} <: AbstractFloat

A floating-point number with `D` digits of 52 bits and a 64-bit exponent, stored in place (no heap memory). At least `52(D-1)` bits
are significant: `Wide256 = WideFloat{6}`, `Wide512 = WideFloat{11}`, `Wide1024 = WideFloat{21}`; [`widefloat`](@ref) picks `D`.

Results are not correctly rounded; the relative error of `+ - * / sqrt exp sin cos tan ^` is about one `eps` at most, and that of
`log` two. There is no `Inf`: division by zero gives `NaN`.
"""
struct WideFloat{D} <: AbstractFloat
    c::Core1{D}
    WideFloat{D}(c::Core1{D}) where {D} = new{D}(c)
end
const Wide256 = WideFloat{6}
const Wide512 = WideFloat{11}
const Wide1024 = WideFloat{21}

"""
    widefloat(bits)

The `WideFloat` type with at least `bits` significant bits (at least 104).
"""
widefloat(bits::Integer) = WideFloat{max(3, cld(Int(bits), BITS) + 1)}

for (op, f) in ((:+, :add), (:-, :sub), (:*, :mul), (:/, :divcore))
    @eval @inline Base.$op(a::WideFloat{D}, b::WideFloat{D}) where {D} = WideFloat{D}($f(a.c, b.c))
end
@inline Base.:-(a::WideFloat{D}) where {D} = WideFloat{D}(negcore(a.c))
Base.inv(a::WideFloat) = one(a) / a
function Base.sqrt(a::WideFloat{D}) where {D}
    a < zero(a) && throw(DomainError(a, "sqrt needs a nonnegative argument"))
    return WideFloat{D}(sqrtcore(a.c))
end
Base.:^(a::WideFloat, n::Integer) = n >= 0 ? Base.power_by_squaring(a, n) : inv(Base.power_by_squaring(a, -n))
Base.muladd(a::T, b::T, c::T) where {T<:WideFloat} = a * b + c
Base.fma(a::T, b::T, c::T) where {T<:WideFloat} = a * b + c

Base.signbit(a::WideFloat) = a.c.s != 0
Base.abs(a::WideFloat) = signbit(a) ? -a : a
Base.iszero(a::WideFloat{D}) where {D} = a.c.d[D] == 0 && !isnan(a)
Base.isnan(a::WideFloat) = a.c.e > ELIM
Base.isinf(::WideFloat) = false
Base.isfinite(a::WideFloat) = !isnan(a)

# -1, 0, 1 for numbers that are not NaN
function compare(a::WideFloat{D}, b::WideFloat{D}) where {D}
    a.c.s == b.c.s || return signbit(a) ? -1 : 1
    r = a.c.e == b.c.e ? 0 : a.c.e < b.c.e ? -1 : 1
    k = D
    while r == 0 && k >= 1
        r = a.c.d[k] == b.c.d[k] ? 0 : a.c.d[k] < b.c.d[k] ? -1 : 1
        k -= 1
    end
    return signbit(a) ? -r : r
end
for (op, t) in ((:(==), :(r == 0)), (:<, :(r < 0)), (:<=, :(r <= 0)))
    @eval Base.$op(a::T, b::T) where {T<:WideFloat} = !isnan(a) && !isnan(b) && (r = compare(a, b); $t)
end
Base.isless(a::T, b::T) where {T<:WideFloat} = isnan(b) ? !isnan(a) : a < b
Base.isequal(a::T, b::T) where {T<:WideFloat} = (isnan(a) && isnan(b)) || a == b
Base.hash(a::WideFloat, h::UInt) = isnan(a) ? hash(NaN, h) : hash(exact_big(a), h)

Base.zero(::Type{WideFloat{D}}) where {D} = WideFloat{D}(zerocore(Core1{D}))
Base.one(::Type{WideFloat{D}}) where {D} = WideFloat{D}(onecore(Core1{D}))
nan(::Type{WideFloat{D}}) where {D} = WideFloat{D}(nancore(Core1{D}))
unit(::Type{WideFloat{D}}, e) where {D} = WideFloat{D}(Core1{D}(onecore(Core1{D}).d, e, 0))
Base.eps(::Type{WideFloat{D}}) where {D} = unit(WideFloat{D}, 2 - D)
Base.eps(a::T) where {D,T<:WideFloat{D}} = isnan(a) ? a : iszero(a) ? floatmin(T) : unit(T, a.c.e - D + 1)
Base.precision(::Type{WideFloat{D}}; base::Integer=2) where {D} = base == 2 ? BITS * (D - 1) + 1 : floor(Int, (BITS * (D - 1) + 1) / log2(base))
Base.floatmin(::Type{T}) where {T<:WideFloat} = unit(T, -(Int64(1) << 38))
Base.floatmax(::Type{WideFloat{D}}) where {D} = WideFloat{D}(Core1{D}(ntuple(_ -> MASK, Val(D)), Int64(1) << 38, 0))
Base.typemax(::Type{T}) where {T<:WideFloat} = floatmax(T)
Base.typemin(::Type{T}) where {T<:WideFloat} = -floatmax(T)
Base.exponent(a::WideFloat{D}) where {D} = isnan(a) || iszero(a) ? throw(DomainError(a, "no exponent")) : BITS * a.c.e - 1 - (leading_zeros(a.c.d[D]) - (64 - BITS))

# ---- conversions ----------------------------------------------------------------------------------------------------------------
# (-1)^neg * m * 2^p, rounded to nearest
function from_integer(::Type{WideFloat{D}}, m::BigInt, p::Integer, neg::Bool) where {D}
    iszero(m) && return zero(WideFloat{D})
    e = fld(ndigits(m; base=2) - 1 + p, BITS) + 1
    sh = p + BITS * (D - e)
    n = sh >= 0 ? m << sh : (m + (big(1) << (-sh - 1))) >> -sh
    n >> (BITS * D) == 0 || (n >>= BITS; e += 1)
    return WideFloat{D}(Core1{D}(ntuple(k -> (n >> (BITS * (k - 1))) % UInt64 & MASK, Val(D)), e, neg ? -1 : 0))
end
# m * 2^p with m < 2^64: at most three digits, exact
function from_small(::Type{WideFloat{D}}, m::UInt64, p::Int, neg::Bool) where {D}
    m == 0 && return zero(WideFloat{D})
    k, sh = fldmod(p, BITS)
    w = UInt128(m) << sh
    n = w >> (2BITS) != 0 ? 3 : w >> BITS != 0 ? 2 : 1
    return WideFloat{D}(Core1{D}(ntuple(j -> j - 1 - D + n >= 0 ? (w >> (BITS * (j - 1 - D + n))) % UInt64 & MASK : UInt64(0), Val(D)), k + n, neg ? -1 : 0))
end
function WideFloat{D}(x::Union{Float16,Float32,Float64}) where {D}
    isfinite(x) || return nan(WideFloat{D})
    m, p, _ = Base.decompose(Float64(x))
    return from_small(WideFloat{D}, UInt64(abs(m)), Int(p), x < 0)
end
WideFloat{D}(x::Base.BitInteger64) where {D} = from_small(WideFloat{D}, UInt64(unsigned(abs(widen(x)))), 0, x < 0)
WideFloat{D}(x::Bool) where {D} = x ? one(WideFloat{D}) : zero(WideFloat{D})
WideFloat{D}(x::Integer) where {D} = from_integer(WideFloat{D}, abs(BigInt(x)), 0, x < 0)
function WideFloat{D}(x::BigFloat) where {D}
    isfinite(x) || return nan(WideFloat{D})
    m, p, _ = Base.decompose(x)
    return from_integer(WideFloat{D}, abs(m), p, x < 0)
end
WideFloat{D}(x::Rational) where {D} = WideFloat{D}(BigFloat(x; precision=BITS * D + 64))
WideFloat{D}(x::AbstractIrrational) where {D} = WideFloat{D}(BigFloat(x; precision=BITS * D + 64))
WideFloat{D}(x::AbstractString) where {D} = WideFloat{D}(BigFloat(x; precision=BITS * D + 64))
WideFloat{D}(x::WideFloat{D}) where {D} = x
WideFloat{D}(x::WideFloat{H}) where {D,H} = isnan(x) ? nan(WideFloat{D}) : WideFloat{D}(resize(x.c, Val(D)))
Base.parse(::Type{T}, s::AbstractString) where {T<:WideFloat} = T(s)

function integer_parts(a::WideFloat{D}) where {D}
    n = big(0)
    for k in D:-1:1
        n = n << BITS + a.c.d[k]
    end
    return signbit(a) ? -n : n, iszero(a) ? 0 : BITS * (a.c.e - D)
end
function Base.BigFloat(a::WideFloat, r::RoundingMode=RoundNearest; precision::Integer=Base.precision(BigFloat))
    isnan(a) && return BigFloat(NaN; precision)
    n, p = integer_parts(a)
    z = BigFloat(n, r; precision)
    ccall((:mpfr_mul_2si, Base.MPFR.libmpfr), Int32, (Ref{BigFloat}, Ref{BigFloat}, Clong, Base.MPFR.MPFRRoundingMode), z, z, p, r)
    return z
end
exact_big(a::WideFloat{D}) where {D} = BigFloat(a; precision=BITS * D)
function Base.Float64(a::WideFloat{D}) where {D}
    isnan(a) && return NaN
    iszero(a) && return 0.0
    d = a.c.d
    rest = d[D-2] & 0xffffffff
    for k in 1:D-3
        rest |= d[k]
    end
    m = (UInt128(d[D]) << BITS | d[D-1]) << 20 | (d[D-2] >> 32) | (rest != 0)
    v = ldexp(Float64(m), clamp(BITS * (a.c.e - 2) - 20, -10_000, 10_000))
    return signbit(a) ? -v : v
end
(::Type{T})(a::WideFloat) where {T<:Union{Float16,Float32}} = T(exact_big(a))
Base.Rational{BigInt}(a::WideFloat) = Rational{BigInt}(exact_big(a))
(::Type{T})(a::WideFloat) where {T<:Integer} = T(exact_big(a))
Base.BigInt(a::WideFloat) = BigInt(exact_big(a))
Base.Bool(a::WideFloat) = Bool(exact_big(a))
for f in (:trunc, :floor, :ceil, :round)
    @eval Base.$f(::Type{T}, a::WideFloat) where {T<:Integer} = $f(T, exact_big(a))
end
Base.round(a::T, r::RoundingMode) where {T<:WideFloat} = isnan(a) ? a : T(round(exact_big(a), r))
function Base.ldexp(a::T, n::Integer) where {T<:WideFloat}
    (iszero(a) || isnan(a)) && return a
    m, p = integer_parts(a)
    return from_integer(T, abs(m), p + n, signbit(a))
end

Base.promote_rule(::Type{WideFloat{D}}, ::Type{<:Union{Integer,Float16,Float32,Float64,Rational,AbstractIrrational}}) where {D} = WideFloat{D}
Base.promote_rule(::Type{WideFloat{D}}, ::Type{WideFloat{H}}) where {D,H} = WideFloat{max(D, H)}
Base.promote_rule(::Type{<:WideFloat}, ::Type{BigFloat}) = BigFloat

Base.show(io::IO, a::WideFloat{D}) where {D} = print(io, BigFloat(a; precision=BITS * (D - 1) + 1))
Base.print(io::IO, a::WideFloat) = show(io, a)
