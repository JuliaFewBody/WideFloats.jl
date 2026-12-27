"""
    WideFloat{D} <: AbstractFloat

A floating-point number with `D` digits of 52 bits and a 64-bit exponent, stored in place (no heap memory). At least `52(D-1)` bits
are significant: `Wide256 = WideFloat{6}`, `Wide512 = WideFloat{11}`, `Wide1024 = WideFloat{21}`; [`widefloat`](@ref) picks `D`.

Results are not correctly rounded; the relative error of `+ - * / sqrt exp sin cos tan ^` is about one `eps` at most, and that of
`log` two. `Inf`, `-0.0` and `NaN` follow the rules of `Float64`.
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
Base.isnan(a::WideFloat) = a.c.e > ENANLIM
Base.isinf(a::WideFloat) = ELIM < a.c.e <= ENANLIM
Base.isfinite(a::WideFloat) = a.c.e <= ELIM

# -1, 0, 1 for numbers that are not NaN
function compare(a::WideFloat{D}, b::WideFloat{D}) where {D}
    a.c.d[D] | b.c.d[D] == 0 && return 0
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
both_zero(a::WideFloat{D}, b::WideFloat{D}) where {D} = iszero(a) && iszero(b)
Base.isless(a::T, b::T) where {T<:WideFloat} = isnan(b) ? !isnan(a) : both_zero(a, b) ? signbit(a) && !signbit(b) : a < b
Base.isequal(a::T, b::T) where {T<:WideFloat} = both_zero(a, b) ? signbit(a) == signbit(b) : (isnan(a) && isnan(b)) || a == b
Base.hash(a::WideFloat, h::UInt) = isnan(a) ? hash(NaN, h) : hash(exact_big(a), h)

Base.zero(::Type{WideFloat{D}}) where {D} = WideFloat{D}(zerocore(Core1{D}))
Base.one(::Type{WideFloat{D}}) where {D} = WideFloat{D}(onecore(Core1{D}))
nan(::Type{WideFloat{D}}) where {D} = WideFloat{D}(nancore(Core1{D}))
inf(::Type{WideFloat{D}}, negative=false) where {D} = WideFloat{D}(infcore(Core1{D}, negative ? -1 : 0))
signed_zero(::Type{WideFloat{D}}, negative) where {D} = WideFloat{D}(flip_sign(zerocore(Core1{D}), negative ? -1 : 0))
# The number for a zero, an infinity or a NaN of another type
special(::Type{T}, x) where {T<:WideFloat} = isnan(x) ? nan(T) : isinf(x) ? inf(T, signbit(x)) : signed_zero(T, signbit(x))
special_float(a::WideFloat) = isnan(a) ? NaN : copysign(isinf(a) ? Inf : 0.0, signbit(a) ? -1.0 : 1.0)
unit(::Type{WideFloat{D}}, e) where {D} = WideFloat{D}(Core1{D}(onecore(Core1{D}).d, e, 0))
Base.eps(::Type{WideFloat{D}}) where {D} = unit(WideFloat{D}, 2 - D)
Base.eps(a::T) where {D,T<:WideFloat{D}} = !isfinite(a) ? nan(T) : iszero(a) ? floatmin(T) : unit(T, a.c.e - D + 1)
Base.precision(::Type{WideFloat{D}}; base::Integer=2) where {D} = base == 2 ? BITS * (D - 1) + 1 : floor(Int, (BITS * (D - 1) + 1) / log2(base))
Base.floatmin(::Type{T}) where {T<:WideFloat} = unit(T, -(Int64(1) << 38))
Base.floatmax(::Type{WideFloat{D}}) where {D} = WideFloat{D}(Core1{D}(ntuple(_ -> MASK, Val(D)), Int64(1) << 38, 0))
Base.typemax(::Type{T}) where {T<:WideFloat} = inf(T)
Base.typemin(::Type{T}) where {T<:WideFloat} = inf(T, true)
Base.exponent(a::WideFloat{D}) where {D} = !isfinite(a) || iszero(a) ? throw(DomainError(a, "no exponent")) : BITS * a.c.e - 1 - (leading_zeros(a.c.d[D]) - (64 - BITS))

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
    isfinite(x) && !iszero(x) || return special(WideFloat{D}, x)
    m, p, _ = Base.decompose(Float64(x))
    return from_small(WideFloat{D}, UInt64(abs(m)), Int(p), x < 0)
end
WideFloat{D}(x::Base.BitInteger64) where {D} = from_small(WideFloat{D}, UInt64(unsigned(abs(widen(x)))), 0, x < 0)
WideFloat{D}(x::Bool) where {D} = x ? one(WideFloat{D}) : zero(WideFloat{D})
WideFloat{D}(x::Integer) where {D} = from_integer(WideFloat{D}, abs(BigInt(x)), 0, x < 0)
# The C structure of an MPFR number: 0.m * 2^exp with m in 64-bit words, the highest bit set
struct MPFRHeader
    prec::Clong
    sign::Cint
    exp::Clong
    d::Ptr{UInt64}
end
function WideFloat{D}(x::BigFloat) where {D}
    isfinite(x) && !iszero(x) || return special(WideFloat{D}, x)
    ref = Base.cconvert(Ref{BigFloat}, x)
    GC.@preserve ref begin
        h = unsafe_load(Ptr{MPFRHeader}(Base.unsafe_convert(Ref{BigFloat}, ref)))
        n = cld(h.prec, 64)
        e = cld(h.exp, BITS)
        low = 64n - h.exp + BITS * (e - D)                      # bits of m below the last digit
        up = low > 0 && isodd(word_bits(h.d, n, low - 1))
        c, over = carry(ntuple(k -> (@inline; signedint(word_bits(h.d, n, low + BITS * (k - 1))) + (k == 1 && up)), Val(D)), UInt64)
    end
    s = h.sign < 0 ? -1 : 0
    return WideFloat{D}(over == 0 ? Core1{D}(c, e, s) : Core1{D}(one_digit(Core1{D}, 1).d, e + 1, s))
end
# 52 bits from bit i on (counted from 0) of n words
@inline function word_bits(d::Ptr{UInt64}, n, i)
    q, r = i >> 6, i & 63
    word(j) = 0 <= j < n ? unsafe_load(d, j + 1) : UInt64(0)
    return ((word(q) >> r) | ((word(q + 1) << 1) << (63 - r))) & MASK
end
WideFloat{D}(x::Rational) where {D} = WideFloat{D}(BigFloat(x; precision=BITS * D + 64))
WideFloat{D}(x::AbstractIrrational) where {D} = WideFloat{D}(BigFloat(x; precision=BITS * D + 64))
WideFloat{D}(x::AbstractString) where {D} = WideFloat{D}(BigFloat(x; precision=BITS * D + 64))
WideFloat{D}(x::WideFloat{D}) where {D} = x
WideFloat{D}(x::WideFloat{H}) where {D,H} = WideFloat{D}(resize(x.c, Val(D)))
Base.parse(::Type{T}, s::AbstractString) where {T<:WideFloat} = T(s)

function integer_parts(a::WideFloat{D}) where {D}
    n = big(0)
    for k in D:-1:1
        n = n << BITS + a.c.d[k]
    end
    return signbit(a) ? -n : n, iszero(a) ? 0 : BITS * (a.c.e - D)
end
# The words of the number are put together on the stack; MPFR rounds.
function Base.BigFloat(a::WideFloat{D}, r::RoundingMode=RoundNearest; precision::Integer=Base.precision(BigFloat)) where {D}
    z = BigFloat(; precision)
    if !isfinite(a) || iszero(a)
        ccall((:mpfr_set_d, Base.MPFR.libmpfr), Cint, (Ref{BigFloat}, Cdouble, Base.MPFR.MPFRRoundingMode), z, special_float(a), r)
        return z
    end
    sh = leading_zeros(a.c.d[D]) - (64 - BITS)
    words = Ref(to_words(a.c.d, sh))
    GC.@preserve words begin
        h = Ref(MPFRHeader(64 * length(words[]), signbit(a) ? -1 : 1, BITS * a.c.e - sh, Ptr{UInt64}(pointer_from_objref(words))))
        ccall((:mpfr_set, Base.MPFR.libmpfr), Cint, (Ref{BigFloat}, Ref{MPFRHeader}, Base.MPFR.MPFRRoundingMode), z, h, r)
    end
    return z
end
# D digits times 2^sh as words, aligned at the top
@generated function to_words(d::NTuple{D,UInt64}, sh) where {D}
    n = cld(BITS * D, 64)
    q = quote
        Base.@_inline_meta
        z = UInt64(0)
    end
    for k in 0:D                        # digits after the shift
        push!(q.args, :($(Symbol(:x, k)) = $(k == 0 ? :z : :(shifted_digit(d, $k, sh)))))
    end
    word(i) = begin                     # bits 64 i ... 64 i + 63, bit 0 being 64 n - 52 D below the last digit
        low = 64i - (64n - BITS * D)
        foldl((u, k) -> (s = BITS * (k - 1) - low; -BITS < s < 64 ? :($u | $(s >= 0 ? :($(Symbol(:x, k)) << $s) : :($(Symbol(:x, k)) >> $(-s)))) : u), 1:D; init=:z)
    end
    push!(q.args, Expr(:tuple, [word(i) for i in 0:n-1]...))
    return q
end
exact_big(a::WideFloat{D}) where {D} = BigFloat(a; precision=BITS * D)
function Base.Float64(a::WideFloat{D}) where {D}
    (!isfinite(a) || iszero(a)) && return special_float(a)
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
Base.Rational(a::WideFloat) = Rational{BigInt}(a)
# a = num * 2^pow / den, for comparisons with rational numbers
function Base.decompose(a::WideFloat)
    isfinite(a) || return big(isnan(a) ? 0 : signbit(a) ? -1 : 1), 0, 0
    n, p = integer_parts(a)
    return n, p, signbit(a) && iszero(a) ? -1 : 1
end
(::Type{T})(a::WideFloat) where {T<:Integer} = T(exact_big(a))
Base.BigInt(a::WideFloat) = BigInt(exact_big(a))
Base.Bool(a::WideFloat) = Bool(exact_big(a))
for f in (:trunc, :floor, :ceil, :round)
    @eval Base.$f(::Type{T}, a::WideFloat) where {T<:Integer} = $f(T, exact_big(a))
end
Base.unsafe_trunc(::Type{T}, a::WideFloat) where {T<:Integer} = unsafe_trunc(T, exact_big(a))
Base.round(a::T, r::RoundingMode) where {T<:WideFloat} = isfinite(a) ? T(round(exact_big(a), r)) : a
function Base.ldexp(a::T, n::Integer) where {T<:WideFloat}
    k, r = fldmod(n, BITS)
    return a * T(Core1{length(a.c.d)}(one_digit(typeof(a.c), Int64(1) << r).d, k + 1, 0))
end

# The neighbour one unit in the last digit away from zero (step 1) or towards it (step -1)
function neighbour(a::WideFloat{D}, step) where {D}
    iszero(a) && return a
    isfinite(a) || return isinf(a) && step < 0 ? (signbit(a) ? -floatmax(a) : floatmax(a)) : a
    step > 0 && abs(a) == floatmax(a) && return inf(typeof(a), signbit(a))
    n = (abs(integer_parts(a)[1])) + step
    p = BITS * (a.c.e - D)
    n >> (BITS * (D - 1)) == 0 && return from_integer(WideFloat{D}, (big(1) << (BITS * D)) - 1, p - BITS, signbit(a))         # one digit shorter: finer steps
    return from_integer(WideFloat{D}, n, p, signbit(a))
end
function Base.nextfloat(a::WideFloat, n::Integer=1)
    for _ in 1:abs(n)
        a = iszero(a) ? (n < 0 ? -floatmin(a) : floatmin(a)) : neighbour(a, signbit(a) == (n < 0) ? 1 : -1)
    end
    return a
end
Base.prevfloat(a::WideFloat, n::Integer=1) = nextfloat(a, -n)
Base.frexp(a::WideFloat) = !isfinite(a) || iszero(a) ? (a, 0) : (n = exponent(a) + 1; (ldexp(a, -n), n))
Base.significand(a::WideFloat) = !isfinite(a) || iszero(a) ? a : ldexp(a, -exponent(a))
Base.modf(a::WideFloat) = (i = trunc(a); (copysign(isinf(a) ? zero(a) : a - i, a), i))
# Exact
function Base.rem(a::T, b::T) where {T<:WideFloat}
    (!isfinite(a) || isnan(b) || iszero(b)) && return nan(T)
    (isinf(b) || iszero(a)) && return a
    abs(a) < abs(b) && return a
    (m, p), (n, q) = integer_parts(abs(a)), integer_parts(abs(b))
    r = p >= q ? mod(m * powermod(big(2), p - q, n), n) : mod(m, n << (q - p))
    return iszero(r) ? signed_zero(T, signbit(a)) : from_integer(T, r, min(p, q), signbit(a))
end
# With as many digits of 2pi as the exponent needs
function Base.rem2pi(a::T, r::RoundingMode) where {D,T<:WideFloat{D}}
    isfinite(a) || return nan(T)
    iszero(a) && return a
    return T(setprecision(() -> rem(BigFloat(a), 2 * BigFloat(pi), r), BigFloat, BITS * (2D + max(0, a.c.e)) + 64))
end
Random.rand(rng::Random.AbstractRNG, ::Random.SamplerTrivial{Random.CloseOpen01{WideFloat{D}}}) where {D} =
    WideFloat{D}(Core1{D}(normalize_digits(ntuple(_ -> rand(rng, UInt64) & MASK, Val(D)), 0, 0)...))
Random.Sampler(::Type{R}, ::Type{T}, n::Random.Repetition) where {R<:Random.AbstractRNG,T<:WideFloat} = Random.SamplerTrivial(Random.CloseOpen01{T}())

Base.promote_rule(::Type{WideFloat{D}}, ::Type{<:Union{Integer,Float16,Float32,Float64,Rational,AbstractIrrational}}) where {D} = WideFloat{D}
Base.promote_rule(::Type{WideFloat{D}}, ::Type{WideFloat{H}}) where {D,H} = WideFloat{max(D, H)}
Base.promote_rule(::Type{<:WideFloat}, ::Type{BigFloat}) = BigFloat
Base.widen(::Type{WideFloat{D}}) where {D} = WideFloat{2D - 1}                                     # twice the bits: Wide256, Wide512, Wide1024

Base.show(io::IO, a::WideFloat{D}) where {D} = print(io, BigFloat(a; precision=BITS * (D - 1) + 1))
Base.print(io::IO, a::WideFloat) = show(io, a)
