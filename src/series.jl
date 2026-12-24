# Fixed-point fractions in [0, 1), the tables, and the power series behind the elementary functions.
const Digits{H,U} = NTuple{H,U}         # d[H] has weight B^-1
const MID = 1.5 * 2.0^104               # splits signed products below 2^103, as HI does for products of digits

utype(::Type{Int64}) = UInt64
utype(::Type{VI}) = VU
# Signed integer (magnitude up to 2^51) <-> Float64
@inline int2float(x::I) where {I} = reinterpret(ftype(utype(I)), x + reinterpret(Int64, LO)) - LO
@inline float2int(::Type{I}, x) where {I} = reinterpret(I, x + LO) - reinterpret(Int64, LO)

@inline add_columns(a::NTuple{L}, b::NTuple{L}) where {L} = ntuple(k -> (@inline; a[k] + b[k]), Val(L))
@inline sub_columns(a::NTuple{L}, b::NTuple{L}) where {L} = ntuple(k -> (@inline; a[k] - b[k]), Val(L))
@inline shift_columns(a::NTuple{L}, n) where {L} = ntuple(k -> (@inline; a[k] << n), Val(L))
@inline fixmulcore(a::Digits{H}, b::Digits{H}, sq) where {H} = topdigits(muldigits(a, b, sq), Val(H))
@inline fixmul(a::Digits{H}, b::Digits{H}, sq=Val(false)) where {H} = H <= 6 ? (@inline fixmulcore(a, b, sq)) : (@noinline fixmulcore(a, b, sq))
@inline fixsquare(a::Digits) = fixmul(a, a, Val(true))

# Signed columns, the top one of weight B^(e-1) -> number
@inline function from_columns(t::NTuple{L}, e::I, ::Val{D}, ::Type{U}) where {L,I,D,U}
    r, c = carry(t, U)
    neg = c < I(0)
    m = anylane(neg) ? pick(neg, carry(negated(r), U)[1], r) : r
    d, e1, s = normalize_digits(m, e, vifelse(neg, I(-1), I(0)))
    return Core{D,U,I}(topdigits(d, Val(D)), e1, s)
end

# ---- constants and tables, computed with BigFloat when a method is compiled --------------------------------------------------------
# floor(x * B^H) as H digits of the fraction and the integer part
function fixed_digits(x::Union{BigFloat,Rational}, H)
    n = floor(BigInt, x isa BigFloat ? ldexp(x, BITS * H) : x * big(2)^(BITS * H))
    return Tuple(Int64[k <= H ? Int64((n >> (BITS * (k - 1))) & MASK) : Int64(n >> (BITS * H)) for k in 1:H+1])
end
with_guard(f, D) = setprecision(f, BigFloat, BITS * (D + 4))
digit_table(rows) = UInt64[reinterpret(UInt64, r[k]) for r in rows, k in eachindex(first(rows))]

# Row i (counted from 0) of a table
@inline lookup(t::Matrix{UInt64}, i::Int64, k::Int) = @inbounds t[i+1, k]
@inline lookup(t::Matrix{UInt64}, i::VI, k::Int) = GC.@preserve t vgather(reinterpret(Vec{8,Ptr{UInt64}}, reinterpret(Int64, pointer(t, 1 + size(t, 1) * (k - 1))) + 8i))
@inline lookup_digits(t::Matrix{UInt64}, i, ::Val{H}) where {H} = ntuple(k -> (@inline; lookup(t, i, k)), Val(H))

# Sum of b[i] * x[i] as signed columns, one more than the digits of x; |b[i]| < 2^51 are integers, x[i] digits, all as Float64
@inline lanes(::Type{F}, x::Float64) where {F} = F(x)
@inline lanes(::Type{F}, x::F) where {F<:Vec} = x
@generated function combine(x::NTuple{M,NTuple{H,Any}}, b::NTuple{M,Any}, ::Type{U}) where {M,H,U}
    I, F = itype(U), ftype(U)
    q = quote
        Base.@_inline_meta
        h0 = $I(0)
    end
    for k in 1:H
        l, h = Symbol(:l, k), Symbol(:h, k)
        push!(q.args, :($l = $I(0); $h = $I(0)))
        for i in 1:M
            push!(q.args, :(v = lanes($F, x[$i][$k]); w = lanes($F, b[$i]); u = fma(v, w, $F(MID))))
            push!(q.args, :($h += reinterpret($I, u); $l += reinterpret($I, fma(v, w, (MID - u) + LO))))
        end
        push!(q.args, :($h -= $(M * reinterpret(Int64, MID)); $l -= $(M * reinterpret(Int64, LO))))        # wraps, as the sums do
    end
    push!(q.args, Expr(:tuple, [:($(Symbol(:l, k)) + $(Symbol(:h, k - 1))) for k in 1:H]..., Symbol(:h, H)))
    return q
end
# k times a constant with H digits of the fraction, as H + 2 columns (two of the integer part); |k| < 2^51
named_constant(::Val{:ln2}) = log(big(2.0))
named_constant(::Val{:halfpi}) = big(pi) / 2
named_constant(::Val{:pi}) = big(pi)
named_constant(::Val{:inv_ln2}) = 1 / log(big(2.0))
named_constant(::Val{:inv_ln10}) = 1 / log(big(10.0))
named_constant(::Val{:third}) = 1 / big(3.0)
@generated function times_constant(::Val{name}, k, ::Val{H}, ::Type{U}) where {name,H,U}
    c = with_guard(() -> fixed_digits(named_constant(Val(name)), H + 1), H)
    return :(Base.@_inline_meta; t = combine(($(Float64.(c)),), (int2float(k),), U); $(Expr(:tuple, [:(t[$j]) for j in 2:H+3]...)))
end

# ---- power series ------------------------------------------------------------------------------------------------------------------
# |S(x) - 1| for S(x) = c(0) + c(1) x + c(2) x^2 + ... with 0 <= x < 2^-s, where c(0) = 1 and the rational c(k) decrease in size and are
# all positive or alternate in sign. The terms are taken in blocks of m. The coefficients of a block are integers below 2^51 over a
# common denominator, so that a block costs one product with the inverse of that denominator, one with x^m, and products of numbers
# with single digits. Since x^k is small, blocks of higher order need fewer digits. `series_code` writes the code for several series
# of the same x, which share its powers.
number_of_terms(D, s, c) = findfirst(k -> k * s - log2(abs(BigFloat(c(k)))) > BITS * D, 1:1000)
term_digits(D, s, k) = clamp(cld(BITS * D - k * s, BITS) + 1, 2, D)                # digits needed for the sum from term k on
zero_digits_of(s, i) = s * i ÷ BITS                                                # leading zero digits of x^i
# c(k0 + i) = b[i+1] * r with integers |b| < 2^51, b[1] >= 2^50; nothing if there are none
function block_coefficients(c, k0, m)
    q = lcm([denominator(c(k)) for k in k0:k0+m-1])
    b = [numerator(c(k) * q) for k in k0:k0+m-1]
    t = 51 - ndigits(abs(b[1]); base=2)
    return t < 0 ? nothing : (Tuple(Float64.(b .<< t)), 1 // (big(q) << t))
end
# The cheapest m, counted in products of digits
product_cost(H) = H * (H + 1) ÷ 2 + 4H
function best_block(D, s, cs)
    ns = [number_of_terms(D, s, c) for c in cs]
    best, cost = 0, Inf
    for m in 2:2:8                      # even, so that every block starts with a positive term; larger blocks gain nothing
        any(isnothing(block_coefficients(c, k0, m)) for (c, n) in zip(cs, ns) for k0 in 0:m:n) && break
        powers = sum(product_cost(D - zero_digits_of(s, i)) * (iseven(i) ? 0.6 : 1.0) for i in 2:m)
        blocks = sum(product_cost(term_digits(D, s, k0) + 1) + product_cost(term_digits(D, s, k0 + m)) + m * term_digits(D, s, k0) for n in ns for k0 in 0:m:n)
        powers + blocks < cost && ((best, cost) = (m, powers + blocks))
    end
    return best
end

# x^i has zero_digits_of(s, i) leading zeros, which take no part in the product
@inline function power_product(a::Digits{D}, ::Val{za}, b::Digits{D}, ::Val{zb}, sq) where {D,za,zb}
    G = Val(max(2, D - za - zb))
    return topdigits(fixmul(topdigits(a, G, Val(za)), topdigits(b, G, Val(zb)), sq), Val(D), Val(-za - zb))
end

# (b1 + b[1] x + b[2] x^2 + ...) r + p x^m, or minus p x^m; x^m = B^-z y, xs are the powers of x as Float64 digits, r is scaled by B
@inline function block_sum(p::Digits{G,U}, y::Digits{G,U}, ::Val{z}, xs::NTuple{M,NTuple{H}}, b1, b, r::NTuple{L,UInt64}, ::Val{minus}) where {G,U,z,M,H,L,minus}
    t = combine(xs, b, U)
    s, _ = carry(ntuple(k -> (@inline; k == L ? t[k] + b1 : t[k]), Val(L)), U)
    q = topdigits(fixmul(s, each(U, r)), Val(H))
    f = minus ? sub_columns : add_columns
    return carry(f(signedint(q), signedint(topdigits(fixmul(p, y), Val(H), Val(-z)))), U)[1]
end
@inline block(p, y, z, xs::NTuple{M,NTuple{H}}, args...) where {M,H} = H <= 6 ? (@inline block_sum(p, y, z, xs, args...)) : (@noinline block_sum(p, y, z, xs, args...))

function series_code(D, s, cs...)
    m = best_block(D, s, cs)
    q = quote
        Base.@_inline_meta
        x1 = x
    end
    for i in 2:m
        a, b = i ÷ 2, i - i ÷ 2
        push!(q.args, :($(Symbol(:x, i)) = power_product($(Symbol(:x, a)), Val($(zero_digits_of(s, a))), $(Symbol(:x, b)), Val($(zero_digits_of(s, b))), Val($(a == b)))))
    end
    append!(q.args, [:($(Symbol(:f, i)) = each(tofloat, $(Symbol(:x, i)))) for i in 1:m-1])
    for (j, c) in enumerate(cs)
        append!(q.args, [block_code(D, s, c, m), :($(Symbol(:r, j)) = p)])
    end
    push!(q.args, length(cs) == 1 ? :r1 : Expr(:tuple, [Symbol(:r, j) for j in eachindex(cs)]...))
    return q
end
function block_code(D, s, c, m)
    n = number_of_terms(D, s, c)
    z = zero_digits_of(s, m)
    G = 2
    q = :(p = zero_digits(U, Val(2)))
    for k0 in m*(n÷m):-m:0
        H = term_digits(D, s, k0)
        b, r = block_coefficients(k -> c(k) // 8, k0, m)          # 1/8 keeps r below 1/B
        inverse = UInt64.(fixed_digits(r * big(2)^BITS, H + 1)[1:H+1])
        xs = Expr(:tuple, [:(topdigits($(Symbol(:f, i)), Val($H))) for i in 1:m-1]...)
        first = k0 == 0                 # here c(0) is left out, and the sign of the rest is changed if it is negative
        flip = first && c(1) < 0
        q = :($q; p = block(p, topdigits($(Symbol(:x, m)), Val($G), Val($z)), Val($z), $xs, $(first ? 0 : Int64(b[1])), $(flip ? .-b[2:end] : b[2:end]), $inverse, Val($flip)))
        G = H
    end
    return :($q; p = carry(shift_columns(signedint(topdigits(p, Val(D))), 3), U)[1])
end
