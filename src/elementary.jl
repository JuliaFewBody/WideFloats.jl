# exp, log, sin, cos, tan and powers, for one number and for eight at a time (same code).

# The leading bits of a fraction r go through tables of f(j / 2^(8i)), i = 1, 2, ..., the rest through a power series.
const TABLE_BITS = 8
table_function(::Val{:expm1}) = expm1
table_function(::Val{:sin}) = sin
table_function(::Val{:vercos}) = x -> 2sin(x / 2)^2         # 1 - cos(x)
@generated function function_table(::Val{f}, ::Val{D}, ::Val{i}) where {f,D,i}
    g = table_function(Val(f))
    return with_guard(() -> digit_table([fixed_digits(g(ldexp(big(1.0) * j, -TABLE_BITS * i)), D)[1:D] for j in 0:2^TABLE_BITS-1]), D)
end
# Its value for field i of the top digit h
@inline table_value(f, h, i, ::Val{D}) where {D} = lookup_digits(function_table(f, Val(D), i), bitfield(h, i), Val(D))
@inline bitfield(h, ::Val{i}) where {i} = signedint((h >> (BITS - TABLE_BITS * i)) & (2^TABLE_BITS - 1))
# r without the bits of n tables
@inline without_fields(r::NTuple{L}, n, ::Val{D}) where {L,D} = ntuple(j -> (@inline; j == D ? r[D] & (MASK >> (TABLE_BITS * n)) : r[j]), Val(D))

# ---- exp ------------------------------------------------------------------------------------------------------------------------
# x = k ln 2 + r with 0 <= r < ln 2
const EXP_TABLES = 4
const EXP_LIMIT = 2.0^43                # beyond this the exponent of the result does not fit
@generated exp_series(x::Digits{D,U}) where {D,U} = series_code(D, TABLE_BITS * EXP_TABLES, k -> 1 // factorial(big(k + 1)))        # (exp(x) - 1) / x
@inline function times_one_plus(y::Digits{D,U}, t::Digits{D,U}) where {D,U}        # (1 + y)(1 + t) - 1 and its integer part
    return carry(add_columns(add_columns(signedint(y), signedint(t)), signedint(fixmul(y, t))), U)
end
# Digits of |a| < 2^52 with one more for the integer part, and a Float64 near |a|
@inline function fixed_point(a::Core{D,U,I}) where {D,U,I}
    x = shiftdown(withguard(a.d), max(1 - a.e, I(0)))
    return x, tofloat(x[D+1]) + tofloat(x[D]) * 2.0^-52 + tofloat(x[D-1]) * 2.0^-104
end
# Digits as signed columns with an empty one on top
@inline with_sign(x::NTuple{L}, s::I) where {L,I} = ntuple(j -> (@inline; j > L ? I(0) : (signedint(x[min(j, L)]) ⊻ s) - s), Val(L + 1))
# r (1 + p), or r (1 - p) with s = -1, for a fraction p
@inline function times_one_plus(r::Core{D,U,I}, p::Digits{D,U}, s) where {D,U,I}
    return from_columns(add_columns(with_sign(r.d, r.s), with_sign(fixmul(r.d, p), r.s ⊻ s)), r.e + 1, Val(D), U)
end
# r^2 as a fraction, |r| < 1, and 1 - v for a fraction v
@inline fixed_square(r::Core{D,U,I}) where {D,U,I} = (r2 = square(r); shiftdown(r2.d, max(-r2.e, I(0))))
@inline one_minus(v::Digits{D,U}) where {D,U} = (I = itype(U); from_columns(ntuple(j -> (@inline; j == D + 1 ? I(1) : -signedint(v[min(j, D)])), Val(D + 1)), I(1), Val(D), U))

function expcore(a::Core{D,U,I}) where {D,U,I}
    F = ftype(U)
    x, f0 = fixed_point(a)
    large = (a.e > I(1)) | (f0 >= F(EXP_LIMIT))
    f = vifelse(large, F(0.0), vifelse(a.s != I(0), -f0, f0))
    k0 = float2int(I, floor(f * 1.4426950408889634))
    ln2 = Val(:ln2)
    r0, c0 = carry(sub_columns(with_sign(x, a.s), times_constant(ln2, k0, Val(D), U)), U)
    low = c0 < I(0)                                             # k0 is too large by one
    r = anylane(low) ? pick(low, carry(add_columns(signedint(r0), times_constant(ln2, I(1), Val(D), U)), U)[1], r0) : r0
    k1 = vifelse(low, k0 - 1, k0)
    z = without_fields(r, EXP_TABLES, Val(D))
    y0, c1 = exp_tables(carry(add_columns(signedint(z), signedint(fixmul(exp_series(z), z))), U)[1], r[D], Val(EXP_TABLES))
    over = c1 != I(0)                                           # the remainder was slightly above ln 2
    y = anylane(over) ? pick(over, half_digits(y0), y0) : y0
    k = vifelse(over, k1 + 1, k1)
    # (1 + y) 2^k with k = BITS * e + t
    e0 = float2int(I, floor(int2float(k) * (1 / 52)))
    t0 = k - 52 * e0
    fix = vifelse(t0 < I(0), I(-1), vifelse(t0 >= I(52), I(1), I(0)))
    t = reinterpret(U, t0 - 52fix)
    w = ntuple(j -> (@inline; shift_left(j > D ? U(1) : y[min(j, D)], j > 1 ? y[max(j - 1, 1)] : U(0), t)), Val(D + 1))
    res = round_last(w, e0 + fix + 1)
    res = pick(large, pick(a.s == I(0), infcore(typeof(a)), zerocore(typeof(a))), res)
    return pick(a.e > ENANLIM, nancore(typeof(a)), res)
end
@inline function exp_tables(y::Digits{D}, h, ::Val{i}) where {D,i}
    z, c = times_one_plus(y, table_value(Val(:expm1), h, Val(i), Val(D)))
    return i == 1 ? (z, c) : exp_tables(z, h, Val(i - 1))
end
# D + 1 digits, the top one not zero -> D digits, rounded to nearest
@inline function round_last(w::NTuple{L,U}, e::I) where {L,U,I}
    d, c = carry(ntuple(j -> (@inline; signedint(w[j+1]) + (j == 1 ? signedint(w[1] >> (BITS - 1)) : I(0))), Val(L - 1)), U)
    return Core{L - 1,U,I}(ntuple(j -> (@inline; j == L - 1 ? d[j] | reinterpret(U, c) : d[j]), Val(L - 1)), e + c, I(0))
end

# ---- log ------------------------------------------------------------------------------------------------------------------------
# a = X 2^K with 1/2 <= X < 1. Two short factors p1 and p2 from tables bring X p1 p2 within 2^-12 of 1. They are exactly 2 or 1 when
# a is near 1, so that nothing cancels there.
const LOG1 = [j == 64 ? 1024 : j == 127 ? 512 : j < 91 ? 2round(Int, 512 * 128 / (2j + 1)) : round(Int, 512 * 256 / (2j + 1)) for j in 64:127]     # p1 * 2^9
const LOG2 = [i in (-1, 0) ? 2^15 : round(Int, 2.0^15 / (1 + (i + 0.5) / 4096)) for i in -80:79]                                                  # p2 * 2^15
const LOG1_FACTORS = reshape(UInt64.(LOG1), :, 1)
const LOG2_FACTORS = reshape(UInt64.(LOG2), :, 1)
# -log(p1), without the factor 2 of the first half of the table, and -log(p2)
@generated function log1_table(::Val{D}) where {D}
    return with_guard(() -> digit_table([fixed_digits(-log(big(p) / (j < 91 ? 1024 : 512)), D) for (j, p) in zip(64:127, LOG1)]), D)
end
@generated function log2_table(::Val{D}) where {D}
    return with_guard(() -> digit_table([fixed_digits(-log(big(p) / 2^15), D) for p in LOG2]), D)
end
@generated atanh_series(x::Digits{D,U}) where {D,U} = series_code(D, 25, k -> 1 // (2big(k) + 1))        # atanh(u) / u, x = u^2

function logcore(a::Core{D,U,I}) where {D,U,I}
    invalid = (a.e > ELIM) | (a.s != I(0)) | (a.d[D] == U(0))
    # X: digits of a shifted so that the top bit is set. The exponent field of the top digit as a Float64 is 1022 + its number of bits.
    sh = reinterpret(U, vifelse(invalid, I(0), 1074 - signedint(reinterpret(U, tofloat(a.d[D])) >> 52)))
    x = ntuple(k -> (@inline; shifted_digit(a.d, k, sh)), Val(D))
    j = vifelse(invalid, I(0), signedint(x[D] >> 45) - 64)
    p1 = tofloat(lookup(LOG1_FACTORS, j, 1))
    z = (tofloat(x[D]) * 2.0^-52 + tofloat(x[D-1]) * 2.0^-104) * p1 * 2.0^-9                    # X p1
    i = min(max(float2int(I, floor((z - 1) * 4096)) + 80, I(0)), I(159))
    p = p1 * tofloat(lookup(LOG2_FACTORS, i, 1))                                              # p1 p2 2^24 < 2^26
    # E = X p1 p2 2^24 - 2^24, exactly; the logarithm of 1 + E / 2^24 is 2 atanh(u) with u = E / (2^25 + E)
    t = combine((each(tofloat, x),), (p,), U)
    E = from_columns(ntuple(k -> (@inline; k == D + 1 ? t[k] - 2^24 : t[k]), Val(D + 1)), I(1), Val(D), U)
    u = divcore(E, add(one_digit(typeof(E), 2^25), E))
    half = times_one_plus(u, atanh_series(fixed_square(u)), I(0))
    small = add(half, half)
    # the rest: K ln 2 - log p1 - log p2
    k = 52a.e - signedint(sh) - vifelse(j < I(27), I(1), I(0))
    logs = add_columns(signedint(lookup_digits(log1_table(Val(D)), j, Val(D + 1))), signedint(lookup_digits(log2_table(Val(D)), i, Val(D + 1))))
    rest = add_columns(times_constant(Val(:ln2), k, Val(D), U), ntuple(k -> (@inline; k > D + 1 ? I(0) : logs[min(k, D + 1)]), Val(D + 2)))
    r = add(from_columns(rest, I(2), Val(D), U), small)
    anylane(invalid) || return r
    r = pick(invalid, nancore(typeof(a)), r)
    r = pick((a.e > ELIM) & (a.s == I(0)), a, r)
    return pick(a.d[D] == U(0), infcore(typeof(a), I(-1)), r)
end

# ---- sin and cos ------------------------------------------------------------------------------------------------------------------
# |a| = k pi/2 + r with |r| <= pi/4. sin and 1 - cos of |r| are put together from the tables and the series.
trig_tables(D) = D > 16 ? 3 : 2
const TRIG_LIMIT = 2.0^50               # larger numbers are computed with BigFloat
const TRIG_FAR = 1000                   # those of 2^52000 and more are not computed at all
# 1 - sin(z) / z and 1 - cos(z), x = z^2
@generated trig_series(x::Digits{D,U}) where {D,U} = series_code(D, 2TABLE_BITS * trig_tables(D), k -> (-1)^k // factorial(big(2k + 1)), k -> (-1)^k // factorial(big(2k)))

# From sin and 1 - cos of two angles (sum below pi/2) to those of the sum
@inline function add_angles((s1, v1)::Tuple{Digits{D,U},Digits{D,U}}, (s2, v2)::Tuple{Digits{D,U},Digits{D,U}}) where {D,U}
    s = sub_columns(add_columns(signedint(s1), signedint(s2)), add_columns(signedint(fixmul(s1, v2)), signedint(fixmul(v1, s2))))
    v = add_columns(add_columns(signedint(v1), signedint(v2)), sub_columns(signedint(fixmul(s1, s2)), signedint(fixmul(v1, v2))))
    return carry(s, U)[1], carry(v, U)[1]
end
@inline function angle_tables(sv::Tuple{Digits{D},Digits{D}}, h, ::Val{i}) where {D,i}
    sum = add_angles(sv, (table_value(Val(:sin), h, Val(i), Val(D)), table_value(Val(:vercos), h, Val(i), Val(D))))
    return i == 1 ? sum : angle_tables(sum, h, Val(i - 1))
end
# |a| - k pi/2 with 2D + 1 digits of the fraction, enough for D correct digits when a is as close to a multiple of pi/2 as possible.
@inline function reduce_angle(a::Core{D,U,I}, k) where {D,U,I}
    M = 2D + 1
    one_up = a.e == I(1)                                        # otherwise the exponent is 0, or k = 0 and this is not used
    digit(j) = 1 <= j <= D ? signedint(a.d[j]) : I(0)
    x = ntuple(j -> (@inline; vifelse(one_up, digit(j - (D + 2)), digit(j - (D + 1)))), Val(M + 2))
    r = from_columns(sub_columns(x, times_constant(Val(:halfpi), k, Val(M), U)), I(2), Val(D), U)
    return pick(k == I(0), Core{D,U,I}(a.d, a.e, I(0)), r)
end
function sincoscore(a::Core{D,U,I}) where {D,U,I}
    F = ftype(U)
    _, f0 = fixed_point(a)
    large = (a.e > I(1)) | (f0 >= F(TRIG_LIMIT))
    k = float2int(I, floor(vifelse(large, F(0.0), f0) * 0.6366197723675814 + 0.5))
    r = reduce_angle(a, k)
    x = shiftdown(r.d, max(-r.e, I(0)))
    z = without_fields(x, trig_tables(D), Val(D))
    p, vz = trig_series(fixsquare(z))
    sz = carry(sub_columns(signedint(z), signedint(fixmul(z, p))), U)[1]
    s, v = angle_tables((sz, vz), x[D], Val(trig_tables(D)))
    sinr = flip_sign(from_columns(signedint(s), I(0), Val(D), U), r.s)
    tiny = (x[D] >> (BITS - TABLE_BITS * trig_tables(D))) == U(0)   # fixed point would lose digits; here z = |r|
    if anylane(tiny)
        sinr = pick(tiny, times_one_plus(r, p, I(-1)), sinr)
    end
    cosr = one_minus(v)
    odd = (k & 1) != I(0)
    sina = flip_sign(pick(odd, cosr, sinr), -((k >> 1) & 1) ⊻ a.s)
    cosa = flip_sign(pick(odd, sinr, cosr), -(((k + 1) >> 1) & 1))
    # beyond TRIG_FAR the reduction would need too many digits
    nan = a.e > I(TRIG_FAR)
    res = (pick(nan, nancore(typeof(a)), sina), pick(nan, nancore(typeof(a)), cosa))
    return anylane(large & !nan) ? sincos_large(a, large & !nan, res) : res
end
@noinline function sincos_large(a::Core1{D}, _, _) where {D}
    setprecision(BigFloat, BITS * (a.e + D + 4)) do
        return map(v -> WideFloat{D}(v).c, sincos(exact_big(WideFloat{D}(a))))
    end
end
@noinline function sincos_large(a::Core8{D}, large, (s, c)) where {D}
    one_by_one = ntuple(i -> large[i] ? sincos_large(lane(a, i), true, nothing) : (lane(s, i), lane(c, i)), Val(8))
    return join_lanes(map(first, one_by_one)), join_lanes(map(last, one_by_one))
end

# ---- powers -----------------------------------------------------------------------------------------------------------------------
# a^b = exp(b log a) with one digit more. A negative base needs an integer exponent.
function powcore(a::Core{D,U,I}, b::Core{D,U,I}) where {D,U,I}
    V = Val(D + 1)
    r = resize_rounded(expcore(mul(resize(b, V), logcore(Core{D + 1,U,I}(resize(a, V).d, a.e, I(0))))), Val(D))
    whole, odd = parity(b)
    nan = (a.e > ENANLIM) | (b.e > ENANLIM) | ((a.s != I(0)) & !whole & (a.d[D] != U(0)) & (a.e <= ELIM))
    r = pick(nan, nancore(typeof(a)), flip_sign(r, vifelse(odd, a.s, I(0))))
    # a^0 = 1, 1^b = 1 and (-1)^(+-Inf) = 1
    unit = (sub(magnitude(a), onecore(typeof(a))).d[D] == U(0)) & ((a.s == I(0)) | ((b.e > ELIM) & (b.e <= ENANLIM)))
    return pick((b.d[D] == U(0)) | unit, onecore(typeof(a)), r)
end
# A result within 16 units of the relative precision B^(-D) of a number with a digit less becomes that number. This is far below eps and
# makes results such as 8^(1/3) = 2 exact.
@inline function resize_rounded(a::Core{L,U,I}, ::Val{D}) where {L,U,I,D}
    r = round_last(a.d, a.e)
    tol = r.d[D] >> (BITS - 4)
    t, c = carry(ntuple(k -> (@inline; signedint(k == 1 ? r.d[1] + tol : r.d[k])), Val(D)), U)
    short = Core{D,U,I}(ntuple(k -> (@inline; k == 1 ? U(0) : k == D ? t[D] | reinterpret(U, c) : t[k]), Val(D)), r.e + c, I(0))
    res = pick(t[1] <= tol << 1, short, r)
    return pick((a.e > ELIM) | (a.d[L] == U(0)), resize(a, Val(D)), Core{D,U,I}(res.d, res.e, a.s))
end
# Whether b is an integer, and an odd one
@generated function parity(b::Core{D,U,I}) where {D,U,I}
    q = quote
        Base.@_inline_meta
        rest = U(0)
        unit = U(0)
    end
    for k in 1:D                        # digit k has weight B^(k - 1 - D + e): below 1 if e < D + 1 - k
        push!(q.args, :(rest |= vifelse(b.e < I($(D + 1 - k)), b.d[$k], U(0)); unit |= vifelse(b.e == I($(D + 1 - k)), b.d[$k], U(0))))
    end
    push!(q.args, :((rest == U(0), (rest == U(0)) & ((unit & 1) != U(0)))))
    return q
end

# ---- methods ------------------------------------------------------------------------------------------------------------------------
check_angle(::WideVec) = nothing
check_angle(a::WideFloat) = isinf(a) && throw(DomainError(a, "sin, cos and tan are not defined at infinity"))
for T in (:WideFloat, :WideVec)
    @eval begin
        Base.exp(a::$T{D}) where {D} = $T{D}(expcore(a.c))
        Base.sincos(a::$T{D}) where {D} = (check_angle(a); map($T{D}, sincoscore(a.c)))
        Base.sin(a::$T) = sincos(a)[1]
        Base.cos(a::$T) = sincos(a)[2]
        Base.tan(a::$T) = /(sincos(a)...)
    end
end
Base.log(a::WideVec{D}) where {D} = WideVec{D}(logcore(a.c))
function Base.log(a::WideFloat{D}) where {D}
    a < zero(a) && throw(DomainError(a, "log needs a nonnegative argument"))
    return WideFloat{D}(logcore(a.c))
end
Base.:^(a::WideVec{D}, b::WideVec{D}) where {D} = WideVec{D}(powcore(a.c, b.c))
Base.:^(a::WideVec{D}, b::Real) where {D} = a^WideVec(WideFloat{D}(b))
Base.:^(a::Real, b::WideVec{D}) where {D} = WideVec(WideFloat{D}(a))^b
Base.:^(a::WideVec{D}, n::Integer) where {D} = n == 0 ? WideVec(one(WideFloat{D})) : n > 0 ? Base.power_by_squaring(a, n) : inv(Base.power_by_squaring(a, -n))
function Base.:^(a::WideFloat{D}, b::WideFloat{D}) where {D}
    a < zero(a) && isfinite(a) && !isnan(b) && !parity(b.c)[1] && throw(DomainError(a, "a negative number needs an integer exponent"))
    return WideFloat{D}(powcore(a.c, b.c))
end
