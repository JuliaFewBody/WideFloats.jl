# Functions made from exp, log and the tables. They are computed with one digit more and rounded at the end.
@inline rounded(f::F, args::Vararg{Core{D},N}) where {F,D,N} = resize_rounded(f(map(a -> (@inline; resize(a, Val(D + 1))), args)...), Val(D))
@inline magnitude(a::Core{D,U,I}) where {D,U,I} = Core{D,U,I}(a.d, a.e, I(0))
@inline isnancore(a::Core) = a.e > ENANLIM
@inline isinfcore(a::Core) = (a.e > ELIM) & (a.e <= ENANLIM)
@inline iszerocore(a::Core{D,U}) where {D,U} = a.d[D] == U(0)
@inline one_plus(a::Core) = add(onecore(typeof(a)), a)
@generated function constant(::Val{name}, ::Type{Core{D,U,I}}) where {name,D,U,I}
    c = with_guard(() -> WideFloat{D}(named_constant(Val(name))).c, D)
    return :(Base.@_inline_meta; Core{D,U,I}(map(U, $(c.d)), I($(c.e)), I(0)))
end

# ---- exp(x) - 1, log(1 + x) and what follows from them ------------------------------------------------------------------------------
function expm1wide(a::Core{D,U,I}) where {D,U,I}
    y = expcore(a)
    r = sub(y, onecore(typeof(a)))
    small = (a.e < I(0)) | ((a.e == I(0)) & (a.d[D] >> (BITS - TABLE_BITS * EXP_TABLES) == U(0)))        # the subtraction would cancel
    anylane(small) || return r
    m = times_one_plus(magnitude(a), exp_series(shiftdown(a.d, max(-a.e, I(0)))), I(0))                   # exp(|a|) - 1
    return pick(small, pick(a.s == I(0), m, negcore(mul(m, y))), r)
end
function log1pwide(a::Core)
    w = one_plus(a)
    lost = sub(a, sub(w, onecore(typeof(a))))                   # what 1 + a has rounded off
    return pick((w.e > ELIM) | iszerocore(w) | iszerocore(a), pick(iszerocore(a), a, logcore(w)), add(logcore(w), divcore(lost, w)))
end
function sinhwide(a::Core)
    m = expm1wide(magnitude(a))
    return flip_sign(pick(isinfcore(m), m, halve(add(m, divcore(m, one_plus(m))))), a.s)
end
function coshwide(a::Core)
    y = expcore(magnitude(a))
    return halve(add(y, divcore(onecore(typeof(a)), y)))
end
function tanhwide(a::Core{D,U,I}) where {D,U,I}
    limit = one_digit(typeof(a), 2^20)                          # tanh is 1 from here on
    b = pick((sub(limit, magnitude(a)).s != I(0)) & !isnancore(a), limit, magnitude(a))
    m = expm1wide(add(b, b))
    return flip_sign(divcore(m, add(m, one_digit(typeof(a), 2))), a.s)
end
function asinhwide(a::Core)
    b = magnitude(a)
    b2 = square(b)
    return pick(isinfcore(a), a, flip_sign(log1pwide(add(b, divcore(b2, one_plus(sqrtcore(one_plus(b2)))))), a.s))
end
function acoshwide(a::Core{D,U,I}) where {D,U,I}
    t = sub(a, onecore(typeof(a)))
    r = log1pwide(add(t, sqrtcore(mul(t, one_plus(a)))))
    return pick(t.s != I(0), nancore(typeof(a)), r)
end
function atanhwide(a::Core)
    b = magnitude(a)
    return flip_sign(halve(log1pwide(divcore(add(b, b), sub(onecore(typeof(a)), b)))), a.s)
end
log2wide(a::Core) = mul(logcore(a), constant(Val(:inv_ln2), typeof(a)))
log10wide(a::Core) = mul(logcore(a), constant(Val(:inv_ln10), typeof(a)))

# ---- cube root: Newton iteration for a^(-1/3) -------------------------------------------------------------------------------------------
@inline lanewise(f::F, x::Float64) where {F} = f(x)
@inline lanewise(f::F, x::VF) where {F} = VF(ntuple(i -> (@inline; f(x[i])), Val(8)))
@inline function rcbrt(a::Core{2,U,I}) where {U,I}
    n = a.e - 1
    k = float2int(I, floor((int2float(n) + 0.5) * (1 / 3)))
    j = n - 3k
    scale = vifelse(j == I(0), 1.0, vifelse(j == I(1), ftype(U)(2.0^52), ftype(U)(2.0^104)))
    return from_seed(2.0^52 / lanewise(cbrt, seed(a) * scale), -k, I(0), U)
end
# Each step is a function of its own; inlined, they take minutes to compile.
@noinline function rcbrt(a::Core{D}, H=Val(step_digits(D))) where {D}
    y = rcbrt(resize(a, H))
    Y = resize(y, Val(D))
    r = resize(sub(onecore(typeof(a)), mul(a, mul(square(Y), Y))), H)
    return add(Y, resize(mul(mul(y, r), constant(Val(:third), typeof(r))), Val(D)))
end
function cbrtwide(a::Core{D,U,I}) where {D,U,I}
    b = magnitude(pick((a.e > ELIM) | iszerocore(a), onecore(typeof(a)), a))
    r = flip_sign(mul(b, square(rcbrt(b, Val(last_digits(D))))), a.s)
    return pick((a.e > ELIM) | iszerocore(a), a, r)
end

# ---- atan ---------------------------------------------------------------------------------------------------------------------------
# With c = cos(t), s = sin(t) for a t from the tables near atan(p / q),   atan(p / q) = t + atan((p c - q s) / (q c + p s)).
const ATAN_TABLES = 3
const ATAN_BITS = TABLE_BITS * ATAN_TABLES
@generated atan_series(x::Digits{D,U}) where {D,U} = series_code(D, 2ATAN_BITS + 1, k -> (-1)^k // (2big(k) + 1))        # 1 - atan(u) / u, x = u^2

# With an infinite argument the angle is that of the numbers with 1 for Inf and 0 for the finite ones.
function atanwide(y::Core{D,U,I}, x::Core{D,U,I}) where {D,U,I}
    inf = isinfcore(x) | isinfcore(y)
    anylane(inf) || return atanfinite(y, x)
    z = one_digit(typeof(x), 1)
    part(a) = pick(inf, pick(isinfcore(a), flip_sign(z, a.s), pick(isnancore(a), a, flip_sign(zerocore(typeof(a)), a.s))), a)
    return atanfinite(part(y), part(x))
end
function atanfinite(y::Core{D,U,I}, x::Core{D,U,I}) where {D,U,I}
    F = ftype(U)
    swap = sub(magnitude(x), magnitude(y)).s != I(0)
    p = magnitude(pick(swap, x, y))                             # p <= q
    q = magnitude(pick(swap, y, x))
    f = seed(resize(p, Val(2))) / max(seed(resize(q, Val(2))), F(1.0))
    f = vifelse(p.e == q.e, f, vifelse(p.e == q.e - 1, f * 2.0^-52, F(0.0)))
    h = reinterpret(U, float2int(I, floor(lanewise(atan, f) * 2.0^ATAN_BITS + 0.5))) << (BITS - ATAN_BITS)
    last = Val(ATAN_TABLES)
    s, v = angle_tables((table_value(Val(:sin), h, last, Val(D)), table_value(Val(:vercos), h, last, Val(D))), h, Val(ATAN_TABLES - 1))
    sint = from_columns(signedint(s), I(0), Val(D), U)
    cost = one_minus(v)
    u = divcore(sub(mul(p, cost), mul(q, sint)), add(mul(q, cost), mul(p, sint)))
    t = from_columns(signedint(ntuple(k -> (@inline; k == D ? h : U(0)), Val(D))), I(0), Val(D), U)
    r = add(t, times_one_plus(u, atan_series(fixed_square(u)), I(-1)))
    r = pick(swap, sub(constant(Val(:halfpi), typeof(r)), r), r)
    r = pick(iszerocore(q), q, r)
    r = pick(x.s != I(0), sub(constant(Val(:pi), typeof(r)), r), r)
    return pick(isnancore(x) | isnancore(y), nancore(typeof(r)), flip_sign(r, y.s))
end
atanwide(a::Core) = atanwide(a, onecore(typeof(a)))
@inline cofunction(a::Core) = sqrtcore(mul(sub(onecore(typeof(a)), a), one_plus(a)))         # sqrt(1 - a^2)
asinwide(a::Core) = atanwide(a, cofunction(a))
acoswide(a::Core) = atanwide(cofunction(a), a)

# ---- methods ------------------------------------------------------------------------------------------------------------------------
for (f, wide, outside) in ((:expm1, :expm1wide, nothing), (:log1p, :log1pwide, :(a < -1)), (:log2, :log2wide, :(a < 0)), (:log10, :log10wide, :(a < 0)),
    (:cbrt, :cbrtwide, nothing), (:sinh, :sinhwide, nothing), (:cosh, :coshwide, nothing), (:tanh, :tanhwide, nothing),
    (:asinh, :asinhwide, nothing), (:acosh, :acoshwide, :(a < 1)), (:atanh, :atanhwide, :(abs(a) > 1)),
    (:atan, :atanwide, nothing), (:asin, :asinwide, :(abs(a) > 1)), (:acos, :acoswide, :(abs(a) > 1)))
    @eval Base.$f(a::WideVec{D}) where {D} = WideVec{D}(rounded($wide, a.c))
    check = outside === nothing ? nothing : :($outside && throw(DomainError(a, $("$f is not defined here"))))
    @eval Base.$f(a::WideFloat{D}) where {D} = ($check; WideFloat{D}(rounded($wide, a.c)))
end
for T in (:WideFloat, :WideVec)
    @eval Base.atan(y::$T{D}, x::$T{D}) where {D} = $T{D}(rounded(atanwide, y.c, x.c))
end
Base.exp2(a::WideVec) = 2^a
Base.exp10(a::WideVec) = 10^a
Base.hypot(a::WideVec{D}, b::WideVec{D}) where {D} = sqrt(a * a + b * b)
