# Arithmetic on numbers stored as D digits in base 2^52, written once for one number (UInt64/Int64/Float64) and for eight numbers
# at a time (SIMD vectors of the same).
#     value = (-1)^s * sum(d[k] * B^(k-1-D) for k in 1:D) * B^e,   B = 2^52,   d[D] != 0   (s is stored as 0 or -1)
# Zero has all digits 0 and exponent EZERO, and a sign. An exponent above ELIM means Inf, one above ENANLIM NaN; both have the digits of 1,
# so that a sum is right without a test: the larger exponent wins, and Inf - Inf cancels to NaN.
const BITS = 52
const MASK = (UInt64(1) << BITS) - 1
const EZERO = -(Int64(1) << 40)
const ELIM = Int64(1) << 41
const EINF = Int64(1) << 42
const ENANLIM = Int64(1) << 44
const ENAN = Int64(1) << 45

const VU = Vec{8,UInt64}
const VI = Vec{8,Int64}
const VF = Vec{8,Float64}

struct Core{D,U,I}
    d::NTuple{D,U}
    e::I
    s::I
end
const Core1{D} = Core{D,UInt64,Int64}
const Core8{D} = Core{D,VU,VI}

itype(::Type{UInt64}) = Int64
itype(::Type{VU}) = VI
ftype(::Type{UInt64}) = Float64
ftype(::Type{VU}) = VF

@inline signedint(x::U) where {U} = reinterpret(itype(U), x)
@inline each(f::F, x::NTuple{L}) where {F,L} = ntuple(k -> (@inline; f(x[k])), Val(L))                # map is slow above 31 digits
@inline signedint(x::NTuple) = each(signedint, x)
@inline zero_digits(::Type{U}, ::Val{H}) where {U,H} = ntuple(_ -> (@inline; U(0)), Val(H))
# H digits from z places below the top (or above it, z < 0) downwards; zeros where there are none
@inline function topdigits(a::NTuple{L,U}, ::Val{H}, ::Val{z}=Val(0)) where {L,U,H,z}
    return ntuple(k -> (@inline; 1 <= k + L - z - H <= L ? a[clamp(k + L - z - H, 1, L)] : U(0)), Val(H))
end
# (g B + below) 2^t, t < 52: the upper digit
@inline shift_left(g::U, below::U, t) where {U} = ((g << t) & MASK) | (below >> (BITS - t))

@inline pick(m, a, b) = vifelse(m, a, b)
@inline pick(m, a::NTuple{D}, b::NTuple{D}) where {D} = ntuple(k -> (@inline; vifelse(m, a[k], b[k])), Val(D))
@inline pick(m, a::C, b::C) where {C<:Core} = C(pick(m, a.d, b.d), vifelse(m, a.e, b.e), vifelse(m, a.s, b.s))
@inline anylane(m::Bool) = m
@inline anylane(m::Vec) = any(m)

# Digit (below 2^52) <-> Float64, by bit patterns, so that no 64-bit conversion instruction is needed
@inline tofloat(x::U) where {U} = reinterpret(ftype(U), x | reinterpret(UInt64, 2.0^52)) - 2.0^52
@inline touint(::Type{U}, x) where {U} = reinterpret(U, x + 2.0^52) & MASK

# One digit of carries: signed columns -> digits in [0, 2^52) and what is left above the top
@generated function carry(t::NTuple{L,I}, ::Type{U}) where {L,I,U}
    q = quote
        Base.@_inline_meta
        c = I(0)
    end
    for k in 1:L
        push!(q.args, :(c += t[$k]; $(Symbol(:r, k)) = reinterpret(U, c) & MASK; c = c >> BITS))
    end
    push!(q.args, :(($(Expr(:tuple, [Symbol(:r, k) for k in 1:L]...)), c)))
    return q
end

# Move digits down by n places (n >= L gives zeros)
@generated function shiftdown(d::NTuple{L,U}, n0) where {L,U}
    top = ndigits(L; base=2)
    q = quote
        Base.@_inline_meta
        z = U(0)
        n = min(n0, itype(U)($(2^top - 1)))
    end
    cur = Any[:(d[$k]) for k in 1:L]
    for j in top-1:-1:0
        st = 2^j
        push!(q.args, :(m = (n & $st) != itype(U)(0)))
        new = [Symbol(:x, j, :_, k) for k in 1:L]
        for k in 1:L
            push!(q.args, :($(new[k]) = vifelse(m, $(k + st <= L ? cur[k+st] : :z), $(cur[k]))))
        end
        cur = new
    end
    push!(q.args, Expr(:tuple, cur...))
    return q
end

# Remove leading zero digits; an all-zero number becomes the canonical zero (or stays NaN)
@generated function normalize_digits(d::NTuple{L,U}, e, s) where {L,U}
    q = quote
        Base.@_inline_meta
        z = U(0)
    end
    cur = Any[:(d[$k]) for k in 1:L]
    for j in ndigits(L - 1; base=2)-1:-1:0
        st = 2^j
        upper = foldl((a, k) -> :($a | $(cur[k])), L-st+1:L-1; init=cur[L])
        push!(q.args, :(m = $upper == z))
        new = [Symbol(:x, j, :_, k) for k in 1:L]
        for k in 1:L
            push!(q.args, :($(new[k]) = vifelse(m, $(k - st >= 1 ? cur[k-st] : :z), $(cur[k]))))
        end
        push!(q.args, :(e = vifelse(m, e - $st, e)))
        cur = new
    end
    push!(q.args, quote
        zero_ = $(cur[L]) == z
        e = vifelse(zero_, vifelse(e > ELIM, itype(U)(ENAN), itype(U)(EZERO)), e)
        s = vifelse(zero_, itype(U)(0), s)
        ($(Expr(:tuple, cur...)), e, s)
    end)
    return q
end

# ---- multiplication -------------------------------------------------------------------------------------------------------------
# Each digit product a*b < 2^104 is split exactly into high and low parts with two fused multiply-adds. The bit patterns are summed
# as integers, so the number of terms is not limited by the 53 bits of a Float64.
const HI = 2.0^104
const LO = 1.5 * 2.0^52

# Index pairs (i, s - i) of a column; for a square the pairs with i < s - i, which count twice, and the middle one apart
function column_pairs(D, s, square)
    r = max(0, s - D + 1):min(s, D - 1)
    return square ? ([i for i in r if 2i < s], [i for i in r if 2i == s]) : (collect(r), Int[])
end
# Column s of the product: sum of the low parts, and sum of the high parts, which belongs to column s+1.
@generated function mulcolumn(a::NTuple{D,F}, b::NTuple{D,F}, ::Type{I}, ::Val{s}, ::Val{square}) where {D,F,I,s,square}
    q = quote
        Base.@_inline_meta
        lo = I(0)
        hi = I(0)
    end
    for (k, pairs) in enumerate(column_pairs(D, s, square))
        for i in pairs
            push!(q.args, :(x = a[$(i + 1)]; y = b[$(s - i + 1)]; h = fma(x, y, HI); hi += reinterpret(I, h)))
            s >= D - 2 && push!(q.args, :(lo += reinterpret(I, fma(x, y, (HI - h) + LO))))
        end
        n = length(pairs)
        push!(q.args, :(hi -= $(n * reinterpret(Int64, HI)); lo -= $(s >= D - 2 ? n * reinterpret(Int64, LO) : 0)))        # wraps, as the sums do
        square && k == 1 && push!(q.args, :(hi <<= 1; lo <<= 1))
    end
    push!(q.args, :((lo, hi)))
    return q
end
# In long numbers each column is a separate function: in one big block the compiler moves most values through memory.
@inline column(a::NTuple{D}, b::NTuple{D}, ::Type{I}, v, sq) where {D,I} = D <= 12 ? (@inline mulcolumn(a, b, I, v, sq)) : (@noinline mulcolumn(a, b, I, v, sq))
# Columns D-2 ... 2D-1 of the product. The part left out is below D units of column D-2.
@generated function mulcolumns(a::NTuple{D,U}, b::NTuple{D,U}, sq) where {D,U}
    q = quote
        Base.@_inline_meta
        x, y = each(tofloat, a), each(tofloat, b)
    end
    for s in D-3:2D-2
        push!(q.args, :(($(Symbol(:l, s)), $(Symbol(:h, s + 1))) = column(x, y, itype(U), Val($s), sq)))
    end
    push!(q.args, Expr(:tuple, [s == 2D - 1 ? Symbol(:h, s) : :($(Symbol(:l, s)) + $(Symbol(:h, s))) for s in D-2:2D-1]...))
    return q
end
# Columns D-2 ... 2D-1 of the product as digits, with half a unit added to the lowest one for rounding. `sq` is Val(true) if a and b
# are the same.
@inline function muldigits(a::NTuple{D,U}, b::NTuple{D,U}, sq=Val(false)) where {D,U}
    t = mulcolumns(a, b, sq)
    return carry(ntuple(k -> (@inline; k == 1 ? t[1] + (Int64(1) << (BITS - 1)) : t[k]), Val(D + 2)), U)[1]
end
@static if IFMA
    const VData = NTuple{8,VecElement{UInt64}}
    # c + the low or high 52 bits of a * b
    @inline madd_low(c::VU, a::VU, b::VU) = VU(ccall("llvm.x86.avx512.vpmadd52l.uq.512", llvmcall, VData, (VData, VData, VData), c.data, a.data, b.data))
    @inline madd_high(c::VU, a::VU, b::VU) = VU(ccall("llvm.x86.avx512.vpmadd52h.uq.512", llvmcall, VData, (VData, VData, VData), c.data, a.data, b.data))
    # As above, but the part taken from column D-3 is cut instead of rounded. It is far below the result, whose last bit it can only
    # change close to a tie: results on CPUs with and without IFMA are the same except in such rare cases.
    @generated function mulcolumns(a::NTuple{D,VU}, b::NTuple{D,VU}, ::Val{square}) where {D,square}
        q = quote
            Base.@_inline_meta
        end
        append!(q.args, [:($(Symbol(n, s)) = VU(0)) for n in (:l, :h), s in D-3:2D-1])
        for s in D-3:2D-2
            twice, once = column_pairs(D, s, square)
            for (k, pairs) in enumerate((twice, once))
                for i in pairs
                    s >= D - 2 && push!(q.args, :($(Symbol(:l, s)) = madd_low($(Symbol(:l, s)), a[$(i + 1)], b[$(s - i + 1)])))
                    push!(q.args, :($(Symbol(:h, s + 1)) = madd_high($(Symbol(:h, s + 1)), a[$(i + 1)], b[$(s - i + 1)])))
                end
                square && k == 1 && push!(q.args, :($(Symbol(:l, s)) <<= 1; $(Symbol(:h, s + 1)) <<= 1))
            end
        end
        push!(q.args, Expr(:tuple, [:(signedint($(Symbol(:l, s)) + $(Symbol(:h, s)))) for s in D-2:2D-1]...))
        return q
    end
end
# Half a unit and what column D-3 gives to column D-2, as in the products of eight numbers
function low_part(D, square)
    half = Int64(1) << (BITS - 1)
    IFMA || return :(UInt128((mulcolumn(each(tofloat, a), each(tofloat, b), Int64, Val($(D - 3)), Val($square))[2] + $half) % UInt64))
    return foldl((u, i) -> :($u + (widemul(a[$(i + 1)], b[$(D - 3 - i + 1)]) >> BITS)), 0:D-3; init=:(UInt128($half)))
end
# One number: 64 x 64 -> 128 bit integer products are faster. Same digits as above, bit for bit: the part taken from column D-3 is
# rounded in the same way.
@generated function muldigits(a::NTuple{D,UInt64}, b::NTuple{D,UInt64}, ::Val{square}=Val(false)) where {D,square}
    q = quote
        Base.@_inline_meta
        w = $(low_part(D, square))
    end
    for s in D-2:2D-2
        twice, once = column_pairs(D, s, square)
        term(i) = :(widemul(a[$(i + 1)], b[$(s - i + 1)]))
        push!(q.args, :(v = $(foldl((u, i) -> :($u + $(term(i))), twice; init=:(UInt128(0))))))
        square && push!(q.args, :(v <<= 1))
        push!(q.args, :(w += $(foldl((u, i) -> :($u + $(term(i))), once; init=:v))))
        push!(q.args, :($(Symbol(:r, s - D + 3)) = (w % UInt64) & MASK; w >>= BITS))
    end
    push!(q.args, :($(Symbol(:r, D + 2)) = w % UInt64), Expr(:tuple, [Symbol(:r, k) for k in 1:D+2]...))
    return q
end

# The lowest digit of d rounded by the digit below it. Where a carry would leave the digit (one case in 2^52) the number is cut instead,
# so that no carries have to be passed on.
@inline rounded(d::NTuple{D,U}, below::U) where {D,U} =
    ntuple(k -> (@inline; k == 1 ? min(d[1] + (below >> (BITS - 1)), U(MASK)) : d[k]), Val(D))

@inline mulcore(a::Core, b::Core, sq=Val(false)) = mulplain(a, b, sq)
@inline mulcore(a::Core1{D}, b::Core1{D}, sq=Val(false)) where {D} = side_product(D) ? mulside(a, b) : mulplain(a, b, sq)       # single.jl
@inline function mulplain(a::Core{D,U,I}, b::Core{D,U,I}, sq=Val(false)) where {D,U,I}
    r = muldigits(a.d, b.d, sq)
    z = r[D+2] == U(0)
    d = rounded(ntuple(k -> (@inline; vifelse(z, r[k+1], r[k+2])), Val(D)), vifelse(z, U(0), r[2]))      # r[2] is rounded already
    e = a.e + b.e + vifelse(z, I(-1), I(0))
    zer = d[D] == U(0)
    s = a.s ⊻ b.s
    # 0 * Inf is NaN
    return anylane(e > ELIM) ? canonical(Core{D,U,I}(d, vifelse(zer, vifelse(e > ELIM, I(ENAN), I(EZERO)), e), s)) : Core{D,U,I}(d, vifelse(zer, I(EZERO), e), s)
end

# ---- addition -------------------------------------------------------------------------------------------------------------------
@inline withguard(d::NTuple{D}) where {D} = topdigits(d, Val(D + 1))
@inline push_one(r::NTuple{L,U}) where {L,U} = ntuple(k -> (@inline; k == L ? U(1) : r[min(k + 1, L)]), Val(L))
@inline negated(r::NTuple{L}) where {L} = ntuple(k -> (@inline; -signedint(r[k])), Val(L))
@inline function signed_sum(h::NTuple{L}, l::NTuple{L}, o, round) where {L}
    return ntuple(k -> (@inline; signedint(h[k]) + ((signedint(l[k]) ⊻ o) - o) + (k == 1 ? round : 0)), Val(L))
end

# `round` is added to the guard digit; it must be 0 unless the exponents of a and of the sum are known to agree.
@inline addcore(a::Core, b::Core, round::Int64=0) = addplain(a, b, round)
@inline addcore(a::Core1{D}, b::Core1{D}, round::Int64=0) where {D} = side_sum(D) && round == 0 ? addside(a, b) : addplain(a, b, round)
@inline function addplain(a::Core{D,U,I}, b::Core{D,U,I}, round::Int64=0) where {D,U,I}
    sw = a.e < b.e
    hi = pick(sw, b, a)
    lo = pick(sw, a, b)
    low = shiftdown(withguard(lo.d), hi.e - lo.e)
    r0, c = carry(signed_sum(withguard(hi.d), low, a.s ⊻ b.s, round), U)
    neg = c < I(0)
    r1, s1 = anylane(neg) ? (pick(neg, carry(negated(r0), U)[1], r0), vifelse(neg, ~hi.s, hi.s)) : (r0, hi.s)
    over = c > I(0)
    r2 = pick(over, push_one(r1), r1)
    e2 = vifelse(over, hi.e + 1, hi.e)
    r3, e3, s3 = anylane(r2[D+1] == U(0)) ? cancelled(r2, e2, s1, a, b) : (r2, e2, s1)
    # A sum can be nonzero in the guard digit only after normalization, which moves it up, so the top digit is always kept.
    d = topdigits(r3, Val(D))
    r = Core{D,U,I}(round == 0 ? rounded(d, r3[1]) : d, e3, s3)
    return anylane(e3 > ELIM) ? canonical(r) : r
end
# A sum with a zero on top. A zero sum is positive unless both numbers are -0.
@inline function cancelled(r, e, s, a::Core{D,U}, b::Core{D,U}) where {D,U}
    d, e1, s1 = normalize_digits(r, e, s)
    return d, e1, vifelse((a.d[D] | b.d[D]) == U(0), a.s & b.s, s1)
end
# Inf and NaN with the digits and exponents they are stored with
@inline function canonical(a::Core{D,U,I}) where {D,U,I}
    nan = a.e > ENANLIM
    return pick(nan, nancore(typeof(a)), pick((a.e > ELIM) & !nan, infcore(typeof(a), a.s), a))
end
# The sign changes where s is -1
@inline flip_sign(a::Core{D,U,I}, s) where {D,U,I} = Core{D,U,I}(a.d, a.e, a.s ⊻ s)
@inline negcore(a::Core) = flip_sign(a, -1)

# Short numbers are inlined; for long ones a call costs little and keeps the compile time down.
inlined(D, ::Type{UInt64}) = D <= 7
inlined_product(D, U) = inlined(D, U) || (side_product(D) && D <= 12)
inlined(D, ::Type{VU}) = D <= 12
@inline mul(a::Core{D,U}, b::Core{D,U}, sq=Val(false)) where {D,U} = inlined_product(D, U) ? (@inline mulcore(a, b, sq)) : (@noinline mulcore(a, b, sq))
@inline square(a::Core) = mul(a, a, Val(true))
@inline add(a::Core{D,U}, b::Core{D,U}, round=0) where {D,U} = inlined(D, U) ? (@inline addcore(a, b, round)) : (@noinline addcore(a, b, round))
@inline sub(a::Core, b::Core) = add(a, negcore(b))

# ---- division and square root (Newton) --------------------------------------------------------------------------------------------
@inline resize(a::Core{D,U,I}, ::Val{H}) where {D,U,I,H} = Core{H,U,I}(topdigits(a.d, Val(H)), a.e, a.s)
@inline onecore(::Type{Core{D,U,I}}) where {D,U,I} = one_digit(Core{D,U,I}, 1)
# The integer n < 2^52
@inline one_digit(::Type{Core{D,U,I}}, n) where {D,U,I} = Core{D,U,I}(ntuple(k -> (@inline; U(k == D ? n : 0)), Val(D)), I(1), I(0))
@inline zerocore(::Type{Core{D,U,I}}) where {D,U,I} = Core{D,U,I}(zero_digits(U, Val(D)), I(EZERO), I(0))
@inline nancore(::Type{Core{D,U,I}}) where {D,U,I} = Core{D,U,I}(one_digit(Core{D,U,I}, 1).d, I(ENAN), I(0))
@inline infcore(::Type{Core{D,U,I}}, s=I(0)) where {D,U,I} = Core{D,U,I}(one_digit(Core{D,U,I}, 1).d, I(EINF), s)
# A value good to H digits has a relative error near B^(1-H), and a Newton step squares it.
step_digits(D) = cld(D + 1, 2)          # start of a step that ends with D digits
last_digits(D) = min(D, D ÷ 2 + 2)      # start of the last step, with one digit to spare so that exact results come out exact

# 1 <= v < 2^52 as two digits, value v * B^(e-1)
@inline function from_seed(v, e::I, s::I, ::Type{U}) where {U,I}
    v = max(v * (1 - 2.0^-52), 1.0)
    h = floor(v)
    return Core{2,U,I}((touint(U, (v - h) * 2.0^52), touint(U, h)), e, s)
end
@inline seed(a::Core{2}) = tofloat(a.d[2]) + tofloat(a.d[1]) * 2.0^-52

@inline recip(a::Core{2,U,I}) where {U,I} = from_seed(2.0^52 / seed(a), 1 - a.e, a.s, U)
@inline function recip(a::Core{D,U,I}) where {D,U,I}
    H = Val(step_digits(D))
    x = recip(resize(a, H))
    X = resize(x, Val(D))
    r = sub(onecore(typeof(a)), mul(a, X))
    return add(X, resize(mul(x, resize(r, H)), Val(D)))
end
# c - a*b with one more digit than the arguments have, since most of it cancels
@inline function residual(c::Core{D}, a::Core{D}, b::Core{D}, h::Val) where {D}
    v = Val(D + 1)
    return resize(sub(resize(c, v), mul(resize(a, v), resize(b, v))), h)
end
divcore(b::Core, a::Core) = divnewton(b, a)
function divnewton(b::Core{D,U,I}, a::Core{D,U,I}) where {D,U,I}
    H = Val(last_digits(D))
    x = recip(resize(a, H))
    q0 = resize(mul(resize(b, H), x), Val(D))
    q = add(q0, resize(mul(x, residual(b, a, q0, H)), Val(D)), Int64(1) << (BITS - 1))
    return anylane(special_quotient(b, a)) ? quotient(b, a, q) : q
end
@inline special_quotient(b::Core{D,U}, a::Core{D,U}) where {D,U} = (a.e > ELIM) | (b.e > ELIM) | (a.d[D] == U(0)) | (b.d[D] == U(0))
# b / a where one of them is zero, Inf or NaN; q elsewhere
@noinline function quotient(b::Core{D,U,I}, a::Core{D,U,I}, q) where {D,U,I}
    s = a.s ⊻ b.s
    zero_a, zero_b, inf_a, inf_b = a.d[D] == U(0), b.d[D] == U(0), a.e > ELIM, b.e > ELIM
    nan = (a.e > ENANLIM) | (b.e > ENANLIM) | (zero_a & zero_b) | (inf_a & inf_b)
    r = pick(zero_b | inf_a, flip_sign(zerocore(typeof(a)), s), q)
    return pick(nan, nancore(typeof(a)), pick(zero_a | inf_b, infcore(typeof(a), s), r))
end

@inline half_digits(d::NTuple{D,U}) where {D,U} = ntuple(k -> (@inline; (d[k] >> 1) | (k < D ? (d[min(k + 1, D)] & 1) << (BITS - 1) : U(0))), Val(D))
@inline function halve(a::Core{D,U,I}) where {D,U,I}
    d = half_digits(a.d)
    z = d[D] == U(0)
    low = (a.d[1] & 1) << (BITS - 1)
    d2 = ntuple(k -> (@inline; vifelse(z, k == 1 ? low : d[max(k - 1, 1)], d[k])), Val(D))
    return pick(a.e > ELIM, a, Core{D,U,I}(d2, vifelse(z & (a.d[D] != U(0)), a.e - 1, a.e), a.s))
end
@inline function rsqrt(a::Core{2,U,I}) where {U,I}
    m = seed(a)
    k = (a.e - 1) >> 1
    m = vifelse(((a.e - 1) & 1) != I(0), m * 2.0^52, m)
    return from_seed(2.0^52 / sqrt(m), -k, I(0), U)
end
@inline function rsqrt(a::Core{D,U,I}) where {D,U,I}
    H = Val(step_digits(D))
    y = rsqrt(resize(a, H))
    Y = resize(y, Val(D))
    r = sub(onecore(typeof(a)), mul(a, square(Y)))
    return add(Y, resize(halve(mul(y, resize(r, H))), Val(D)))
end
# Negative numbers give NaN.
sqrtcore(a::Core) = sqrtnewton(a)
function sqrtnewton(a::Core{D,U,I}) where {D,U,I}
    H = Val(last_digits(D))
    y = rsqrt(resize(a, H))
    r0 = resize(mul(resize(a, H), y), Val(D))
    r = add(r0, resize(halve(mul(y, residual(a, r0, r0, H))), Val(D)), Int64(1) << (BITS - 1))
    zer = a.d[D] == U(0)
    return pick((a.s != I(0)) & !zer, nancore(typeof(a)), pick(zer | (a.e > ELIM), a, r))
end
