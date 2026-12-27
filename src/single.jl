# Products and sums of single numbers with the digits of one number side by side in vectors. The results are the same, digit for digit, as
# those of kernels.jl. From these lengths on it is faster, also where the next step waits for the result, as in a sum of products. (A shorter
# product alone would be faster with IFMA, but not together with the sum after it.)
side_product(D) = AVX2 && D >= 10
side_sum(D) = AVX2 && D >= 14
vectors(D) = cld(D + 2, 8)

# The digits as P vectors, with `low` zeros below
@generated function side_digits(a::NTuple{D,UInt64}, ::Val{low}, ::Val{P}) where {D,low,P}
    digit(i) = 1 <= i <= D ? :(a[$i]) : :(UInt64(0))
    return Expr(:block, :(Base.@_inline_meta), Expr(:tuple, [:(VU(tuple($([digit(8(k - 1) + l - low) for l in 1:8]...)))) for k in 1:P]...))
end
@generated function from_side(t::NTuple{P,VU}, ::Val{D}) where {P,D}
    return quote
        Base.@_inline_meta
        r = Ref{NTuple{$(8P),UInt64}}()
        GC.@preserve r begin
            p = Ptr{UInt64}(pointer_from_objref(r))
            $([:(vstore(t[$k], p + $(64(k - 1)))) for k in 1:P]...)
            unsafe_load(Ptr{NTuple{D,UInt64}}(p))
        end
    end
end
# All digits l places down
@generated function lanes_down(t::NTuple{P,V}, ::Val{l}) where {P,V,l}
    get(k) = 1 <= k <= P ? :(t[$k]) : :(V(0))
    q, r = fldmod(l, 8)
    perm = Val(ntuple(i -> i - 1 + r, 8))
    part(k) = r == 0 ? get(k + q) : :(shufflevector($(get(k + q)), $(get(k + q + 1)), $perm))
    return Expr(:block, :(Base.@_inline_meta), Expr(:tuple, [part(k) for k in 1:P]...))
end
# n places down, 0 <= n < 8P
@generated function lanes_down(t::NTuple{P,VU}, n::Int64) where {P}
    q = :(Base.@_inline_meta; t0 = t)
    top = ndigits(8P - 1; base=2) - 1
    for j in top:-1:0
        push!(q.args, :(u = lanes_down($(Symbol(:t, top - j)), Val($(2^j))); m = Vec{8,Bool}(n & $(2^j) != 0)),
              :($(Symbol(:t, top - j + 1)) = $(Expr(:tuple, [:(vifelse(m, u[$k], $(Symbol(:t, top - j))[$k])) for k in 1:P]...))))
    end
    return q
end

# One bit for each digit, and back
@generated function digit_bits(f::F, t::NTuple{P,Vec}) where {F,P}
    return Expr(:block, :(Base.@_inline_meta), foldl((a, b) -> :($a | $b), [:((bitmask(f(t[$k])) % UInt64) << $(8(k - 1))) for k in 1:P]))
end
@inline ones_at(m::UInt64, k) = vifelse((VU((m >> (8(k - 1))) & 0xff) & VU((1, 2, 4, 8, 16, 32, 64, 128))) != VU(0), VU(1), VU(0))
# Carries: g has the digits that give one, p those that pass one on. An addition of the two integers finds where they arrive.
@inline arrivals(g, p) = ((g << 1) + p) ⊻ p
@inline function pass_carries(t::NTuple{P,VU}) where {P}
    g = digit_bits(v -> (@inline; v > VU(MASK)), t)
    g == 0 && return t
    m = arrivals(g, digit_bits(v -> (@inline; v == VU(MASK)), t))
    return ntuple(k -> (@inline; (t[k] + ones_at(m, k)) & MASK), Val(P))
end
# As `rounded` in kernels.jl
@inline function rounded(t::NTuple{P,VU}, below::UInt64) where {P}
    return (min(t[1] + VU((below >> (BITS - 1), 0, 0, 0, 0, 0, 0, 0)), VU(MASK)), Base.tail(t)...)
end

# ---- multiplication -------------------------------------------------------------------------------------------------------------
# Low and high parts of the columns D-3 ... 2D-2 of the product
@generated function side_columns(a::NTuple{D,UInt64}, b::NTuple{D,UInt64}) where {D}
    P = vectors(D)
    B = cld(D, 8)
    chains = D >= 8 ? 2 : 1                          # sums kept apart, so that an addition does not wait for the last one
    sums = [Symbol(n, v, :_, c) for n in (:l, :h), v in 0:P-1, c in 0:chains-1]
    q = quote
        Base.@_inline_meta
        y = side_digits(b, Val(0), Val($B))
    end
    IFMA || push!(q.args, :(y = each(tofloat, y)))
    append!(q.args, [:($s = $(IFMA ? :VU : :VI)(0)) for s in sums])
    get(k) = 1 <= k <= B ? :(y[$k]) : IFMA ? :(VU(0)) : :(VF(0))
    for n in -7:D-1                                  # y_n: b from digit n on
        k, r = fldmod(n, 8)
        push!(q.args, :($(Symbol(:y, n + 7)) = $(r == 0 ? get(k + 1) : :(shufflevector($(get(k + 1)), $(get(k + 2)), $(Val(ntuple(i -> i - 1 + r, 8))))))))
    end
    terms = zeros(Int, P)
    for i in 0:D-1
        push!(q.args, IFMA ? :(x = VU(a[$(i + 1)])) : :(x = VF(tofloat(a[$(i + 1)]))))
        for v in 0:P-1
            n = D - 3 - i + 8v
            -7 <= n <= D - 1 || continue
            l, h, z = Symbol(:l, v, :_, i % chains), Symbol(:h, v, :_, i % chains), Symbol(:y, n + 7)
            terms[v+1] += 1
            if IFMA
                push!(q.args, :($l = madd_low($l, x, $z)), :($h = madd_high($h, x, $z)))
            else
                push!(q.args, :(u = fma(x, $z, VF(HI))), :($h += reinterpret(VI, u)), :($l += reinterpret(VI, fma(x, $z, (HI - u) + LO))))
            end
        end
    end
    total(n, v) = foldl((s, t) -> :($s + $t), [Symbol(n, v, :_, c) for c in 0:chains-1])
    part(n, v, bias) = IFMA ? total(n, v) : :(reinterpret(VU, $(total(n, v)) - $(terms[v+1] * reinterpret(Int64, bias))))
    push!(q.args, :(($(Expr(:tuple, [part(:l, v, LO) for v in 0:P-1]...)), $(Expr(:tuple, [part(:h, v, HI) for v in 0:P-1]...)))))
    return q
end
# Added to every column, so that none is negative; the carry it makes is taken off again in the next one
const COLUMN_BIAS = (UInt64(1) << 57) - (UInt64(1) << 5)
@inline function mulside(a::Core1{D}, b::Core1{D}) where {D}
    P = Val(vectors(D))
    l, h = side_columns(a.d, b.d)
    l1 = lanes_down(l, Val(1))
    first_ = VU((UInt64(1) << (BITS - 1) + UInt64(1) << 5, 0, 0, 0, 0, 0, 0, 0))                 # half a unit, as in muldigits
    t = ntuple(k -> (@inline; k == 1 ? l1[k] + h[k] + COLUMN_BIAS + first_ : l1[k] + h[k] + COLUMN_BIAS), P)
    c = lanes_down((VU(0), ntuple(k -> (@inline; t[k] >> BITS), P)...), Val(7))
    r = pass_carries(ntuple(k -> (@inline; (t[k] & MASK) + c[k]), P))
    z = r[(D+1)÷8+1][(D+1)%8+1] == 0
    r1, r2, m = lanes_down(r, Val(1)), lanes_down(r, Val(2)), Vec{8,Bool}(z)
    d = from_side(rounded(ntuple(k -> (@inline; vifelse(m, r1[k], r2[k])), P), z ? UInt64(0) : r[1][2]), Val(D))
    e = a.e + b.e - z
    s = a.s ⊻ b.s
    zer = d[D] == 0
    e > ELIM && return canonical(Core1{D}(d, zer ? ENAN : e, s))
    return Core1{D}(d, zer ? EZERO : e, s)
end

# ---- addition -------------------------------------------------------------------------------------------------------------------
# Without branches on the signs and on which number is larger, since these are often random.
@inline function addside(a::Core1{D}, b::Core1{D}) where {D}
    P = Val(vectors(D))
    sw = a.e < b.e
    ha, lb = ntuple(k -> (@inline; ifelse(sw, b.d[k], a.d[k])), Val(D)), ntuple(k -> (@inline; ifelse(sw, a.d[k], b.d[k])), Val(D))
    e, s = ifelse(sw, b.e, a.e), ifelse(sw, b.s, a.s)
    e > ELIM && return addplain(a, b)
    n = min(e - ifelse(sw, a.e, b.e), D + 1)
    x = side_digits(ha, Val(1), P)                                                               # digit 1 is the guard digit
    y = lanes_down(side_digits(lb, Val(1), P), n)
    o = a.s ⊻ b.s                                                                                # -1: a difference
    ov = VI(o)
    t0 = ntuple(k -> (@inline; reinterpret(VI, x[k]) + ((reinterpret(VI, y[k]) ⊻ ov) - ov)), P)
    # The sign of a difference is that of its highest digit that is not zero.
    n0 = digit_bits(v -> (@inline; v != VI(0)), t0)
    n0 == 0 && return o == 0 ? Core1{D}(zerocore(typeof(a)).d, EZERO, s) : zerocore(typeof(a))
    neg = ((digit_bits(v -> (@inline; v < VI(0)), t0) >> (63 - leading_zeros(n0))) & 1) % Int64  # 1: b is larger
    nv = VI(-neg)
    t = ntuple(k -> (@inline; (t0[k] ⊻ nv) - nv), P)
    # Carries of a sum or borrows of a difference
    top = VI(ifelse(o == 0, MASK % Int64, 0))
    g = ifelse(o == 0, digit_bits(v -> (@inline; v > VI(MASK % Int64)), t), digit_bits(v -> (@inline; v < VI(0)), t))
    m = arrivals(g, digit_bits(v -> (@inline; v == top), t))
    r = ntuple(k -> (@inline; reinterpret(VU, t[k] + ((reinterpret(VI, ones_at(m, k)) ⊻ ov) - ov)) & MASK), P)
    h = 63 - leading_zeros(digit_bits(v -> (@inline; v != VU(0)), r))                            # the top digit: D, or D + 1 after a carry
    s1 = s ⊻ -neg
    if h >= D
        over = h > D
        mv = Vec{8,Bool}(over)
        r1, r2 = lanes_down(r, Val(1)), lanes_down(r, Val(2))
        d = from_side(rounded(ntuple(k -> (@inline; vifelse(mv, r2[k], r1[k])), P), ifelse(over, r[1][2], r[1][1])), Val(D))
        c = Core1{D}(d, e + over, s1)
        return c.e > ELIM ? canonical(c) : c
    end
    up = lanes_down((ntuple(_ -> VU(0), P)..., r...), 8vectors(D) + h - D + 1)
    return Core1{D}(from_side(ntuple(k -> (@inline; up[k]), P), Val(D)), e - (D - h), s1)
end
