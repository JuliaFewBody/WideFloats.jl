# Division and square root of single numbers, digit by digit from the top. Each column is summed in 128-bit integers once, so the
# whole costs about one multiplication; the Newton iteration in kernels.jl needs several and pays only for eight numbers at a time.
#
# Quotient digits are signed and only nearly right: the remainder is exact, so the next digits make up for the error of the last.

# Remainder w (128 bits) times 1/x as an integer; an error of a few units is allowed
@inline digit_estimate(w::Int128, xinv::Float64) = unsafe_trunc(Int64, Float64((w >> 48) % Int64) * (2.0^48 * xinv))
# 2^126 / x for x >= 2^63, a few units off at most, and with it w / x rounded to nearest, for an x 2^12 whose inverse is known: an error
# of about 2^-10 without a conversion to Float64 in each step
@inline function integer_reciprocal(x::UInt64)
    y = 1 / Float64(x)
    i = unsafe_trunc(UInt64, min(2.0^126 * y, 2.0^63))
    r = (Int128(1) << 126) - reinterpret(Int128, widemul(x, i))
    return min(i + (unsafe_trunc(Int64, Float64((r >> 16) % Int64) * (2.0^16 * y)) % UInt64), UInt64(typemax(Int64))) % Int64
end
@inline quotient_digit(w::Int128, xinv::Int64) = ((widemul((w >> 41) % Int64, xinv) >> 64) % Int64 + 256) >> 9
# Digit k of d 2^sh
@inline shifted_digit(d::NTuple{D,U}, k, sh) where {D,U} = shift_left(k <= D ? d[min(k, D)] : U(0), k > 1 ? d[max(k - 1, 1)] : U(0), sh)

# Signed digits q (highest first) times 2^-t -> D digits, rounded to nearest. The digit q[1] may turn out to be 0; then the
# result starts at q[2] and `moved` is true.
@generated function collect_digits(q::NTuple{L,Int64}, t::Int, ::Val{D}) where {L,D}
    x = quote
        Base.@_inline_meta
        c = Int64(0)
    end
    for k in L:-1:1
        push!(x.args, :(c += q[$k]; $(Symbol(:r, k)) = reinterpret(UInt64, c) & MASK; c = c >> BITS))
    end
    push!(x.args, :(moved = r1 >> t == 0))
    at(k) = 1 <= k <= L ? Symbol(:r, k) : :(UInt64(0))
    low(k) = :(($(at(k)) >> t) | ($(at(k - 1)) << (BITS - t)) & MASK)
    push!(x.args, :(c = ifelse(moved, $(low(D + 2)), $(low(D + 1))) >> (BITS - 1)))        # the digit below the result
    for k in D:-1:1
        push!(x.args, :(c += ifelse(moved, $(low(k + 1)), $(low(k))); $(Symbol(:d, k)) = c & MASK; c >>= BITS))
    end
    push!(x.args, :((($([Symbol(:d, k) for k in D:-1:2]...), d1 | c), moved, c)))
    return x
end

@generated function longdivision(b::NTuple{D,UInt64}, a::NTuple{D,UInt64}) where {D}
    L = D + 2                       # digits of weight B^0 ... B^(-D-1); b/a < B
    q = quote
        Base.@_inline_meta
        sh = leading_zeros(a[$D]) - $(64 - BITS)                       # makes the top bit of a's top digit 1
    end
    for k in 1:D
        push!(q.args, :($(Symbol(:a, D - k)) = reinterpret(Int64, shifted_digit(a, $k, sh)); $(Symbol(:b, D - k + 1)) = reinterpret(Int64, shifted_digit(b, $k, sh))))
    end
    push!(q.args, :(b0 = reinterpret(Int64, shifted_digit(b, $(D + 1), sh))))
    push!(q.args, :(xinv = integer_reciprocal((a0 % UInt64) << 12 | (a1 % UInt64) >> 40)))
    push!(q.args, :(w = Int128(b0) << BITS + b1))
    for k in 1:L                    # w: what is left at the weight of digit k; v: the next column without q[k]
        qk = Symbol(:q, k)
        push!(q.args, :(v = Int128($(k + 1 <= D ? Symbol(:b, k + 1) : 0))))
        for i in max(1, k + 1 - (D - 1)):k-1
            push!(q.args, :(v -= widemul($(Symbol(:q, i)), $(Symbol(:a, k + 1 - i)))))
        end
        push!(q.args, :($qk = quotient_digit(w + (v >> BITS), xinv)))
        k < L && push!(q.args, :(w = (w - widemul($qk, a0)) << BITS + v - widemul($qk, a1)))
    end
    push!(q.args, :(collect_digits($(Expr(:tuple, [Symbol(:q, k) for k in 1:L]...)), 0, Val(D))))
    return q
end
function divcore(b::Core1{D}, a::Core1{D}) where {D}
    special_quotient(b, a) && return quotient(b, a, a)
    b.d[D] == 0 && return b
    d, moved, c = longdivision(b.d, a.d)
    return Core1{D}(d, b.e - a.e + !moved + (c % Int64), a.s ⊻ b.s)
end

@generated function longsqrt(a::NTuple{D,UInt64}, odd::Bool) where {D}
    L = D + 2
    q = quote
        Base.@_inline_meta
        sh = (leading_zeros(a[$D]) - $(64 - BITS)) & ~1                # even; the root is then at least 2^51
        t = sh >> 1 + ifelse(odd, 0, $(BITS ÷ 2))
    end
    for k in 1:D
        push!(q.args, :($(Symbol(:a, D - k)) = reinterpret(Int64, shifted_digit(a, $k, sh))))
    end
    push!(q.args, :(f = sqrt(Float64(a0) * 2.0^52 + Float64(a1)); q1 = min(unsafe_trunc(Int64, f), $(Int64(MASK)))))
    push!(q.args, :(w = (Int128(a0) << BITS + a1 - widemul(q1, q1)) << BITS + $(D > 2 ? :a2 : 0); xinv = 0.5 / f))
    for k in 2:L                    # as in the division, with divisor 2 sqrt(a)
        qk = Symbol(:q, k)
        push!(q.args, :(v = Int128(0)))
        for i in 3:k-1              # q[i] * q[j] with i + j = k + 2: weight of the next column
            j = k + 2 - i
            i < j && push!(q.args, :(v += widemul($(Symbol(:q, i)), $(Symbol(:q, j)))))
        end
        push!(q.args, :(v = Int128($(k + 1 <= D - 1 ? Symbol(:a, k + 1) : 0)) - v << 1))
        iseven(k) && k > 2 && push!(q.args, :(v -= widemul($(Symbol(:q, k ÷ 2 + 1)), $(Symbol(:q, k ÷ 2 + 1)))))
        push!(q.args, :($qk = digit_estimate(w + (v >> BITS), xinv)))
        if k < L
            push!(q.args, :(w = (w - widemul($qk, q1) << 1) << BITS + v - $(k == 2 ? :(widemul(q2, q2)) : :(widemul($qk, q2) << 1))))
        end
    end
    push!(q.args, :(collect_digits($(Expr(:tuple, [Symbol(:q, k) for k in 1:L]...)), t, Val(D))))
    return q
end
function sqrtcore(a::Core1{D}) where {D}
    (a.d[D] == 0 || (a.e > ELIM && a.s == 0)) && return a
    a.s != 0 && return nancore(Core1{D})
    a.d[D] == 0 && return a
    d, moved, c = longsqrt(a.d, isodd(a.e - 1))
    return Core1{D}(d, (a.e - 1) >> 1 + 1 - moved + (c % Int64), 0)
end
