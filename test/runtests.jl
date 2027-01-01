using WideFloats
using LinearAlgebra
using MultiFloats
using Printf
using Random
using Test

const ALL = (WideFloat{3}, WideFloat{4}, WideFloat{5}, Wide256, WideFloat{7}, WideFloat{8}, Wide512, WideFloat{12}, Wide1024)
# `Pkg.test(test_args=["6", "11"])` tests only these numbers of digits
const TYPES = isempty(ARGS) ? ALL : Tuple(WideFloat{parse(Int, a)} for a in ARGS)
digits_of(::Type{WideFloat{D}}) where {D} = D
exact(x::WideFloat{D}) where {D} = BigFloat(x; precision=52D)

# Random numbers, many of them with digits 0 or 2^52 - 1 and with nearly equal or very different exponents
function sample(rng, T)
    D = digits_of(T)
    kind = rand(rng, 1:4)
    d = [kind == 1 ? rand(rng, UInt64) >> 12 : rand(rng, (UInt64(0), UInt64(1), UInt64(2)^52 - 1, UInt64(2)^51, rand(rng, UInt64) >> 12)) for _ in 1:D]
    d[D] = max(d[D], 1)
    e = rand(rng, (0, 1, rand(rng, -D-2:D+2), rand(rng, -1000:1000)))
    return T(WideFloats.Core1{D}(Tuple(d), e, rand(rng, (0, -1))))
end
near(rng, x::T) where {T} = rand(rng, Bool) ? T(exact(x) * (1 + big(2.0)^-rand(rng, 1:52digits_of(T)))) : -x
valid(x::WideFloat{D}) where {D} = isnan(x) || isinf(x) || (iszero(x) ? x.c.e == WideFloats.EZERO : x.c.d[D] != 0 && all(<(UInt64(2)^52), x.c.d))
ulps(x::T, y::BigFloat) where {T} = iszero(y) ? (iszero(x) ? 0.0 : Inf) : Float64(abs((exact(x) - y) / y) / big(2.0)^(-52 * (digits_of(T) - 1)))

@testset "one number: $T" for T in TYPES
    rng = MersenneTwister(1)
    setprecision(BigFloat, 8 * 52 * digits_of(T)) do
        worst = Dict(op => 0.0 for op in (+, -, *, /, sqrt))
        ok = true
        for i in 1:3000
            a = sample(rng, T)
            b = i % 3 == 0 ? near(rng, a) : sample(rng, T)
            for op in (+, -, *, /)
                r = op(a, b)
                ok &= valid(r)
                worst[op] = max(worst[op], ulps(r, op(exact(a), exact(b))))
            end
            r = sqrt(abs(a))
            ok &= valid(r)
            worst[sqrt] = max(worst[sqrt], ulps(r, sqrt(exact(abs(a)))))
            ok &= (a < b) == (exact(a) < exact(b)) && (a == b) == (exact(a) == exact(b)) && isless(a, b) == isless(exact(a), exact(b))
            ok &= iszero(a - a) && a + zero(T) == a && a * one(T) == a && T(exact(a)) == a
        end
        @test ok
        println(rpad(T, 14), " largest error in units of eps: ", join(("$op $(round(worst[op]; digits=2))" for op in (+, -, *, /, sqrt)), ", "))
        @test worst[+] <= 1 && worst[-] <= 1 && worst[*] <= 1.01 && worst[/] <= 0.501 && worst[sqrt] <= 0.501
    end
end

@testset "special values: $T" for T in TYPES
    n = T(NaN)
    x = T(3)
    for op in (+, -, *, /), (a, b) in ((n, x), (x, n), (n, n), (n, zero(T)), (zero(T), n))
        @test isnan(op(a, b))
    end
    @test isinf(x / zero(T)) && isnan(zero(T) / zero(T)) && isinf(T(Inf)) && isnan(sqrt(n)) && isnan(n^50)
    @test iszero(zero(T) * x) && iszero(zero(T) / x) && iszero(sqrt(zero(T))) && signbit(-zero(T)) && zero(T) - x == -x
    @test !(n == n) && !(n < x) && isequal(n, n) && isless(x, n)
    @test_throws DomainError sqrt(-x)
    # exact results come out exact
    @test all(T(a * b) / T(b) == T(a) for a in 1:40, b in 1:40)
    @test all(sqrt(T(a)^2) == T(a) for a in 1:300)
    @test one(T) - (one(T) - eps(T)) == eps(T)
    @test one(T) + eps(T) > one(T)
end

@testset "conversions: $T" for T in TYPES
    rng = MersenneTwister(2)
    for x in (0.0, 1.0, -1.5, 0.1, 5.0e-324, floatmax(Float64), 2.0^52, -2.0^-52, typemax(Int64), typemin(Int64), typemax(UInt64), -7, big(3)^70, true)
        @test T(x) == T(BigFloat(x; precision=200))
        @test x isa Float64 ? Float64(T(x)) === x : true
    end
    # Float64(x) is correctly rounded
    @test all(1:3000) do _
        a = sample(rng, T)
        Float64(a) === Float64(exact(a))
    end
    # to and from BigFloat of any precision, compared with whole numbers
    D = digits_of(T)
    @test setprecision(BigFloat, 4000) do
        all(1:3000) do _
            a = sample(rng, T)
            n = sum(big(a.c.d[k]) << (52 * (k - 1)) for k in 1:D) * (signbit(a) ? -1 : 1)
            p = rand(rng, (2, 53, 64, 52D, rand(rng, 1:1300)))
            m = rand(rng, (RoundNearest, RoundUp, RoundDown, RoundToZero))
            x = BigFloat(a, m; precision=p)
            exact(a) == ldexp(BigFloat(n; precision=52D), 52 * (a.c.e - D)) && x == BigFloat(exact(a), m; precision=p) && precision(x) == p &&
                abs(exact(T(x)) - x) <= abs(x) * big(2.0)^-(52D - 51) && (p > 52 * (D - 1) || exact(T(x)) == x)
        end
    end
    @test T("0.1") == T(big"1" / 10) || abs(T("0.1") - T(1) / 10) <= eps(T)
    @test Int(T(-12)) == -12 && round(Int, T(2.6)) == 3 && floor(T(-2.5)) == -3 && trunc(Int, T(2.6)) == 2
    @test T(1 // 3) * 3 ≈ 1 && T(π) ≈ BigFloat(π)
    @test ldexp(T(3), 200) == T(3) * T(big(2)^200) && all(ldexp(T(3), -k) == T(3) / T(big(2)^k) for k in 1:120) && exponent(T(0.75)) == -1 && exponent(T(2)^60) == 60
    @test T(2)^-58 == ldexp(one(T), -58) && T(3)^0 == 1 && (k = -3; T(2)^k == 0.125) && T(3)^5 == 243
    @test T(2) + 1 isa T && 0.5 * T(2) == 1 && T(2) * big"1.0" isa BigFloat && hash(T(3)) == hash(3)
    @test parse(T, string(T(2) / 3)) == T(string(T(2) / 3)) && abs(parse(T, string(T(2) / 3)) - T(2) / 3) <= eps(T)
end
@test widefloat(212) == widefloat(256) == Wide256 && widefloat(512) == Wide512 && widefloat(1024) == Wide1024
@test Wide512(Wide256(3) / 7) == Wide256(3) / 7 && isbitstype(Wide512)

@testset "eight at a time agrees with one at a time: $T" for T in TYPES
    rng = MersenneTwister(3)
    n = 403
    a = [sample(rng, T) for _ in 1:n]
    b = [i % 5 == 0 ? near(rng, a[i]) : i % 17 == 0 ? zero(T) : i % 23 == 0 ? T(NaN) : sample(rng, T) for i in 1:n]
    A, B = WideVector(a), WideVector(b)
    same(x, y) = all(isequal.(x, y))
    @test same(A, a) && length(similar(A)) == n
    y = similar(A)
    for f in (+, -, *, (x, y) -> x + 3 * y, (x, y) -> abs(x) - y)
        @test same(batchmap!(f, y, A, B), f.(a, b))
    end
    # Division and square root use another method than for one number, so they are checked against the exact values.
    setprecision(BigFloat, 8 * 52 * digits_of(T)) do
        batchmap!(/, y, A, B)
        @test all(isfinite(r) && !iszero(q) ? ulps(r, exact(p) / exact(q)) <= 1 : isequal(r, p / q) for (r, p, q) in zip(y, a, b))
        batchmap!(x -> sqrt(abs(x)), y, A)
        @test all(ulps(r, sqrt(exact(abs(p)))) <= 1 for (r, p) in zip(y, a))
    end
    @test all(isnan(r) == (x < 0) for (r, x) in zip(batchmap!(sqrt, y, A), a))
    @test_throws DimensionMismatch batchmap!(-, y, WideVector{digits_of(T)}(undef, 3))
end

@testset "exp and log: $T" for T in TYPES
    rng = MersenneTwister(5)
    D = digits_of(T)
    setprecision(BigFloat, 52D + 200) do
        r() = rand(rng, BigFloat) - 0.5
        tiny(n) = big(2.0)^-rand(rng, 0:n)
        # ordinary, large, tiny arguments, neighbours of multiples of log(2) and of 1, whole numbers
        x = T.(vcat([[2r(), 1400r(), r() * tiny(60D), r() * big(2.0)^rand(rng, 0:43), log(big(2)) * rand(rng, -100:100) + r() * tiny(300), big(rand(rng, -20:20))] for _ in 1:300]...))
        y = T.(vcat([[2abs(r()), 1 + r() * tiny(50D), abs(r()) * big(2.0)^rand(rng, -5000:5000), big(2.0)^rand(rng, -100:100) * (1 + r() * tiny(200)), 1 + r() / 8, big(rand(rng, 1:200))] for _ in 1:300]...))
        worst(f, v, w) = maximum(ulps(p, f(exact(q))) for (p, q) in zip(w, v))
        e1, l1 = worst(exp, x, exp.(x)), worst(log, y, log.(y))
        println(rpad(T, 14), " largest error in units of eps: exp $(round(e1; digits=2)), log $(round(l1; digits=2))")
        @test e1 <= 0.6 && l1 <= 2
        X, Y = WideVector(x), WideVector(y)
        @test batchmap!(exp, similar(X), X) == exp.(x)
        @test worst(log, y, batchmap!(log, similar(Y), Y)) <= 2
    end
    @test exp(zero(T)) == 1 && iszero(log(one(T))) && isnan(exp(T(NaN))) && isnan(log(T(NaN)))
    @test exp(T(1.0e14)) == Inf && iszero(exp(T(-1.0e14))) && exp(T(2)^1000) == Inf && iszero(exp(-T(2)^1000))
    @test log(zero(T)) == -Inf && isnan(log(WideVec(-one(T)))[1])
    @test_throws DomainError log(-one(T))
end

@testset "sin, cos, tan and powers: $T" for T in TYPES
    rng = MersenneTwister(6)
    D = digits_of(T)
    setprecision(BigFloat, 2 * 52D + 400) do
        r() = rand(rng, BigFloat) - 0.5
        tiny(n) = big(2.0)^-rand(rng, 0:n)
        halfpi = big(pi) / 2
        # ordinary, tiny and large arguments, neighbours of multiples of pi/2 up to the closest possible, large multiples
        x = T.(vcat([[2r(), 200r(), r() * tiny(60D), r() * big(2.0)^rand(rng, 0:49), halfpi * rand(rng, -9:9) + r() * tiny(60D), halfpi * rand(rng, -300:300) * big(2)^rand(rng, 0:39)] for _ in 1:200]...))
        append!(x, T.([big(2.0)^50, 3 * big(2.0)^80, -big(10.0)^50]))                                    # computed with BigFloat
        y = T.(vcat([[10abs(r()), abs(r()) * big(2.0)^rand(rng, -200:200), 1 + r() * tiny(40D)] for _ in 1:200]...))
        z = T.([(6r(), big(0.5), 2000r(), big(rand(rng, -9:9)), big(1) / 3, r() / 100)[mod1(i, 6)] for i in eachindex(y)])
        worst(w, exact_values) = maximum(ulps(p, q) for (p, q) in zip(w, exact_values))
        sc = sincos.(exact.(x))
        errors = (sin=worst(sin.(x), first.(sc)), cos=worst(cos.(x), last.(sc)), tan=worst(tan.(x), first.(sc) ./ last.(sc)), pow=worst(y .^ z, exact.(y) .^ exact.(z)))
        println(rpad(T, 14), " largest error in units of eps: ", join(("$k $(round(v; digits=2))" for (k, v) in pairs(errors)), ", "))
        @test errors.sin <= 1 && errors.cos <= 1 && errors.tan <= 1.5 && errors.pow <= 0.6
        X, Y, Z = WideVector(x), WideVector(y), WideVector(z)
        @test batchmap!(sin, similar(X), X) == sin.(x) && batchmap!(cos, similar(X), X) == cos.(x)
        @test worst(batchmap!(tan, similar(X), X), first.(sc) ./ last.(sc)) <= 2
        @test worst(batchmap!(^, similar(Y), Y, Z), exact.(y) .^ exact.(z)) <= 0.6
    end
    o, x = zero(T), T(2)
    @test iszero(sin(o)) && cos(o) == 1 && iszero(tan(o)) && all(isnan, sincos(T(NaN))) && all(isnan, sincos(x^53000))
    @test x^0.5 == sqrt(x) && T(4)^0.5 == 2 && T(1024)^T(-0.5) == T(1) / 32 && (-x)^T(3) == -8 && (-x)^T(-2) == 0.25 && 2^x == 4 && abs(x^(1 // 3) * x^(2 // 3) - 2) <= 4eps(T)
    @test o^x == 0 && o^o == 1 && o^-x == Inf && isnan(T(NaN)^x) && isnan(x^T(NaN)) && x^T(1.0e14) == Inf && iszero(x^T(-1.0e14))
    @test_throws DomainError (-x)^0.5
    @test isnan(sqrt(-T(NaN))) && isnan(log(-T(NaN))) && isnan((-T(NaN))^0.5)          # NaN with a sign
    v = WideVec(x)
    @test (v^2)[1] == 4 && (v^-1)[8] == 0.5 && (n = 0; (v^n)[1] == 1) && (v^0.5)[1] == x^0.5 && (2^v)[1] == 4 && (v^(1 // 2))[1] == x^0.5
    @test isnan((WideVec(-x)^0.5)[1]) && (WideVec(-x)^3.0)[1] == -8
end

@testset "inverse, hyperbolic and other functions: $T" for T in TYPES
    rng = MersenneTwister(7)
    D = digits_of(T)
    setprecision(BigFloat, 3 * 52D + 400) do
        r() = rand(rng, BigFloat) - 0.5
        tiny(n) = big(2.0)^-rand(rng, 0:n)
        many(f, n=60) = T.(vcat([f() for _ in 1:n]...))
        any_size = many(() -> [2r(), 60r(), r() * tiny(60D), r() * big(2.0)^-rand(rng, 28:36), big(rand(rng, -9:9))])
        positive = abs.(many(() -> [20r(), 1 + r() * tiny(50D), r() * big(2.0)^rand(rng, -3000:3000)]))
        inside = many(() -> [2r(), r() * tiny(60D), 1 - abs(r()) * tiny(50D), abs(r()) * tiny(50D) - 1])            # [-1, 1]
        inside = filter(x -> abs(x) < 1, inside)
        huge = many(() -> [r() * big(2.0)^rand(rng, 1:3000)])
        worst(w, v) = maximum(ulps(p, q) for (p, q) in zip(w, v))
        report = String[]
        for (f, x) in ((expm1, any_size), (log1p, vcat(positive, inside)), (log2, positive), (log10, positive), (cbrt, vcat(any_size, huge)), (exp2, any_size), (exp10, any_size),
            (sinh, any_size), (cosh, any_size), (tanh, vcat(any_size, huge)), (asinh, vcat(any_size, huge)), (acosh, filter(>=(1), positive)), (atanh, inside),
            (atan, vcat(any_size, huge)), (asin, inside), (acos, inside))
            y = f.(exact.(x))
            e1, e8 = worst(f.(x), y), worst(batchmap!(f, similar(WideVector(x)), WideVector(x)), y)
            push!(report, "$f $(round(max(e1, e8); digits=2))")
            @test max(e1, e8) <= 0.6
        end
        x, y = vcat(any_size, huge), shuffle(rng, vcat(any_size, huge))
        for (f, bound) in ((atan, 0.6), (hypot, 3))
            z = f.(exact.(x), exact.(y))
            e = max(worst(f.(x, y), z), worst(batchmap!(f, similar(WideVector(x)), WideVector(x), WideVector(y)), z))
            push!(report, "$f(x, y) $(round(e; digits=2))")
            @test e <= bound
        end
        println(rpad(T, 14), " largest error in units of eps: ", join(report, ", "))
        b = filter(!iszero, y)
        @test all(rem(p, q) == T(rem(exact(p), exact(q))) for (p, q) in zip(x, b) if iszero(p) || abs(exponent(p) - exponent(q)) < 100)
    end
    o, x, n = zero(T), T(2), T(NaN)
    @test all(iszero(f(o)) for f in (expm1, log1p, cbrt, sinh, tanh, asinh, atanh, atan, asin)) && cosh(o) == 1 && iszero(acosh(one(T))) && iszero(acos(one(T)))
    @test all(isnan(f(n)) && isnan(f(WideVec(n))[1]) for f in (expm1, log1p, log2, log10, cbrt, exp2, exp10, sinh, cosh, tanh, asinh, acosh, atanh, atan, asin, acos))
    @test all(log2(x^k) == k for k in -9:9) && all(log10(T(10)^k) == k for k in 0:9) && all(cbrt(T(k)^3) == k for k in -9:9) && all(cbrt(T(2)^(3k)) == T(2)^k for k in -99:99)
    @test all(log2(T(2)^k) == k for k in -999:7:999) && all((T(k)^2)^0.5 == k && (T(k)^-2)^-0.5 == k for k in 1:99) && all((T(2)^4k)^0.25 == T(2)^k for k in -99:99) && atanh(tanh(o)) == 0
    @test atan(o, x) == 0 && atan(o, o) == 0 && atan(x, o) == acos(o) && atan(o, -x) == acos(-one(T)) && atan(-x, o) == asin(-one(T)) && abs(4atan(one(T)) - T(π)) <= eps(T(π))
    @test tanh(T(2)^3000) == 1 && tanh(-T(2)^3000) == -1 && expm1(-T(2)^3000) == -1 && sinh(T(2)^3000) == Inf
    for (f, v) in ((log1p, -x), (log2, -x), (log10, -x), (acosh, o), (acosh, -T(2)^500), (atanh, x), (asin, x), (acos, -x))
        @test_throws DomainError f(v)
        @test isnan(f(WideVec(v))[1])
    end
end

@testset "neighbours, remainders, random and complex numbers: $T" for T in TYPES
    x = T(2) / 3
    @test all(prevfloat(v) < v < nextfloat(v) && nextfloat(prevfloat(v)) == v == prevfloat(nextfloat(v)) for v in (x, -x, one(T), -one(T), T(2)^52, T(2)^-52, T(floatmax(Float64))))
    @test nextfloat(one(T)) == 1 + eps(T) && nextfloat(x, 3) == nextfloat(nextfloat(nextfloat(x))) && prevfloat(zero(T)) < 0 < nextfloat(zero(T))
    @test all(((m, e) = frexp(v); 0.5 <= abs(m) < 1 && ldexp(m, e) == v && 1 <= abs(significand(v)) < 2) for v in (x, -x, one(T), T(1000), T(2)^-300))
    @test mod(-T(7), T(3)) == 2 && rem(-T(7), T(3)) == -1 && fld(-T(7), T(3)) == -3 && mod(x, 1) == x && rem(T(2)^10_000_000, T(7)) == powermod(2, 10_000_000, 7) && isnan(mod(x, 0)) && modf(T(-2.5)) == (-0.5, -2)
    r = rand(MersenneTwister(1), T, 1000)
    @test all(valid, r) && all(v -> 0 <= v < 1, r) && abs(sum(r) / 1000 - 0.5) < 0.05 && rand(T) isa T
    z = complex(-x, x / 7)
    @test abs(sqrt(z)^2 - z) < 8eps(T) && abs(exp(log(z)) - z) < 16eps(T) && abs(sin(z)^2 + cos(z)^2 - 1) < 32eps(T) && abs(sqrt(complex(-x)) - im * sqrt(x)) < 2eps(T)
end

@testset "comparisons of eight: $T" for T in TYPES
    rng = MersenneTwister(8)
    a = [sample(rng, T) for _ in 1:400]
    b = [i % 5 == 0 ? near(rng, a[i]) : i % 7 == 0 ? a[i] : i % 11 == 0 ? T(NaN) : sample(rng, T) for i in 1:400]
    pick_one(op) = (x, y) -> ifelse(op(x, y), x + 1, y)
    y = similar(WideVector(a))
    for f in (pick_one(<), pick_one(<=), pick_one(==), pick_one(>), pick_one(>=), min, max)
        @test all(isequal.(batchmap!(f, y, WideVector(a), WideVector(b)), f.(a, b)))
    end
    A = WideVector(a)
    total = WideVec(zero(T))
    for g in 1:WideFloats.groups(A)
        keep = ntuple(l -> 11 <= 8(g - 1) + l <= 397, 8)
        total += ifelse(keep, abs(WideFloats.loadgroup(A, g)), zero(total))
    end
    @test abs(sum(total) - sum(abs, a[11:397])) <= 400eps(T) * sum(total)
    v = WideVec(T(3))
    @test all(v > 2) && !any(1 > v) && abs2(v)[1] == 9 && (zero(v) + one(v))[2] == 1
end

@testset "generic linear algebra: $T" for T in (Wide256, Wide512)
    rng = MersenneTwister(4)
    H = [T(1) / (i + j - 1) for i in 1:20, j in 1:20]         # Hilbert matrix, condition number about 1e28
    x = T.(rand(rng, 20))
    @test norm(lu(H) \ (H * x) - x) < 1.0e-45
    @test norm(cholesky(Symmetric(H)) \ (H * x) - x) < 1.0e-45
    Q = qr(H)
    @test norm(Q.Q * Q.R - H) < 1.0e-70
end

@testset "no heap allocation" begin
    f(a, b) = log(sqrt(a * b + a) / b) + exp(a) + tan(b) + a^b + tanh(a) + atan(a, b)
    a, b = Wide512(2), Wide512(3)
    f(a, b)
    @test (@allocated f(a, b)) == 0
    A = WideVector([a for _ in 1:64])
    g!(A) = batchmap!((x, y) -> tanh(y) + atan(x, y) + exp(-abs(x * y)) + log(abs(x)) + sin(x) * cos(y) + abs(x)^y, A, A, A)
    g!(A)
    @test (@allocated g!(A)) == 0
    B = WideVector{32}(fill(2, 8))                # Julia treats tuples of 32 and more elements differently
    h!(B) = batchmap!(x -> exp(inv(x)) * x, B, B)
    h!(B)
    @test (@allocated h!(B)) == 0
    @test (@allocated frexp(a)) == 0
end

@testset "Inf, -0.0 and NaN as in Float64, $T" for T in intersect(TYPES, (WideFloat{3}, Wide256, Wide512))
    class(x) = isnan(x) ? :nan : isinf(x) ? (:inf, signbit(x)) : iszero(x) ? (:zero, signbit(x)) : (:finite, signbit(x))
    call(f, x...) = try class(f(x...)) catch e; e isa DomainError ? :nan : rethrow() end
    V = [0.0, -0.0, Inf, -Inf, NaN, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0]
    for x in V, f in (-, abs, sqrt, inv, exp, log, sin, cos, tan, expm1, log1p, log2, log10, cbrt, exp2, exp10, sinh, cosh, tanh, asinh, acosh, atanh, atan, asin, acos)
        @test call(f, T(x)) == call(f, x)
        f in (sin, cos, tan) && isinf(x) || @test call(x -> f(WideVec(x))[3], T(x)) == call(f, x)
    end
    for x in V, y in V, f in (+, -, *, /, atan, hypot, rem)
        @test call(f, T(x), T(y)) == call(f, x, y)
    end
    for x in V, y in V
        x == -Inf && y in (0.5, -0.5, -3.0) || @test call(^, T(x), T(y)) == call(^, x, y)
        @test all(f(T(x), T(y)) == f(x, y) for f in (==, <, <=, isless, isequal))
        @test all(f(WideVec(T(x)), WideVec(T(y)))[2] == f(x, y) for f in (==, <, <=))
        isfinite(x) && isfinite(y) || isnan(x) || isnan(y) || class(T(x)) == :nan || @test abs(atan(T(x), T(y)) - atan(x, y)) < 1e-15
    end
    for x in (Inf, -Inf, -0.0)
        @test class(Float64(T(x))) == class(BigFloat(T(x))) == class(T(BigFloat(x))) == class(WideFloat{8}(T(x))) == class(x)
        @test string(T(x)) == string(BigFloat(x)) && isequal(parse(T, string(x)), T(x))
    end
    @test typemax(T) == Inf && prevfloat(T(Inf)) == floatmax(T) && nextfloat(floatmax(T)) == Inf && hash(T(0.0)) != hash(T(-0.0))
    big_ = T(2)^(2^36); @test isinf(foldl((a, _) -> a * a, 1:14; init=big_)) && iszero(1 / T(Inf))
end

@testset "@printf with all digits" begin
    setprecision(BigFloat, 1200) do
        for T in (Wide256, Wide512, Wide1024), x in (1 / 3, -2.0e10 / 7, 1.0e-30 / 3)
            a = T(x) / 7
            @test @sprintf("%.70f|%.60e|%+.12g|%30.8f", a, a, a, a) == (b = BigFloat(a); @sprintf("%.70f|%.60e|%+.12g|%30.8f", b, b, b, b))
        end
        @test @sprintf("%f %f %.1f", Wide256(Inf), Wide256(-Inf), Wide256(-0.0)) == @sprintf("%f %f %.1f", big(Inf), big(-Inf), big(-0.0))
    end
end

@testset "MultiFloats, $T" for T in intersect(TYPES, (Wide256, Wide512))
    rng = Xoshiro(7); value(x) = sum(BigFloat, x._limbs)
    setprecision(BigFloat, 2000) do
        for M in (Float64x2, Float64x3, Float64x4), k in 1:200
            x = M(randn(rng)) / 3 * 2.0^rand(rng, -300:300); w = T(x)
            @test abs(BigFloat(w) - value(x)) <= abs(value(x)) * big(2.0)^(1 - precision(T))
            y = M(w); @test abs(value(y) - BigFloat(w)) <= abs(value(x)) * big(2.0)^(-52length(x._limbs))
        end
    end
    # every digit pattern, exponents on both sides of the limits of the fast method
    setprecision(BigFloat, 4000) do
        for M in (Float64x2, Float64x3, Float64x4), k in 1:2000
            w = sample(rng, T); w = T(WideFloats.Core1{digits_of(T)}(w.c.d, rand(rng, -14:18), w.c.s)); y = M(w); l = y._limbs
            @test abs(value(y) - BigFloat(w)) <= abs(BigFloat(w)) * big(2.0)^(-52length(l))
            @test all(i -> abs(l[i+1]) <= eps(l[i]), 1:length(l)-1)
        end
        @test signbit(Float64x4(T(-0.0))._limbs[1]) && iszero(Float64x4(T(0))) && isnan(Float64x4(T(NaN))._limbs[1]) && Float64x4(T(-Inf))._limbs[1] == -Inf
    end
    @test T(Float64x4(1.5)) == 1.5 && isinf(T(Float64x2(Inf))) && isnan(T(Float64x2(NaN))) && Float64x2(T(Inf))._limbs[1] == Inf
    @test promote_type(T, Float64x4) == T && T(2) * Float64x4(1.5) == 3
end

@testset "sums as integers, $T" for T in intersect(TYPES, (WideFloat{3}, Wide256, Wide512))
    D = digits_of(T); rng = Xoshiro(9)
    setprecision(BigFloat, 52 * 3D) do
        for scale in (1, 100), signs in ((1, 1), (1, -1), (-1, -1))
            n = 64; x = [rand(rng, T) * T(2)^rand(rng, -scale:0) for _ in 1:8n]; y = [rand(rng, 1:9) == 1 ? zero(T) : rand(rng, T) for _ in 1:8n]; X, Y = WideVector(x), WideVector(y)
            top = 2; C = ntuple(_ -> WideFloats.VI(0), D + 1)
            for g in 1:n; f = WideFloats.mulfixed(WideFloats.loadgroup(X, g), WideFloats.loadgroup(Y, g), top); C = C .+ signs[1 + (g > 30)] .* reinterpret.(WideFloats.VI, f); end
            d = WideFloats.carryfixed(C); s = WideFloats.carryfixed(ntuple(k -> sum(d[k]), D + 2))
            q = sum(signs[1 + (i > 240)] * big(x[i]) * big(y[i]) for i in 1:8n)
            @test abs(big(WideFloats.fromfixed(T, s, top + 1)) - q) <= 8n * big(2.0)^(52 * (top - D - 1)) + abs(q) * big(2.0)^(1 - precision(T))
            @test WideFloats.carryfixed(Int128.(s)) === s
        end
        @test iszero(WideFloats.fromfixed(T, ntuple(_ -> 0, D + 2), 5))
    end
end

# The two ways to compute with single numbers (src/kernels.jl, src/single.jl); which one is used depends on the length and on the CPU.
@testset "digits side by side give the same: $T" for T in (TYPES..., (isempty(ARGS) ? (WideFloat{14}, WideFloat{15}, WideFloat{30}) : ())...)
    W = WideFloats
    rng = MersenneTwister(8)
    special = [x.c for x in (zero(T), -zero(T), T(Inf), T(-Inf), T(NaN), one(T))]
    pick(i) = i % 20 == 0 ? rand(rng, special) : sample(rng, T).c
    same = true
    for i in 1:3000
        a = pick(i)
        b = i % 7 == 0 ? near(rng, T(a)).c : i % 11 == 0 ? W.negcore(a) : pick(i + rand(rng, 0:19))
        same &= W.mulside(a, b) === W.mulplain(a, b) && W.addside(a, b) === W.addplain(a, b) && W.square(a) === W.mul(a, a)
    end
    @test same
    for i in 1:300
        a, b = ntuple(_ -> pick(rand(rng, 1:20)), 8), ntuple(_ -> pick(rand(rng, 1:20)), 8)
        x, y = W.join_lanes(a), W.join_lanes(b)
        same &= all(l -> W.lane(W.mul(x, y), l) === W.mul(a[l], b[l]) && W.lane(W.square(x), l) === W.square(a[l]) && W.lane(W.add(x, y), l) === W.add(a[l], b[l]), 1:8)
    end
    @test same
end

@testset "rational numbers, rem2pi, widen: $T" for T in TYPES
    x = T(0.375)
    @test x == 3//8 && 3//8 == x && x > 1//3 && 1//3 < x && !(x < 1//3) && -x < -1//3
    @test isequal(x, 3//8) && hash(x) == hash(3//8)
    @test T(Inf) > 1//3 && T(-Inf) < 1//3 && T(NaN) != 1//3 && -zero(T) == 0//1
    @test Rational(x) isa Rational{BigInt} && Rational(x) == 3//8 && Rational(T(1) / 3) == Rational(exact(T(1) / 3))
    @test widen(T) === WideFloat{2digits_of(T) - 1} && widen(T(1) / 3) == T(1) / 3
    @test unsafe_trunc(Int, T(-2.75)) == -2 && unsafe_trunc(UInt8, T(200)) == 0xc8
    for r in (RoundNearest, RoundToZero, RoundDown, RoundUp), v in (T(10), -T(10), T(1) / 3, T(2)^200, -T(1e30))
        y = setprecision(() -> rem(BigFloat(v), 2 * BigFloat(pi), r), BigFloat, 104digits_of(T) + 1000)
        @test abs(exact(rem2pi(v, r)) - y) <= abs(y) * big(2.0)^(-52 * (digits_of(T) - 1))
    end
    @test isnan(rem2pi(T(Inf), RoundNearest)) && iszero(rem2pi(zero(T), RoundUp))
end
