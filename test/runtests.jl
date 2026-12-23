using WideFloats
using LinearAlgebra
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
valid(x::WideFloat{D}) where {D} = isnan(x) || (iszero(x) ? x.c.e == WideFloats.EZERO && x.c.s == 0 : x.c.d[D] != 0 && all(<(UInt64(2)^52), x.c.d))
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
    @test isnan(x / zero(T)) && isnan(zero(T) / zero(T)) && isnan(T(Inf)) && isnan(sqrt(n)) && isnan(n^50)
    @test iszero(zero(T) * x) && iszero(zero(T) / x) && iszero(sqrt(zero(T))) && !signbit(-zero(T)) && zero(T) - x == -x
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
        @test all(isnan(r) ? isnan(q) || iszero(q) : ulps(r, exact(p) / exact(q)) <= 1 for (r, p, q) in zip(y, a, b))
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
    @test isnan(exp(T(1.0e14))) && iszero(exp(T(-1.0e14))) && isnan(exp(T(2)^1000)) && iszero(exp(-T(2)^1000))
    @test isnan(log(zero(T))) && isnan(log(WideVec(-one(T)))[1])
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
    @test o^x == 0 && o^o == 1 && isnan(o^-x) && isnan(T(NaN)^x) && isnan(x^T(NaN)) && isnan(x^T(1.0e14)) && iszero(x^T(-1.0e14))
    @test_throws DomainError (-x)^0.5
    @test isnan(sqrt(-T(NaN))) && isnan(log(-T(NaN))) && isnan((-T(NaN))^0.5)          # NaN with a sign
    v = WideVec(x)
    @test (v^2)[1] == 4 && (v^-1)[8] == 0.5 && (n = 0; (v^n)[1] == 1) && (v^0.5)[1] == x^0.5 && (2^v)[1] == 4 && (v^(1 // 2))[1] == x^0.5
    @test isnan((WideVec(-x)^0.5)[1]) && (WideVec(-x)^3.0)[1] == -8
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
    f(a, b) = log(sqrt(a * b + a) / b) + exp(a) + tan(b) + a^b
    a, b = Wide512(2), Wide512(3)
    f(a, b)
    @test (@allocated f(a, b)) == 0
    A = WideVector([a for _ in 1:64])
    g!(A) = batchmap!((x, y) -> exp(-abs(x * y)) + log(abs(x)) + sin(x) * cos(y) + abs(x)^y, A, A, A)
    g!(A)
    @test (@allocated g!(A)) == 0
end
