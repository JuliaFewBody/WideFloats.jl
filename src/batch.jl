"""
    WideVec{D}

Eight `WideFloat{D}` numbers that are computed together, each with its own sign and exponent. Supports arithmetic, powers, and the
elementary functions listed in the README. Comparisons give eight `Bool`s, to be used as in `ifelse(x < y, x, y)`. Where one
number would throw a `DomainError`, as in the square root of a negative number, the result is `NaN`. `WideVec(x)` repeats one
number, `x[i]` reads one of the eight.
"""
struct WideVec{D}
    c::Core8{D}
end
WideVec(x::WideFloat{D}) where {D} = WideVec{D}(Core8{D}(each(VU, x.c.d), VI(x.c.e), VI(x.c.s)))
Base.getindex(x::WideVec{D}, i::Integer) where {D} = WideFloat{D}(lane(x.c, i))
lane(c::Core8{D}, i) where {D} = Core1{D}(each(d -> d[i], c.d), c.e[i], c.s[i])
join_lanes(c::NTuple{8,Core1{D}}) where {D} = Core8{D}(ntuple(k -> VU(map(x -> x.d[k], c)), Val(D)), VI(map(x -> x.e, c)), VI(map(x -> x.s, c)))
Base.length(::WideVec) = 8
Base.copy(x::WideVec) = x
Base.zero(::WideVec{D}) where {D} = WideVec(zero(WideFloat{D}))
Base.one(::WideVec{D}) where {D} = WideVec(one(WideFloat{D}))
for (op, f) in ((:+, :add), (:-, :sub), (:*, :mul), (:/, :divcore))
    @eval @inline Base.$op(a::WideVec{D}, b::WideVec{D}) where {D} = WideVec{D}($f(a.c, b.c))
    @eval @inline Base.$op(a::WideVec{D}, b::Real) where {D} = $op(a, WideVec(WideFloat{D}(b)))
    @eval @inline Base.$op(a::Real, b::WideVec{D}) where {D} = $op(WideVec(WideFloat{D}(a)), b)
end
@inline Base.:-(a::WideVec{D}) where {D} = WideVec{D}(negcore(a.c))
@inline Base.abs(a::WideVec{D}) where {D} = WideVec{D}(Core8{D}(a.c.d, a.c.e, VI(0)))
Base.abs2(a::WideVec{D}) where {D} = WideVec{D}(square(a.c))
Base.inv(a::WideVec) = 1 / a
# Comparisons give eight Bools, for `ifelse`.
Base.isnan(a::WideVec) = a.c.e > ENANLIM
Base.isinf(a::WideVec) = (a.c.e > ELIM) & (a.c.e <= ENANLIM)
Base.isfinite(a::WideVec) = a.c.e <= ELIM
Base.:<(a::WideVec{D}, b::WideVec{D}) where {D} = (d = sub(a.c, b.c); (d.s != VI(0)) & (d.d[D] != VU(0)) & !isnan(a) & !isnan(b))
Base.:(==)(a::WideVec{D}, b::WideVec{D}) where {D} = ((sub(a.c, b.c).d[D] == VU(0)) & !isnan(a) & !isnan(b)) | (isinf(a) & isinf(b) & (a.c.s == b.c.s))
Base.:<=(a::WideVec{D}, b::WideVec{D}) where {D} = (a < b) | (a == b)
for op in (:<, :<=, :(==))
    @eval Base.$op(a::WideVec{D}, b::Real) where {D} = $op(a, WideVec(WideFloat{D}(b)))
    @eval Base.$op(a::Real, b::WideVec{D}) where {D} = $op(WideVec(WideFloat{D}(a)), b)
end
Base.ifelse(m::Vec{8,Bool}, a::WideVec{D}, b::WideVec{D}) where {D} = WideVec{D}(pick(m, a.c, b.c))
Base.ifelse(m::NTuple{8,Bool}, a::WideVec{D}, b::WideVec{D}) where {D} = ifelse(Vec{8,Bool}(m), a, b)
Base.sum(a::WideVec) = ((a[1] + a[2]) + (a[3] + a[4])) + ((a[5] + a[6]) + (a[7] + a[8]))
Base.min(a::WideVec{D}, b::WideVec{D}) where {D} = ifelse((a < b) | isnan(a), a, b)
Base.max(a::WideVec{D}, b::WideVec{D}) where {D} = ifelse((b < a) | isnan(a), a, b)
Base.sqrt(a::WideVec{D}) where {D} = WideVec{D}(sqrtcore(a.c))
Base.muladd(a::WideVec, b::WideVec, c::WideVec) = a * b + c

"""
    WideVector{D}(undef, n)
    WideVector{D}(x)
    WideVector(x::AbstractVector{WideFloat{D}})

A vector of `WideFloat{D}` laid out for work on eight numbers at a time; see [`batchmap!`](@ref). It can be used as an ordinary
vector, but reading and writing single elements is slower than the batched functions.
"""
struct WideVector{D} <: AbstractVector{WideFloat{D}}
    d::Array{UInt64,3}          # lane, digit, group
    e::Matrix{Int64}
    s::Matrix{Int64}
    n::Int
end
function WideVector{D}(::UndefInitializer, n::Integer) where {D}
    g = cld(n, 8)
    return WideVector{D}(zeros(UInt64, 8, D, g), fill(EZERO, 8, g), zeros(Int64, 8, g), n)       # the padding must be valid numbers
end
WideVector{D}(x::AbstractVector) where {D} = copyto!(WideVector{D}(undef, length(x)), x)
WideVector(x::AbstractVector{WideFloat{D}}) where {D} = WideVector{D}(x)
Base.size(x::WideVector) = (x.n,)
Base.similar(::WideVector, ::Type{WideFloat{D}}, dims::Tuple{Int}) where {D} = WideVector{D}(undef, dims[1])
Base.@propagate_inbounds function Base.getindex(x::WideVector{D}, i::Int) where {D}
    @boundscheck checkbounds(x, i)
    g, l = divrem(i - 1, 8) .+ 1
    @inbounds return WideFloat{D}(Core1{D}(ntuple(k -> (@inline; x.d[l, k, g]), Val(D)), x.e[l, g], x.s[l, g]))
end
Base.@propagate_inbounds function Base.setindex!(x::WideVector{D}, v, i::Int) where {D}
    @boundscheck checkbounds(x, i)
    c = WideFloat{D}(v).c
    g, l = divrem(i - 1, 8) .+ 1
    @inbounds begin
        for k in 1:D
            x.d[l, k, g] = c.d[k]
        end
        x.e[l, g] = c.e
        x.s[l, g] = c.s
    end
    return x
end

"""
    groups(x::WideVector)

The number of groups of eight in `x`. Element `i` is number `l` of group `g` with `i = 8(g - 1) + l`; the last group is filled up with
zeros. For loops that [`batchmap!`](@ref) cannot express, such as sums, use this with [`loadgroup`](@ref) and [`storegroup!`](@ref).
"""
groups(x::WideVector) = size(x.d, 3)
"""
    loadgroup(x::WideVector, g)

Group `g` of `x` as a [`WideVec`](@ref). `g` is not checked.

    total = WideVec(zero(Wide512))
    for g in 1:WideFloats.groups(x)
        total += exp(WideFloats.loadgroup(x, g))        # of the zeros in the last group, too
    end
    sum(total)                                          # one number
"""
@inline function loadgroup(x::WideVector{D}, g) where {D}
    GC.@preserve x begin
        d = ntuple(k -> (@inline; vload(VU, pointer(x.d) + 64 * ((k - 1) + D * (g - 1)))), Val(D))
        return WideVec{D}(Core8{D}(d, vload(VI, pointer(x.e) + 64 * (g - 1)), vload(VI, pointer(x.s) + 64 * (g - 1))))
    end
end
"""
    storegroup!(x::WideVector, v::WideVec, g)

Write `v` to group `g` of `x`. `g` is not checked.
"""
@inline function storegroup!(x::WideVector{D}, v::WideVec{D}, g) where {D}
    GC.@preserve x begin
        ntuple(k -> (@inline; (vstore(v.c.d[k], pointer(x.d) + 64 * ((k - 1) + D * (g - 1))); nothing)), Val(D))
        vstore(v.c.e, pointer(x.e) + 64 * (g - 1))
        vstore(v.c.s, pointer(x.s) + 64 * (g - 1))
    end
    return x
end

"""
    batchmap!(f, y, x...)

Set `y[i] = f(x[1][i], x[2][i], ...)` for vectors of type [`WideVector`](@ref) of equal length, eight elements at a time. `f` receives
[`WideVec`](@ref) arguments, so it must not branch on their values. `y` may be one of the inputs.

    a = WideVec(Wide512(2))
    batchmap!((y, x) -> y + a * x, y, y, x)
"""
function batchmap!(f::F, y::WideVector{D}, x::Vararg{WideVector{D},N}) where {F,D,N}
    all(v -> length(v) == length(y), x) || throw(DimensionMismatch("the vectors must have equal lengths"))
    for g in 1:groups(y)
        storegroup!(y, f(ntuple(j -> (@inline; loadgroup(x[j], g)), Val(N))...), g)
    end
    return y
end
