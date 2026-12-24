# Conversions from and to the numbers of MultiFloats.jl (sums of N Float64 or Float32 numbers)
module WideFloatsMultiFloatsExt

using MultiFloats: MultiFloat
using WideFloats: WideFloats, WideFloat

# From the smallest part upwards; exact if the parts fit into the digits
function WideFloats.WideFloat{D}(x::MultiFloat{T,N}) where {D,T,N}
    isfinite(x._limbs[1]) || return WideFloat{D}(x._limbs[1])
    s = WideFloat{D}(x._limbs[N])
    for n in N-1:-1:1
        s = WideFloat{D}(x._limbs[n]) + s
    end
    return s
end
function MultiFloat{T,N}(a::WideFloat) where {T<:Union{Float32,Float64},N}
    x = T(a)
    isfinite(x) || return MultiFloat{T,N}(x)
    return MultiFloat{T,N}(ntuple(Val(N)) do n
        n == 1 && return x
        a -= x
        x = T(a)
    end)
end
Base.promote_rule(::Type{WideFloat{D}}, ::Type{MultiFloat{T,N}}) where {D,T,N} = WideFloat{D}

end
