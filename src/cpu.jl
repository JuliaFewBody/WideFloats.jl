# What the CPU can do, asked once while the package is compiled. Julia compiles it again for a CPU that lacks an instruction used here, but
# not for one that has more. With another target than the CPU itself (JULIA_CPU_TARGET, `julia -C`) nothing special is used.
function cpu_has(feature::Symbol)
    Sys.ARCH === :x86_64 || return false
    target = Base.JLOptions().cpu_target
    target == C_NULL || unsafe_string(target) == "native" || return false
    C = Base.BinaryPlatforms.CPUID
    return isdefined(C, feature) && C.test_cpu_feature(getfield(C, feature))
end
"Whether products use the AVX-512 IFMA instructions."
const IFMA = cpu_has(:JL_X86_avx512f) && cpu_has(:JL_X86_avx512ifma)
const AVX2 = cpu_has(:JL_X86_avx2) && cpu_has(:JL_X86_fma)
