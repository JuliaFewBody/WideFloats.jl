# WideFloats.jl

[![Julia 1.12+](https://badgen.net/static/Julia/1.12%2B/007ec6?icon=https%3A%2F%2Fraw.githubusercontent.com%2FJuliaLang%2Fjulia-logo-graphics%2Fmaster%2Fimages%2Fjulia-dots.svg)](https://julialang.org/downloads/)
[![CI](https://github.com/JuliaFewBody/WideFloats.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaFewBody/WideFloats.jl/actions/workflows/CI.yml?query=branch%3Amain)

Fast fixed-size high-precision floating-point numbers with integer digits, one at a time or eight at a time.

`BigFloat` handles any precision, but every number lives on the heap and is computed by itself. `WideFloats` fixes the size in the type, stores the number in place, and computes eight numbers with the same instructions. It is meant for doing the same operation on many numbers with roughly 200 to 1000 bits.

## Quick Start

Requires [Julia](https://julialang.org/install/) 1.12 or later. Paste the following into the Julia REPL or a notebook cell:

```julia
import Pkg; Pkg.add(url="https://github.com/JuliaFewBody/WideFloats.jl.git")
using WideFloats

x = sqrt(Wide512(2))              # an ordinary Julia number: 512 bits, no heap memory
BigFloat(x; precision=512)        # conversions from and to BigFloat, Float64, integers, strings

using LinearAlgebra
A = [Wide512(1) / (i + j - 1) for i in 1:20, j in 1:20]
cholesky(Symmetric(A))            # generic linear algebra works

v = WideVector{11}(rand(1000))    # Wide512 is WideFloat{11}
w = WideVector{11}(rand(1000))
a = WideVec(x)
batchmap!((w, v) -> w + a * v, w, w, v)       # eight elements at a time
batchmap!(v -> exp(-v) * cos(v), w, v)
batchmap!(v -> v^0.5, w, v)
```

## Functions

| | One number and eight at a time |
|---|---|
| Arithmetic | `+ - * /`, `^` with integer and real exponents, `abs`, `abs2`, `inv`, `sqrt`, `cbrt`, `hypot`, `min`, `max` |
| Exponential, logarithm | `exp`, `exp2`, `exp10`, `expm1`, `log`, `log2`, `log10`, `log1p` |
| Trigonometric | `sin`, `cos`, `sincos`, `tan`, `asin`, `acos`, `atan(x)`, `atan(y, x)` |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |

For single numbers there are also `rem`, `mod`, `rem2pi`, comparisons with rational numbers, rounding, `nextfloat`, `frexp`, `rand`, conversions, and what generic Julia code builds from these, such as functions of complex numbers. `@printf` prints all digits. If MultiFloats.jl is loaded, its numbers convert to and from `WideFloat`, and mixed arithmetic gives a `WideFloat`. In a group of eight, a comparison gives eight `Bool`s; use `ifelse(x < y, a, b)` instead of a branch. For loops that `batchmap!` cannot express, such as sums, see `WideFloats.loadgroup`.

Eigenvalues and singular values need a package with generic algorithms, such as GenericLinearAlgebra.jl.

## Types

| Type | Significant bits (at least) | Bytes |
|---|---|---|
| `Wide256 = WideFloat{6}` | 260 | 64 |
| `Wide512 = WideFloat{11}` | 520 | 104 |
| `Wide1024 = WideFloat{21}` | 1040 | 184 |
| `WideFloat{D}`, `D >= 3` | `52(D-1)` | `8(D+2)` |

`widefloat(bits)` returns the smallest type with at least `bits` bits. `WideVec{D}` is a group of eight numbers and `WideVector{D}` is a vector stored for work on such groups.

## Accuracy and limits

- Numbers have base-2^52 digits, and every number has its own 64-bit exponent.
- Results are not guaranteed to be correctly rounded. In the tests, which include nearly cancelling sums and extreme digits, the relative error is at most about one `eps`, half an `eps` for most functions and for `+ - * /` and `sqrt` of single numbers, and at most two `eps` for `log`. Rounding errors have no preferred direction, so they largely cancel in long sums. All this includes `log(x)` close to `x = 1` and the other functions close to their zeros.
- `+ - *`, `exp`, `sin` and `cos` give identical results one at a time and eight at a time; the others may differ in the last unit. CPUs with and without IFMA give the same products except in rare cases close to a tie, where the last unit may differ.
- `Inf`, `-0.0` and `NaN` follow the rules of `Float64`. `exp(x)` is `Inf` for `x >= 2^43` and zero for `x <= -2^43`. Outside its domain, as in the square root of a negative number or `asin(x)` for `abs(x) > 1`, a function throws a `DomainError` for one number and gives `NaN` in a group of eight.
- `sin`, `cos` and `tan` are much slower for `abs(x) >= 2^50`, where they use `BigFloat`, and `NaN` from about `abs(x) = 2^52000` on.
- Common calls with single `Wide256` and `Wide512` numbers are compiled when the package is installed. For other sizes, and in groups of eight, the first call of a function compiles for several seconds, in some cases for up to half a minute.

## Speed

Nanoseconds per number on one core, 256 numbers. `BigFloat` is MPFR called with preallocated results.

AMD EPYC 9755, which has the AVX-512 IFMA instructions:

| Operation | 520 bits: `BigFloat` | one at a time | eight at a time | 1040 bits: `BigFloat` | one at a time | eight at a time |
|---|---|---|---|---|---|---|
| `x + y` | 18 | 30 | 2.7 | 22 | 59 | 11 |
| `x * y` | 73 | 11 | 3.6 | 118 | 51 | 18 |
| `y + a * x` | 90 | 49 | 11 | 190 | 94 | 23 |
| `x / y` | 135 | 146 | 52 | 223 | 275 | 93 |
| `sqrt(x)` | 230 | 140 | 57 | 351 | 233 | 102 |
| `exp(x)` | 3567 | 852 | 103 | 8098 | 2571 | 348 |
| `log(x)` | 5402 | 1180 | 168 | 9985 | 3018 | 432 |
| `sincos(x)` | 3645 | 1439 | 164 | 7728 | 4525 | 710 |
| `x^y` | 9856 | 2608 | 316 | 19673 | 6274 | 1040 |
| `sinh(x)` | 4155 | 1406 | 194 | 8714 | 3252 | 505 |
| `atan(x)` | 13887 | 2000 | 251 | 26000 | 3993 | 652 |

Intel Xeon W-2155, with AVX-512 but without IFMA:

| Operation | 520 bits: `BigFloat` | one at a time | eight at a time | 1040 bits: `BigFloat` | one at a time | eight at a time |
|---|---|---|---|---|---|---|
| `x + y` | 27 | 27 | 5.3 | 33 | 66 | 16 |
| `x * y` | 90 | 40 | 14 | 178 | 108 | 57 |
| `y + a * x` | 116 | 75 | 22 | 246 | 174 | 71 |
| `x / y` | 176 | 173 | 81 | 315 | 412 | 227 |
| `sqrt(x)` | 306 | 170 | 82 | 490 | 332 | 237 |
| `exp(x)` | 4440 | 1148 | 318 | 10219 | 3578 | 1278 |
| `log(x)` | 7016 | 1457 | 403 | 12398 | 4546 | 1453 |
| `sincos(x)` | 4376 | 1811 | 526 | 9358 | 5971 | 2016 |
| `x^y` | 12808 | 3357 | 949 | 23839 | 9660 | 3030 |
| `sinh(x)` | 4972 | 1659 | 553 | 11058 | 4791 | 1719 |
| `atan(x)` | 20356 | 2494 | 671 | 39825 | 6133 | 2191 |

The package is compiled for the CPU on which it is installed. IFMA is used if that CPU has it (Intel since Ice Lake, AMD since Zen 4) and Julia compiles for the native CPU, which is the default; nothing has to be switched on.

## Development

Clone the repository, move into its directory, and run the test suite with:

```shell
git clone https://github.com/JuliaFewBody/WideFloats.jl.git
cd WideFloats.jl
julia --project=. --startup-file=no -e "using Pkg; Pkg.test()"
```

## Acknowledgments

This package is built on an initial project template generated using [Julia Package Factory](https://github.com/JuliaPackageFactory).
