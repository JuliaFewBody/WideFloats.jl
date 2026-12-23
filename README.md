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
```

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
- Results are not guaranteed to be correctly rounded. In the tests, which include nearly cancelling sums and extreme digits, the relative error is at most about one `eps`, and half an `eps` for `/` and `sqrt` of single numbers.
- `+ - *` give identical results one at a time and eight at a time; `/` and `sqrt` may differ in the last unit.
- There is no `Inf`: division by zero, `Inf`, and `NaN` all become `NaN`. The square root of a negative number throws a `DomainError` for one number and is `NaN` in a group of eight.
- `exp`, `log`, and the trigonometric functions are not available yet.

## Speed

Nanoseconds per number on one core of an Intel Xeon W-2155 (AVX-512), 256 numbers. `BigFloat` is MPFR called with preallocated results.

| Operation | 512 bits: `BigFloat` | one at a time | eight at a time | 1024 bits: `BigFloat` | one at a time | eight at a time |
|---|---|---|---|---|---|---|
| `x + y` | 29 | 29 | 5.3 | 42 | 62 | 14 |
| `x * y` | 72 | 56 | 11 | 168 | 153 | 48 |
| `y + a * x` | 92 | 75 | 16 | 204 | 202 | 54 |
| `x / y` | 142 | 168 | 62 | 260 | 368 | 186 |
| `sqrt(x)` | 271 | 161 | 65 | 434 | 294 | 192 |

## Development

Clone the repository, move into its directory, and run the test suite with:

```shell
git clone https://github.com/JuliaFewBody/WideFloats.jl.git
cd WideFloats.jl
julia --project=. --startup-file=no -e "using Pkg; Pkg.test()"
```

## Acknowledgments

This package is built on an initial project template generated using [Julia Package Factory](https://github.com/JuliaPackageFactory).
