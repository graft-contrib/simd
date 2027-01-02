# simd

English | [简体中文](README.zh-CN.md)

Typed 128-bit and unrolled 256-bit SIMD vectors with runtime CPU detection, built on MoonBit `V128` intrinsics (NEON on `aarch64`, SSE2/AVX2 on `x86_64`, SIMD128 on `wasm`, scalar fallback on `wasm-gc` and `js`). Works with standard MoonBit; generic `Vec[T, N]` and columnar SoA kernels live in `simd/vec`.

## Contents

- [Install](#install)
- [Packages](#packages)
- [Usage](#usage)
  - [Generic Vectors](#generic-vectors)
  - [Columnar Batches](#columnar-batches)
- [Pure MoonBit](#pure-moonbit)

## Install

```bash
moon add graft-contrib/simd
```

## Packages

| Package | Description |
| --- | --- |
| `simd` | Typed 128-bit and 256-bit vector and mask types, packed buffers, runtime CPU `Level`, byte/pixel kernels, transcendental math, and text scanners. |
| `simd/vec` | Graft `Vec[T, N]` width-checked generic vectors, columnar kernels, and single-pass AoS-to-SoA struct batch helpers. |

## Usage

### Generic Vectors

`simd/vec` maps `(T, N)` pairs to concrete hardware vector types at compile time and provides zero-overhead generic reductions and masked operations:

```gmbt
let a : @vec.Vec[Float, 4] = @simd.F32x4::new(1.0F, 2.0F, 3.0F, 4.0F)
let b : @vec.Vec[Float, 4] = @simd.F32x4::new(2.0F, 3.0F, 4.0F, 5.0F)

let lanes = @vec.vec_lanes[Float, 4]()             // 4
let dot = @vec.vec_dot[Float, 4](a, b)             // 40.0F
let mask : @vec.MaskFor[Float, 4] = @vec.vec_lt[Float, 4](a, b)
let min_v = @vec.vec_select[Float, 4](mask, a, b)
let col_sum = @vec.elem_col_sum[Float]([1.0F, 2.0F, 3.0F, 4.0F]) // 10.0
```

### Columnar Batches

Process arrays of numeric structs through single-pass AoS-to-SoA vectorized reductions and scaling:

```gmbt
pub(all) struct Particle {
  x : Float
  y : Float
  mass : Double
}

let ps : Array[Particle] = [
  { x: 1.0F, y: 2.0F, mass: 10.0 },
  { x: 3.0F, y: 4.0F, mass: 20.0 },
]

let #(x = sx, y = sy, mass = sm) = @vec.soa_sum_struct(ps) // 4.0, 6.0, 30.0
let scaled = @vec.soa_scale_struct(ps, #(x = 2.0F, y = 0.5F, mass = 1.0))
```

See [vec/README.mbt.md](vec/README.mbt.md) for all vector and columnar helpers.

## Pure MoonBit

The root `graft-contrib/simd` package enforces `mbt_compat = "strict"` and works directly in standard `.mbt` for typed vectors, masks, packed buffers, and pixel or text kernels:

```mbt nocheck
///|
let level = @simd.Level::detect()

///|
let width = level.vector_bytes()

///|
let a = @simd.F32x4::new(1.0F, 2.0F, 3.0F, 4.0F)

///|
let b = @simd.F32x4::splat(2.0F)

///|
let c = a.mul_add(b, @simd.F32x4::splat(1.0F))

///|
let sum = c.hsum() // 24.0F

///|
let mask = c.gt(@simd.F32x4::splat(5.0F))

///|
let bits = mask.bitmask() // 0b1100U

///|
let masked = a.masked_add(mask, b).hsum() // 14.0F

///|
let buf = @simd.F32Buf::make(8, 2.0F)

///|
let dot = @simd.dot_f32_buf(buf, buf) // 32.0F

///|
let linear = @simd.srgb_to_linear_f32x4(@simd.F32x4::splat(0.5F))

///|
let srgb = @simd.linear_to_srgb_f32x4(linear)
```
