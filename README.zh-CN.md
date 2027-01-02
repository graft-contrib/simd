# simd

[English](README.md) | 简体中文

带运行时 CPU 特性检测的强类型 128-bit 与展开 256-bit SIMD 向量库，基于 MoonBit `V128` 内建指令构建（`aarch64` 下为 NEON，`x86_64` 下为 SSE2/AVX2，`wasm` 下为 SIMD128，`wasm-gc` 与 `js` 下自动回退标量）。核心包兼容标准 MoonBit；泛型 `Vec[T, N]` 与列式 SoA 核函数位于 `simd/vec`。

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
| `simd` | 强类型 128-bit 与 256-bit 向量和掩码、紧凑缓冲区、运行时 CPU `Level`、字节/像素核函数、超越数学与文本扫描。 |
| `simd/vec` | Graft 编译期宽度校验泛型向量 `Vec[T, N]`、列式核函数与单遍 AoS-to-SoA struct 批处理工具。 |

## Usage

### Generic Vectors

`simd/vec` 在编译期将 `(T, N)` 映射为具体硬件向量类型，并提供零开销的泛型归约与掩码运算：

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

通过单遍 AoS-to-SoA 向量化归约与缩放直接处理数值型 struct 数组：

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

完整向量与列式工具见 [vec/README.mbt.md](vec/README.mbt.md)。

## Pure MoonBit

根包 `graft-contrib/simd` 启用了 `mbt_compat = "strict"`，可直接在标准 `.mbt` 中使用强类型向量、掩码、紧凑缓冲区与像素/文本核函数，零 Graft 依赖：

```mbt
let level = @simd.Level::detect()
let width = level.vector_bytes()

let a = @simd.F32x4::new(1.0F, 2.0F, 3.0F, 4.0F)
let b = @simd.F32x4::splat(2.0F)
let c = a.mul_add(b, @simd.F32x4::splat(1.0F))
let sum = c.hsum() // 24.0F

let mask = c.gt(@simd.F32x4::splat(5.0F))
let bits = mask.bitmask()                 // 0b1100U
let masked = a.masked_add(mask, b).hsum() // 14.0F

let buf = @simd.F32Buf::make(8, 2.0F)
let dot = @simd.dot_f32_buf(buf, buf) // 32.0F

let linear = @simd.srgb_to_linear_f32x4(@simd.F32x4::splat(0.5F))
let srgb = @simd.linear_to_srgb_f32x4(linear)
```
