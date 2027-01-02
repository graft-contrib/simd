# simd/vec

Graft subpackage providing compile-time width-checked `Vec[T, N]` generic vectors, columnar kernels, and single-pass AoS-to-SoA struct batch helpers on top of `graft-contrib/simd`.

## Usage

```gmbt
pub(all) struct Particle {
  x : Float
  y : Float
  mass : Double
}

// Compile-time width-checked generic vectors and masks
let a : @vec.Vec[Float, 4] = @simd.F32x4::new(1.0F, 2.0F, 3.0F, 4.0F)
let b : @vec.Vec[Float, 4] = @simd.F32x4::new(2.0F, 3.0F, 4.0F, 5.0F)
let lanes = @vec.vec_lanes[Float, 4]()             // 4
let dot = @vec.vec_dot[Float, 4](a, b)             // 40.0F
let mask : @vec.MaskFor[Float, 4] = @vec.vec_lt[Float, 4](a, b)
let picked = @vec.vec_select[Float, 4](mask, a, b)

// Columnar reductions and AoS-to-SoA struct batches
let sum = @vec.elem_col_sum[Float]([1.0F, 2.0F, 3.0F, 4.0F]) // 10.0
let ps : Array[Particle] = [
  { x: 1.0F, y: 2.0F, mass: 10.0 },
  { x: 3.0F, y: 4.0F, mass: 20.0 },
]
let #(x = sx, y = sy, mass = sm) = @vec.soa_sum_struct(ps) // 4.0, 6.0, 30.0
let scaled = @vec.soa_scale_struct(ps, #(x = 2.0F, y = 0.5F, mass = 1.0))
```

Columnar kernels (`elem_col_sum`, `elem_col_dot`, `elem_col_scale`, `elem_col_add`) cover `Byte`, `Int16`, `UInt16`, `Int32`, `UInt32`, `Int64`, `UInt64`, `Float`, and `Double` with wrapping integer arithmetic; use `add_sat_byte_vec` and `sub_sat_byte_vec` for saturating byte operations.
