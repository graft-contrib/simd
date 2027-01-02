///|
pub extern "c" fn detect_level() -> Int32 = "mbt_simd_detect_level"

///|
#borrow(dst, src)
pub extern "c" fn avx2_swap_rb_rgba8(
  dst : FixedArray[Byte],
  src : FixedArray[Byte],
  n : Int32,
) -> Int32 = "mbt_simd_avx2_swap_rb_rgba8"

///|
#borrow(dst, a, b)
pub extern "c" fn avx2_lerp_u8(
  dst : FixedArray[Byte],
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  n : Int32,
  t_u8 : Byte,
) -> Int32 = "mbt_simd_avx2_lerp_u8"

///|
#borrow(a, b, out)
pub extern "c" fn avx2_dot_f32_bytes(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  n : Int32,
  out : Ref[Float],
) -> Int32 = "mbt_simd_avx2_dot_f32_bytes"

///|
#borrow(dst, a, b)
pub extern "c" fn avx2_blend_u8_256(
  dst : FixedArray[Byte],
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  n : Int32,
  alpha_256 : Int32,
) -> Int32 = "mbt_simd_avx2_blend_u8_256"

///|
#borrow(dst, src)
pub extern "c" fn avx2_premul_src_over_rgba8(
  dst : FixedArray[Byte],
  src : FixedArray[Byte],
  n : Int32,
) -> Int32 = "mbt_simd_avx2_premul_src_over_rgba8"

///|
#borrow(data, out)
pub extern "c" fn avx2_find_byte_bytes(
  data : Bytes,
  start : Int32,
  end : Int32,
  needle : Byte,
  out : Ref[Int32],
) -> Int32 = "mbt_simd_avx2_find_byte_bytes"

///|
#borrow(data, out)
pub extern "c" fn avx2_count_byte_bytes(
  data : Bytes,
  start : Int32,
  end : Int32,
  needle : Byte,
  out : Ref[Int32],
) -> Int32 = "mbt_simd_avx2_count_byte_bytes"

///|
#borrow(data, out)
pub extern "c" fn avx2_is_ascii_bytes(
  data : Bytes,
  start : Int32,
  end : Int32,
  out : Ref[Int32],
) -> Int32 = "mbt_simd_avx2_is_ascii_bytes"

///|
#borrow(a, b, out)
pub extern "c" fn avx2_memeq_bytes(
  a : Bytes,
  a_off : Int32,
  b : Bytes,
  b_off : Int32,
  n : Int32,
  out : Ref[Int32],
) -> Int32 = "mbt_simd_avx2_memeq_bytes"

///|
#borrow(dst, src)
pub extern "c" fn avx2_xor_u8_in_place(
  dst : FixedArray[Byte],
  src : FixedArray[Byte],
  n : Int32,
) -> Int32 = "mbt_simd_avx2_xor_u8_in_place"

///|
#borrow(a, b, out)
pub extern "c" fn avx2_dot_f64_bytes(
  a : FixedArray[Byte],
  b : FixedArray[Byte],
  n : Int32,
  out : Ref[Double],
) -> Int32 = "mbt_simd_avx2_dot_f64_bytes"
