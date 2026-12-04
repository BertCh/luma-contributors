var e=`
fn scaleDownFloat32(value: f32, shift: u32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 0xffu;
  if (exponent > shift && exponent < 0xffu) {
    return bitcast<f32>(bits - (shift << 23u));
  }
  if (exponent == 0xffu) { return value; }
  // Also handle signed zero, subnormals and normals whose result is subnormal.
  return ldexp(value, -i32(shift));
}
`;export{e as t};