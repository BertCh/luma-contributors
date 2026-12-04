var e=`fn getScaledColocationWeight(weight: f32) -> f32 {
  let bits = bitcast<u32>(weight);
  // Divide by 2^64 through exponent bits where the result is normal. In particular,
  // do not divide by the largest weight: its reciprocal can flush to zero on Metal.
  if (bits >= 0x20800000u) { return bitcast<f32>(bits - 0x20000000u); }
  return weight * 5.421010862427522e-20;
}
fn getRaisedColocationWeight(weight: f32) -> f32 {
  let bits = bitcast<u32>(weight);
  // Multiply by 2^64 without arithmetic on a subnormal input: its integer
  // significand times 2^-85 is normal even for the smallest positive f32.
  if (bits < 0x00800000u) { return f32(bits) * 2.5849394142282115e-26; }
  return bitcast<f32>(bits + 0x20000000u);
}`;export{e as t};