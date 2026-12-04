import{a as e,m as t,r as n,t as r}from"./wgsl-common-BKrfDSni.js";var i=`
// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${n}

${t}

${e}

${r}

// Numeric equality merges signed zeros; the raw getOrderedKey remains available for bit ordering.
// Test bits because Metal may fold a float select on x == 0.0 back to x.
fn getComparisonKey(x: f32) -> u32 {
  if ((bitcast<u32>(x) & 0x7fffffffu) == 0u) {
    return 0x80000000u;
  }
  return getOrderedKey(x);
}
`;new Uint32Array(new Float32Array(1).buffer);export{i as t};