import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./gpu-lagrangian-flow-map-D2Lh3XhS.js";import{n}from"./uint64-wgsl-j3I60ZlC.js";import{o as r,x as i}from"./gpu-contributor-utils-OuVhDNj4.js";var a=`GPUParticleFootprint`,o=t,s=2**20,c=r(8),l=4294967295,u=65536,d=r(8),f=2**-125,p=2**127/4294967296,m=2**-126;function h(t,n=new Float32Array(7)){let r=a;e(r,n.length>=7,`parameters destination must hold at least 7 float32 rows`);let o=Math.fround(t.timeStep);e(r,o>=f&&o<=p,`timeStep must be in [${f}, ${p}] after float32 rounding`);let s=t.releaseTime??0;i(r,`releaseTime`,s);let c=g(r,`sliceSpacing`,t.sliceSpacing),l=v(r,t.affine);return n.set([o,s,c,...l]),n}function g(t,n,r,i=1){let a=Math.fround(r);return e(t,a>=m&&Number.isFinite(Math.fround(a*Math.max(1,i-1))),`${n} must remain positive and normal and the slice span finite in float32`),a}function _(){return`
${n}

fn inverseAxisFactor(value: u32) -> vec3<u32> {
  let exponent = (value >> 23u) & 255u;
  let significand = (value & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return vec3<u32>(0u); }
  let trailing = countTrailingZeros(significand);
  let oddSignificand = significand >> trailing;
  let signBit = value >> 31u;
  return vec3<u32>(oddSignificand, max(exponent, 1u) + trailing, signBit);
}

fn inverseAxesAreNonsingular(column: vec2<f32>, row: vec2<f32>) -> bool {
  // Compare exact dyadic cross products. Float products can overflow, underflow or round equal.
  let columnX = inverseAxisFactor(bitcast<u32>(column.x));
  let columnY = inverseAxisFactor(bitcast<u32>(column.y));
  let rowX = inverseAxisFactor(bitcast<u32>(row.x));
  let rowY = inverseAxisFactor(bitcast<u32>(row.y));
  let diagonalZero = columnX.x == 0u || rowY.x == 0u;
  let offDiagonalZero = columnY.x == 0u || rowX.x == 0u;
  if (diagonalZero || offDiagonalZero) { return diagonalZero != offDiagonalZero; }
  // Odd significands make distinct product exponents unambiguous.
  if ((columnX.z ^ rowY.z) != (columnY.z ^ rowX.z) ||
      columnX.y + rowY.y != columnY.y + rowX.y) {
    return true;
  }
  return any(multiplyUint32Wide(columnX.x, rowY.x) != multiplyUint32Wide(columnY.x, rowX.x));
}

fn parametersAreValid() -> bool {
  let timeStep = parameters[parametersOffset];
  let releaseTime = parameters[parametersOffset + 1u];
  let spacing = parameters[parametersOffset + 2u];
  let column = vec2<f32>(parameters[parametersOffset + 3u], parameters[parametersOffset + 4u]);
  let row = vec2<f32>(parameters[parametersOffset + 5u], parameters[parametersOffset + 6u]);
  return isFiniteValue(timeStep) && isFiniteValue(releaseTime) &&
    timeStep >= ${f} && timeStep <= ${p} &&
    spacing >= ${m} && isFiniteValue(spacing * f32(max(1u, SLICE_COUNT - 1u))) &&
    isFiniteValue(column.x) && isFiniteValue(column.y) &&
    isFiniteValue(row.x) && isFiniteValue(row.y) && inverseAxesAreNonsingular(column, row);
}
`}function v(t,n){e(t,Array.isArray(n)&&n.length===6&&n.every(Number.isFinite),`grid.affine must contain six finite values`);let[r,i,,a,o]=n,s=Math.max(Math.abs(r),Math.abs(i),Math.abs(a),Math.abs(o)),c=r/s,l=i/s,u=a/s,d=o/s,f=c*d-l*u,p=Float32Array.of(d/f/s,-l/f/s,-u/f/s,c/f/s);return e(t,p.every(e=>Number.isFinite(e)&&(e===0||Math.abs(e)>=m))&&p[0]*p[3]!==p[1]*p[2],`grid.affine must have a finite, nonsingular float32 inverse with normal nonzero axes`),p}export{l as a,h as c,g as d,c as i,v as l,s as n,a as o,o as r,u as s,d as t,_ as u};