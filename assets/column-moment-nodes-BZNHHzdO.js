import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,d as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as i,N as a,_ as o,j as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as c,r as l}from"./fixed-point-accumulator-UHrsJ1AF.js";import{p as u,r as d}from"./wgsl-common-BKrfDSni.js";import{t as f}from"./float32-scale-down-wgsl-CdKr8KpA.js";var p=2**20,m=4e-6,h=c(1,p);function g(e){let t=[Math.max(1,Math.ceil(e/128))];for(;t[t.length-1]>1;)t.push(Math.ceil(t[t.length-1]/16));return t}var _=u;function v(e){return`
const COLUMN_COUNT: u32 = ${e}u;
const PAIR_COUNT: u32 = ${e*(e+1)/2}u;

fn getColumnPair(pairIndex: u32) -> vec2<u32> {
  var remaining = pairIndex;
  var first = 0u;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let width = COLUMN_COUNT - column;
    if (remaining < width) {
      first = column;
      break;
    }
    remaining -= width;
  }
  return vec2<u32>(first, first + remaining);
}
`}var y=`
const EXTENT_WORDS: u32 = 4u;

fn getEmptyExtent() -> vec4<f32> {
  // Finite reversed bounds are neutral under min/max, including at the float32 endpoints.
  let largest = bitcast<f32>(0x7f7fffffu);
  return vec4<f32>(largest, largest, -largest, -largest);
}

fn mergeColumnExtent(left: vec4<f32>, right: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(min(left.xy, right.xy), max(left.zw, right.zw));
}
`;function b(e){return`
fn readColumnExtent(index: u32) -> vec4<f32> {
  let offset = ${e}Offset + EXTENT_WORDS * index;
  return vec4<f32>(${e}[offset], ${e}[offset + 1u],
    ${e}[offset + 2u], ${e}[offset + 3u]);
}
`}var x=`
fn writeColumnExtent(index: u32, extent: vec4<f32>) {
  let offset = extentOutputOffset + EXTENT_WORDS * index;
  extentOutput[offset] = extent.x;
  extentOutput[offset + 1u] = extent.y;
  extentOutput[offset + 2u] = extent.z;
  extentOutput[offset + 3u] = extent.w;
}
`,S=d+f+`
struct ColumnFrame {
  origin: f32,
  power: i32,
}

fn getColumnPower(magnitude: f32) -> i32 {
  if (magnitude == 0.0) { return 0i; }
  return max(-126i, frexp(magnitude).exp);
}

fn normalizeColumnValue(value: f32, power: i32) -> f32 {
  // For shifts of 127 or 128, ldexp may return zero even for a normal result.
  if (power > 0i) { return scaleDownFloat32(value, u32(power)); }
  return ldexp(value, -power);
}

fn getColumnFrame(low: f32, high: f32) -> ColumnFrame {
  if (low > high) { return ColumnFrame(0.0, 0i); }
  let power = getColumnPower(max(abs(low), abs(high)));
  let lower = normalizeColumnValue(low, power);
  let upper = normalizeColumnValue(high, power);
  // Use a nearby endpoint when all differences are exact by Sterbenz's lemma.
  if (lower > 0.0 && 0.5 * upper <= lower) { return ColumnFrame(lower, power); }
  if (upper < 0.0 && 0.5 * lower >= upper) { return ColumnFrame(upper, power); }
  return ColumnFrame(0.0, power);
}

fn shiftColumnValue(value: f32, frame: ColumnFrame) -> f32 {
  return normalizeColumnValue(value, frame.power) - frame.origin;
}

fn restoreColumnScale(value: f32, power: i32) -> f32 {
  if (value == 0.0) { return value; }
  let parts = frexp(value);
  let exponent = parts.exp + power;
  // Recognize overflow before ldexp. Do not make a nonfinite intermediate and then test it.
  if (exponent > 128i) { return getNaN(); }
  if (exponent < -149i) { return 0.0; }
  return ldexp(parts.fract, exponent);
}
`,C=`
const MOMENT_WORDS: u32 = 6u;

struct ColumnMoment {
  count: f32,
  mean: vec2<f32>,
  // First variance numerator, second variance numerator, cross-product numerator.
  scatter: vec3<f32>,
}

fn mergeColumnMoments(left: ColumnMoment, right: ColumnMoment) -> ColumnMoment {
  if (left.count == 0.0) { return right; }
  if (right.count == 0.0) { return left; }
  let count = left.count + right.count;
  let fraction = right.count / count;
  let difference = right.mean - left.mean;
  // Between-group scatter is n_left*n_right/n times the outer product of the mean difference.
  let between = vec3<f32>(difference.x * difference.x, difference.y * difference.y,
    difference.x * difference.y) * (left.count * fraction);
  return ColumnMoment(count, left.mean + fraction * difference,
    left.scatter + right.scatter + between);
}
`;function w(e,t){return e*(e+1)/2*6+(t?e*3:0)}function T(e,t){return`
const MOMENT_PAIR_COUNT: u32 = ${e*(e+1)/2}u;
const MOMENT_TILE_WORDS: u32 = ${w(e,t)}u;

fn getColumnMomentWord(index: u32) -> u32 {
  return (index / MOMENT_PAIR_COUNT) * MOMENT_TILE_WORDS + (index % MOMENT_PAIR_COUNT) * MOMENT_WORDS;
}
${t?`
fn getColumnSumWord(tile: u32, column: u32) -> u32 {
  return tile * MOMENT_TILE_WORDS + MOMENT_PAIR_COUNT * MOMENT_WORDS + 3u * column;
}
`:``}
`}function E(e){return`
fn readColumnMoment(index: u32) -> ColumnMoment {
  let offset = ${e}Offset + getColumnMomentWord(index);
  return ColumnMoment(bitcast<f32>(${e}[offset]),
    vec2<f32>(bitcast<f32>(${e}[offset + 1u]), bitcast<f32>(${e}[offset + 2u])),
    vec3<f32>(bitcast<f32>(${e}[offset + 3u]), bitcast<f32>(${e}[offset + 4u]),
      bitcast<f32>(${e}[offset + 5u])));
}
`}function D(e){return`
fn readColumnSum(tile: u32, column: u32) -> vec3<u32> {
  let offset = ${e}Offset + getColumnSumWord(tile, column);
  return vec3<u32>(${e}[offset], ${e}[offset + 1u], ${e}[offset + 2u]);
}
`}var O=`
fn writeColumnMoment(index: u32, moment: ColumnMoment) {
  let offset = momentOutputOffset + getColumnMomentWord(index);
  momentOutput[offset] = bitcast<u32>(moment.count);
  momentOutput[offset + 1u] = bitcast<u32>(moment.mean.x);
  momentOutput[offset + 2u] = bitcast<u32>(moment.mean.y);
  momentOutput[offset + 3u] = bitcast<u32>(moment.scatter.x);
  momentOutput[offset + 4u] = bitcast<u32>(moment.scatter.y);
  momentOutput[offset + 5u] = bitcast<u32>(moment.scatter.z);
}
`,k=`
fn writeColumnSum(tile: u32, column: u32, sum: vec3<u32>) {
  let offset = momentOutputOffset + getColumnSumWord(tile, column);
  momentOutput[offset] = sum.x;
  momentOutput[offset + 1u] = sum.y;
  momentOutput[offset + 2u] = sum.z;
}
`;function A(e,t,n,r,i){s(n,r,`${e} ${t}`,e),a(e,t,n,i)}function j(t,n){let{values:r,mask:i,columnCount:a}=n;o(t,`columnCount`,a,1,16),s(r,[`float32`],`${t} values`,t),e(t,r.length%a===0,`values.length must be a multiple of columnCount`);let c=r.length/a;return o(t,`rowCount (values.length / columnCount)`,c,0,p),i&&A(t,`mask`,i,[`uint32`],r.length),c}function M(e,a,o,s,c,u,d){let{values:f,mask:p,columnCount:m}=s,g=m*(m+1)/2,A=u[0],j=w(m,d);i(e.device,a,`column moment scratch`,A*j*Uint32Array.BYTES_PER_ELEMENT,`reduce rowCount or columnCount`),d&&i(e.device,a,`complete-case row scratch`,c*Uint32Array.BYTES_PER_ELEMENT,`reduce rowCount`);let M=[],F=d?t(e,`${a}-internal-complete-rows`,`uint32`,c):void 0,I=n(`values`,f),L=p?[n(`maskWords`,p)]:[],R=v(m);F&&M.push(r(e,{id:`${a}-complete-rows`,operation:o,invocationCount:c,bindings:[I,...L,n(`completeRows`,F,`read_write`)],declarations:_+R,body:`
var keep = true;
for (var column = 0u; column < COLUMN_COUNT; column++) {
  let cell = index * COLUMN_COUNT + column;
  if (!isFiniteValue(values[valuesOffset + cell]) ${p?`|| maskWords[maskWordsOffset + cell] == 0u`:``}) {
    keep = false;
    break;
  }
}
completeRows[completeRowsOffset + index] = select(0u, 1u, keep);`}));let z=[I,...F?[n(`completeRows`,F)]:L],B=`
let pairIndex = index % PAIR_COUNT;
let columns = getColumnPair(pairIndex);
let firstRow = (index / PAIR_COUNT) * 128u;
let endRow = min(firstRow + 128u, ROW_COUNT);`,V=`
  ${F?`if (completeRows[completeRowsOffset + row] == 0u) { continue; }`:``}
  let firstCell = row * COLUMN_COUNT + columns.x;
  let secondCell = row * COLUMN_COUNT + columns.y;
  let pairValues = vec2<f32>(values[valuesOffset + firstCell], values[valuesOffset + secondCell]);
  ${F?``:`if (!isFiniteValue(pairValues.x) || !isFiniteValue(pairValues.y)
    ${p?`|| maskWords[maskWordsOffset + firstCell] == 0u || maskWords[maskWordsOffset + secondCell] == 0u`:``}) {
    continue;
  }`}`,H=t(e,`${a}-internal-extents-0`,`float32`,A*g*4);M.push(r(e,{id:`${a}-tile-extents`,operation:o,invocationCount:A*g,bindings:[...z,n(`extentOutput`,H,`read_write`)],declarations:_+R+y+x+`override ROW_COUNT: u32;`,constants:{ROW_COUNT:c},body:`${B}
var extent = getEmptyExtent();
for (var row = firstRow; row < endRow; row++) {
  ${V}
  extent = mergeColumnExtent(extent, vec4<f32>(pairValues, pairValues));
}
writeColumnExtent(index, extent);`}));for(let i=1;i<u.length;i++){let s=t(e,`${a}-internal-extents-${i}`,`float32`,u[i]*g*4);M.push(r(e,{id:`${a}-merge-extents-${i}`,operation:o,invocationCount:u[i]*g,bindings:[n(`extentInput`,H),n(`extentOutput`,s,`read_write`)],declarations:y+b(`extentInput`)+x+N(g),constants:{PREVIOUS_TILE_COUNT:u[i-1]},body:`
var extent = getEmptyExtent();
${P}
  extent = mergeColumnExtent(extent, readColumnExtent(tile * PAIR_COUNT + pairIndex));
}
writeColumnExtent(index, extent);`})),H=s}let U=t(e,`${a}-internal-moments-0`,`uint32`,A*j),W=C+T(m,d),G=d?l+k:``;M.push(r(e,{id:`${a}-tile-moments`,operation:o,invocationCount:A*g,bindings:[...z,n(`extents`,H),n(`momentOutput`,U,`read_write`)],declarations:_+R+y+b(`extents`)+S+W+O+G+`override ROW_COUNT: u32;`,constants:{ROW_COUNT:c},body:`${B}
let extent = readColumnExtent(pairIndex);
let firstFrame = getColumnFrame(extent.x, extent.z);
let secondFrame = getColumnFrame(extent.y, extent.w);
var moment: ColumnMoment;
${d?`var sum = vec3<u32>(0u);`:``}
for (var row = firstRow; row < endRow; row++) {
  ${V}
  let shifted = vec2<f32>(shiftColumnValue(pairValues.x, firstFrame),
    shiftColumnValue(pairValues.y, secondFrame));
  moment = mergeColumnMoments(moment, ColumnMoment(1.0, shifted, vec3<f32>(0.0)));
  ${d?`if (columns.x == columns.y) {
    sum = addFixedPoint(sum, quantizeFixedPoint(shifted.x, ${h}i));
  }`:``}
}
writeColumnMoment(index, moment);
${d?`if (columns.x == columns.y) {
  writeColumnSum(index / PAIR_COUNT, columns.x, sum);
}`:``}`}));for(let i=1;i<u.length;i++){let s=t(e,`${a}-internal-moments-${i}`,`uint32`,u[i]*j);M.push(r(e,{id:`${a}-merge-moments-${i}`,operation:o,invocationCount:u[i]*g,bindings:[n(`momentInput`,U),n(`momentOutput`,s,`read_write`)],declarations:W+E(`momentInput`)+O+G+R+(d?D(`momentInput`):``)+`override PREVIOUS_TILE_COUNT: u32;`,constants:{PREVIOUS_TILE_COUNT:u[i-1]},body:`
var moment: ColumnMoment;
${d?`let columns = getColumnPair(index % PAIR_COUNT);
var sum = vec3<u32>(0u);`:``}
${P}
  moment = mergeColumnMoments(moment, readColumnMoment(tile * PAIR_COUNT + pairIndex));
  ${d?`if (columns.x == columns.y) {
    sum = addFixedPoint(sum, readColumnSum(tile, columns.x));
  }`:``}
}
writeColumnMoment(index, moment);
${d?`if (columns.x == columns.y) {
  writeColumnSum(index / PAIR_COUNT, columns.x, sum);
}`:``}`})),U=s}return{nodes:M,extents:H,moments:U,completeRows:F,pairCount:g}}function N(e){return`
const PAIR_COUNT: u32 = ${e}u;
override PREVIOUS_TILE_COUNT: u32;
`}var P=`
let pairIndex = index % PAIR_COUNT;
let firstTile = (index / PAIR_COUNT) * 16u;
let endTile = min(firstTile + 16u, PREVIOUS_TILE_COUNT);
for (var tile = firstTile; tile < endTile; tile++) {`;export{y as a,T as c,E as d,D as f,g as h,_ as i,v as l,m,A as n,S as o,h as p,j as r,C as s,M as t,b as u};