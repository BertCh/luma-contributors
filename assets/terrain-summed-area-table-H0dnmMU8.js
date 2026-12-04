import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./gpu-scan-DYqXBYCv.js";import{t as n}from"./gpu-uint64-scan--vn3YvRq.js";import{t as r}from"./gpu-transpose-dANiRTAd.js";import{s as i,u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as o}from"./raster-band-utils-CSuUYOxG.js";import{O as s,f as c}from"./gpu-contributor-utils-OuVhDNj4.js";function l(e){return c(e,12)}var u=2147483520,d=`
${o}
const MAXIMUM_QUANTIZED: f32 = ${a(u)};
fn add64(left: vec2<u32>, right: vec2<u32>) -> vec2<u32> {
  let low = left.x + right.x;
  return vec2<u32>(low, left.y + right.y + select(0u, 1u, low < left.x));
}
fn subtract64(left: vec2<u32>, right: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(left.x - right.x, left.y - right.y - select(0u, 1u, left.x < right.x));
}
fn multiplyWide32(left: u32, right: u32) -> vec2<u32> {
  let left0 = left & 0xffffu;
  let left1 = left >> 16u;
  let right0 = right & 0xffffu;
  let right1 = right >> 16u;
  let product00 = left0 * right0;
  let product01 = left0 * right1;
  let product10 = left1 * right0;
  let product11 = left1 * right1;
  let middle = (product00 >> 16u) + (product01 & 0xffffu) + (product10 & 0xffffu);
  return vec2<u32>(
    (product00 & 0xffffu) | (middle << 16u),
    product11 + (product01 >> 16u) + (product10 >> 16u) + (middle >> 16u)
  );
}
fn multiply64By32(left: vec2<u32>, right: u32) -> vec2<u32> {
  let wide = multiplyWide32(left.x, right);
  return vec2<u32>(wide.x, wide.y + left.y * right);
}
fn negate64(value: vec2<u32>) -> vec2<u32> {
  return subtract64(vec2<u32>(0u, 0u), value);
}
fn unsigned64ToFloat(value: vec2<u32>) -> f32 {
  return f32(value.y) * 4294967296.0 + f32(value.x);
}
// Converts the magnitude, not the two's-complement words: f32(hi) * 2^32 + f32(lo) of a small
// negative value cancels -2^32 against a low word rounded up to 2^32.
fn signed64ToFloat(value: vec2<u32>) -> f32 {
  if (bitcast<i32>(value.y) < 0i) {
    return -unsigned64ToFloat(negate64(value));
  }
  return unsigned64ToFloat(value);
}
fn isQuantizable(elevation: f32) -> bool {
  return isFiniteValue(elevation) && abs(elevation * INVERSE_QUANTUM) <= MAXIMUM_QUANTIZED;
}
fn quantizeElevation(elevation: f32) -> i32 {
  return i32(round(elevation * INVERSE_QUANTUM));
}`,f=`let elevation = elevationValues[elevationValuesOffset + index];
  let isValid = elevationValidity[elevationValidityOffset + index] != 0u && isQuantizable(elevation);
  var quantized = 0i;
  if (isValid) {
    quantized = quantizeElevation(elevation);
  }`,p=`
const ABSOLUTE_LIMIT: f32 = ${a(2**62)};
fn getSigned64FromInteger(integer: f32) -> vec2<u32> {
  let magnitude = abs(integer);
  let high = floor(magnitude * ${a(2**-32)});
  let words = vec2<u32>(u32(magnitude - high * 4294967296.0), u32(high));
  return select(words, negate64(words), integer < 0.0);
}`,m=`let scaled = elevationValues[elevationValuesOffset + index] * INVERSE_QUANTUM;
  let rounded = round(scaled);
  let anchorScaled = anchor[anchorOffset] * INVERSE_QUANTUM;
  var isValid = elevationValidity[elevationValidityOffset + index] != 0u &&
    isFiniteValue(scaled) && abs(rounded) < ABSOLUTE_LIMIT &&
    isFiniteValue(anchorScaled) && abs(anchorScaled) < ABSOLUTE_LIMIT;
  var quantized = 0i;
  if (isValid) {
    let offset = subtract64(getSigned64FromInteger(rounded), getSigned64FromInteger(anchorScaled));
    let low = bitcast<i32>(offset.x);
    isValid = offset.y == select(0u, 0xffffffffu, low < 0i) &&
      low >= -${u}i && low <= ${u}i;
    if (isValid) {
      quantized = low;
    }
  }`;function h(c,u){let{id:h,width:g,height:_}=u,v=u.includeSquares??!0,y=v?3:2,b=v?2:1,x=y-1,S=g*_;s(h,`summed-area table cells`,S,l(c.device));let C=t=>({low:e(c,`${h}-summed-area-${t}-low`,`uint32`,y*S),high:e(c,`${h}-summed-area-${t}-high`,`uint32`,b*S)}),w=C(`first`),T=C(`second`),E=(e,t)=>c.createDataView(e.buffer,{format:`uint32`,length:S,byteOffset:e.byteOffset+t*S*4}),D=u.elevation.validity;if(!D)throw Error(`${h} summed-area table requires a canonical elevation band`);let O=u.originRelative?e(c,`${h}-anchor-index`,`uint32`,1):void 0,k=u.originRelative?e(c,`${h}-anchor`,`float32`,1):void 0,A=[];O&&k&&A.push(i(c,{id:`${h}-anchor-reset`,operation:`GPUTerrainTopographicPosition`,bindings:[{name:`anchorIndex`,view:O,type:`u32`,access:`read_write`}],invocationCount:1,body:`anchorIndex[anchorIndexOffset] = 0xffffffffu;`}),i(c,{id:`${h}-anchor-select`,operation:`GPUTerrainTopographicPosition`,bindings:[{name:`values`,view:u.elevation.storage.values,type:`f32`,access:`read`},{name:`validity`,view:D,type:`u32`,access:`read`},{name:`anchorIndex`,view:O,type:`atomic<u32>`,access:`read_write`}],invocationCount:S,declarations:o,body:`if (validity[validityOffset + index] != 0u && isFiniteValue(values[valuesOffset + index])) {
          atomicMin(&anchorIndex[anchorIndexOffset], index);
        }`}),i(c,{id:`${h}-anchor-publish`,operation:`GPUTerrainTopographicPosition`,bindings:[{name:`values`,view:u.elevation.storage.values,type:`f32`,access:`read`},{name:`anchorIndex`,view:O,type:`u32`,access:`read`},{name:`anchor`,view:k,type:`f32`,access:`read_write`}],invocationCount:1,body:`let first = anchorIndex[anchorIndexOffset];
          var origin = 0.0;
          if (first != 0xffffffffu) { origin = values[valuesOffset + first]; }
          // Snap only small anchors; large f32 values already lie on the quantum lattice.
          if (abs(origin) < ${a(u.quantum*2**23)}) {
            origin = round(origin * ${a(1/u.quantum)}) * ${a(u.quantum)};
          }
          anchor[anchorOffset] = origin;`})),A.push(i(c,{id:`${h}-summed-area-quantize`,operation:`GPUTerrainTopographicPosition`,variant:`quantize`,bindings:[{name:`elevationValues`,view:u.elevation.storage.values,type:`f32`,access:`read`},...k?[{name:`anchor`,view:k,type:`f32`,access:`read`}]:[],{name:`elevationValidity`,view:D,type:`u32`,access:`read`},{name:`lowPlanes`,view:w.low,type:`u32`,access:`read_write`},{name:`highPlanes`,view:w.high,type:`u32`,access:`read_write`}],invocationCount:S,declarations:`const PIXEL_COUNT: u32 = ${S}u;
const INVERSE_QUANTUM: f32 = ${a(1/u.quantum)};
${d}${k?p:``}`,body:`${k?m:f}
  lowPlanes[lowPlanesOffset + index] = bitcast<u32>(quantized);
  lowPlanes[lowPlanesOffset + ${x}u * PIXEL_COUNT + index] = select(0u, 1u, isValid);
  highPlanes[highPlanesOffset + index] = select(0u, 0xffffffffu, quantized < 0i);${v?`
  let magnitude = u32(abs(quantized));
  let square = multiplyWide32(magnitude, magnitude);
  lowPlanes[lowPlanesOffset + PIXEL_COUNT + index] = square.x;
  highPlanes[highPlanesOffset + PIXEL_COUNT + index] = square.y;`:``}`}));let j=(e,r,i)=>{for(let[t,a]of v?[[`sum`,0],[`square`,1]]:[[`sum`,0]])A.push(...new n({id:`${h}-summed-area-${e}-${t}`,inputLow:E(r.low,a),inputHigh:E(r.high,a),outputLow:E(i.low,a),outputHigh:E(i.high,a)}).getCommandNodes(c));A.push(...new t({id:`${h}-summed-area-${e}-count`,input:E(r.low,x),output:E(i.low,x),mode:`inclusive`}).getCommandNodes(c))};j(`rows`,w,T);for(let[e,t]of[[`low`,y],[`high`,b]])for(let n=0;n<t;n++)A.push(...new r({id:`${h}-summed-area-transpose-${e}-${n}`,input:E(T[e],n),output:E(w[e],n),rows:_,columns:g}).getCommandNodes(c));return j(`columns`,w,T),{lowTable:T.low,highTable:T.high,anchor:k,nodes:A}}var g=`
struct TerrainBoxSums {
  sum: vec2<u32>,
  square: vec2<u32>,
  count: u32,
}
fn readTablePlane64(plane: u32, linearIndex: i32) -> vec2<u32> {
  if (linearIndex < 0i) {
    return vec2<u32>(0u, 0u);
  }
  let offset = plane * PIXEL_COUNT + u32(linearIndex);
  return vec2<u32>(lowTable[lowTableOffset + offset], highTable[highTableOffset + offset]);
}
fn readTableCount(linearIndex: i32) -> u32 {
  if (linearIndex < 0i) {
    return 0u;
  }
  return lowTable[lowTableOffset + 2u * PIXEL_COUNT + u32(linearIndex)];
}
fn readColumnRange(column: i32, firstRow: i32, lastRow: i32) -> TerrainBoxSums {
  var upper: i32;
  var lower: i32;
  if (column >= 0i) {
    upper = column * i32(HEIGHT) + lastRow;
    lower = column * i32(HEIGHT) + firstRow - 1i;
  } else {
    let lastColumnStart = (i32(WIDTH) - 1i) * i32(HEIGHT);
    upper = lastColumnStart + lastRow - 1i;
    lower = lastColumnStart + max(firstRow, 1i) - 2i;
  }
  return TerrainBoxSums(
    subtract64(readTablePlane64(0u, upper), readTablePlane64(0u, lower)),
    subtract64(readTablePlane64(1u, upper), readTablePlane64(1u, lower)),
    readTableCount(upper) - readTableCount(lower)
  );
}
fn readBoxSums(firstColumn: i32, lastColumn: i32, firstRow: i32, lastRow: i32) -> TerrainBoxSums {
  let right = readColumnRange(lastColumn, firstRow, lastRow);
  let left = readColumnRange(firstColumn - 1i, firstRow, lastRow);
  return TerrainBoxSums(
    subtract64(right.sum, left.sum),
    subtract64(right.square, left.square),
    right.count - left.count
  );
}`,_=`
struct TerrainBoxSums {
  sum: vec2<u32>,
  count: u32,
}
fn readTableSum64(linearIndex: i32) -> vec2<u32> {
  if (linearIndex < 0i) {
    return vec2<u32>(0u, 0u);
  }
  return vec2<u32>(lowTable[lowTableOffset + u32(linearIndex)], highTable[highTableOffset + u32(linearIndex)]);
}
fn readTableCount(linearIndex: i32) -> u32 {
  if (linearIndex < 0i) {
    return 0u;
  }
  return lowTable[lowTableOffset + PIXEL_COUNT + u32(linearIndex)];
}
fn readColumnRange(column: i32, firstRow: i32, lastRow: i32) -> TerrainBoxSums {
  var upper: i32;
  var lower: i32;
  if (column >= 0i) {
    upper = column * i32(HEIGHT) + lastRow;
    lower = column * i32(HEIGHT) + firstRow - 1i;
  } else {
    let lastColumnStart = (i32(WIDTH) - 1i) * i32(HEIGHT);
    upper = lastColumnStart + lastRow - 1i;
    lower = lastColumnStart + max(firstRow, 1i) - 2i;
  }
  return TerrainBoxSums(
    subtract64(readTableSum64(upper), readTableSum64(lower)),
    readTableCount(upper) - readTableCount(lower)
  );
}
fn readBoxSums(firstColumn: i32, lastColumn: i32, firstRow: i32, lastRow: i32) -> TerrainBoxSums {
  let right = readColumnRange(lastColumn, firstRow, lastRow);
  let left = readColumnRange(firstColumn - 1i, firstRow, lastRow);
  return TerrainBoxSums(subtract64(right.sum, left.sum), right.count - left.count);
}`;export{l as a,h as i,_ as n,d as r,g as t};