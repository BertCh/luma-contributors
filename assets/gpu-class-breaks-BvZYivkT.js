import{t as e}from"./classification-kernel-node-B6qbDy_U.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,h as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-sort-DJW-ayr2.js";import{t as o}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as s}from"./column-classification-shared-BYgWGx4H.js";import{C as c,_ as l,g as u,j as d,r as f,u as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as g}from"./dist-DkmyNt-b.js";import{t as _}from"./column-quantiles-nodes-BuLNKdBI.js";import{n as v,t as y}from"./order-statistic-wgsl-q-L2t-35.js";import{C as b,c as x,o as S,s as C,u as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as T}from"./float32-scale-down-wgsl-CdKr8KpA.js";import{t as E}from"./gpu-scan-DYqXBYCv.js";import{t as D}from"./gpu-uint64-scan--vn3YvRq.js";import{a as O,i as k,r as A,t as j}from"./column-classification-rows-Bksf58W8.js";var M=2048,N={method:0,classCount:1,layerCursor:2,refinementCursor:3,refinementMoved:4,refinementDone:5},P={minimumKey:0,maximumKey:1,validCount:2,finiteCount:3},F={done:0,breakCount:1,thresholdKey:2,previousCount:3},I=`
struct Moments {
  count: f32,
  mean: f32,
  m2: f32,
  minimum: f32,
  maximum: f32,
}

fn mergeMoments(left: Moments, right: Moments) -> Moments {
  if (right.count == 0.0) {
    return left;
  }
  if (left.count == 0.0) {
    return right;
  }
  let count = left.count + right.count;
  let delta = right.mean - left.mean;
  let mean = left.mean + delta * (right.count / count);
  let m2 = left.m2 + right.m2 + delta * delta * (left.count * right.count / count);
  return Moments(count, mean, m2, min(left.minimum, right.minimum), max(left.maximum, right.maximum));
}

fn emptyMoments() -> Moments {
  return Moments(0.0, 0.0, 0.0, 0.0, 0.0);
}

var<workgroup> sharedMoments: array<Moments, 256>;
var<workgroup> gateShared: u32;

fn reduceSharedMoments(local: u32) {
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (local < stride) {
      sharedMoments[local] = mergeMoments(sharedMoments[local], sharedMoments[local + stride]);
    }
  }
}
`,L=3;function R(e,t,n){return{condition:{id:`${e}-gate`,source:`gpu`,mode:`indirect`,buffer:t.buffer,byteOffset:t.byteOffset+n*L*4},extraResources:[{buffer:t,usage:`indirect`}]}}function z(e,t){let n=o(t.operation,Math.max(t.invocationCount,1),t.workgroupSize,e.device.limits.maxComputeWorkgroupsPerDimension),r=t.slot*L;return`dispatch[dispatchOffset + ${r}u] = select(0u, ${n.x}u, ${t.activeExpression});
  dispatch[dispatchOffset + ${r+1}u] = ${n.y}u;
  dispatch[dispatchOffset + ${r+2}u] = ${n.z}u;`}function ee(t,r){let{id:i,operation:a,values:o,mask:c,state:l,partials:u,moments:d,slot:f,gate:p,indirectGates:m}=r,h=o.length,g=Math.ceil(h/M),_=p.kind===`head-tail`?p.headTail:void 0,v=p.kind===`head-tail`?`state[stateOffset + ${N.method}u] == ${p.methodCode}u && headTail[headTailOffset + ${F.done}u] == 0u`:`state[stateOffset + ${N.method}u] == ${p.methodCode}u`,y=n(t,`${i}-origin`,`float32`,1),b=[{name:`values`,view:o,type:`f32`,access:`read`},...c?[{name:`rowMask`,view:c,type:`u32`,access:`read`}]:[],{name:`state`,view:l,type:`u32`,access:`read`},..._?[{name:`headTail`,view:_,type:`u32`,access:`read`}]:[]],x=e(t,{id:`${i}-origin`,operation:a,variant:`moments-origin`,bindings:[...b,{name:`origin`,view:y,type:`f32`,access:`read_write`}],invocationCount:256,workgroupSize:256,workgroupCollective:!0,...m?.merge,declarations:`fn getMomentRowCount() -> u32 { return arrayLength(&values) - valuesOffset; }
${s}
var<workgroup> firstRows: array<u32, 256>;
var<workgroup> gateShared: u32;`,body:`let local = localInvocationIndex;
  if (local == 0u) {
    gateShared = select(0u, 1u, ${v});
  }
  if (workgroupUniformLoad(&gateShared) == 0u) {
    return;
  }
  ${_?`let thresholdKey = headTail[headTailOffset + ${F.thresholdKey}u];`:``}
  var firstRow = getMomentRowCount();
  for (var row = local; row < getMomentRowCount(); row += 256u) {
    let value = values[valuesOffset + row];
    var include = (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
    ${c?`include = include && rowMask[rowMaskOffset + row] != 0u;`:``}
    ${_?`include = include && getOrderedKey(value) > thresholdKey;`:``}
    if (include) {
      firstRow = row;
      break;
    }
  }
  firstRows[local] = firstRow;
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    workgroupBarrier();
    if (local < stride) {
      firstRows[local] = min(firstRows[local], firstRows[local + stride]);
    }
  }
  if (local == 0u) {
    var pivot = 0.0;
    if (firstRows[0] < getMomentRowCount()) {
      pivot = values[valuesOffset + firstRows[0]];
    }
    origin[originOffset] = pivot;
  }`}),S=[{name:`values`,view:o,type:`f32`,access:`read`},...c?[{name:`rowMask`,view:c,type:`u32`,access:`read`}]:[],{name:`state`,view:l,type:`u32`,access:`read`},..._?[{name:`headTail`,view:_,type:`u32`,access:`read`}]:[],{name:`origin`,view:y,type:`f32`,access:`read`},{name:`partials`,view:u,type:`f32`,access:`read_write`}],C=e(t,{id:`${i}-tile`,operation:a,variant:`moments-tile`,bindings:S,invocationCount:g*256,workgroupSize:256,workgroupCollective:!0,...m?.tile,declarations:`fn getMomentRowCount() -> u32 { return arrayLength(&values) - valuesOffset; }
const TILE_SIZE: u32 = ${M}u;
const ROWS_PER_INVOCATION: u32 = 8u;
${s}
${I}
var<workgroup> centeredValueBits: array<u32, ${M}>;`,body:`let local = localInvocationIndex;
  if (local == 0u) {
    gateShared = select(0u, 1u, ${v});
  }
  if (workgroupUniformLoad(&gateShared) == 0u) {
    return;
  }
  let tile = workgroupIndex;
  ${_?`let thresholdKey = headTail[headTailOffset + ${F.thresholdKey}u];`:``}
  let pivot = origin[originOffset];
  for (var step = 0u; step < ROWS_PER_INVOCATION; step = step + 1u) {
    // Uniform trip count: rows past the end are skipped by a predicate, never by a break, so
    // the barriers after the loop stay in uniform control flow.
    let row = min(tile * TILE_SIZE + step * 256u + local, getMomentRowCount() - 1u);
    let inRange = tile * TILE_SIZE + step * 256u + local < getMomentRowCount();
    let value = values[valuesOffset + row];
    var include = inRange && (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
    ${c?`include = include && rowMask[rowMaskOffset + row] != 0u;`:``}
    ${_?`include = include && getOrderedKey(value) > thresholdKey;`:``}
    centeredValueBits[step * 256u + local] = select(0x7fc00000u, bitcast<u32>(value - pivot), include);
  }
  workgroupBarrier();
  var accumulated = emptyMoments();
  for (var step = 0u; step < ROWS_PER_INVOCATION; step += 1u) {
    // Read another invocation's materialized subtraction, so the optimizer cannot reassociate
    // (value - pivot) - mean into value - (pivot + mean) at the original large offset.
    let tileRow = step * 256u + (local ^ 128u);
    let shifted = bitcast<f32>(centeredValueBits[tileRow]);
    // Only the NaN sentinel excludes a row; an overflowing finite difference still counts.
    if ((bitcast<u32>(shifted) & 0x7fffffffu) <= 0x7f800000u) {
      let value = values[valuesOffset + tile * TILE_SIZE + tileRow];
      accumulated = mergeMoments(accumulated, Moments(1.0, shifted, 0.0, value, value));
    }
  }
  sharedMoments[local] = accumulated;
  reduceSharedMoments(local);
  if (local == 0u) {
    let record = sharedMoments[0];
    let base = partialsOffset + tile * 6u;
    partials[base] = record.count;
    partials[base + 1u] = record.mean;
    partials[base + 2u] = record.m2;
    partials[base + 3u] = record.minimum;
    partials[base + 4u] = record.maximum;
    partials[base + 5u] = select(0.0, pivot, record.count > 0.0);
  }`}),w=[{name:`state`,view:l,type:`u32`,access:`read`},..._?[{name:`headTail`,view:_,type:`u32`,access:`read`}]:[],{name:`origin`,view:y,type:`f32`,access:`read`},{name:`partials`,view:u,type:`f32`,access:`read`},{name:`moments`,view:d,type:`f32`,access:`read_write`}];return[x,C,e(t,{id:`${i}-merge`,operation:a,variant:`moments-merge`,bindings:w,invocationCount:256,workgroupSize:256,workgroupCollective:!0,...m?.merge,declarations:`fn getMomentTileCount() -> u32 { return (arrayLength(&partials) - partialsOffset) / 6u; }
fn getMomentStepCount() -> u32 { return (getMomentTileCount() + 255u) / 256u; }
${I}`,body:`let local = localInvocationIndex;
  if (local == 0u) {
    gateShared = select(0u, 1u, ${v});
  }
  if (workgroupUniformLoad(&gateShared) == 0u) {
    return;
  }
  var accumulated = emptyMoments();
  for (var step = 0u; step < getMomentStepCount(); step = step + 1u) {
    let tile = step * 256u + local;
    if (tile < getMomentTileCount()) {
      let base = partialsOffset + tile * 6u;
      accumulated = mergeMoments(
        accumulated,
        Moments(partials[base], partials[base + 1u], partials[base + 2u], partials[base + 3u], partials[base + 4u])
      );
    }
  }
  sharedMoments[local] = accumulated;
  reduceSharedMoments(local);
  if (local == 0u) {
    let record = sharedMoments[0];
    let base = momentsOffset + ${f*6}u;
    moments[base] = record.count;
    moments[base + 1u] = select(0.0, origin[originOffset] + record.mean, record.count > 0.0);
    moments[base + 2u] = record.m2;
    moments[base + 3u] = record.minimum;
    moments[base + 4u] = record.maximum;
    moments[base + 5u] = 0.0;
  }`})]}function B(e){return Math.ceil(e/M)}var te=`
fn getBinIndex(value: f32, minimum: f32, width: f32) -> u32 {
  let difference = value - minimum;
  var bin = floor(difference / width);
  bin = clamp(bin, 0.0, f32(BIN_COUNT - 1u));
  if (difference < bin * width) {
    bin = bin - 1.0;
  } else if (difference >= (bin + 1.0) * width) {
    bin = bin + 1.0;
  }
  return u32(clamp(bin, 0.0, f32(BIN_COUNT - 1u)));
}
`,ne=1024,V=`
fn addWide(left: vec2<u32>, right: vec2<u32>) -> vec2<u32> {
  let low = left.x + right.x;
  let carry = select(0u, 1u, low < left.x);
  return vec2<u32>(low, left.y + right.y + carry);
}

fn subtractWide(left: vec2<u32>, right: vec2<u32>) -> vec2<u32> {
  let low = left.x - right.x;
  let borrow = select(0u, 1u, left.x < right.x);
  return vec2<u32>(low, left.y - right.y - borrow);
}

// Full 32 x 32 -> 64 bit product from 16-bit limbs; no partial product exceeds 2^32.
fn multiplyWide(left: u32, right: u32) -> vec2<u32> {
  let leftLow = left & 0xffffu;
  let leftHigh = left >> 16u;
  let rightLow = right & 0xffffu;
  let rightHigh = right >> 16u;
  let lowProduct = leftLow * rightLow;
  let crossA = leftLow * rightHigh;
  let crossB = leftHigh * rightLow;
  let highProduct = leftHigh * rightHigh;
  let cross = crossA + crossB;
  let crossCarry = select(0u, 1u, cross < crossA);
  let low = lowProduct + ((cross & 0xffffu) << 16u);
  let lowCarry = select(0u, 1u, low < lowProduct);
  return vec2<u32>(low, highProduct + (cross >> 16u) + (crossCarry << 16u) + lowCarry);
}

// Product modulo 2^64.
fn multiplyWideLow(left: vec2<u32>, right: vec2<u32>) -> vec2<u32> {
  let product = multiplyWide(left.x, right.x);
  return vec2<u32>(product.x, product.y + left.x * right.y + left.y * right.x);
}

fn wideToUnsignedFloat(value: vec2<u32>) -> f32 {
  return f32(value.y) * 4294967296.0 + f32(value.x);
}

// A small negative number has a huge low word in two's complement, so convert the magnitude.
fn wideToSignedFloat(value: vec2<u32>) -> f32 {
  if (bitcast<i32>(value.y) < 0) {
    return -wideToUnsignedFloat(subtractWide(vec2<u32>(0u, 0u), value));
  }
  return wideToUnsignedFloat(value);
}

fn getClassCost(count: u32, sum: vec2<u32>, squares: vec2<u32>) -> f32 {
  if (count == 0u) {
    return 0.0;
  }
  let countFloat = f32(count);
  let center = i32(round(wideToSignedFloat(sum) / countFloat));
  let centerBits = bitcast<u32>(center);
  let centerWide = vec2<u32>(centerBits, select(0u, 0xffffffffu, (center < 0)));
  let centeredSum = bitcast<i32>(sum.x - centerBits * count);
  let crossTerm = multiplyWideLow(centerWide, sum);
  let centerSquared = multiplyWideLow(centerWide, centerWide);
  let centeredSquares = addWide(
    subtractWide(squares, addWide(crossTerm, crossTerm)),
    multiplyWideLow(centerSquared, vec2<u32>(count, 0u))
  );
  let centeredSumFloat = f32(centeredSum);
  let correction = centeredSumFloat * centeredSumFloat / countFloat;
  return max(wideToUnsignedFloat(centeredSquares) - correction, 0.0);
}
`,H={"equal-interval":0,quantile:1,"standard-deviation":2,"head-tail":3,"box-plot":4,"maximum-breaks":5,"natural-breaks":6,custom:7},U=Object.keys(H);function W(e){return 8+e+1}function re(e,n,r=new Float32Array(W(n))){let i=W(n);if(r.length<i)throw Error(`GPUClassBreaks parameter target must hold ${i} elements`);let{method:a}=e,o=H[a];if(!Object.hasOwn(H,a))throw Error(`GPUClassBreaks unknown method ${String(a)}; method must be ${U.join(`, `)}`);let s=a===`custom`?Array.from(e.customEdges??[]):[],c=e.classCount??5;if(a===`box-plot`)c=6;else if(a===`custom`){let e=s.length;if(e<2)throw Error(`GPUClassBreaks custom needs at least two edges`);c=e-1}l(`GPUClassBreaks`,`classCount`,c,1,n);let{standardDeviationInterval:u,headTailRatio:d,boxPlotHinge:f}=e;for(let[e,t]of[[`standardDeviationInterval`,u],[`headTailRatio`,d],[`boxPlotHinge`,f]])t!==void 0&&h(`GPUClassBreaks`,e,t);if(a===`custom`&&s.some(Number.isNaN))throw Error(`GPUClassBreaks custom edges must not be NaN`);if(a===`custom`){let e=s;for(let n=1;n<e.length;n++)t(`GPUClassBreaks`,Math.fround(e[n-1])<=Math.fround(e[n]),`customEdges[${n-1}] (${e[n-1]}, packed ${Math.fround(e[n-1])}) must be <= customEdges[${n}] (${e[n]}, packed ${Math.fround(e[n])}); supply nondecreasing edges`)}if(r.fill(NaN,0,i),r[0]=o,r[1]=c,r[2]=u??1,r[3]=d??.4,r[4]=f??1.5,r[5]=0,r[6]=0,r[7]=0,a===`quantile`)for(let e=1;e<c;e++)r[8+e-1]=e/c;else if(a===`box-plot`)r[8]=.25,r[9]=.5,r[10]=.75;else if(a===`custom`){let e=s;for(let t=0;t<e.length;t++)r[8+t]=e[t]}return r}function G(e,t,r,i=!1){let a=i=>n(e,`${t}-${i}`,`uint32`,r),o=a(`keys`),s=i?a(`sorted-keys`):void 0;return{keys:o,rows:a(`rows`),sortedKeys:s??a(`sorted-keys`),sortedRows:a(`sorted-rows`)}}function K(e,t,n,r){let{id:i,values:o,mask:s,state:c}=r,{keys:l,rows:u,sortedKeys:d,sortedRows:f}=n,p=`state[stateOffset + ${N.method}u]`,m=`${p} == ${H[`natural-breaks`]}u`,h=c?`if (${p} != ${H[`maximum-breaks`]}u${r.shareInputSort?` && !(${m})`:``}) {
    return;
  }
  `:``,g=r.shareInputSort?`select(getComparisonKey(value), getOrderedKey(value), ${m})`:c?`getComparisonKey(value)`:`getOrderedKey(value)`;return[t(e,{id:`${i}-keys`,operation:`GPUClassBreaks`,variant:r.variant,invocationCount:o.length,bindings:[{name:`values`,view:o,type:`f32`,access:`read`},...s?[{name:`rowMask`,view:s,type:`u32`,access:`read`}]:[],...c?[{name:`state`,view:c,type:`u32`,access:`read`}]:[],{name:`keys`,view:l,type:`u32`,access:`read_write`},{name:`rows`,view:u,type:`u32`,access:`read_write`}],declarations:r.declarations,body:`${h}let value = values[valuesOffset + index];
  let include = (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u ${s?`&& rowMask[rowMaskOffset + index] != 0u`:``};
  keys[keysOffset + index] = select(0xffffffffu, ${g}, include);
  rows[rowsOffset + index] = index;`}),...new a({id:`${i}-sort`,keys:l,values:u,outputKeys:d,outputValues:f,algorithm:`radix`}).getCommandNodes(e)]}var ie=1024,q=8192,ae=16384,oe=262144;function J(e){return e.naturalBreaksMode===`exact`&&e.naturalBreaksExactStorage===`divide-and-conquer`&&e.methods?.length&&e.methods.every(e=>e===`natural-breaks`)?128:64}var se=2048;function Y(e,n,r=!1,i=!0){let a=[...new Set(n.methods??U.filter(e=>(e!==`box-plot`||n.maximumClassCount>=6)&&(!r||e!==`maximum-breaks`&&(e!==`natural-breaks`||(n.naturalBreaksMode??`approximate`)===`approximate`))&&(!i||e!==`natural-breaks`||n.naturalBreaksMode===`exact`||n.naturalBreaksMode===`monotone`||n.maximumClassCount<=(n.naturalBreaksBinCount??2048))))];t(e,a.length>0,`methods needs at least one method`);for(let i of a)t(e,U.includes(i),`methods unknown method ${String(i)}; accepted values: ${U.join(`, `)}`),t(e,i!==`box-plot`||n.maximumClassCount>=6,`box-plot needs maximumClassCount of at least 6; received ${n.maximumClassCount}`),t(e,!r||i!==`maximum-breaks`&&(i!==`natural-breaks`||(n.naturalBreaksMode??`approximate`)===`approximate`),`methods ${i} requires one packed view; use approximate natural-breaks or omit this method for chunked input`);return Object.freeze(a)}function ce(e,n){t(e,n.naturalBreaksMode===void 0||[`approximate`,`exact`,`monotone`].includes(n.naturalBreaksMode),`naturalBreaksMode must be approximate, exact or monotone; received ${String(n.naturalBreaksMode)}`),t(e,n.naturalBreaksExactStorage===void 0||[`auto`,`materialized`,`recompute`,`divide-and-conquer`].includes(n.naturalBreaksExactStorage),`naturalBreaksExactStorage must be auto, materialized, recompute or divide-and-conquer; received ${String(n.naturalBreaksExactStorage)}`),t(e,n.naturalBreaksExactStorage===void 0||n.naturalBreaksMode===`exact`,`naturalBreaksExactStorage requires exact mode`)}function le(e,n){n.rowCount!==void 0&&l(e,`rowCount`,n.rowCount,0),t(e,n.valuesFormat===void 0||[`float32`,`uint32`,`sint32`].includes(n.valuesFormat),`valuesFormat must be float32, uint32 or sint32`)}function ue(e,n,r=`gpu`){ce(e,n),l(e,`maximumClassCount`,n.maximumClassCount,1,r===`gpu`&&n.naturalBreaksExactStorage===`divide-and-conquer`?J(n):4294967294),n.naturalBreaksBinCount!==void 0&&l(e,`naturalBreaksBinCount`,n.naturalBreaksBinCount,2,r===`gpu`?se:4294967295);let i=Y(e,n,!1,r===`gpu`),a=n.naturalBreaksMode===`approximate`||n.methods?.includes(`natural-breaks`);return t(e,r===`cpu`&&!a||!i.includes(`natural-breaks`)||(n.naturalBreaksMode??`approximate`)!==`approximate`||n.maximumClassCount<=(n.naturalBreaksBinCount??2048),`maximumClassCount ${n.maximumClassCount} must not exceed naturalBreaksBinCount ${n.naturalBreaksBinCount??2048} in approximate natural-breaks mode`),i}function de(e,t){let n=e.naturalBreaksMode??`approximate`,r=t===`cpu`?`exact-fisher-jenks-float64`:n===`exact`?e.naturalBreaksExactStorage===`divide-and-conquer`?`fisher-jenks-tiled-exhaustive-double-single`:`exact-fisher-jenks-normalized-float32`:n===`monotone`?`monotone-quantized-dynamic-programming`:`histogram-refinement`;return Object.freeze({naturalBreaksMode:n,naturalBreaksAlgorithm:r,methods:Object.freeze([...Y(`class-breaks-provenance`,e,!1,t!==`cpu`)])})}var fe=`
${T}
const NATURAL_SCALE_DOWN: f32 = 5.421010862427522e-20;
const NATURAL_SCALE_UP: f32 = 1.8446744073709552e19;

fn getNaturalCoordinateScale(minimum: f32, maximum: f32) -> f32 {
  let magnitude = max(abs(minimum), abs(maximum));
  if (magnitude > 1e19) { return NATURAL_SCALE_DOWN; }
  if (magnitude > 0.0 && magnitude < 1e-19) { return NATURAL_SCALE_UP; }
  return 1.0;
}

fn scaleNaturalCoordinate(value: f32, scale: f32) -> f32 {
  // Change the exponent bits on the wide route. A floating multiply can be factored out
  // of a subtraction by the backend, exposing the original overflowing span again.
  if (scale == NATURAL_SCALE_DOWN) { return scaleDownFloat32(value, 64u); }
  return value * scale;
}

fn increaseNaturalDistance(value: f32, limit: f32) -> f32 {
  if (value >= limit * NATURAL_SCALE_DOWN) { return limit; }
  return value * NATURAL_SCALE_UP;
}

// Saved widths and neighbor movements carry their own coordinate scale. Convert in at most
// two exact power-of-two steps, capping upward conversions before a second step can overflow.
fn convertNaturalDistance(value: f32, previousScale: f32, scale: f32, limit: f32) -> f32 {
  if (value == 0.0) { return 0.0; }
  if (previousScale == 0.0) { return limit; }
  var converted = value;
  if (scale > previousScale) {
    converted = increaseNaturalDistance(converted, limit);
    if (previousScale == NATURAL_SCALE_DOWN && scale == NATURAL_SCALE_UP) {
      converted = increaseNaturalDistance(converted, limit);
    }
  } else if (scale < previousScale) {
    converted = converted * NATURAL_SCALE_DOWN;
    if (previousScale == NATURAL_SCALE_UP && scale == NATURAL_SCALE_DOWN) {
      converted = converted * NATURAL_SCALE_DOWN;
    }
  }
  return min(converted, limit);
}
`,X=H,pe=`3.0e38`,me=`0xffffffffu`,he=99,ge=16,_e=256;function ve(e,t,n,r,i){return`{
    let previousLow = atomicAdd(&${e}[${t}], ${r});
    let carry = select(0u, 1u, previousLow + ${r} < previousLow);
    let highPart = ${i} + carry;
    if (highPart != 0u) {
      atomicAdd(&${e}[${n}], highPart);
    }
  }`}var ye=6,be=3,xe=3;function Se(e){return(ye+be*Math.max(e-1,0))*xe+be}function Ce(t,r){let{operation:i,values:a,mask:o,maximumClassCount:c,binCount:l}=r,u=`${r.id}-natural-breaks`,d=(e,r)=>n(t,`${u}-${e}`,`uint32`,Math.max(r,1)),f=(e,r)=>n(t,`${u}-${e}`,`float32`,Math.max(r,1)),m=d(`histogram`,5*l),h=d(`prefix`,5*(l+1)),_=f(`totals`,c*l),v=d(`starts`,c*l),y={name:`state`,view:r.state,type:`u32`,access:`read`},b=p(a),x=o?p(o):void 0,S=`state[stateOffset + ${N.method}u] != ${X[`natural-breaks`]}u`,C=`${s}
const BIN_COUNT: u32 = ${l}u;
const INVERSE_BIN_COUNT: f32 = ${w(1/l)};
${te}`,T=[],E={name:`coordinateScale`,view:f(`coordinate-scale`,c+1),type:`f32`,access:`read`};T.push(e(t,{id:`${u}-coordinate-scale`,operation:i,variant:`natural-breaks-coordinate-scale`,bindings:[{...E,access:`read_write`}],invocationCount:c+1,body:`coordinateScale[coordinateScaleOffset + index] = 0.0;`}));let D=`let rawMinimum = decodeOrderedKey(extremes[extremesOffset + ${P.minimumKey}u]);
  let rawMaximum = decodeOrderedKey(extremes[extremesOffset + ${P.maximumKey}u]);
  let scale = getNaturalCoordinateScale(rawMinimum, rawMaximum);
  let minimum = scaleNaturalCoordinate(rawMinimum, scale);
  let maximum = scaleNaturalCoordinate(rawMaximum, scale);
  let width = (maximum - minimum) * INVERSE_BIN_COUNT;`,O=a=>{let o=`${u}${a}`,s=[];s.push(e(t,{id:`${o}-clear`,operation:i,variant:`natural-breaks-clear`,bindings:[y,{name:`histogram`,view:m,type:`u32`,access:`read_write`}],invocationCount:5*l,body:`if (${S}) {
      return;
    }
    histogram[histogramOffset + index] = 0u;`}));for(let[n,a]of b.entries()){if(a.length===0)continue;let c=x?.[n],u=c?[{name:`rowMask`,view:c,type:`u32`,access:`read`}]:[],d=a.length;s.push(e(t,{id:b.length===1?`${o}-histogram`:`${o}-histogram-chunk-${n}`,operation:i,variant:`natural-breaks-histogram`,bindings:[{name:`values`,view:a,type:`f32`,access:`read`},...u,y,{name:`extremes`,view:r.extremes,type:`u32`,access:`read`},{name:`histogram`,view:m,type:`atomic<u32>`,access:`read_write`}],invocationCount:d,declarations:`${C}
${fe}
  ${V}`,body:`if (${S}) {
      return;
    }
    let value = values[valuesOffset + index];
    if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u) {
      return;
    }
    ${c?`if (rowMask[rowMaskOffset + index] == 0u) {
    return;
  }`:``}
    // Rows outside [minimum, maximum] belong to other classes when the stage runs over one.
    let key = getOrderedKey(value);
    if (key < extremes[extremesOffset + ${P.minimumKey}u] || key > extremes[extremesOffset + ${P.maximumKey}u]) {
      return;
    }
    ${D}
    var bin = 0u;
    var offset = 0u;
    if (width > 0.0) {
      let coordinate = scaleNaturalCoordinate(value, scale);
      bin = getBinIndex(coordinate, minimum, width);
      // Position inside the bin in 1/256 bins.
      let remainder = (coordinate - minimum) - f32(bin) * width;
      offset = u32(clamp(floor(remainder * (256.0 / width)), 0.0, 255.0));
    }
    let position = bin * 256u + offset;
    let square = multiplyWide(position, position);
    atomicAdd(&histogram[histogramOffset + bin], 1u);
    ${ve(`histogram`,`histogramOffset + ${l}u + bin`,`histogramOffset + ${2*l}u + bin`,`position`,`0u`)}
    ${ve(`histogram`,`histogramOffset + ${3*l}u + bin`,`histogramOffset + ${4*l}u + bin`,`square.x`,`square.y`)}`}))}s.push(e(t,{id:`${o}-prefix`,operation:i,variant:`natural-breaks-prefix`,bindings:[y,{name:`histogram`,view:m,type:`u32`,access:`read`},{name:`prefix`,view:h,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const BIN_COUNT: u32 = ${l}u;
  const PREFIX_STRIDE: u32 = ${l+1}u;
  ${V}`,body:`if (${S}) {
      return;
    }
    var count = 0u;
    var sum = vec2<u32>(0u, 0u);
    var squares = vec2<u32>(0u, 0u);
    for (var bin = 0u; bin < BIN_COUNT; bin = bin + 1u) {
      prefix[prefixOffset + bin] = count;
      prefix[prefixOffset + PREFIX_STRIDE + bin] = sum.x;
      prefix[prefixOffset + 2u * PREFIX_STRIDE + bin] = sum.y;
      prefix[prefixOffset + 3u * PREFIX_STRIDE + bin] = squares.x;
      prefix[prefixOffset + 4u * PREFIX_STRIDE + bin] = squares.y;
      count = count + histogram[histogramOffset + bin];
      sum = addWide(sum, vec2<u32>(histogram[histogramOffset + BIN_COUNT + bin], histogram[histogramOffset + 2u * BIN_COUNT + bin]));
      squares = addWide(squares, vec2<u32>(histogram[histogramOffset + 3u * BIN_COUNT + bin], histogram[histogramOffset + 4u * BIN_COUNT + bin]));
    }
    prefix[prefixOffset + BIN_COUNT] = count;
    prefix[prefixOffset + PREFIX_STRIDE + BIN_COUNT] = sum.x;
    prefix[prefixOffset + 2u * PREFIX_STRIDE + BIN_COUNT] = sum.y;
    prefix[prefixOffset + 3u * PREFIX_STRIDE + BIN_COUNT] = squares.x;
    prefix[prefixOffset + 4u * PREFIX_STRIDE + BIN_COUNT] = squares.y;`}));let d=`const BIN_COUNT: u32 = ${l}u;
  const PREFIX_STRIDE: u32 = ${l+1}u;
  ${V}

  fn getRangeCost(first: u32, last: u32) -> f32 {
    let end = last + 1u;
    let count = prefix[prefixOffset + end] - prefix[prefixOffset + first];
    let sum = subtractWide(
      vec2<u32>(prefix[prefixOffset + PREFIX_STRIDE + end], prefix[prefixOffset + 2u * PREFIX_STRIDE + end]),
      vec2<u32>(prefix[prefixOffset + PREFIX_STRIDE + first], prefix[prefixOffset + 2u * PREFIX_STRIDE + first])
    );
    let squares = subtractWide(
      vec2<u32>(prefix[prefixOffset + 3u * PREFIX_STRIDE + end], prefix[prefixOffset + 4u * PREFIX_STRIDE + end]),
      vec2<u32>(prefix[prefixOffset + 3u * PREFIX_STRIDE + first], prefix[prefixOffset + 4u * PREFIX_STRIDE + first])
    );
    return getClassCost(count, sum, squares);
  }`,f={name:`prefix`,view:h,type:`u32`,access:`read`},p={name:`totals`,view:_,type:`f32`,access:`read_write`},w={name:`starts`,view:v,type:`u32`,access:`read_write`};s.push(e(t,{id:`${o}-layer-0`,operation:i,variant:`natural-breaks-layer`,bindings:[y,f,p,w],invocationCount:l,declarations:d,body:`if (${S}) {
      return;
    }
    totals[totalsOffset + index] = getRangeCost(0u, index);
    starts[startsOffset + index] = 0u;`}));let T=n(t,`${o}-layer-dispatch`,`uint32`,3,g.STORAGE|g.INDIRECT),E=`state[stateOffset + ${N.layerCursor}u]`,O=`state[stateOffset + ${N.method}u] == ${X[`natural-breaks`]}u && layer < state[stateOffset + ${N.classCount}u]`;for(let n=1;n<c;n++){let a=`${o}-layer-${n}`;s.push(e(t,{id:`${a}-advance`,operation:i,variant:`natural-breaks-layer-advance`,bindings:[{name:`state`,view:r.state,type:`u32`,access:`read_write`},{name:`dispatch`,view:T,type:`u32`,access:`read_write`}],invocationCount:1,body:`let layer = ${E} + 1u;
    ${E} = layer;
    ${z(t,{operation:i,slot:0,invocationCount:_e,workgroupSize:_e,activeExpression:`(${O})`})}`}),e(t,{id:a,operation:i,variant:`natural-breaks-layer`,workgroupCollective:!0,bindings:[y,f,p,w],invocationCount:_e,workgroupSize:_e,...R(a,T,0),declarations:`${d}
  const WORKGROUP_SIZE: u32 = ${_e}u;
  // Best start of the last class for every solved end bin (opt_c). 4 B per bin: 8 KiB at 2048 bins.
  var<workgroup> optimum: array<u32, ${l}>;
  var<workgroup> candidateCost: array<f32, ${_e}>;
  var<workgroup> candidateStart: array<u32, ${_e}>;
  var<workgroup> sharedLayer: u32;

  // Candidates for the last class of a mid at 1-based position 'position' (end bin 'end'): from the
  // optimum of the solved neighbour on the left to that of the solved neighbour on the right.
  fn getSearchLow(layer: u32, position: u32, stride: u32, end: u32) -> u32 {
    if (position == stride) {
      return layer;
    }
    return max(optimum[end - stride], layer);
  }

  fn getSearchHigh(count: u32, position: u32, stride: u32, end: u32, low: u32) -> u32 {
    var high = BIN_COUNT - 1u;
    if (position + stride <= count) {
      high = optimum[end + stride];
    }
    // Rounding in the costs can break monotonicity by one step; never search an empty range.
    return min(end, max(high, low));
  }

  fn getCandidateCost(layer: u32, start: u32, end: u32) -> f32 {
    return totals[totalsOffset + (layer - 1u) * BIN_COUNT + start - 1u] + getRangeCost(start, end);
  }`,body:`let local = localInvocationIndex;
    if (local == 0u) {
      sharedLayer = ${E};
    }
    let layer = workgroupUniformLoad(&sharedLayer);
    if (layer >= BIN_COUNT) {
      return;
    }
    // Ends layer..BIN_COUNT-1 are positions 1..count of a perfect tree with 2^levels - 1 mids.
    let count = BIN_COUNT - layer;
    var levels = 0u;
    while ((1u << levels) - 1u < count) {
      levels = levels + 1u;
    }
    for (var level = 0u; level < levels; level = level + 1u) {
      let stride = 1u << (levels - 1u - level);
      let nodeCount = 1u << level;
      let teamSize = max(WORKGROUP_SIZE >> level, 1u);
      let teamCount = WORKGROUP_SIZE / teamSize;
      let team = local / teamSize;
      let lane = local % teamSize;
      if (teamSize == 1u) {
        // Deep levels: a thread per node, no cooperation and so no barrier in the loop.
        for (var node = team; node < nodeCount; node = node + teamCount) {
          let position = (2u * node + 1u) * stride;
          if (position <= count) {
            let end = layer + position - 1u;
            let low = getSearchLow(layer, position, stride, end);
            let high = getSearchHigh(count, position, stride, end, low);
            var bestCost = ${pe};
            var bestStart = low;
            for (var start = low; start <= high; start = start + 1u) {
              let cost = getCandidateCost(layer, start, end);
              if (cost < bestCost) {
                bestCost = cost;
                bestStart = start;
              }
            }
            optimum[end] = bestStart;
            totals[totalsOffset + layer * BIN_COUNT + end] = bestCost;
            starts[startsOffset + layer * BIN_COUNT + end] = bestStart;
          }
        }
      } else {
        // Shallow levels: a team of lanes per node scans its range together and the lanes reduce
        // to the lowest start of least cost.
        let position = (2u * team + 1u) * stride;
        let valid = position <= count;
        let end = layer + position - 1u;
        var bestCost = ${pe};
        var bestStart = 0xffffffffu;
        if (valid) {
          let low = getSearchLow(layer, position, stride, end);
          let high = getSearchHigh(count, position, stride, end, low);
          for (var start = low + lane; start <= high; start = start + teamSize) {
            let cost = getCandidateCost(layer, start, end);
            if (cost < bestCost) {
              bestCost = cost;
              bestStart = start;
            }
          }
        }
        candidateCost[local] = bestCost;
        candidateStart[local] = bestStart;
        for (var reduction = teamSize >> 1u; reduction > 0u; reduction = reduction >> 1u) {
          workgroupBarrier();
          if (lane < reduction) {
            let otherCost = candidateCost[local + reduction];
            let otherStart = candidateStart[local + reduction];
            if (otherCost < candidateCost[local] || (otherCost == candidateCost[local] && otherStart < candidateStart[local])) {
              candidateCost[local] = otherCost;
              candidateStart[local] = otherStart;
            }
          }
        }
        if (valid && lane == 0u) {
          optimum[end] = candidateStart[local];
          totals[totalsOffset + layer * BIN_COUNT + end] = candidateCost[local];
          starts[startsOffset + layer * BIN_COUNT + end] = candidateStart[local];
        }
      }
      // The next level reads the optima of this one.
      workgroupBarrier();
    }`}))}return s};return T.push(...O(``)),T.push(...Z(t,r,{prefix:u,u32:d,f32:f,starts:v,getCoarseNodes:O,gate:S,binDeclarations:C,scaledExtremesRead:D,coordinateScaleBinding:E})),T}function Z(t,r,i){let{operation:a,values:c,mask:l,maximumClassCount:u,binCount:d,edges:f,edgeState:m}=r,h=p(c),_=l?p(l):void 0,{prefix:v,gate:y,binDeclarations:b,scaledExtremesRead:S,coordinateScaleBinding:C}=i,T=`min(state[stateOffset + ${N.classCount}u], BIN_COUNT)`,E=`const BIN_COUNT: u32 = ${d}u;`,D=c.length,O=ne,k=O+2,A=Math.max(u-1,1),j=`state[stateOffset + ${N.method}u]`,M={name:`state`,view:r.state,type:`u32`,access:`read`},F=[],I=i.u32(`extents`,3*u),L=i.f32(`bulk-edges`,u+1),ee=i.u32(`backup`,8),B=i.u32(`break-state`,3*(u+1)),te=i.f32(`plan`,4*(u+1)),H=i.u32(`cells`,A*k*7),U=n(t,`${v}-refinement-dispatch`,`uint32`,Se(h.length),g.STORAGE|g.INDIRECT),W=A*k*7,re=_e,G=(e,t)=>t===0?e:ye+be*(t-1)+(e===0?0:e===3?1:2),K=e=>e===0?0:e===3?1:2,ie=(e,t)=>`dispatch[arrayLength(&dispatch) - 3u + ${K(e)}u] = select(0u, 1u, ${t});`,q=(n,r)=>h.flatMap((i,s)=>{if(i.length===0)return[];let c=o(a,i.length,re,t.device.limits.maxComputeWorkgroupsPerDimension);return[e(t,{id:`${n}-chunk-${s}`,operation:a,variant:`natural-breaks-arm-rows`,invocationCount:1,parameterValues:[G(r,s)*3,K(r),c.x,c.y,c.z],bindings:[{name:`dispatch`,view:U,type:`u32`,access:`read_write`}],body:`let first = dispatchOffset + getChunkParameter(36u);
  let isEnabled = dispatch[arrayLength(&dispatch) - 3u + getChunkParameter(37u)] != 0u;
  dispatch[first] = select(0u, getChunkParameter(38u), isEnabled);
  dispatch[first + 1u] = getChunkParameter(39u);
  dispatch[first + 2u] = getChunkParameter(40u);`})]}),ae=x(A),oe=x(W),J=`const MAXIMUM_CLASS_COUNT: u32 = ${u}u;
${E}`,se=`const HALF_WIDTH_BASE: u32 = 0u;
const MOVEMENT_BASE: u32 = ${u+1}u;
const LEVEL_BASE: u32 = ${2*(u+1)}u;`,Y=`const CELL_COUNT: u32 = ${O}u;
const ELEMENT_COUNT: u32 = ${k}u;
const ELEMENT_STRIDE: u32 = 7u;
const NO_MINIMUM: u32 = ${me};`,ce=2**18,le=(n,o)=>e(t,{id:n,operation:a,variant:`natural-breaks-scaled-edges`,bindings:[M,{name:`extremes`,view:r.extremes,type:`u32`,access:`read`},{name:`starts`,view:i.starts,type:`u32`,access:`read`},{name:`destination`,view:o,type:`f32`,access:`read_write`}],invocationCount:u,declarations:`${b}
${fe}`,body:`let cut = index + 1u;
  let classCount = ${T};
  if (${y} || cut >= classCount) { return; }
  ${S}
  var end = BIN_COUNT - 1u;
  var start = 0u;
  for (var layer = classCount - 1u; layer >= cut; layer = layer - 1u) {
    start = starts[startsOffset + layer * BIN_COUNT + end];
    end = start - 1u;
  }
  let cutCoordinate = minimum + f32(start) * width;
  if (scale == NATURAL_SCALE_DOWN) {
    // Roundoff at the top bin must stay inside the scaled finite endpoints before restoring units.
    destination[destinationOffset + cut] = ldexp(clamp(cutCoordinate, minimum, maximum), 64i);
  } else {
    destination[destinationOffset + cut] = cutCoordinate / scale;
  }`});if(F.push(e(t,{id:`${v}-backtrack`,operation:a,variant:`natural-breaks-backtrack`,bindings:[M,{name:`extremes`,view:r.extremes,type:`u32`,access:`read`},{name:`edgeState`,view:m,type:`u32`,access:`read_write`},{name:`extents`,view:I,type:`u32`,access:`read_write`},{name:`dispatch`,view:U,type:`u32`,access:`read_write`}],invocationCount:u,declarations:J,body:`let classCount = ${T};
  let isNatural = !(${y});
  if (index == 0u) {
    let isActive = isNatural && classCount >= 2u && extremes[extremesOffset + ${P.minimumKey}u] < extremes[extremesOffset + ${P.maximumKey}u];
    ${ie(0,`isActive`)}
    if (isNatural) {
      edgeState[edgeStateOffset] = classCount;
    }
  }
  if (!isNatural) {
    return;
  }
  extents[extentsOffset + index] = 0xffffffffu;
  extents[extentsOffset + MAXIMUM_CLASS_COUNT + index] = 0u;
  extents[extentsOffset + 2u * MAXIMUM_CLASS_COUNT + index] = 0u;`})),F.push(le(`${v}-scaled-edges`,f)),u<2)return F;let ue=(n,r)=>h.flatMap((i,o)=>{if(i.length===0)return[];let c=h.length===1?n:`${n}-chunk-${o}`,l=_?.[o],u=l?[{name:`rowMask`,view:l,type:`u32`,access:`read`}]:[],d=l?`rowMask[rowMaskOffset + index] != 0u`:`true`;return[e(t,{id:c,operation:a,variant:`natural-breaks-extents`,bindings:[{name:`values`,view:i,type:`f32`,access:`read`},...u,M,{name:`edges`,view:f,type:`f32`,access:`read`},{name:`extents`,view:I,type:`atomic<u32>`,access:`read_write`}],invocationCount:i.length,workgroupSize:re,...R(c,U,G(r,o)),declarations:`${s}
${J}`,body:`let value = values[valuesOffset + index];
  if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u || !(${d})) {
    return;
  }
  let classCount = ${T};
  let key = getOrderedKey(value);
  let comparisonKey = getComparisonKey(value);
  // The class is the number of cuts e[1..classCount-1] at or below the key.
  var low = 1u;
  var high = classCount;
  while (low < high) {
    let middle = (low + high) >> 1u;
    if (getComparisonKey(edges[edgesOffset + middle]) <= comparisonKey) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  atomicMin(&extents[extentsOffset + low - 1u], key);
  atomicMax(&extents[extentsOffset + MAXIMUM_CLASS_COUNT + low - 1u], key);
  atomicAdd(&extents[extentsOffset + 2u * MAXIMUM_CLASS_COUNT + low - 1u], 1u);`})]}),de=n=>e(t,{id:n,operation:a,variant:`natural-breaks-snap`,bindings:[M,{name:`extents`,view:I,type:`u32`,access:`read`},{name:`edges`,view:f,type:`f32`,access:`read_write`},{name:`breakState`,view:B,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`${s}
${J}
${se}`,body:`if (${y}) {
    return;
  }
  let classCount = ${T};
  for (var cut = 1u; cut < classCount; cut = cut + 1u) {
    let smallest = extents[extentsOffset + cut];
    if (smallest != 0xffffffffu) {
      edges[edgesOffset + cut] = decodeOrderedKey(smallest);
    }
  }
  for (var index = 0u; index <= MAXIMUM_CLASS_COUNT; index = index + 1u) {
    breakState[breakStateOffset + HALF_WIDTH_BASE + index] = 0u;
    breakState[breakStateOffset + MOVEMENT_BASE + index] = bitcast<u32>(${pe});
    breakState[breakStateOffset + LEVEL_BASE + index] = 0u;
  }
  // No break lies beside the first and last class.
  breakState[breakStateOffset + MOVEMENT_BASE] = 0u;
  breakState[breakStateOffset + MOVEMENT_BASE + classCount] = 0u;`});F.push(...q(`${v}-extents-arm`,0)),F.push(...ue(`${v}-extents`,0)),F.push(de(`${v}-snap`)),F.push(e(t,{id:`${v}-bulk-switch`,operation:a,variant:`natural-breaks-bulk-switch`,bindings:[{name:`state`,view:r.state,type:`u32`,access:`read_write`},{name:`extremes`,view:r.extremes,type:`u32`,access:`read_write`},{name:`extents`,view:I,type:`u32`,access:`read`},{name:`backup`,view:ee,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`${J}
const NO_MINIMUM: u32 = ${me};`,body:`let classCount = ${T};
  let minimumKey = extremes[extremesOffset + ${P.minimumKey}u];
  let maximumKey = extremes[extremesOffset + ${P.maximumKey}u];
  backup[backupOffset] = ${j};
  backup[backupOffset + 1u] = state[stateOffset + ${N.classCount}u];
  backup[backupOffset + 2u] = minimumKey;
  backup[backupOffset + 3u] = maximumKey;
  backup[backupOffset + 4u] = 0u;
  backup[backupOffset + 5u] = 0u;
  backup[backupOffset + 6u] = 0u;
  var bulk = 0u;
  var bulkRows = 0u;
  var nonEmpty = 0u;
  for (var index = 0u; index < classCount; index = index + 1u) {
    if (extents[extentsOffset + index] != NO_MINIMUM) {
      nonEmpty = nonEmpty + 1u;
      let rows = extents[extentsOffset + 2u * MAXIMUM_CLASS_COUNT + index];
      if (rows > bulkRows) {
        bulkRows = rows;
        bulk = index;
      }
    }
  }
  let emptyCount = classCount - nonEmpty;
  let bulkLow = extents[extentsOffset + bulk];
  let bulkHigh = extents[extentsOffset + MAXIMUM_CLASS_COUNT + bulk];
  let isActive = ${j} == ${X[`natural-breaks`]}u && classCount >= 2u && minimumKey < maximumKey
    && emptyCount > 0u && bulkLow < bulkHigh;
  if (isActive) {
    backup[backupOffset + 4u] = bulk;
    backup[backupOffset + 5u] = 1u;
    backup[backupOffset + 6u] = emptyCount;
    extremes[extremesOffset + ${P.minimumKey}u] = bulkLow;
    extremes[extremesOffset + ${P.maximumKey}u] = bulkHigh;
    state[stateOffset + ${N.classCount}u] = min(1u + emptyCount, BIN_COUNT);
    ${`state[stateOffset + ${N.layerCursor}u]`} = 0u;
  } else {
    // Every node of the second stage returns at once.
    ${j} = 0xffffffffu;
  }`})),F.push(...i.getCoarseNodes(`-bulk`)),F.push(le(`${v}-bulk-scaled-edges`,L)),F.push(e(t,{id:`${v}-bulk-assemble`,operation:a,variant:`natural-breaks-bulk-assemble`,bindings:[{name:`state`,view:r.state,type:`u32`,access:`read_write`},{name:`extremes`,view:r.extremes,type:`u32`,access:`read_write`},{name:`extents`,view:I,type:`u32`,access:`read_write`},{name:`edges`,view:f,type:`f32`,access:`read_write`},{name:`bulkEdges`,view:L,type:`f32`,access:`read`},{name:`backup`,view:ee,type:`u32`,access:`read`},{name:`dispatch`,view:U,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`${s}
${J}
const NO_MINIMUM: u32 = ${me};`,body:`let isActive = backup[backupOffset + 5u] == 1u;
  ${ie(5,`isActive`)}
  ${j} = backup[backupOffset];
  state[stateOffset + ${N.classCount}u] = backup[backupOffset + 1u];
  extremes[extremesOffset + ${P.minimumKey}u] = backup[backupOffset + 2u];
  extremes[extremesOffset + ${P.maximumKey}u] = backup[backupOffset + 3u];
  if (!isActive) {
    return;
  }
  let classCount = min(backup[backupOffset + 1u], BIN_COUNT);
  let bulk = backup[backupOffset + 4u];
  let parts = min(1u + backup[backupOffset + 6u], BIN_COUNT);
  var emitted = 0u;
  var isFirst = true;
  for (var index = 0u; index < classCount; index = index + 1u) {
    if (extents[extentsOffset + index] == NO_MINIMUM) {
      continue;
    }
    // The smallest value of the class starts it; the first start is the column minimum.
    if (isFirst) {
      isFirst = false;
    } else {
      emitted = emitted + 1u;
      edges[edgesOffset + emitted] = decodeOrderedKey(extents[extentsOffset + index]);
    }
    if (index == bulk) {
      for (var part = 1u; part < parts; part = part + 1u) {
        emitted = emitted + 1u;
        edges[edgesOffset + emitted] = bulkEdges[bulkEdgesOffset + part];
      }
    }
  }
  for (var index = 0u; index < MAXIMUM_CLASS_COUNT; index = index + 1u) {
    extents[extentsOffset + index] = NO_MINIMUM;
    extents[extentsOffset + MAXIMUM_CLASS_COUNT + index] = 0u;
    extents[extentsOffset + 2u * MAXIMUM_CLASS_COUNT + index] = 0u;
  }`})),F.push(...q(`${v}-extents-bulk-arm`,5)),F.push(...ue(`${v}-extents-bulk`,5)),F.push(de(`${v}-snap-bulk`));let xe=`state[stateOffset + ${N.refinementCursor}u]`,Ce=`(1u - (${`(${xe} - 1u)`} & 1u))`,Z=O/2,we=2/O;for(let n=0;n<ge;n++){let i=`${v}-refine-${n}`;F.push(e(t,{id:`${i}-advance`,operation:a,variant:`natural-breaks-refine-advance`,bindings:[{name:`state`,view:r.state,type:`u32`,access:`read_write`},{name:`extremes`,view:r.extremes,type:`u32`,access:`read`},{name:`breakState`,view:B,type:`u32`,access:`read`},{name:`dispatch`,view:U,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`${E}
${se}`,body:`let cursor = ${xe};
  let classCount = ${T};
  var isActive = ${j} == ${X[`natural-breaks`]}u && classCount >= 2u
    && extremes[extremesOffset + ${P.minimumKey}u] < extremes[extremesOffset + ${P.maximumKey}u]
    && state[stateOffset + ${N.refinementDone}u] == 0u
    && cursor < ${ge}u;
  if (isActive && cursor > 0u && (cursor & 1u) == 0u) {
    var zoomed = true;
    for (var cut = 1u; cut < classCount; cut = cut + 1u) {
      if (breakState[breakStateOffset + LEVEL_BASE + cut] < 2u) {
        zoomed = false;
      }
    }
    if (state[stateOffset + ${N.refinementMoved}u] == 0u && zoomed) {
      state[stateOffset + ${N.refinementDone}u] = 1u;
      isActive = false;
    }
    state[stateOffset + ${N.refinementMoved}u] = 0u;
  }
  ${xe} = cursor + 1u;
  ${[{slot:1,invocationCount:A,workgroupSize:ae},{slot:2,invocationCount:W,workgroupSize:oe},{slot:3,invocationCount:D,workgroupSize:re},{slot:4,invocationCount:A,workgroupSize:ae}].map(e=>e.slot===3?ie(3,`isActive`):z(t,{operation:a,...e,activeExpression:`isActive`})).join(`
  `)}`})),F.push(...q(`${i}-rows-arm`,3)),F.push(e(t,{id:`${i}-plan`,operation:a,variant:`natural-breaks-refine-plan`,bindings:[C,M,{name:`edges`,view:f,type:`f32`,access:`read`},{name:`extents`,view:I,type:`u32`,access:`read`},{name:`breakState`,view:B,type:`u32`,access:`read_write`},{name:`plan`,view:te,type:`f32`,access:`read_write`}],invocationCount:A,workgroupSize:ae,...R(`${i}-plan`,U,1),declarations:`${s}
${J}
${fe}
${se}`,body:`let cut = index + 1u;
  if (cut >= ${T}) {
    return;
  }
  plan[planOffset + 4u * cut + 1u] = 0.0;
  if ((cut & 1u) != ${Ce}) {
    return;
  }
  // The data extent of the two classes beside the cut.
  let lowKey = min(extents[extentsOffset + cut - 1u], extents[extentsOffset + cut]);
  let highKey = max(extents[extentsOffset + MAXIMUM_CLASS_COUNT + cut - 1u], extents[extentsOffset + MAXIMUM_CLASS_COUNT + cut]);
  if (lowKey == 0xffffffffu) {
    breakState[breakStateOffset + LEVEL_BASE + cut] = ${he}u;
    return;
  }
  let scale = getNaturalCoordinateScale(decodeOrderedKey(lowKey), decodeOrderedKey(highKey));
  plan[planOffset + 4u * cut + 3u] = scale;
  let lowValue = scaleNaturalCoordinate(decodeOrderedKey(lowKey), scale);
  let highValue = scaleNaturalCoordinate(decodeOrderedKey(highKey), scale);
  // A cut beside an empty class lies outside the data; centre the window inside the extent.
  let anchor = min(max(scaleNaturalCoordinate(edges[edgesOffset + cut], scale), lowValue), highValue);
  let span = max(anchor - lowValue, highValue - anchor);
  if (!(span > 0.0)) {
    breakState[breakStateOffset + LEVEL_BASE + cut] = ${he}u;
    return;
  }
  // The whole extent until the break has been refined; then the zoomed window, widened to follow
  // neighbours that moved since the break's own last update.
  var halfWidth = span;
  let stored = bitcast<f32>(breakState[breakStateOffset + HALF_WIDTH_BASE + cut]);
  if (stored > 0.0) {
    let previousWidth = convertNaturalDistance(stored, coordinateScale[coordinateScaleOffset + cut], scale, span);
    let shift = max(
      convertNaturalDistance(bitcast<f32>(breakState[breakStateOffset + MOVEMENT_BASE + cut - 1u]), coordinateScale[coordinateScaleOffset + cut - 1u], scale, span),
      convertNaturalDistance(bitcast<f32>(breakState[breakStateOffset + MOVEMENT_BASE + cut + 1u]), coordinateScale[coordinateScaleOffset + cut + 1u], scale, span)
    );
    halfWidth = min(max(previousWidth, 2.0 * min(shift, span)), span);
  }
  plan[planOffset + 4u * cut] = anchor;
  plan[planOffset + 4u * cut + 1u] = halfWidth * ${w(we)};
  plan[planOffset + 4u * cut + 2u] = ${w(ce)} / span;`})),F.push(e(t,{id:`${i}-clear`,operation:a,variant:`natural-breaks-refine-clear`,bindings:[{name:`cells`,view:H,type:`u32`,access:`read_write`}],invocationCount:W,workgroupSize:oe,...R(`${i}-clear`,U,2),declarations:Y,body:`// Words: count, sum, squares (low and high), smallest key, largest key.
  let word = index % ELEMENT_STRIDE;
  cells[cellsOffset + index] = select(0u, NO_MINIMUM, word == 5u);`}));for(let[n,r]of h.entries()){if(r.length===0)continue;let o=_?.[n],c=o?[{name:`rowMask`,view:o,type:`u32`,access:`read`}]:[],l=r.length,u=o?`rowMask[rowMaskOffset + index] != 0u`:`true`;F.push(e(t,{id:h.length===1?`${i}-accumulate`:`${i}-accumulate-chunk-${n}`,operation:a,variant:`natural-breaks-refine-accumulate`,bindings:[{name:`values`,view:r,type:`f32`,access:`read`},...c,M,{name:`edges`,view:f,type:`f32`,access:`read`},{name:`plan`,view:te,type:`f32`,access:`read`},{name:`cells`,view:H,type:`atomic<u32>`,access:`read_write`}],invocationCount:l,workgroupSize:re,...R(`${i}-accumulate-chunk-${n}`,U,G(3,n)),declarations:`${s}
${V}
${E}
${Y}
${fe}
const QUANTIZATION: f32 = ${w(ce)};`,body:`let value = values[valuesOffset + index];
  if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u || !(${u})) {
    return;
  }
  let classCount = ${T};
  let key = getOrderedKey(value);
  let comparisonKey = getComparisonKey(value);
  // The class of the row: the number of cuts e[1..classCount-1] at or below its key.
  var low = 1u;
  var high = classCount;
  while (low < high) {
    let middle = (low + high) >> 1u;
    if (getComparisonKey(edges[edgesOffset + middle]) <= comparisonKey) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let rowClass = low - 1u;
  // The one break of this half-round beside the class: below it (rowClass) or above it.
  let wanted = ${Ce};
  var cut = 0u;
  if (rowClass >= 1u && (rowClass & 1u) == wanted) {
    cut = rowClass;
  } else if (rowClass + 1u < classCount && ((rowClass + 1u) & 1u) == wanted) {
    cut = rowClass + 1u;
  }
  if (cut == 0u) {
    return;
  }
  let cellWidth = plan[planOffset + 4u * cut + 1u];
  if (!(cellWidth > 0.0)) {
    return;
  }
  let coordinate = scaleNaturalCoordinate(value, plan[planOffset + 4u * cut + 3u]);
  let offset = coordinate - plan[planOffset + 4u * cut];
  // Cell of the row, with the current boundary at cell ${Z}: rows of the class on the
  // right of the cut never fall left of it and the other way round.
  var cell = i32(floor(clamp(offset / cellWidth, -${2*O}.0, ${2*O}.0))) + ${Z};
  if (rowClass == cut) {
    cell = max(cell, ${Z});
  } else {
    cell = min(cell, ${Z-1});
  }
  // Element 0 holds the rows left of the window, 1..CELL_COUNT the cells, the last the rows right.
  var element = u32(cell) + 1u;
  if (cell < 0) {
    element = 0u;
  } else if (cell >= ${O}) {
    element = ELEMENT_COUNT - 1u;
  }
  let quantized = i32(round(clamp(offset * plan[planOffset + 4u * cut + 2u], -QUANTIZATION, QUANTIZATION)));
  let magnitude = u32(abs(quantized));
  let square = multiplyWide(magnitude, magnitude);
  let base = cellsOffset + ((cut - 1u) * ELEMENT_COUNT + element) * ELEMENT_STRIDE;
  atomicAdd(&cells[base], 1u);
  ${ve(`cells`,`base + 1u`,`base + 2u`,`bitcast<u32>(quantized)`,`select(0u, 0xffffffffu, (quantized < 0))`)}
  ${ve(`cells`,`base + 3u`,`base + 4u`,`square.x`,`square.y`)}
  atomicMin(&cells[base + 5u], key);
  atomicMax(&cells[base + 6u], key);`}))}F.push(e(t,{id:`${i}-solve`,operation:a,variant:`natural-breaks-refine-solve`,bindings:[{...C,access:`read_write`},{name:`state`,view:r.state,type:`atomic<u32>`,access:`read_write`},{name:`edges`,view:f,type:`f32`,access:`read_write`},{name:`extents`,view:I,type:`u32`,access:`read_write`},{name:`breakState`,view:B,type:`u32`,access:`read_write`},{name:`plan`,view:te,type:`f32`,access:`read`},{name:`cells`,view:H,type:`u32`,access:`read`}],invocationCount:A,workgroupSize:ae,...R(`${i}-solve`,U,4),declarations:`${s}
${V}
${J}
${se}
${fe}
${Y}`,body:`let cut = index + 1u;
  if (cut >= min(atomicLoad(&state[stateOffset + ${N.classCount}u]), BIN_COUNT)) {
    return;
  }
  let cellWidth = plan[planOffset + 4u * cut + 1u];
  if (!(cellWidth > 0.0)) {
    return;
  }
  let base = cellsOffset + (cut - 1u) * ELEMENT_COUNT * ELEMENT_STRIDE;
  var totalCount = 0u;
  var totalSum = vec2<u32>(0u, 0u);
  var totalSquares = vec2<u32>(0u, 0u);
  for (var element = 0u; element < ELEMENT_COUNT; element = element + 1u) {
    let at = base + element * ELEMENT_STRIDE;
    totalCount = totalCount + cells[at];
    totalSum = addWide(totalSum, vec2<u32>(cells[at + 1u], cells[at + 2u]));
    totalSquares = addWide(totalSquares, vec2<u32>(cells[at + 3u], cells[at + 4u]));
  }
  // Cost of every boundary 0..CELL_COUNT: elements 0..boundary are left of it. The current cut is
  // boundary ${Z}; another boundary has to be strictly cheaper to replace it.
  var leftCount = cells[base];
  var leftSum = vec2<u32>(cells[base + 1u], cells[base + 2u]);
  var leftSquares = vec2<u32>(cells[base + 3u], cells[base + 4u]);
  var bestCost = ${pe};
  var bestBoundary = ${Z}u;
  var currentCost = ${pe};
  var currentLeftCount = 0u;
  var cost = ${pe};
  for (var boundary = 0u; boundary <= CELL_COUNT; boundary = boundary + 1u) {
    // An empty cell leaves the partition, and so the cost, as it was one boundary before.
    var isChanged = boundary == 0u || boundary == ${Z}u;
    if (boundary > 0u) {
      let at = base + boundary * ELEMENT_STRIDE;
      isChanged = isChanged || cells[at] != 0u;
      leftCount = leftCount + cells[at];
      leftSum = addWide(leftSum, vec2<u32>(cells[at + 1u], cells[at + 2u]));
      leftSquares = addWide(leftSquares, vec2<u32>(cells[at + 3u], cells[at + 4u]));
    }
    if (isChanged) {
      cost = getClassCost(leftCount, leftSum, leftSquares)
        + getClassCost(totalCount - leftCount, subtractWide(totalSum, leftSum), subtractWide(totalSquares, leftSquares));
    }
    if (boundary == ${Z}u) {
      currentCost = cost;
      currentLeftCount = leftCount;
    }
    if (cost < bestCost) {
      bestCost = cost;
      bestBoundary = boundary;
    }
  }
  if (currentCost <= bestCost) {
    bestBoundary = ${Z}u;
  }
  // Extents of the two new classes: elements 0..bestBoundary on the left, the rest on the right.
  var leftMinimum = NO_MINIMUM;
  var leftMaximum = 0u;
  var rightMinimum = NO_MINIMUM;
  var rightMaximum = 0u;
  for (var element = 0u; element < ELEMENT_COUNT; element = element + 1u) {
    let at = base + element * ELEMENT_STRIDE;
    if (cells[at] != 0u) {
      if (element <= bestBoundary) {
        leftMinimum = min(leftMinimum, cells[at + 5u]);
        leftMaximum = max(leftMaximum, cells[at + 6u]);
      } else {
        rightMinimum = min(rightMinimum, cells[at + 5u]);
        rightMaximum = max(rightMaximum, cells[at + 6u]);
      }
    }
  }
  extents[extentsOffset + cut - 1u] = leftMinimum;
  extents[extentsOffset + MAXIMUM_CLASS_COUNT + cut - 1u] = leftMaximum;
  extents[extentsOffset + cut] = rightMinimum;
  extents[extentsOffset + MAXIMUM_CLASS_COUNT + cut] = rightMaximum;
  // The cut is the smallest value on its right: an actual data value.
  var movement = 0.0;
  if (rightMinimum != NO_MINIMUM) {
    let newCut = decodeOrderedKey(rightMinimum);
    let scale = plan[planOffset + 4u * cut + 3u];
    movement = abs(scaleNaturalCoordinate(newCut, scale) - scaleNaturalCoordinate(edges[edgesOffset + cut], scale));
    edges[edgesOffset + cut] = newCut;
    if (movement > 0.0) {
      atomicOr(&state[stateOffset + ${N.refinementMoved}u], 1u);
    }
  }
  coordinateScale[coordinateScaleOffset + cut] = plan[planOffset + 4u * cut + 3u];
  breakState[breakStateOffset + MOVEMENT_BASE + cut] = bitcast<u32>(movement);
  // Zoom around the chosen boundary, unless a class beside the break was empty (the window must
  // cover the extent again) or the optimum sits at the window edge (the cut may continue).
  let degenerate = currentLeftCount == 0u || totalCount - currentLeftCount == 0u;
  let atEdge = abs(i32(bestBoundary) - ${Z}) >= ${Z-4};
  let halfWidth = cellWidth * ${w(Z)};
  var nextHalfWidth = halfWidth * ${w(8/O)};
  var level = breakState[breakStateOffset + LEVEL_BASE + cut] + 1u;
  if (degenerate) {
    nextHalfWidth = 0.0;
    level = 0u;
  } else if (atEdge) {
    nextHalfWidth = halfWidth;
    level = level - 1u;
  }
  breakState[breakStateOffset + HALF_WIDTH_BASE + cut] = bitcast<u32>(nextHalfWidth);
  breakState[breakStateOffset + LEVEL_BASE + cut] = level;`}))}return F.push(e(t,{id:`${v}-finalize`,operation:a,variant:`natural-breaks-finalize`,bindings:[M,{name:`extents`,view:I,type:`u32`,access:`read`},{name:`edges`,view:f,type:`f32`,access:`read_write`},{name:`edgeState`,view:m,type:`u32`,access:`read_write`}],invocationCount:1,declarations:J,body:`if (${y}) {
    return;
  }
  let classCount = edgeState[edgeStateOffset];
  var kept = 0u;
  for (var cut = 1u; cut < classCount; cut = cut + 1u) {
    if (extents[extentsOffset + cut] != 0xffffffffu) {
      kept = kept + 1u;
      edges[edgesOffset + kept] = edges[edgesOffset + cut];
    }
  }
  edgeState[edgeStateOffset] = kept + 1u;`})),F}var we=`fn getNormalizedValue(value: f32, scale: f32) -> f32 {
  let valueParts = frexp(value);
  let scaleParts = frexp(scale);
  return ldexp(valueParts.fract / scaleParts.fract, valueParts.exp - scaleParts.exp);
}`;function Te(t,r){let{values:i,mask:a,state:l,extremes:u,edges:d,edgeState:f,maximumClassCount:p}=r,m=`${r.id}-exact-natural-breaks`,h=i.length,_=h+1,v=o(`GPUClassBreaks`,h,64,t.device.limits.maxComputeWorkgroupsPerDimension),y=(t,n)=>e(t,{...n,parameterValues:[h,_,v.x,v.y,v.z]}),b=(e,r)=>n(t,`${m}-${e}`,`uint32`,r),x=b(`cursor`,1),S=n(t,`${m}-dispatch`,`uint32`,3,g.STORAGE|g.INDIRECT),C=r.sortedKeys??G(t,m,h),w=`sortedKeys`in C?C.sortedKeys:C,T=r.exactStorage===`materialized`||r.exactStorage!==`recompute`&&h<=1024;c(t.device,m,`exact partitions`,(p+1)*_*4,`reduce rows or maximumClassCount`),T&&c(t.device,m,`exact costs`,h*h*4,`use naturalBreaksExactStorage: recompute`);let E=T?n(t,`${m}-costs`,`float32`,h*h):void 0,D=b(`partitions`,(p+1)*_),O=n(t,`${m}-scores`,`float32`,(T?p+1:2)*_),k=(e,t,n=`u32`,r=`read`)=>({name:e,view:t,type:n,access:r}),A=`state[stateOffset + ${N.method}u] != ${H[`natural-breaks`]}u`,j=`extremes[extremesOffset + ${P.finiteCount}u]`,M=`${s}\nfn getReferenceRowCount() -> u32 { return getChunkParameter(36u); }\nfn getReferenceStride() -> u32 { return getChunkParameter(37u); }`,F=[];`sortedKeys`in C&&F.push(...K(t,y,C,{id:m,variant:`exact-keys`,values:i,mask:a,declarations:M})),E&&F.push(y(t,{id:`${m}-costs`,operation:`GPUClassBreaks`,variant:`exact-costs`,invocationCount:h,bindings:[k(`state`,l),k(`extremes`,u),k(`sortedKeys`,w),k(`costs`,E,`f32`,`read_write`)],declarations:`${M}\n${we}`,body:`if (${A}) { return; }
  let count = ${j};
  if (index >= count) { return; }
  let minimum = decodeOrderedKey(sortedKeys[sortedKeysOffset]);
  let maximum = decodeOrderedKey(sortedKeys[sortedKeysOffset + count - 1u]);
  let magnitude = max(abs(minimum), abs(maximum));
  // Power-of-two scaling preserves normal f32 mantissas and avoids overflow on opposite extremes.
  // Use the magnitude itself for subnormals; zero is the only scale replaced with one.
  let exponentScale = bitcast<f32>(bitcast<u32>(magnitude) & 0x7f800000u);
  let scale = select(select(1.0, magnitude, magnitude > 0.0), exponentScale, exponentScale > 0.0);
  let origin = getNormalizedValue(decodeOrderedKey(sortedKeys[sortedKeysOffset + index]), scale);
  var mean = 0.0;
  var variance = 0.0;
  for (var start = index + 1u; start > 0u;) {
    start = start - 1u;
    let value = getNormalizedValue(decodeOrderedKey(sortedKeys[sortedKeysOffset + start]), scale) - origin;
    let delta = value - mean;
    mean = mean + delta / f32(index - start + 1u);
    variance = variance + delta * (value - mean);
    costs[costsOffset + index * getReferenceRowCount() + start] = max(variance, 0.0);
  }`})),F.push(y(t,{id:`${m}-initialize`,operation:`GPUClassBreaks`,variant:`exact-initialize`,invocationCount:(p+1)*_,bindings:[k(`scores`,O,`f32`,`read_write`),k(`partitions`,D,`u32`,`read_write`),k(`cursor`,x,`u32`,`read_write`)],body:`if (index == 0u) { cursor[cursorOffset] = 0u; }
  // Normalized finite interval costs are at most 16 * getReferenceRowCount(), far below this sentinel.
  if (index < (arrayLength(&scores) - scoresOffset)) { scores[scoresOffset + index] = select(1e30, 0.0, index == 0u); }
  partitions[partitionsOffset + index] = 0u;`}));for(let e=1;e<=p;e++)F.push(y(t,{id:`${m}-advance-${e}`,operation:`GPUClassBreaks`,variant:`exact-advance`,invocationCount:1,bindings:[k(`cursor`,x,`u32`,`read_write`),k(`state`,l),k(`dispatch`,S,`u32`,`read_write`)],body:`let layer = cursor[cursorOffset] + 1u;
  cursor[cursorOffset] = layer;
  let isEnabled = !(${A}) && layer <= state[stateOffset + ${N.classCount}u];
  dispatch[dispatchOffset] = select(0u, getChunkParameter(38u), isEnabled);
  dispatch[dispatchOffset + 1u] = getChunkParameter(39u);
  dispatch[dispatchOffset + 2u] = getChunkParameter(40u);`})),F.push(y(t,{id:`${m}-layer-${e}`,operation:`GPUClassBreaks`,variant:`exact-layer`,invocationCount:h,workgroupSize:64,...R(`${m}-layer-${e}`,S,0),bindings:[k(`state`,l),k(`cursor`,x),k(`extremes`,u),k(`sortedKeys`,w),...E?[k(`costs`,E,`f32`)]:[],k(`scores`,O,`f32`,`read_write`),k(`partitions`,D,`u32`,`read_write`)],declarations:`${M}\n${we}`,body:`if (${A}) { return; }
  let layer = cursor[cursorOffset];
  if (layer > state[stateOffset + ${N.classCount}u]) { return; }
  let end = index + 1u;
  if (end > ${j}) { return; }
  var best = 1e30;
  var split = 0u;
  ${E?`for (var start = 0u; start < end; start = start + 1u) {
    if (start > 0u && decodeOrderedKey(sortedKeys[sortedKeysOffset + start - 1u]) == decodeOrderedKey(sortedKeys[sortedKeysOffset + start])) { continue; }
    let candidate = scores[scoresOffset + (layer - 1u) * getReferenceStride() + start] + costs[costsOffset + index * getReferenceRowCount() + start];
    if (candidate < best) { best = candidate; split = start; }
  }
  scores[scoresOffset + layer * getReferenceStride() + end] = best;`:`
  let minimum = decodeOrderedKey(sortedKeys[sortedKeysOffset]);
  let maximum = decodeOrderedKey(sortedKeys[sortedKeysOffset + ${j} - 1u]);
  let magnitude = max(abs(minimum), abs(maximum));
  let exponentScale = bitcast<f32>(bitcast<u32>(magnitude) & 0x7f800000u);
  let scale = select(select(1.0, magnitude, magnitude > 0.0), exponentScale, exponentScale > 0.0);
  let origin = getNormalizedValue(decodeOrderedKey(sortedKeys[sortedKeysOffset + index]), scale);
  var mean = 0.0;
  var variance = 0.0;
  for (var start = end; start > 0u;) {
    start--;
    // Keep every update, including duplicates: weighting or reordering changes this recurrence.
    let value = getNormalizedValue(decodeOrderedKey(sortedKeys[sortedKeysOffset + start]), scale) - origin;
    let delta = value - mean;
    mean = mean + delta / f32(end - start);
    variance = variance + delta * (value - mean);
    if (start > 0u && decodeOrderedKey(sortedKeys[sortedKeysOffset + start - 1u]) == decodeOrderedKey(sortedKeys[sortedKeysOffset + start])) { continue; }
    let candidate = scores[scoresOffset + ((layer - 1u) & 1u) * getReferenceStride() + start] + max(variance, 0.0);
    // Descending traversal still chooses the same lowest split as the ascending materialized path.
    if (candidate < best || (candidate == best && start < split)) { best = candidate; split = start; }
  }
  if (index == 0u) { scores[scoresOffset + (layer & 1u) * getReferenceStride()] = 1e30; }
  scores[scoresOffset + (layer & 1u) * getReferenceStride() + end] = best;`}
  partitions[partitionsOffset + layer * getReferenceStride() + end] = split;`}));return F.push(y(t,{id:`${m}-backtrack`,operation:`GPUClassBreaks`,variant:`exact-backtrack`,invocationCount:1,bindings:[k(`state`,l),k(`extremes`,u),k(`sortedKeys`,w),k(`partitions`,D),k(`edges`,d,`f32`,`read_write`),k(`edgeState`,f,`u32`,`read_write`)],declarations:M,body:`if (${A}) { return; }
  var end = ${j};
  var distinct = select(0u, 1u, end > 0u);
  for (var row = 1u; row < end; row = row + 1u) {
    if (decodeOrderedKey(sortedKeys[sortedKeysOffset + row - 1u]) != decodeOrderedKey(sortedKeys[sortedKeysOffset + row])) { distinct = distinct + 1u; }
  }
  let classes = min(distinct, state[stateOffset + ${N.classCount}u]);
  edgeState[edgeStateOffset] = classes;
  for (var layer = classes; layer > 1u; layer = layer - 1u) {
    let split = partitions[partitionsOffset + layer * getReferenceStride() + end];
    edges[edgesOffset + layer - 1u] = decodeOrderedKey(sortedKeys[sortedKeysOffset + split]);
    end = split;
  }`})),F}function Ee(t,r){let{values:i,mask:a,state:l,extremes:u,edges:d,edgeState:f,maximumClassCount:p}=r,m=`${r.id}-monotone-natural-breaks`,h=i.length,_=h+1,v=(t,n)=>e(t,{...n,parameterValues:[h,_,...n.parameterValues??[]]}),y=o(m,h*64,64,t.device.limits.maxComputeWorkgroupsPerDimension);for(let[e,n]of[[`partitions`,(p+1)*_],[`tasks`,h*8],[`prefix moments`,h*5]])c(t.device,m,e,n*4,`reduce rows or maximumClassCount`);let b=(e,r)=>n(t,`${m}-${e}`,`uint32`,r),x=r.sortedKeys??G(t,m,h,!0),S=`sortedKeys`in x?x.sortedKeys:x,C=b(`moments`,h*5),w=b(`prefix`,h*5),T=b(`partitions`,(p+1)*_),O=n(t,`${m}-scores`,`float32`,_*2),k=b(`tasks`,h*8),A=b(`cursor`,5),j=(e,t,n=`u32`,r=`read`)=>({name:e,view:t,type:n,access:r}),M=`state[stateOffset + ${N.method}u] == ${H[`natural-breaks`]}u`,F=`extremes[extremesOffset + ${P.finiteCount}u]`,I=`${s}\n${V}\nfn getReferenceRowCount() -> u32 { return getChunkParameter(36u); }\nfn getReferenceStride() -> u32 { return getChunkParameter(37u); }`,L=[v(t,{id:`${m}-initialize`,operation:`GPUClassBreaks`,variant:`monotone-initialize`,invocationCount:Math.max(O.length,5),bindings:[j(`scores`,O,`f32`,`read_write`),j(`cursor`,A,`u32`,`read_write`)],body:`if (index < (arrayLength(&scores) - scoresOffset)) { scores[scoresOffset + index] = select(1e30, 0.0, index == 0u); }
  if (index < 5u) { cursor[cursorOffset + index] = 0u; }`})];`sortedKeys`in x&&L.push(...K(t,v,x,{id:m,variant:`monotone-keys`,values:i,mask:a,declarations:s})),L.push(v(t,{id:`${m}-quantize`,operation:`GPUClassBreaks`,variant:`monotone-quantize`,invocationCount:h,bindings:[j(`sortedKeys`,S),j(`extremes`,u),j(`moments`,C,`u32`,`read_write`),j(`cursor`,A,`atomic<u32>`,`read_write`)],declarations:`${I}\n${we}`,body:`let count = ${F};
  var position = 0u;
  var distinct = false;
  if (index < count) {
    let minimum = decodeOrderedKey(sortedKeys[sortedKeysOffset]);
    let maximum = decodeOrderedKey(sortedKeys[sortedKeysOffset + count - 1u]);
    let magnitude = max(abs(minimum), abs(maximum));
    let exponentScale = bitcast<f32>(bitcast<u32>(magnitude) & 0x7f800000u);
    let scale = select(select(1.0, magnitude, magnitude > 0.0), exponentScale, exponentScale > 0.0);
    let lower = getNormalizedValue(minimum, scale);
    let span = getNormalizedValue(maximum, scale) - lower;
    let value = decodeOrderedKey(sortedKeys[sortedKeysOffset + index]);
    if (span > 0.0) {
      position = u32(round(clamp((getNormalizedValue(value, scale) - lower) / span, 0.0, 1.0) * 1048575.0));
    }
    // Numeric equality makes negative and positive zero one value, even though their keys differ.
    distinct = index == 0u;
    if (index > 0u) { distinct = value != decodeOrderedKey(sortedKeys[sortedKeysOffset + index - 1u]); }
    if (distinct) { atomicAdd(&cursor[cursorOffset + 4u], 1u); }
  }
  let square = multiplyWide(position, position);
  moments[momentsOffset + index] = position;
  moments[momentsOffset + getReferenceRowCount() + index] = 0u;
  moments[momentsOffset + 2u * getReferenceRowCount() + index] = square.x;
  moments[momentsOffset + 3u * getReferenceRowCount() + index] = square.y;
  moments[momentsOffset + 4u * getReferenceRowCount() + index] = u32(distinct);`}));let z=(e,n)=>t.createDataView(e.buffer,{format:`uint32`,length:h,byteOffset:e.byteOffset+n*h*4}),ee=b(`prefix-low`,h),B=b(`prefix-high`,h),te=n(t,`${m}-task-dispatch`,`uint32`,3,g.STORAGE|g.INDIRECT);for(let e of[0,2])L.push(...new D({id:`${m}-prefix-${e}`,inputLow:z(C,e),inputHigh:z(C,e+1),outputLow:ee,outputHigh:B}).getCommandNodes(t),v(t,{id:`${m}-pack-prefix-${e}`,operation:`GPUClassBreaks`,variant:`monotone-pack-prefix`,invocationCount:h,bindings:[j(`low`,ee),j(`high`,B),j(`prefix`,t.createDataView(w.buffer,{format:`uint32`,byteOffset:w.byteOffset+e*h*4,length:2*h}),`u32`,`read_write`)],body:`prefix[prefixOffset + index] = low[lowOffset + index];
  prefix[prefixOffset + getChunkParameter(36u) + index] = high[highOffset + index];`}));L.push(...new E({id:`${m}-distinct-prefix`,input:z(C,4),output:z(w,4),mode:`inclusive`}).getCommandNodes(t));let ne=Math.floor(Math.log2(h))+1;for(let e=0;e<p;e++){L.push(v(t,{id:`${m}-layer-${e}`,operation:`GPUClassBreaks`,variant:`monotone-layer`,invocationCount:1,bindings:[j(`state`,l),j(`extremes`,u),j(`cursor`,A,`u32`,`read_write`),j(`tasks`,k,`u32`,`read_write`),j(`scores`,O,`f32`,`read_write`)],declarations:I,body:`let layer = cursor[cursorOffset] + 1u;
  let count = ${F};
  cursor[cursorOffset] = layer;
  cursor[cursorOffset + 1u] = 0u;
  cursor[cursorOffset + 2u] = select(0u, 1u, ${M} && count > 0u && layer <= min(cursor[cursorOffset + 4u], state[stateOffset + ${N.classCount}u]));
  cursor[cursorOffset + 3u] = count;
  scores[scoresOffset + (layer & 1u) * getReferenceStride()] = 1e30;
  tasks[tasksOffset] = 1u;
  tasks[tasksOffset + 1u] = count;
  tasks[tasksOffset + 2u] = layer - 1u;
  tasks[tasksOffset + 3u] = select(0u, count - 1u, count > 0u);`}));for(let n=0;n<ne;n++)L.push(v(t,{id:`${m}-dispatch-${e}-${n}`,operation:`GPUClassBreaks`,invocationCount:1,parameterValues:[y.x,y.y],bindings:[j(`cursor`,A),j(`dispatch`,te,`u32`,`read_write`)],body:`let taskCount = min(cursor[cursorOffset + 2u], getChunkParameter(36u));
  let maximumX = getChunkParameter(38u);
  let maximumY = getChunkParameter(39u);
  var x = min(taskCount, maximumX);
  var y = 1u;
  var z = 1u;
  if (taskCount > maximumX) {
    x = maximumX;
    y = min((taskCount + maximumX - 1u) / maximumX, maximumY);
  }
  if (taskCount > maximumX * maximumY) {
    y = maximumY;
    z = (taskCount + maximumX * maximumY - 1u) / (maximumX * maximumY);
  }
  dispatch[dispatchOffset] = x;
  dispatch[dispatchOffset + 1u] = y;
  dispatch[dispatchOffset + 2u] = z;`}),v(t,{id:`${m}-search-${e}-${n}`,operation:`GPUClassBreaks`,variant:`monotone-search`,workgroupCollective:!0,invocationCount:h*64,workgroupSize:64,...R(`${m}-search-${e}-${n}`,te,0),bindings:[j(`sortedKeys`,S),j(`prefix`,w),j(`cursor`,A),j(`tasks`,k,`u32`,`read_write`),j(`scores`,O,`f32`,`read_write`),j(`partitions`,T,`u32`,`read_write`)],declarations:`${I}
var<workgroup> candidateCosts: array<f32, 64>;
var<workgroup> candidateSplits: array<u32, 64>;
var<workgroup> requiresFallback: u32;
fn readPrefix(field: u32, end: u32) -> vec2<u32> {
  if (end == 0u) { return vec2<u32>(0u); }
  return vec2<u32>(prefix[prefixOffset + field * getReferenceRowCount() + end - 1u], prefix[prefixOffset + (field + 1u) * getReferenceRowCount() + end - 1u]);
}
fn rangeCost(first: u32, end: u32) -> f32 {
  return getClassCost(end - first, subtractWide(readPrefix(0u, end), readPrefix(0u, first)), subtractWide(readPrefix(2u, end), readPrefix(2u, first)));
}`,body:`let task = index / 64u;
  let local = localInvocationIndex;
  let layer = cursor[cursorOffset];
  let level = cursor[cursorOffset + 1u];
  let taskCount = cursor[cursorOffset + 2u];
  let base = tasksOffset + (level & 1u) * getReferenceRowCount() * 4u + min(task, getReferenceRowCount() - 1u) * 4u;
  let first = tasks[base]; let last = tasks[base + 1u];
  let lower = tasks[base + 2u]; let upper = tasks[base + 3u];
  let end = first + (last - min(first, last)) / 2u;
  var best = 1e30; var split = lower;
  let feasible = task < taskCount && first <= last && prefix[prefixOffset + 4u * getReferenceRowCount() + min(end - 1u, getReferenceRowCount() - 1u)] >= layer;
  if (feasible) {
    let high = min(max(upper, lower), end - 1u);
    for (var start = lower + local; start <= high; start += 64u) {
      if (start > 0u && decodeOrderedKey(sortedKeys[sortedKeysOffset + start - 1u]) == decodeOrderedKey(sortedKeys[sortedKeysOffset + start])) { continue; }
      let candidate = scores[scoresOffset + ((layer - 1u) & 1u) * getReferenceStride() + start] + rangeCost(start, end);
      if (candidate < best || (candidate == best && start < split)) { best = candidate; split = start; }
    }
  }
  candidateCosts[local] = best; candidateSplits[local] = split;
  workgroupBarrier();
  for (var width = 32u; width > 0u; width >>= 1u) {
    if (local < width) {
      let otherCost = candidateCosts[local + width]; let otherSplit = candidateSplits[local + width];
      if (otherCost < candidateCosts[local] || (otherCost == candidateCosts[local] && otherSplit < candidateSplits[local])) {
        candidateCosts[local] = otherCost; candidateSplits[local] = otherSplit;
      }
    }
    workgroupBarrier();
  }
  if (local == 0u) { requiresFallback = u32(feasible && candidateCosts[0] >= 1e30); }
  let fallback = workgroupUniformLoad(&requiresFallback);
  if (fallback != 0u) {
    // Rounding can make the inherited search interval miss all valid boundaries. Recover a
    // valid partition by searching this endpoint exhaustively; this is not an optimality proof.
    best = 1e30; split = layer - 1u;
    for (var start = layer - 1u + local; start < end; start += 64u) {
      if (start > 0u && decodeOrderedKey(sortedKeys[sortedKeysOffset + start - 1u]) == decodeOrderedKey(sortedKeys[sortedKeysOffset + start])) { continue; }
      let candidate = scores[scoresOffset + ((layer - 1u) & 1u) * getReferenceStride() + start] + rangeCost(start, end);
      if (candidate < best || (candidate == best && start < split)) { best = candidate; split = start; }
    }
    candidateCosts[local] = best; candidateSplits[local] = split;
    workgroupBarrier();
    for (var width = 32u; width > 0u; width >>= 1u) {
      if (local < width) {
        let otherCost = candidateCosts[local + width]; let otherSplit = candidateSplits[local + width];
        if (otherCost < candidateCosts[local] || (otherCost == candidateCosts[local] && otherSplit < candidateSplits[local])) {
          candidateCosts[local] = otherCost; candidateSplits[local] = otherSplit;
        }
      }
      workgroupBarrier();
    }
  }
  if (local == 0u && task < taskCount) {
    let selected = candidateSplits[0];
    if (first <= last) {
      scores[scoresOffset + (layer & 1u) * getReferenceStride() + end] = candidateCosts[0];
      partitions[partitionsOffset + layer * getReferenceStride() + end] = selected;
    }
    if (taskCount * 2u <= getReferenceRowCount()) {
      let next = tasksOffset + ((level + 1u) & 1u) * getReferenceRowCount() * 4u + task * 8u;
      tasks[next] = first; tasks[next + 1u] = select(0u, end - 1u, first <= last);
      tasks[next + 2u] = lower; tasks[next + 3u] = max(lower, selected);
      tasks[next + 4u] = select(1u, end + 1u, first <= last); tasks[next + 5u] = select(0u, last, first <= last);
      tasks[next + 6u] = max(lower, selected); tasks[next + 7u] = max(upper, selected);
    }
  }`}),v(t,{id:`${m}-advance-${e}-${n}`,operation:`GPUClassBreaks`,variant:`monotone-advance`,invocationCount:1,bindings:[j(`cursor`,A,`u32`,`read_write`)],body:`cursor[cursorOffset + 1u]++;
  let count = cursor[cursorOffset + 2u] * 2u;
  cursor[cursorOffset + 2u] = select(0u, count, count <= cursor[cursorOffset + 3u]);`}))}return L.push(v(t,{id:`${m}-backtrack`,operation:`GPUClassBreaks`,variant:`monotone-backtrack`,invocationCount:1,bindings:[j(`state`,l),j(`sortedKeys`,S),j(`cursor`,A),j(`partitions`,T),j(`edges`,d,`f32`,`read_write`),j(`edgeState`,f,`u32`,`read_write`)],declarations:I,body:`if (!(${M})) { return; }
  var end = cursor[cursorOffset + 3u];
  let classes = min(cursor[cursorOffset + 4u], state[stateOffset + ${N.classCount}u]);
  edgeState[edgeStateOffset] = classes;
  for (var layer = classes; layer > 1u; layer--) {
    let split = partitions[partitionsOffset + layer * getReferenceStride() + end];
    edges[edgesOffset + layer - 1u] = decodeOrderedKey(sortedKeys[sortedKeysOffset + split]);
    end = split;
  }`})),L}var De=`
struct BreakNumber {
  mantissa: vec2f,
  exponent: i32,
}
const BREAK_ZERO = BreakNumber(vec2f(0.0), 0i);

fn isBreakZero(mantissa: vec2f) -> bool {
  return (bitcast<u32>(mantissa.x) & 0x7fffffffu) == 0u;
}

fn scaleBreakMantissa(mantissa: vec2f, shift: i32) -> vec2f {
  if (shift == 0i) { return mantissa; }
  // The published integer-controlled scaling preserves representable subnormal limbs too.
  return fp64_scale_fp64(mantissa, shift);
}

fn normalizeBreakNumber(mantissa: vec2f, exponent: i32) -> BreakNumber {
  if (isBreakZero(mantissa)) { return BREAK_ZERO; }
  let magnitude = bitcast<u32>(mantissa.x) & 0x7fffffffu;
  let biasedExponent = magnitude >> 23u;
  // A subnormal high limb is significand * 2^-149. Use its leading bit since frexp can flush it.
  let shift = select(i32(biasedExponent) - 126i, i32(firstLeadingBit(magnitude)) - 148i,
    biasedExponent == 0u);
  return BreakNumber(scaleBreakMantissa(mantissa, -shift), exponent + shift);
}

fn readBreakValue(value: f32) -> BreakNumber {
  let bits = bitcast<u32>(value);
  let biasedExponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x007fffffu) | select(0u, 0x00800000u, biasedExponent != 0u);
  let signedSignificand = f32(significand) * select(1.0, -1.0, (bits >> 31u) != 0u);
  return normalizeBreakNumber(vec2f(signedSignificand, 0.0), i32(max(biasedExponent, 1u)) - 150i);
}

fn addBreakNumbers(first: BreakNumber, second: BreakNumber) -> BreakNumber {
  if (isBreakZero(first.mantissa)) { return second; }
  if (isBreakZero(second.mantissa)) { return first; }
  // A distant addend can still occupy the low limb of the aligned result.
  let exponent = max(first.exponent, second.exponent);
  let mantissa = sum_fp64(scaleBreakMantissa(first.mantissa, first.exponent - exponent),
    scaleBreakMantissa(second.mantissa, second.exponent - exponent));
  return normalizeBreakNumber(mantissa, exponent);
}

fn unpackBreakNumber(high: u32, low: u32, exponent: u32) -> BreakNumber {
  return BreakNumber(vec2f(bitcast<f32>(high), bitcast<f32>(low)), bitcast<i32>(exponent));
}

// The nonnegative scores are ordered by normalized exponent and then mantissa. This gives
// every tile and final reduction the same ordering without rounding scores to a shared scale.
fn compareBreakCosts(first: BreakNumber, second: BreakNumber) -> i32 {
  let firstZero = isBreakZero(first.mantissa);
  let secondZero = isBreakZero(second.mantissa);
  if (firstZero || secondZero) {
    return i32(secondZero) - i32(firstZero);
  }
  if (first.exponent != second.exponent) {
    return select(-1i, 1i, first.exponent > second.exponent);
  }
  return compare_fp64(first.mantissa, second.mantissa);
}
`,Oe=`
fn readBreakReciprocal(count: u32) -> vec2f {
  let base = reciprocalsOffset + 2u * (count - 1u);
  return vec2f(reciprocals[base], reciprocals[base + 1u]);
}

struct BreakSummary {
  mean: BreakNumber,
  cost: BreakNumber,
}

fn readBreakSummary(level: u32, row: u32, orientation: u32) -> BreakSummary {
  let base = summariesOffset + 12u * (level * ROW_COUNT + row) +
    6u * orientation;
  return BreakSummary(unpackBreakNumber(summaries[base], summaries[base + 1u], summaries[base + 2u]),
    unpackBreakNumber(summaries[base + 3u], summaries[base + 4u], summaries[base + 5u]));
}

fn subtractBreakMeans(first: BreakSummary, second: BreakSummary) -> BreakNumber {
  let negated = bitcast<vec2f>(bitcast<vec2u>(first.mean.mantissa) ^ vec2u(0x80000000u));
  return addBreakNumbers(second.mean, BreakNumber(negated, first.mean.exponent));
}

// Chan's merge: moving two means to their joint mean adds delta^2 * left * right / total.
fn mergeBreakCosts(first: BreakSummary, second: BreakSummary, difference: BreakNumber,
    leftCount: u32, rightFraction: vec2f) -> BreakNumber {
  let combined = addBreakNumbers(first.cost, second.cost);
  if (isBreakZero(difference.mantissa)) { return combined; }
  let weight = mul_fp64(vec2f(f32(leftCount), 0.0), rightFraction);
  let squared = mul_fp64(difference.mantissa, difference.mantissa);
  return addBreakNumbers(combined,
    normalizeBreakNumber(mul_fp64(squared, weight), 2i * difference.exponent));
}

fn getRightFraction(leftCount: u32, rightCount: u32) -> vec2f {
  return mul_fp64(vec2f(f32(rightCount), 0.0), readBreakReciprocal(leftCount + rightCount));
}
`,ke=`
fn writeBreakSummary(level: u32, row: u32, orientation: u32, summary: BreakSummary) {
  let base = summariesOffset + 12u * (level * ROW_COUNT + row) +
    6u * orientation;
  summaries[base] = bitcast<u32>(summary.mean.mantissa.x);
  summaries[base + 1u] = bitcast<u32>(summary.mean.mantissa.y);
  summaries[base + 2u] = bitcast<u32>(summary.mean.exponent);
  summaries[base + 3u] = bitcast<u32>(summary.cost.mantissa.x);
  summaries[base + 4u] = bitcast<u32>(summary.cost.mantissa.y);
  summaries[base + 5u] = bitcast<u32>(summary.cost.exponent);
}

fn mergeBreakSummaries(first: BreakSummary, second: BreakSummary, leftCount: u32,
    rightCount: u32) -> BreakSummary {
  let difference = subtractBreakMeans(first, second);
  let rightFraction = getRightFraction(leftCount, rightCount);
  let shift = normalizeBreakNumber(mul_fp64(difference.mantissa, rightFraction), difference.exponent);
  return BreakSummary(addBreakNumbers(first.mean, shift),
    mergeBreakCosts(first, second, difference, leftCount, rightFraction));
}
`,Ae=`
fn readBreakScore(layer: u32, endpoint: u32) -> BreakNumber {
  let base = scoresOffset + 3u * ((layer & 1u) * (ROW_COUNT + 1u) + endpoint);
  return unpackBreakNumber(scores[base], scores[base + 1u], scores[base + 2u]);
}

fn writeBreakScore(layer: u32, endpoint: u32, score: BreakNumber) {
  let base = scoresOffset + 3u * ((layer & 1u) * (ROW_COUNT + 1u) + endpoint);
  scores[base] = bitcast<u32>(score.mantissa.x);
  scores[base + 1u] = bitcast<u32>(score.mantissa.y);
  scores[base + 2u] = bitcast<u32>(score.exponent);
}
`,je=`
fn getBreakRangeCost(start: u32, end: u32) -> BreakNumber {
  // The split endpoints are ranks of distinct values. Summaries still count all source rows.
  if (end == start + 1u) { return BREAK_ZERO; }
  let first = distinctRows[distinctRowsOffset + start];
  var last = frame[frameOffset] - 1u;
  if (end < frame[frameOffset + 1u]) { last = distinctRows[distinctRowsOffset + end] - 1u; }
  // The highest differing bit identifies the halves containing the two endpoints. Query one
  // suffix and one prefix: they meet at the half boundary and never double-count a row.
  let level = firstLeadingBit(first ^ last);
  let boundary = ((first >> level) + 1u) << level;
  let left = readBreakSummary(level, first, 1u);
  let right = readBreakSummary(level, last, 0u);
  let leftCount = boundary - first;
  let rightCount = last + 1u - boundary;
  return mergeBreakCosts(left, right, subtractBreakMeans(left, right), leftCount,
    getRightFraction(leftCount, rightCount));
}
`,Me=`
const SPLIT_LANES: u32 = 64u;
const SPLIT_TILE_SIZE: u32 = 256u;
const MISSING_SPLIT: u32 = 0xffffffffu;

fn getBreakEndpointCount(layer: u32) -> u32 {
  let distinctCount = frame[frameOffset + 1u];
  let classes = frame[frameOffset + 2u];
  return select(distinctCount - classes + 1u, 1u, layer == classes);
}

fn getBreakEndpoint(layer: u32, ordinal: u32) -> u32 {
  return select(layer + ordinal, frame[frameOffset + 1u], layer == frame[frameOffset + 2u]);
}

fn getBreakTileCount(candidateCount: u32) -> u32 {
  return (candidateCount + SPLIT_TILE_SIZE - 1u) / SPLIT_TILE_SIZE;
}

fn getBreakPartialOffset(ordinal: u32, tile: u32) -> u32 {
  return splitPartialsOffset + 4u * (ordinal * MAXIMUM_TILE_COUNT + tile);
}

fn isBetterBreak(candidate: BreakNumber, split: u32, best: BreakNumber, bestSplit: u32) -> bool {
  if (split == MISSING_SPLIT) { return false; }
  if (bestSplit == MISSING_SPLIT) { return true; }
  let order = compareBreakCosts(candidate, best);
  return order < 0i || (order == 0i && split < bestSplit);
}
`,Ne=`GPUClassBreaks`;function Pe(e){return Math.floor(Math.log2(Math.max(1,e)))+1}function Fe(e){return Math.ceil(e/256)}function Ie(e,t){let n=Pe(e);return{"divide-and-conquer run starts":e,"divide-and-conquer run ranks":e,"divide-and-conquer distinct rows":e,"divide-and-conquer reciprocals":e*2,"divide-and-conquer summaries":e*n*12,"divide-and-conquer partitions":(t+1)*(e+1),"divide-and-conquer scores":2*(e+1)*3,"divide-and-conquer split partials":e*Fe(e)*4,"divide-and-conquer frame":4,"divide-and-conquer summary dispatch":3,"divide-and-conquer search dispatch":6}}function Le(t,r){let{values:i,mask:a,state:o,extremes:c,edges:l,edgeState:u,maximumClassCount:d}=r,f=`${r.id}-divide-and-conquer-natural-breaks`,p=i.length,m=Pe(p),h=Fe(p),g=Ie(p,d),_=(e,r)=>n(t,`${f}-${e}`,`uint32`,r),v=r.sortedKeys??G(t,f,p),y=`sortedKeys`in v?v.sortedKeys:v,x=_(`run-starts`,g[`divide-and-conquer run starts`]),w=_(`run-ranks`,g[`divide-and-conquer run ranks`]),T=_(`distinct-rows`,g[`divide-and-conquer distinct rows`]),D=n(t,`${f}-reciprocals`,`float32`,g[`divide-and-conquer reciprocals`]),O=_(`summaries`,g[`divide-and-conquer summaries`]),k=_(`partitions`,g[`divide-and-conquer partitions`]),A=_(`scores`,g[`divide-and-conquer scores`]),j=_(`split-partials`,g[`divide-and-conquer split partials`]),M=_(`frame`,g[`divide-and-conquer frame`]),F=S(t,{id:`${f}-summary-dispatch`,operation:Ne,shapes:[[p,128]]}),I=S(t,{id:`${f}-search-dispatch`,operation:Ne,shapes:[[p*h*64,64],[p,64]]}),L=(e,t,n=`u32`,r=`read`)=>({name:e,view:t,type:n,access:r}),R=`extremes[extremesOffset + ${P.finiteCount}u]`,z=`state[stateOffset + ${N.method}u] == ${H[`natural-breaks`]}u`,ee=`const ROW_COUNT: u32 = ${p}u;`,B=`${ee}\n${De}`,te=`${B}\n${Ae}`,ne=`${Oe}\n${ke}`,V=`${Oe}\n${je}`,U=`${te}
const MAXIMUM_TILE_COUNT: u32 = ${h}u;
${Me}`,W=[];`sortedKeys`in v&&W.push(...K(t,e,v,{id:f,variant:`exact-keys`,values:i,mask:a,declarations:s})),W.push(C(t,{id:`${f}-mark-runs`,operation:Ne,variant:`divide-and-conquer-mark-runs`,invocationCount:p,bindings:[L(`state`,o),L(`extremes`,c),L(`sortedKeys`,y),L(`runStarts`,x,`u32`,`read_write`)],declarations:s,body:`
  var isStart = false;
  if ((${z}) && index < ${R}) {
    isStart = index == 0u;
    if (index > 0u) {
      let previous = decodeOrderedKey(sortedKeys[sortedKeysOffset + index - 1u]);
      let current = decodeOrderedKey(sortedKeys[sortedKeysOffset + index]);
      isStart = getComparisonKey(previous) != getComparisonKey(current);
    }
  }
  runStarts[runStartsOffset + index] = u32(isStart);`}),...new E({id:`${f}-ranks`,input:x,output:w,mode:`inclusive`}).getCommandNodes(t),C(t,{id:`${f}-prepare`,operation:Ne,variant:`divide-and-conquer-prepare`,invocationCount:1,bindings:[L(`state`,o),L(`extremes`,c),L(`runRanks`,w),L(`frame`,M,`u32`,`read_write`),F.binding],declarations:ee,body:`
  let distinctCount = runRanks[runRanksOffset + ROW_COUNT - 1u];
  let classes = min(distinctCount, state[stateOffset + ${N.classCount}u]);
  frame[frameOffset] = ${R};
  frame[frameOffset + 1u] = distinctCount;
  frame[frameOffset + 2u] = classes;
  frame[frameOffset + 3u] = 1u;
  ${F.armWGSL}
  if (classes <= 1u || classes == distinctCount) { ${F.disarmWGSL} }`}),C(t,{id:`${f}-scatter-runs`,operation:Ne,variant:`divide-and-conquer-scatter-runs`,invocationCount:p,bindings:[L(`runStarts`,x),L(`runRanks`,w),L(`distinctRows`,T,`u32`,`read_write`)],body:`
  if (runStarts[runStartsOffset + index] != 0u) {
    distinctRows[distinctRowsOffset + runRanks[runRanksOffset + index] - 1u] = index;
  }`}),C(t,{id:`${f}-seed-summaries`,operation:Ne,variant:`divide-and-conquer-seed-summaries`,invocationCount:p,workgroupSize:128,...F.getGate(0),modules:[b],bindings:[L(`sortedKeys`,y),L(`frame`,M),L(`reciprocals`,D,`f32`,`read_write`),L(`summaries`,O,`u32`,`read_write`)],declarations:`${s}\n${B}\n${ne}`,body:`
  if (index >= frame[frameOffset]) { return; }
  let reciprocal = div_fp64(vec2f(1.0, 0.0), vec2f(f32(index + 1u), 0.0));
  reciprocals[reciprocalsOffset + 2u * index] = reciprocal.x;
  reciprocals[reciprocalsOffset + 2u * index + 1u] = reciprocal.y;
  let value = readBreakValue(decodeOrderedKey(sortedKeys[sortedKeysOffset + index]));
  let summary = BreakSummary(value, BREAK_ZERO);
  writeBreakSummary(0u, index, 0u, summary);
  writeBreakSummary(0u, index, 1u, summary);`}));for(let e=1;e<m;e++)W.push(C(t,{id:`${f}-summaries-${e}`,operation:Ne,variant:`divide-and-conquer-summaries`,invocationCount:p,workgroupSize:128,...F.getGate(0),modules:[b],bindings:[L(`frame`,M),L(`reciprocals`,D,`f32`),L(`summaries`,O,`u32`,`read_write`)],constants:{SUMMARY_LEVEL:e},declarations:`${B}\n${ne}\noverride SUMMARY_LEVEL: u32;`,body:`
  let count = frame[frameOffset];
  if (index >= count) { return; }
  let previousLevel = SUMMARY_LEVEL - 1u;
  let halfWidth = 1u << previousLevel;
  let blockStart = (index >> SUMMARY_LEVEL) << SUMMARY_LEVEL;
  let middle = blockStart + halfWidth;
  var prefix = readBreakSummary(previousLevel, index, 0u);
  var suffix = readBreakSummary(previousLevel, index, 1u);
  if (index >= middle) {
    let left = readBreakSummary(previousLevel, middle - 1u, 0u);
    prefix = mergeBreakSummaries(left, prefix, halfWidth, index - middle + 1u);
  } else if (middle < count) {
    let right = readBreakSummary(previousLevel, middle, 1u);
    suffix = mergeBreakSummaries(suffix, right, middle - index, min(middle + halfWidth, count) - middle);
  }
  writeBreakSummary(SUMMARY_LEVEL, index, 0u, prefix);
  writeBreakSummary(SUMMARY_LEVEL, index, 1u, suffix);`}));W.push(C(t,{id:`${f}-first-layer`,operation:Ne,variant:`divide-and-conquer-first-layer`,invocationCount:p,workgroupSize:128,...F.getGate(0),modules:[b],bindings:[L(`frame`,M),L(`distinctRows`,T),L(`reciprocals`,D,`f32`),L(`summaries`,O),L(`scores`,A,`u32`,`read_write`)],declarations:`${te}\n${V}`,body:`
  let endpoints = frame[frameOffset + 1u] - frame[frameOffset + 2u] + 1u;
  let end = index + 1u;
  if (end <= endpoints) { writeBreakScore(1u, end, getBreakRangeCost(0u, end)); }`}));for(let e=2;e<=Math.min(d,p);e++)W.push(C(t,{id:`${f}-prepare-layer-${e}`,operation:Ne,variant:`divide-and-conquer-prepare-layer`,invocationCount:1,bindings:[L(`frame`,M,`u32`,`read_write`),I.binding],declarations:`
fn resizeBreakDispatch(slot: u32, groups: u32) {
  let base = dispatchOffset + 3u * slot;
  let maximumX = dispatch[base];
  let maximumY = dispatch[base + 1u];
  let plane = maximumX * maximumY;
  // The shared linear index uses the maximum layout's strides. A shortened dimension only
  // occurs when every higher dimension is one, so it cannot introduce gaps in the indices.
  dispatch[base] = min(groups, maximumX);
  dispatch[base + 1u] = min((groups + maximumX - 1u) / maximumX, maximumY);
  dispatch[base + 2u] = (groups + plane - 1u) / plane;
}`,body:`
  let layer = frame[frameOffset + 3u] + 1u;
  frame[frameOffset + 3u] = layer;
  let distinctCount = frame[frameOffset + 1u];
  let classes = frame[frameOffset + 2u];
  ${I.armWGSL}
  if (layer > classes || classes == distinctCount) {
    ${I.disarmWGSL}
    return;
  }
  let domainWidth = distinctCount - classes + 1u;
  let endpoints = select(domainWidth, 1u, layer == classes);
  let tiles = (domainWidth + 255u) / 256u;
  resizeBreakDispatch(0u, endpoints * tiles);
  resizeBreakDispatch(1u, (endpoints + 63u) / 64u);`}),C(t,{id:`${f}-search-tiles-${e}`,operation:Ne,variant:`divide-and-conquer-search-tiles`,invocationCount:p*h*64,workgroupSize:64,guardIndex:!1,...I.getGate(0),modules:[b],bindings:[L(`frame`,M),L(`distinctRows`,T),L(`reciprocals`,D,`f32`),L(`summaries`,O),L(`scores`,A,`u32`,`read_write`),L(`splitPartials`,j,`u32`,`read_write`)],declarations:`${U}
${V}
var<workgroup> candidateCosts: array<BreakNumber, 64>;
var<workgroup> candidateSplits: array<u32, 64>;
var<workgroup> tileIsLive: u32;`,body:`
  if (workgroupIndex >= INVOCATION_COUNT / SPLIT_LANES) { return; }
  let lane = localInvocationIndex;
  let layer = frame[frameOffset + 3u];
  let domainWidth = frame[frameOffset + 1u] - frame[frameOffset + 2u] + 1u;
  let tileCount = getBreakTileCount(domainWidth);
  let ordinal = workgroupIndex / tileCount;
  let tile = workgroupIndex % tileCount;
  let end = getBreakEndpoint(layer, ordinal);
  let start = layer - 1u + tile * SPLIT_TILE_SIZE;
  // A rectangle of workgroups covers the triangular set of candidates. The reducer reads
  // only the live tiles, including the last partial tile of each endpoint.
  if (lane == 0u) { tileIsLive = u32(ordinal < getBreakEndpointCount(layer) && start < end); }
  if (workgroupUniformLoad(&tileIsLive) == 0u) { return; }
  let stop = min(start + SPLIT_TILE_SIZE, end);
  var best = BREAK_ZERO;
  var bestSplit = MISSING_SPLIT;
  for (var split = start + lane; split < stop; split += SPLIT_LANES) {
    let candidate = addBreakNumbers(readBreakScore(layer - 1u, split), getBreakRangeCost(split, end));
    if (isBetterBreak(candidate, split, best, bestSplit)) {
      best = candidate;
      bestSplit = split;
    }
  }
  candidateCosts[lane] = best;
  candidateSplits[lane] = bestSplit;
  workgroupBarrier();
  for (var delta = SPLIT_LANES / 2u; delta > 0u; delta >>= 1u) {
    if (lane < delta && isBetterBreak(candidateCosts[lane + delta], candidateSplits[lane + delta],
        candidateCosts[lane], candidateSplits[lane])) {
      candidateCosts[lane] = candidateCosts[lane + delta];
      candidateSplits[lane] = candidateSplits[lane + delta];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let selected = candidateCosts[0];
    let destination = getBreakPartialOffset(ordinal, tile);
    splitPartials[destination] = bitcast<u32>(selected.mantissa.x);
    splitPartials[destination + 1u] = bitcast<u32>(selected.mantissa.y);
    splitPartials[destination + 2u] = bitcast<u32>(selected.exponent);
    splitPartials[destination + 3u] = candidateSplits[0];
  }`}),C(t,{id:`${f}-reduce-tiles-${e}`,operation:Ne,variant:`divide-and-conquer-reduce-tiles`,invocationCount:p,workgroupSize:64,...I.getGate(1),modules:[b],bindings:[L(`frame`,M),L(`splitPartials`,j),L(`scores`,A,`u32`,`read_write`),L(`partitions`,k,`u32`,`read_write`)],declarations:U,body:`
  let layer = frame[frameOffset + 3u];
  if (index >= getBreakEndpointCount(layer)) { return; }
  let end = getBreakEndpoint(layer, index);
  let tiles = getBreakTileCount(end - (layer - 1u));
  var best = BREAK_ZERO;
  var bestSplit = MISSING_SPLIT;
  // At most 64 tile winners per endpoint at the row cap.
  for (var tile = 0u; tile < tiles; tile++) {
    let source = getBreakPartialOffset(index, tile);
    let candidate = unpackBreakNumber(splitPartials[source], splitPartials[source + 1u], splitPartials[source + 2u]);
    let split = splitPartials[source + 3u];
    if (isBetterBreak(candidate, split, best, bestSplit)) {
      best = candidate;
      bestSplit = split;
    }
  }
  writeBreakScore(layer, end, best);
  partitions[partitionsOffset + layer * (ROW_COUNT + 1u) + end] = bestSplit;`}));return W.push(C(t,{id:`${f}-backtrack`,operation:Ne,variant:`divide-and-conquer-backtrack`,invocationCount:d,bindings:[L(`state`,o),L(`frame`,M),L(`partitions`,k),L(`distinctRows`,T),L(`sortedKeys`,y),L(`edges`,l,`f32`,`read_write`),L(`edgeState`,u,`u32`,`read_write`)],declarations:`${s}\n${ee}`,body:`
  if (!(${z})) { return; }
  let distinctCount = frame[frameOffset + 1u];
  let classes = frame[frameOffset + 2u];
  if (index == 0u) { edgeState[edgeStateOffset] = classes; }
  if (index == 0u || index >= classes) { return; }
  var boundary = index;
  if (classes < distinctCount) {
    boundary = distinctCount;
    for (var layer = classes; layer > index; layer--) {
      boundary = partitions[partitionsOffset + layer * (ROW_COUNT + 1u) + boundary];
    }
  }
  let splitRow = distinctRows[distinctRowsOffset + boundary];
  edges[edgesOffset + index] = decodeOrderedKey(sortedKeys[sortedKeysOffset + splitRow]);`})),W}function Re(e){let t=i(e,[`id`,`values`,`mask`,`parameters`,`maximumClassCount`,`methods`,`naturalBreaksBinCount`,`naturalBreaksMode`,`naturalBreaksExactStorage`,`output`]);return Object.freeze({...t,methods:t.methods?Object.freeze([...t.methods]):void 0,output:i(t.output,[`breaks`,`classCount`,`classCounts`])})}var ze=`modules/analysis/src/dataframe-analysis/column-classification/gpu-class-breaks.ts`,Be=`Exact exhaustively optimizes the normalized float32 recurrence; CPU exact uses float64. Approximate histogram/refinement and quantized monotone pruning can change boundaries.`,Ve=`Exhaustive Fisher-Jenks on all eligible distinct source-value boundaries, with double-single interval costs and scores. Rounded near ties can differ from float64.`,He=(e,t,n,r)=>Object.freeze({name:e,kind:`hard-limit`,quantity:`values rows`,unit:`rows`,maximum:t,appliesWhen:n,scope:`domain`,alternative:r,accuracyImplications:Be,source:ze}),Ue=Object.freeze({...He(`rows`,y,`compiled method sets other than quantile-only; total rows over all chunks`,`compile methods: ['quantile'] to use larger quantile ranks`),accuracyImplications:`Float32 rank and moment counts are bounded by the float32 row limit.`}),We=Object.freeze({...He(`quantile-rows`,v,`only quantile is compiled; total rows over all chunks`),accuracyImplications:`Above 2^24 valid rows the rank is integer-exact before float32 interpolation.`}),Ge=Object.freeze([Ue,He(`materialized-rows`,ie,`natural-breaks enabled, exact mode, explicit materialized storage`,`exact recompute`),He(`exact-rows`,q,`natural-breaks enabled, exact mode, auto or recompute storage`,`approximate or monotone (different mathematical guarantee)`),He(`monotone-rows`,oe,`natural-breaks enabled, monotone mode`,`histogram/refinement approximation`),Object.freeze({name:`storage-bindings`,kind:`allocation`,quantity:`each aligned input/output or scratch binding`,unit:`bytes`,byteExpression:`byteLength <= min(device.maxBufferSize, device.maxStorageBufferBindingSize)`,appliesWhen:`all methods; chunked inputs per chunk, materialized moment/conversion scratch over total rows`,scope:`binding`,accuracyImplications:`Smaller chunks do not reduce whole-column scratch. Omit moment/sort methods to avoid their materialization.`,source:ze}),Object.freeze({name:`commands`,kind:`hard-limit`,quantity:`estimated command nodes`,unit:`commands`,maximum:f,appliesWhen:`all compiled methods, including inactive per-frame methods`,scope:`domain`,alternative:`omit unused methods or reduce nonempty chunk count`,accuracyImplications:`Omitting a method makes it unavailable to the per-frame parameters.`,source:ze}),Object.freeze({...He(`divide-and-conquer-rows`,ae,`natural-breaks enabled, exact mode, divide-and-conquer storage`),accuracyImplications:Ve}),We]);function Ke(e,t){let n=e.rowCount,r=e.maximumClassCount,i=Math.max(r-1,t.includes(`box-plot`)?3:1),a=e.naturalBreaksBinCount??2048,o=e.chunkRowCounts?.length??1,s=t.includes(`standard-deviation`)||t.includes(`head-tail`),c=t.includes(`quantile`)||t.includes(`box-plot`),l=t.includes(`natural-breaks`),u=l&&e.naturalBreaksMode===`exact`&&e.naturalBreaksExactStorage===`divide-and-conquer`,d=l&&e.naturalBreaksMode===`exact`&&!u,f=l&&(e.naturalBreaksMode??`approximate`)===`approximate`,p=l&&e.naturalBreaksMode===`monotone`,m=d&&(e.naturalBreaksExactStorage===`materialized`||e.naturalBreaksExactStorage!==`recompute`&&n<=1024);return{state:6,"packed value conversion/moment input":s||(e.valuesFormat??`float32`)!==`float32`?n:0,"packed mask conversion/moment input":e.mask&&(s||(e.valuesFormat??`float32`)!==`float32`)?n:0,"natural refinement dispatch":f?Se(o):0,extremes:4,edges:r+1,"natural coordinate scale":f?r+1:0,"quantile histogram":c?2*i*256:0,"quantile state":c?8*i+2:0,"quantile parameters":c?4+i:0,"head-tail state":t.includes(`head-tail`)?4+Math.max(r-1,1):0,moments:s?12:0,"head-tail dispatch":t.includes(`head-tail`)?6:0,"moment partials":s?B(n)*6:0,"natural histogram":f?5*(a+1):0,"natural DP":f?r*a:0,"natural refinement plan":f?4*(r+1):0,"natural refinement cells":f?Math.max(r-1,1)*(ne+2)*7:0,"sorted row scratch":t.includes(`maximum-breaks`)||d||p||u?n:0,"sorted moments/prefix":p?n*5:0,"exact partitions":d?(r+1)*(n+1):0,"exact scores":d?(m?r+1:2)*(n+1):0,"exact costs":m?n*n:0,"monotone partitions":p?(r+1)*(n+1):0,"monotone scores":p?2*(n+1):0,"monotone tasks":p?n*8:0,"monotone task dispatch":p?3:0,...u?Ie(n,r):{}}}function qe(e,t){let n=[],r=(e,t,r=Number.isFinite(t)&&t>=(e.minimum??0)&&t<=(e.maximum??1/0))=>n.push({...e,received:t,satisfied:r}),i=[];try{le(`GPUClassBreaks.getExecutionPlan`,e),ue(`GPUClassBreaks.getExecutionPlan`,e),i=Y(`GPUClassBreaks.getExecutionPlan`,e,e.chunkRowCounts!==void 0)}catch(e){r({...He(`options`,0,String(e)),quantity:`invalid option configuration`},1,!1)}let a=J(e);r({...He(`class-capacity`,a,`compiled GPU class-breaks methods and exact storage route`),quantity:`maximumClassCount`,unit:`elements`,minimum:1},e.maximumClassCount,Number.isInteger(e.maximumClassCount)&&e.maximumClassCount>=1&&e.maximumClassCount<=a);let o=e.chunkRowCounts??[e.rowCount],s=i.length===1&&i[0]===`quantile`?We:Ue;r({...s,minimum:1},e.rowCount,Number.isInteger(e.rowCount)&&e.rowCount>=1&&e.rowCount<=s.maximum),r({...He(`chunk-topology`,e.rowCount,`chunk lengths are nonnegative integers and sum to rowCount`),quantity:`chunk rows`},o.reduce((e,t)=>e+t,0),o.every(e=>Number.isInteger(e)&&e>=0)&&o.reduce((e,t)=>e+t,0)===e.rowCount);let c=i.includes(`natural-breaks`),l=e.naturalBreaksMode??`approximate`,u=c&&l===`exact`&&e.naturalBreaksExactStorage===`divide-and-conquer`,d=e.naturalBreaksExactStorage===`materialized`||e.naturalBreaksExactStorage!==`recompute`&&e.rowCount<=1024,f=u?`divide-and-conquer`:c&&l===`exact`?d?`materialized`:`recompute`:void 0;u?r(Ge[6],e.rowCount):c&&l!==`approximate`&&r(Ge[l===`monotone`?3:e.naturalBreaksExactStorage===`materialized`?1:2],e.rowCount);let p=o.filter(e=>e>0).length,m=32+8*p+4*e.maximumClassCount+(c?128*e.maximumClassCount+38*p+(l===`approximate`?3:0):0)+(i.includes(`maximum-breaks`)?2049:0)+(c&&l!==`approximate`?1024+4*e.maximumClassCount:0);r(Ge[5],m);let h=Ke(e,i);if(t){let n=Math.min(t.maxBufferSize,t.maxStorageBufferBindingSize),a=(e,t,i=n)=>r({...Ge[4],name:e,maximum:i},t,Number.isInteger(t)&&t>=4&&t%4==0&&t<=i);for(let[e,t]of Object.entries(h))a(`scratch.${e}`,Math.max(t,1)*4);let s=[...o.map((e,t)=>({name:`values.${t}`,byteLength:Math.max(e,1)*4,bufferByteLength:Math.max(e,1)*4})),...e.mask?o.map((e,t)=>({name:`mask.${t}`,byteLength:Math.max(e,1)*4,bufferByteLength:Math.max(e,1)*4})):[],{name:`parameters`,byteLength:(e.maximumClassCount+9)*4,bufferByteLength:(e.maximumClassCount+9)*4},{name:`output.breaks`,byteLength:(e.maximumClassCount+1)*4,bufferByteLength:(e.maximumClassCount+1)*4},{name:`output.classCount`,byteLength:4,bufferByteLength:4},{name:`output.classCounts`,byteLength:e.maximumClassCount*4,bufferByteLength:e.maximumClassCount*4}],d=new Map(s.map(e=>[e.name,e]));for(let t of e.bindings??[]){let e=t.name===`values`||t.name===`mask`?`${t.name}.0`:[`breaks`,`classCount`,`classCounts`].includes(t.name)?`output.${t.name}`:t.name,n=d.get(e);n&&r({...Ge[4],name:`${e}.capacity`,minimum:n.byteLength},t.byteLength,Number.isInteger(t.byteLength)&&t.byteLength>=n.byteLength),d.set(e,{...t,name:e})}for(let e of d.values())a(e.name,e.byteLength),r({...Ge[4],name:`${e.name}.buffer`,minimum:e.byteLength,maximum:t.maxBufferSize},e.bufferByteLength,Number.isInteger(e.bufferByteLength)&&e.bufferByteLength>=e.byteLength&&e.bufferByteLength<=t.maxBufferSize);let f={};for(let[e,t]of o.entries())f[`rows.${e}`]=Math.max(1,Math.ceil(t/256));(i.includes(`standard-deviation`)||i.includes(`head-tail`))&&(f[`moment-tiles`]=B(e.rowCount)),(i.includes(`quantile`)||i.includes(`box-plot`))&&(f[`quantile-histogram-clear`]=2*Math.max(e.maximumClassCount-1,i.includes(`box-plot`)?3:1)),c&&l===`approximate`&&(f[`natural-histogram-clear`]=Math.ceil(5*(e.naturalBreaksBinCount??2048)/256),f[`natural-refinement-clear`]=Math.ceil(h[`natural refinement cells`]/256)),u?(f[`divide-and-conquer-summaries`]=Math.ceil(e.rowCount/128),f[`divide-and-conquer-search`]=e.rowCount*Fe(e.rowCount)):c&&l===`exact`&&(f[`exact-initialize`]=Math.ceil((e.maximumClassCount+1)*(e.rowCount+1)/256),f[`exact-layer`]=Math.ceil(e.rowCount/64)),c&&l===`monotone`&&(f[`monotone-search`]=e.rowCount);let p=t.maxComputeWorkgroupsPerDimension;for(let[e,t]of Object.entries(f))r({name:`dispatch.${e}`,kind:`hard-limit`,quantity:`workgroups`,unit:`elements`,maximum:p**3,appliesWhen:`enabled kernel route; bounded three-dimensional dispatch`,scope:`dispatch`,alternative:`reduce rows per chunk, total rows or omit this method`,accuracyImplications:`Changing the method may change the mathematical guarantee.`,source:ze},t,Number.isSafeInteger(p)&&p>=1&&Number.isFinite(t)&&t<=p**3);for(let[e,n,i]of[[`storage bindings`,8,t.maxStorageBuffersPerShaderStage],[`uniform bytes`,256,t.maxUniformBufferBindingSize],[`uniform buffer bytes`,256,t.maxBufferSize],[`uniform bindings`,1,t.maxUniformBuffersPerShaderStage],[`workgroup size`,256,Math.min(t.maxComputeInvocationsPerWorkgroup,t.maxComputeWorkgroupSizeX)]])r({name:e,kind:`hard-limit`,quantity:e,unit:`elements`,maximum:i,appliesWhen:`all classification kernels`,scope:`dispatch`,accuracyImplications:``,source:ze},n)}return Object.freeze({route:c?`${l}${f?`-${f}`:``}`:`non-natural`,feasible:n.every(e=>e.satisfied),constraints:Object.freeze(n.map(e=>Object.freeze(e))),accuracyImplications:Object.freeze([u?Ve:Be]),methods:i,naturalBreaksMode:l,naturalBreaksExactStorage:f,estimatedCommandNodeCount:m,scratchWordCounts:Object.freeze(h)})}var Q=`GPUClassBreaks`,Je=64,Ye=2048,Xe=8388608,Ze=3,Qe=4294967295,$=H,$e=4,et=class{static limits=Ge;static getExecutionPlan=qe;id;props;methods;provenance;naturalBreaksBinCount;quantileCount;estimatedCommandNodeCount;constructor(e){let n=Re(e);this.id=n.id??`class-breaks`,this.props=n;let r=this.id,{maximumClassCount:i,output:a}=n;l(r,`maximumClassCount`,i,1,i>Je?J(n):Je),this.methods=Y(r,n,u(n.values)),this.provenance=de({...n,methods:this.methods},`gpu`),this.naturalBreaksBinCount=n.naturalBreaksBinCount??2048,l(r,`naturalBreaksBinCount`,this.naturalBreaksBinCount,2,Ye),t(r,!this.methods.includes(`natural-breaks`)||(n.naturalBreaksMode??`approximate`)!==`approximate`||i<=this.naturalBreaksBinCount,`maximumClassCount ${i} must not exceed naturalBreaksBinCount ${this.naturalBreaksBinCount} in approximate natural-breaks mode`),this.quantileCount=Math.max(i-1,this.methods.includes(`box-plot`)?3:1),(this.methods.includes(`maximum-breaks`)||this.methods.includes(`natural-breaks`)&&n.naturalBreaksMode&&n.naturalBreaksMode!==`approximate`)&&d(n.values,[`float32`,`uint32`,`sint32`],`${r} values (compiled sort methods)`),k(r,`values`,n.values,[`float32`,`uint32`,`sint32`]);let o=n.values.length;if(ce(r,n),t(r,o>=1,`values length received ${o}; skip GPU class breaks for empty input or use CPUClassBreaksOperation`),n.mask&&(k(r,`mask`,n.mask,[`uint32`],n.values),n.mask.length!==o))throw Error(`${r} mask length must equal values length`);d(n.parameters,[`float32`],`${r} parameters`);let s=W(i);if(n.parameters.length<s)throw Error(`${r} parameters must hold ${s} float32 values`);if(d(a.breaks,[`float32`],`${r} output.breaks`),a.breaks.length<i+1)throw Error(`${r} output.breaks must hold maximumClassCount + 1 rows`);if(d(a.classCount,[`uint32`],`${r} output.classCount`),a.classCount.length<1)throw Error(`${r} output.classCount must hold one row`);if(a.classCounts&&(d(a.classCounts,[`uint32`],`${r} output.classCounts`),a.classCounts.length<i))throw Error(`${r} output.classCounts must hold maximumClassCount rows`);A(r,[a.breaks,a.classCount,a.classCounts]),m(r,[a.breaks,a.classCount,a.classCounts],[n.values,n.mask,n.parameters]);let c=qe(this.getExecutionShape());this.validateExecutionPlan(c),this.estimatedCommandNodeCount=c.estimatedCommandNodeCount}getExecutionShape(){let{props:e}=this;return{...e,rowCount:e.values.length,valuesFormat:e.values.format,methods:this.methods,mask:!!e.mask,chunkRowCounts:u(e.values)?p(e.values).map(e=>e.length):void 0,bindings:Object.entries({values:e.values,mask:e.mask,parameters:e.parameters,"output.breaks":e.output.breaks,"output.classCount":e.output.classCount,"output.classCounts":e.output.classCounts}).flatMap(([e,t])=>t?p(t).map((t,n)=>({name:e===`values`||e===`mask`?`${e}.${n}`:e,byteLength:r(t).size,bufferByteLength:t.buffer.byteLength})):[])}}validateExecutionPlan(e){for(let n of e.constraints){let e=n.name===`rows`&&n.received>y?`values length must be in [1, ${y}] (2^24): moment counts and quantile ranks are held in float32 and are exact only up to 2^24`:`${n.name} ${n.quantity} received ${n.received}; requires [${n.minimum??0}, ${n.maximum??`unbounded`}] when ${n.appliesWhen}; ${n.alternative?`use ${n.alternative}`:n.accuracyImplications}`;t(this.id,n.satisfied,e)}}getCommandNodes(t){let{id:r,props:i,methods:a,quantileCount:l}=this,{parameters:d,output:f,maximumClassCount:m}=i,h=[],v=qe(this.getExecutionShape(),t.device.limits),b=v.route===`approximate`,x=v.route!==`non-natural`&&!b,S=v.naturalBreaksExactStorage===`divide-and-conquer`;b&&c(t.device,r,`natural-breaks refinement dispatch scratch`,Se(p(i.values).length)*4,`use fewer source chunks`);let C=a.includes(`standard-deviation`)||a.includes(`head-tail`);j(r,t,{values:i.values,mask:i.mask,parameters:d,"output.breaks":f.breaks,"output.classCount":f.classCount,"output.classCounts":f.classCounts}),O(t,r,v.scratchWordCounts),this.validateExecutionPlan(v);let w=i.values.length,T=i.values.format===`float32`?void 0:i.values.format,E=(i,a,o)=>{if(!u(a)&&a.format===o)return a;let s=n(t,`${r}-${i}`,o,a.length),c=0;for(let[n,l]of p(a).entries()){if(l.length>0){let a=t.createDataView(s.buffer,{format:o,length:l.length,byteOffset:c*4});h.push(e(t,{id:`${r}-${i}-${n}`,operation:Q,variant:`pack-convert`,invocationCount:l.length,bindings:[{name:`source`,view:l,type:l.format===`float32`?`f32`:l.format===`uint32`?`u32`:`i32`,access:`read`},{name:`destination`,view:a,type:o===`float32`?`f32`:`u32`,access:`read_write`}],body:`destination[destinationOffset + index] = ${o===`float32`?`f32`:`u32`}(source[sourceOffset + index]);`}))}c+=l.length}return s},D=C||T?E(`float-values`,i.values,`float32`):void 0,k=i.mask&&(C||T)?E(`packed-mask`,i.mask,`uint32`):void 0,A=T?D:i.values,M=T?k:i.mask,I=p(A),L=M?p(M):void 0,z=e=>a.includes(e),te=z(`quantile`)||z(`box-plot`),ne=w>y,V=z(`standard-deviation`),H=z(`head-tail`),U=m-1,W=(e,i)=>n(t,`${r}-${e}`,`uint32`,i),re=(e,i)=>n(t,`${r}-${e}`,`float32`,i),G=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),K=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),ie=M?`rowMask[rowMaskOffset + index] != 0u`:`true`,q=W(`state`,6),ae=W(`extremes`,4),oe=re(`edges`,m+1),J=W(`edge-state`,1),se=te?W(`quantile-gate`,1):void 0,Y=te?re(`quantile-parameters`,4+l):void 0,ce=te?re(`quantile-values`,l):void 0,le=V||H,ue=+!!H+1,de=le?re(`moments`,ue*6):void 0,fe=le?re(`moment-partials`,B(w)*6):void 0,X=H?W(`head-tail`,$e+Math.max(U,1)):void 0,pe=H?n(t,`${r}-head-tail-dispatch`,`uint32`,6,g.STORAGE|g.INDIRECT):void 0,me=(H?[B(w)*256,256]:[]).map(e=>o(Q,e,256,t.device.limits.maxComputeWorkgroupsPerDimension)).flatMap(e=>[e.x,e.y,e.z]),he=e=>[0,1].map(t=>`
  dispatch[dispatchOffset + ${t*3}u] = select(0u, getChunkParameter(${36+t*3}u), ${e});
  dispatch[dispatchOffset + ${t*3+1}u] = getChunkParameter(${37+t*3}u);
  dispatch[dispatchOffset + ${t*3+2}u] = getChunkParameter(${38+t*3}u);`).join(`
`),ge=a.reduce((e,t)=>e|1<<$[t],0),_e=`state[stateOffset + ${N.method}u]`,ve=`state[stateOffset + ${N.classCount}u]`,ye=[G(`params`,d,`f32`),K(`state`,q),K(`extremes`,ae),K(`edgeState`,J),...se&&Y?[K(`quantileGate`,se),K(`quantileParameters`,Y,`f32`)]:[],...X?[K(`headTail`,X)]:[],...pe?[K(`dispatch`,pe)]:[]];h.push(e(t,{id:`${r}-prepare`,operation:Q,variant:`prepare`,parameterValues:me,bindings:ye,invocationCount:Y?l:1,declarations:`const COMPILED_METHODS: u32 = ${ge}u;
const MAXIMUM_CLASS_COUNT: u32 = ${m}u;
const QUANTILE_COUNT: u32 = ${l}u;
const HEADER: u32 = 8u;`,body:`${Y?`// Each lane copies one probability. Lane zero also writes the disjoint header.
  if (index < QUANTILE_COUNT) {
    quantileParameters[quantileParametersOffset + 4u + index] = params[paramsOffset + HEADER + index];
  }
  if (index != 0u) { return; }
  `:``}let methodValue = params[paramsOffset];
  var method = ${Qe}u;
  if (methodValue >= 0.0 && methodValue < 32.0 && floor(methodValue) == methodValue) {
    let code = u32(methodValue);
    if ((COMPILED_METHODS & (1u << code)) != 0u) {
      method = code;
    }
  }
  let classValue = params[paramsOffset + 1u];
  var classCount = 1u;
  if (classValue >= 1.0) {
    classCount = u32(min(classValue, f32(MAXIMUM_CLASS_COUNT)));
  }
  if (method == ${$[`box-plot`]}u) {
    classCount = 6u;
  }
  state[stateOffset + ${N.method}u] = method;
  state[stateOffset + ${N.classCount}u] = classCount;
  state[stateOffset + ${N.layerCursor}u] = 0u;
  state[stateOffset + ${N.refinementCursor}u] = 0u;
  state[stateOffset + ${N.refinementMoved}u] = 0u;
  state[stateOffset + ${N.refinementDone}u] = 0u;
  extremes[extremesOffset + ${P.minimumKey}u] = 0xffffffffu;
  extremes[extremesOffset + ${P.maximumKey}u] = 0u;
  extremes[extremesOffset + ${P.validCount}u] = 0u;
  extremes[extremesOffset + ${P.finiteCount}u] = 0u;
  edgeState[edgeStateOffset] = 0u;
  ${se?`quantileGate[quantileGateOffset] = select(0u, 1u, method == ${$.quantile}u || method == ${$[`box-plot`]}u);
  quantileParameters[quantileParametersOffset] = ${Ze}.0;
  quantileParameters[quantileParametersOffset + 1u] = 0.0;
  quantileParameters[quantileParametersOffset + 2u] = 1.0;
  quantileParameters[quantileParametersOffset + 3u] = ${ne?`f32(classCount)`:`0.0`};`:``}
  ${X?`headTail[headTailOffset + ${F.done}u] = 0u;
  headTail[headTailOffset + ${F.breakCount}u] = 0u;
  headTail[headTailOffset + ${F.thresholdKey}u] = 0u;
  headTail[headTailOffset + ${F.previousCount}u] = 0u;
  ${he(`method == ${$[`head-tail`]}u`)}`:``}`}));for(let[n,i]of I.entries()){if(i.length===0)continue;let a=L?.[n],o=a?[G(`rowMask`,a,`u32`)]:[],c=i.length;h.push(e(t,{id:I.length===1?`${r}-extremes`:`${r}-extremes-chunk-${n}`,operation:Q,variant:`extremes`,bindings:[G(`values`,i,`f32`),...o,K(`extremes`,ae,`atomic<u32>`)],invocationCount:c,declarations:s,body:`let value = values[valuesOffset + index];
  if (isNanBits(value) || !(${ie})) {
    return;
  }
  atomicAdd(&extremes[extremesOffset + ${P.validCount}u], 1u);
  if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u) {
    return;
  }
  let key = getOrderedKey(value);
  atomicAdd(&extremes[extremesOffset + ${P.finiteCount}u], 1u);
  atomicMin(&extremes[extremesOffset + ${P.minimumKey}u], key);
  atomicMax(&extremes[extremesOffset + ${P.maximumKey}u], key);`}))}if(se&&Y&&ce&&h.push(..._(t,{id:`${r}-quantiles`,operation:Q,values:A,mask:M,parameters:Y,largeClassBreaksRanks:ne,quantileCount:l,output:{quantiles:ce,validCount:W(`quantile-valid-count`,1)},gate:{view:se,value:1}})),de&&fe&&V&&h.push(...ee(t,{id:`${r}-moments`,operation:Q,values:D,mask:k,state:q,partials:fe,moments:de,slot:ue-1,gate:{kind:`method`,methodCode:$[`standard-deviation`]}})),de&&fe&&X&&pe)for(let n=0;n<U;n++){let i=`${r}-head-tail-${n}`;h.push(...ee(t,{id:i,operation:Q,values:D,mask:k,state:q,partials:fe,moments:de,slot:0,gate:{kind:`head-tail`,methodCode:$[`head-tail`],headTail:X},indirectGates:{tile:R(`${i}-tile`,pe,0),merge:R(`${i}-merge`,pe,1)}})),h.push(e(t,{id:`${i}-split`,operation:Q,variant:`head-tail-split`,parameterValues:me,bindings:[G(`params`,d,`f32`),G(`state`,q,`u32`),G(`moments`,de,`f32`),K(`headTail`,X),K(`dispatch`,pe)],invocationCount:1,declarations:s,body:tt(_e,ve,he(`false`))}))}let be=x,xe;if(z(`maximum-breaks`)){let e=this.getMaximumBreaksNodes(t,{values:A,state:q,extremes:ae,edges:oe,edgeState:J,shareInputSort:be});h.push(...e.nodes),be&&(xe=e.sortedKeys)}if(z(`natural-breaks`)){let e={id:r,operation:Q,state:q,extremes:ae,edges:oe,edgeState:J,maximumClassCount:m,binCount:this.naturalBreaksBinCount};if(x){let n=v.naturalBreaksMode===`monotone`?Ee:S?Le:Te,r=v.naturalBreaksExactStorage;h.push(...n(t,{...e,values:A,mask:M,sortedKeys:xe,exactStorage:r===`divide-and-conquer`?void 0:r}))}else h.push(...Ce(t,{...e,values:A,mask:M}))}let Z=[G(`params`,d,`f32`),G(`state`,q,`u32`),G(`extremes`,ae,`u32`),...ce?[G(`quantileValues`,ce,`f32`)]:[],...V&&de?[G(`moments`,de,`f32`)]:[],...X?[G(`headTail`,X,`u32`)]:[],K(`edges`,oe,`f32`)];h.push(e(t,{id:`${r}-finish`,operation:Q,variant:`finish`,bindings:[...Z,K(`edgeState`,J)],invocationCount:1,declarations:`${s}
const HEADER: u32 = 8u;`,body:this.getFinishBody({methodRead:_e,classCountRead:ve,hasQuantiles:!!ce,momentsSlot:V?ue-1:-1,hasHeadTail:!!X})}));let we=2**Math.ceil(Math.log2(m+1));if(h.push(e(t,{id:`${r}-publish`,operation:Q,variant:`publish`,bindings:[G(`state`,q,`u32`),G(`extremes`,ae,`u32`),G(`edges`,oe,`u32`),G(`edgeState`,J,`u32`),K(`breaksOut`,f.breaks),K(`classCountOut`,f.classCount)],invocationCount:we,workgroupSize:we,workgroupCollective:!0,declarations:`${s}
const MAXIMUM_CLASS_COUNT: u32 = ${m}u;
var<workgroup> hasInvalidEdge: atomic<u32>;`,body:`let method = ${_e};
  let finiteCount = extremes[extremesOffset + ${P.finiteCount}u];
  let minimum = decodeOrderedKey(extremes[extremesOffset + ${P.minimumKey}u]);
  let maximum = decodeOrderedKey(extremes[extremesOffset + ${P.maximumKey}u]);
  let minimumWord = bitcast<u32>(minimum);
  let maximumWord = bitcast<u32>(maximum);
  var classes = edgeState[edgeStateOffset];
  let isCustom = method == ${$.custom}u;
  if (method == ${Qe}u) {
    classes = 0u;
  } else if (!isCustom && finiteCount == 0u) {
    classes = 0u;
  } else if (!isCustom && getComparisonKey(minimum) == getComparisonKey(maximum)) {
    classes = 1u;
  }${b?` else if (method == ${$[`natural-breaks`]}u) {
    let maximumMagnitude = max(minimumWord & 0x7fffffffu, maximumWord & 0x7fffffffu);
    if (maximumMagnitude < ${Xe}u) { classes = 0u; }
  }`:``}
  classes = min(classes, MAXIMUM_CLASS_COUNT);
  if (index == 0u) { atomicStore(&hasInvalidEdge, 0u); }
  workgroupBarrier();
  // A NaN edge in a hand-written parameter view invalidates the entire classification.
  let isComputedEnd = !isCustom && (index == 0u || index == classes);
  if (index <= classes && !isComputedEnd) {
    let magnitude = edges[edgesOffset + index] & 0x7fffffffu;
    if (magnitude > 0x7f800000u) { atomicOr(&hasInvalidEdge, 1u); }
  }
  workgroupBarrier();
  if (atomicLoad(&hasInvalidEdge) != 0u) { classes = 0u; }
  if (index == 0u) { classCountOut[classCountOutOffset] = classes; }
  if (index > MAXIMUM_CLASS_COUNT) { return; }
  var word = bitcast<u32>(getNaN());
  if (classes > 0u && index <= classes) {
    if (isCustom) {
      word = edges[edgesOffset + index];
    } else if (index == 0u) {
      word = minimumWord;
    } else if (index == classes) {
      word = maximumWord;
    } else {
      let edgeWord = edges[edgesOffset + index];
      ${S?`if (method == ${$[`natural-breaks`]}u) {
        // The exact split is already a selected in-range key.
        word = edgeWord;
      } else {
        word = bitcast<u32>(clamp(bitcast<f32>(edgeWord), minimum, maximum));
      }`:`word = bitcast<u32>(clamp(bitcast<f32>(edgeWord), minimum, maximum));`}
    }
  }
  // Store encoded words so endpoint signs and subnormal bits survive publication.
  breaksOut[breaksOutOffset + index] = word;`})),f.classCounts){h.push(e(t,{id:`${r}-class-counts-clear`,operation:Q,variant:`class-counts-clear`,bindings:[K(`classCounts`,f.classCounts)],invocationCount:m,body:`classCounts[classCountsOffset + index] = 0u;`}));for(let[n,i]of I.entries()){if(i.length===0)continue;let a=L?.[n],o=a?[G(`rowMask`,a,`u32`)]:[],c=i.length;h.push(e(t,{id:I.length===1?`${r}-class-counts`:`${r}-class-counts-chunk-${n}`,operation:Q,variant:`class-counts`,bindings:[G(`values`,i,`f32`),...o,G(`breaks`,f.breaks,`f32`),G(`classCountIn`,f.classCount,`u32`),K(`classCounts`,f.classCounts,`atomic<u32>`)],invocationCount:c,declarations:s,body:`let value = values[valuesOffset + index];
  let classes = classCountIn[classCountInOffset];
  if (classes == 0u || isNanBits(value) || !(${ie})) {
    return;
  }
  let key = getComparisonKey(value);
  // Binary search for the number of inner edges e[1..classes-1] whose key is at or below key.
  var low = 1u;
  var high = classes;
  while (low < high) {
    let middle = (low + high) >> 1u;
    if (getComparisonKey(breaks[breaksOffset + middle]) <= key) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  atomicAdd(&classCounts[classCountsOffset + low - 1u], 1u);`}))}}return h}getFinishBody(e){let{methodRead:t,classCountRead:n,hasQuantiles:r,momentsSlot:i,hasHeadTail:a}=e,o=`extremes[extremesOffset + ${P.minimumKey}u]`,s=`extremes[extremesOffset + ${P.maximumKey}u]`,c=i*6;return`let method = ${t};
  let classCount = ${n};
  let minimum = decodeOrderedKey(${o});
  let maximum = decodeOrderedKey(${s});
  if (method == ${$[`equal-interval`]}u) {
    let span = maximum - minimum;
    let width = span / f32(classCount);
    // Finite extrema can span more than float32 holds ([-3e38, 3e38]); then the edges are built
    // from halved endpoints, where neither the span nor a partial sum can overflow, and doubled
    // exactly. The ordinary rounding is unchanged when the span is finite.
    let isSpanFinite = (bitcast<u32>(span) & 0x7f800000u) != 0x7f800000u;
    let halfMinimum = minimum * 0.5;
    let halfWidth = (maximum * 0.5 - halfMinimum) / f32(classCount);
    for (var edge = 1u; edge < classCount; edge = edge + 1u) {
      edges[edgesOffset + edge] = select(
        2.0 * (halfMinimum + halfWidth * f32(edge)),
        minimum + width * f32(edge),
        isSpanFinite
      );
    }
    edgeState[edgeStateOffset] = classCount;
  }
  ${r?`if (method == ${$.quantile}u) {
    for (var edge = 1u; edge < classCount; edge = edge + 1u) {
      edges[edgesOffset + edge] = quantileValues[quantileValuesOffset + edge - 1u];
    }
    edgeState[edgeStateOffset] = classCount;
  }
  if (method == ${$[`box-plot`]}u) {
    let hinge = params[paramsOffset + 4u];
    let lowerQuartile = quantileValues[quantileValuesOffset];
    let median = quantileValues[quantileValuesOffset + 1u];
    let upperQuartile = quantileValues[quantileValuesOffset + 2u];
    let spread = upperQuartile - lowerQuartile;
    edges[edgesOffset + 1u] = lowerQuartile - hinge * spread;
    edges[edgesOffset + 2u] = lowerQuartile;
    edges[edgesOffset + 3u] = median;
    edges[edgesOffset + 4u] = upperQuartile;
    edges[edgesOffset + 5u] = upperQuartile + hinge * spread;
    edgeState[edgeStateOffset] = 6u;
  }`:``}
  ${i>=0?`if (method == ${$[`standard-deviation`]}u) {
    let count = moments[momentsOffset + ${c}u];
    let mean = moments[momentsOffset + ${c+1}u];
    // Sample standard deviation (n - 1), as mapclassify StdMean and R classInt 'sd'.
    let deviation = sqrt(moments[momentsOffset + ${c+2}u] / max(count - 1.0, 1.0));
    let interval = params[paramsOffset + 2u] * deviation;
    let center = f32(classCount - 2u) * 0.5;
    for (var edge = 1u; edge < classCount; edge = edge + 1u) {
      edges[edgesOffset + edge] = mean + (f32(edge - 1u) - center) * interval;
    }
    edgeState[edgeStateOffset] = classCount;
  }`:``}
  ${a?`if (method == ${$[`head-tail`]}u) {
    let breakCount = headTail[headTailOffset + ${F.breakCount}u];
    for (var edge = 1u; edge <= breakCount; edge = edge + 1u) {
      edges[edgesOffset + edge] = bitcast<f32>(
        headTail[headTailOffset + 3u + edge]
      );
    }
    edgeState[edgeStateOffset] = breakCount + 1u;
  }`:``}
  if (method == ${$.custom}u) {
    for (var edge = 0u; edge <= classCount; edge = edge + 1u) {
      edges[edgesOffset + edge] = params[paramsOffset + HEADER + edge];
    }
    edgeState[edgeStateOffset] = classCount;
  }`}getMaximumBreaksNodes(t,r){let{id:i,props:o}=this,{values:c}=r,{maximumClassCount:l}=o,u=o.mask,d=c.length,f=`${i}-maximum-breaks`,p=e=>n(t,`${f}-${e}`,`uint32`,d),m=G(t,f,d),{sortedKeys:h}=m,g=p(`gap-keys`),_=p(`gap-positions`),v=p(`sorted-gap-keys`),y=p(`sorted-gap-positions`),b=`state[stateOffset + ${N.method}u] != ${$[`maximum-breaks`]}u`,x=K(t,e,m,{id:f,variant:`maximum-breaks-keys`,values:c,mask:u,state:r.state,shareInputSort:r.shareInputSort,declarations:s});return x.push(e(t,{id:`${f}-gaps`,operation:Q,variant:`maximum-breaks-gaps`,bindings:[{name:`state`,view:r.state,type:`u32`,access:`read`},{name:`extremes`,view:r.extremes,type:`u32`,access:`read`},{name:`sortedKeys`,view:h,type:`u32`,access:`read`},{name:`gapKeys`,view:g,type:`u32`,access:`read_write`},{name:`gapPositions`,view:_,type:`u32`,access:`read_write`}],invocationCount:d,declarations:`${s}
// Return the positive gap's IEEE magnitude without subnormal floating-point arithmetic.
// Zero means this pair has a normal gap and may use the ordinary subtraction below.
fn getSmallGapMagnitude(lowerBits: u32, upperBits: u32) -> u32 {
  let lowerMagnitude = lowerBits & 0x7fffffffu;
  let upperMagnitude = upperBits & 0x7fffffffu;
  let largerMagnitude = max(lowerMagnitude, upperMagnitude);
  let smallerMagnitude = min(lowerMagnitude, upperMagnitude);
  var difference: u32;
  var exponent = 1u;
  if (((lowerBits ^ upperBits) & 0x80000000u) != 0u) {
    // These first two binades have integer magnitudes in units of 2^-149.
    if (largerMagnitude >= 0x01000000u) { return 0u; }
    difference = largerMagnitude + smallerMagnitude;
  } else {
    let largerExponent = max(largerMagnitude >> 23u, 1u);
    let smallerExponent = max(smallerMagnitude >> 23u, 1u);
    // A subnormal gap is possible only in these neighboring small binades.
    if (largerExponent > 24u || largerExponent - smallerExponent > 1u) { return 0u; }
    let largerSignificand = (largerMagnitude & 0x007fffffu) |
      select(0u, 0x00800000u, largerMagnitude >= 0x00800000u);
    let smallerSignificand = (smallerMagnitude & 0x007fffffu) |
      select(0u, 0x00800000u, smallerMagnitude >= 0x00800000u);
    difference = (largerSignificand << (largerExponent - smallerExponent)) - smallerSignificand;
    exponent = smallerExponent;
  }
  if (difference == 0u) { return 0u; }
  let leadingBit = firstLeadingBit(difference);
  if (leadingBit + exponent < 24u) {
    return difference << (exponent - 1u);
  }
  // At most 25 significant bits: a single discarded bit uses ties-to-even rounding.
  var significand: u32;
  if (leadingBit > 23u) {
    significand = (difference >> 1u) + select(0u, 1u, (difference & 3u) == 3u);
  } else {
    significand = difference << (23u - leadingBit);
  }
  return ((leadingBit + exponent - 24u) << 23u) + significand;
}
fn getHalfGapEndpoint(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  // Adjust the exponent as an integer so Metal cannot reassociate this into a subtract-first
  // half gap. The large-gap route has at least one huge normal endpoint; a tiny other endpoint
  // cannot affect its rounded gap, so underflow on that endpoint is harmless here.
  if ((bits & 0x7fffffffu) >= 0x01000000u) {
    return bitcast<f32>(bits - 0x00800000u);
  }
  return value * 0.5;
}`,body:`if (${b}) {
    return;
  }
  let finiteCount = extremes[extremesOffset + ${P.finiteCount}u];
  var gapKey = 0xffffffffu;
  if (index > 0u && index < finiteCount) {
    let lowerKey = sortedKeys[sortedKeysOffset + index - 1u];
    let upperKey = sortedKeys[sortedKeysOffset + index];
    if (upperKey != lowerKey) {
      let lower = decodeOrderedKey(lowerKey);
      let upper = decodeOrderedKey(upperKey);
      var magnitude = getSmallGapMagnitude(bitcast<u32>(lower), bitcast<u32>(upper));
      // Gate on endpoint magnitude before subtraction: no overflow test can survive Metal's
      // reciprocal/reassociation optimizations. Large endpoints have no subnormal gap.
      if (magnitude != 0u) {
        // Already encoded exactly from endpoint bits, including subnormal gap magnitudes.
      } else if (max(abs(lower), abs(upper)) >= 0x1p126) {
        let halfGap = getHalfGapEndpoint(upper) - getHalfGapEndpoint(lower);
        // An extra exponent bit preserves distinct gaps above the finite f32 range.
        magnitude = bitcast<u32>(halfGap) + 0x00800000u;
      } else {
        magnitude = bitcast<u32>(upper - lower);
      }
      // Positive IEEE magnitudes ascend; the stable sort keeps lower positions first.
      gapKey = ~magnitude;
    }
  }
  gapKeys[gapKeysOffset + index] = gapKey;
  gapPositions[gapPositionsOffset + index] = index;`})),x.push(...new a({id:`${f}-gap-sort`,keys:g,values:_,outputKeys:v,outputValues:y,algorithm:`radix`}).getCommandNodes(t)),x.push(e(t,{id:`${f}-midpoints`,operation:Q,variant:`maximum-breaks-midpoints`,invocationCount:l,bindings:[{name:`state`,view:r.state,type:`u32`,access:`read`},{name:`sortedKeys`,view:h,type:`u32`,access:`read`},{name:`sortedGapKeys`,view:v,type:`u32`,access:`read`},{name:`sortedGapPositions`,view:y,type:`u32`,access:`read`},{name:`edges`,view:r.edges,type:`f32`,access:`read_write`},{name:`edgeState`,view:r.edgeState,type:`u32`,access:`read_write`}],declarations:s,body:`if (${b}) { return; }
  let classCount = state[stateOffset + ${N.classCount}u];
  let available = arrayLength(&sortedGapKeys) - sortedGapKeysOffset;
  if (index == 0u) {
    var found = 0u;
    for (var rank = 0u; rank + 1u < classCount && rank < available; rank = rank + 1u) {
      if (sortedGapKeys[sortedGapKeysOffset + rank] == 0xffffffffu) { break; }
      found = found + 1u;
    }
    edgeState[edgeStateOffset] = found + 1u;
  }
  if (index + 1u >= classCount || index >= available) { return; }
  if (sortedGapKeys[sortedGapKeysOffset + index] == 0xffffffffu) { return; }
  let position = sortedGapPositions[sortedGapPositionsOffset + index];
  let lower = decodeOrderedKey(sortedKeys[sortedKeysOffset + position - 1u]);
  let upper = decodeOrderedKey(sortedKeys[sortedKeysOffset + position]);
  var midpoint: f32;
  if ((bitcast<u32>(lower) ^ bitcast<u32>(upper)) >= 0x80000000u) {
    midpoint = (lower + upper) * 0.5;
  } else {
    midpoint = lower + (upper - lower) * 0.5;
  }
  // Compare stored float32 bits: Metal may reassociate the midpoint expression.
  if (getComparisonKey(midpoint) <= getComparisonKey(lower)) {
    midpoint = upper;
  }
  var slot = 1u;
  for (var rank = 0u; rank + 1u < classCount && rank < available; rank = rank + 1u) {
    if (sortedGapKeys[sortedGapKeysOffset + rank] == 0xffffffffu) { break; }
    if (sortedGapPositions[sortedGapPositionsOffset + rank] < position) { slot = slot + 1u; }
  }
  edges[edgesOffset + slot] = midpoint;`})),{nodes:x,sortedKeys:h}}};function tt(e,t,n){let r=e=>`headTail[headTailOffset + ${F[e]}u]`,i=r(`done`);return`if (${e} != ${$[`head-tail`]}u || ${i} != 0u) {
    return;
  }
  let round = ${r(`breakCount`)};
  let count = moments[momentsOffset];
  let mean = moments[momentsOffset + 1u];
  let minimum = moments[momentsOffset + 3u];
  let maximum = moments[momentsOffset + 4u];
  var ratio = params[paramsOffset + 3u];
  if (!(ratio >= 0.0)) {
    ratio = 0.4;
  }
  // At most k - 1 breaks; stop on an empty or single-valued head.
  var stop = round + 1u >= ${t} || count < 1.0 || !(minimum < maximum);
  if (!stop && round > 0u) {
    let previousCount = bitcast<f32>(${r(`previousCount`)});
    // The head kept from the previous split must be a minority (the 40% rule).
    stop = count > ratio * previousCount || count <= 1.0;
  }
  if (stop) {
    ${i} = 1u;
    ${n}
    return;
  }
  headTail[headTailOffset + ${$e}u + round] = bitcast<u32>(mean);
  ${r(`breakCount`)} = round + 1u;
  ${r(`thresholdKey`)} = getOrderedKey(mean);
  ${r(`previousCount`)} = bitcast<u32>(count);`}export{ne as a,re as i,Se as n,B as o,W as r,et as t};