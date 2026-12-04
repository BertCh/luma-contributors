import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{m as t,o as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,I as a,M as o,N as s,O as c,_ as l,j as u,v as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as p,n as m}from"./construction-snapshot-DoJVhTks.js";import{r as h}from"./terrain-binding-preflight-BtK0W7sy.js";import{t as g}from"./gpu-reduction-3lRYdrui.js";import{t as _}from"./gpu-scan-DYqXBYCv.js";import{n as v}from"./exact-orientation-wgsl-Dp1z44NC.js";import{n as y}from"./uint64-wgsl-j3I60ZlC.js";import{t as b}from"./raster-band-CkYV6eRc.js";import{t as x}from"./gpu-raster-grid-Czdi1kaA.js";import{n as S}from"./define-run-CmSjKmXo.js";import{a as C}from"./pointer-overlay-BrluZLp7.js";import{I as w}from"./entry-preview-BpX85BBF.js";var T=[`count`,`requiredCount`,`vertexCount`,`requiredVertexCount`,`overflow`,`complete`,`validity`,`approximation`,`invalidCount`,`iterationCount`],E=`GPUTerrainAdaptiveMesh`,D=1025,O=34028234663852886e22,k=10000000150474662e14,A=2**-20,j=2**-126;function M(t,n){e(t,n!=null,`grid must supply raster metadata`);let r=n.affine;e(t,Array.isArray(r)&&r.length===6,`grid affine must be six finite values`);let i=Array.from({length:6},(e,t)=>r[t]);e(t,i.every(Number.isFinite),`grid affine must be six finite values`);let a=D;l(t,`grid.width`,n.width,2,a),l(t,`grid.height`,n.height,2,a),e(t,n.width===n.height&&Number.isInteger(Math.log2(n.width-1)),`grid.width and grid.height must be equal and of the form 2^k + 1 (2 to ${a})`),e(t,n.pixelInterpretation===`area`||n.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),i.forEach((e,n)=>f(t,`grid.affine[${n}]`,e,-10000000150474662e14,k));let[o,s,,c,u]=i,d=Math.max(Math.abs(o),Math.abs(c)),p=Math.max(Math.abs(s),Math.abs(u)),m=o/d*(u/p)-c/d*(s/p);return e(t,Math.fround(d)>=j&&Math.fround(p)>=j&&Math.abs(m)>=A,`grid.affine must have normal float32 axes and absolute normalized determinant at least ${A}`),i}function N(e){let t=new Uint32Array(12),n=new DataView(new ArrayBuffer(Float64Array.BYTES_PER_ELEMENT));return e.forEach((e,r)=>{n.setFloat64(0,e,!0),t[2*r]=n.getUint32(0,!0),t[2*r+1]=n.getUint32(4,!0)}),t}function P(t,n){let r=E,i=new Float32Array(13),a=new Uint32Array(i.buffer);return a.set(N(M(r,t))),f(r,`maxError`,n,0,O),e(r,n>=0,`maxError must be nonnegative`),i[12]=n,i[12]>n&&--a[12],i}var F=`
${y}
// Covers the range from a subnormal binary64 coefficient times 0.5 to three terms
// of magnitude 1e30 times 1024.5, including a sign bit.
const AFFINE_ACCUMULATOR_WORDS: u32 = 38u;

struct AffineProduct {
  digits: vec3u,
  power: i32,
  negative: bool,
}

fn getAffineProduct(coefficient: vec2u, twicePosition: u32) -> AffineProduct {
  let exponent = (coefficient.y >> 20u) & 0x7ffu;
  let highSignificand = (coefficient.y & 0xfffffu) | select(0u, 0x100000u, exponent > 0u);
  let lower = multiplyUint32Wide(coefficient.x, twicePosition);
  let upper = multiplyUint32Wide(highSignificand, twicePosition);
  let middle = lower.x + upper.y;
  let high = upper.x + u32(middle < lower.x);
  return AffineProduct(vec3u(lower.y, middle, high), i32(max(exponent, 1u)) - 1076,
    (coefficient.y >> 31u) != 0u);
}

fn accumulateAffineProduct(
  sum: ptr<function, array<u32, AFFINE_ACCUMULATOR_WORDS>>,
  product: AffineProduct,
  minimumPower: i32,
  wordCount: u32
) {
  let shift = u32(product.power - minimumPower);
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  let lower = product.digits << vec3u(bit);
  let upper = select(vec3u(0u), product.digits >> vec3u((32u - bit) % 32u), bit > 0u);
  let words = vec4u(lower.x, lower.y | upper.x, lower.z | upper.y, upper.z);
  let signMask = select(0u, 0xffffffffu, product.negative);
  var carry = u32(product.negative);
  // contract-allow: single-invocation at most AFFINE_ACCUMULATOR_WORDS = 38 fixed affine words.
  for (var slot = firstWord; slot < wordCount; slot++) {
    let relative = slot - firstWord;
    if (relative >= 4u && carry == u32(product.negative)) { break; }
    let digit = select(0u, words[min(relative, 3u)], relative < 4u) ^ signMask;
    let previous = (*sum)[slot];
    let partial = previous + digit;
    let total = partial + carry;
    carry = u32(partial < previous || total < partial);
    (*sum)[slot] = total;
  }
}

fn projectTerrainAxis(column: vec2u, row: vec2u, origin: vec2u, twicePosition: vec2u) -> u32 {
  var terms = array<AffineProduct, 3>(
    getAffineProduct(column, twicePosition.x), getAffineProduct(row, twicePosition.y),
    getAffineProduct(origin, 2u));
  var minimumPower = 127;
  var maximumPower = -1076;
  for (var term = 0u; term < 3u; term++) {
    if (all(terms[term].digits == vec3u(0u))) { continue; }
    minimumPower = min(minimumPower, terms[term].power);
    maximumPower = max(maximumPower, terms[term].power);
  }
  if (minimumPower > maximumPower) { return 0u; }
  // Products use at most 65 bits. The sum of three needs at most 67, plus the sign.
  let wordCount = u32(maximumPower - minimumPower + 67) / 32u + 1u;
  var sum: array<u32, AFFINE_ACCUMULATOR_WORDS>;
  for (var term = 0u; term < 3u; term++) {
    if (all(terms[term].digits == vec3u(0u))) { continue; }
    accumulateAffineProduct(&sum, terms[term], minimumPower, wordCount);
  }
  let sign = sum[wordCount - 1u] & 0x80000000u;
  var carry = u32(sign != 0u);
  var leading = -1;
  // contract-allow: single-invocation at most AFFINE_ACCUMULATOR_WORDS = 38 fixed affine words.
  for (var slot = 0u; slot < wordCount; slot++) {
    let magnitude = (sum[slot] ^ select(0u, 0xffffffffu, sign != 0u)) + carry;
    carry = u32(carry != 0u && magnitude == 0u);
    sum[slot] = magnitude;
    if (magnitude != 0u) { leading = i32(32u * slot + firstLeadingBit(magnitude)); }
  }
  if (leading < 0) { return 0u; }
  let shift = max(max(0, leading - 23), -149 - minimumPower);
  if (shift > leading + 1) { return sign; }
  let slot = u32(shift) / 32u;
  let bit = u32(shift) % 32u;
  var rounded = sum[slot] >> bit;
  if (bit != 0u && slot + 1u < wordCount) {
    rounded |= sum[slot + 1u] << (32u - bit);
  }
  if (shift > 0) {
    let roundSlot = u32(shift - 1) / 32u;
    let roundMask = 1u << (u32(shift - 1) % 32u);
    var sticky = (sum[roundSlot] & (roundMask - 1u)) != 0u;
    // contract-allow: single-invocation at most AFFINE_ACCUMULATOR_WORDS = 38 fixed affine words.
    for (var lowerSlot = 0u; lowerSlot < roundSlot && !sticky; lowerSlot++) {
      sticky = sum[lowerSlot] != 0u;
    }
    rounded += u32((sum[roundSlot] & roundMask) != 0u && (sticky || (rounded & 1u) != 0u));
  }
  let exponent = leading + minimumPower;
  if (exponent < -126) { return sign | rounded; }
  // The implicit bit supplies one exponent unit, and a rounding carry supplies the next.
  return sign | ((u32(exponent + 126) << 23u) + rounded);
}
`,I=`
override GRID_WIDTH: u32;
struct TerrainTriangle {
  first: vec2u,
  second: vec2u,
  apex: vec2u,
}
fn getTriangle(node: u32) -> TerrainTriangle {
  let edge = GRID_WIDTH - 1u;
  var branch = i32(firstLeadingBit(node)) - 1;
  let upper = ((node >> u32(branch)) & 1u) != 0u;
  var first = select(vec2u(0u), vec2u(edge), upper);
  var second = select(vec2u(edge), vec2u(0u), upper);
  var apex = select(vec2u(0u, edge), vec2u(edge, 0u), upper);
  // At most 20 bits (the fixed grid-size limit), independent of the number of samples.
  // contract-allow: single-invocation at most TERRAIN_ADAPTIVE_MESH_MAXIMUM_SPLIT_LEVELS = 20 child bits.
  for (var depth = 0u; depth < 20u; depth += 1u) {
    if (branch == 0) { break; }
    branch -= 1;
    let midpoint = (first + second) / 2u;
    let right = ((node >> u32(branch)) & 1u) != 0u;
    let previousFirst = first;
    first = select(apex, second, right);
    second = select(previousFirst, apex, right);
    apex = midpoint;
  }
  return TerrainTriangle(first, second, apex);
}
fn getSampleRow(point: vec2u) -> u32 {
  return point.y * GRID_WIDTH + point.x;
}
`,L=`
struct AlignedSample {
  magnitude: u32,
  discarded: u32,
}
fn getSampleExponent(bits: u32) -> u32 {
  return max(1u, (bits >> 23u) & 255u);
}
fn alignSample(bits: u32, exponent: u32) -> AlignedSample {
  let implicitBit = select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
  let significand = ((bits & 0x7fffffu) | implicitBit) << 5u;
  let shift = min(31u, exponent - getSampleExponent(bits));
  let magnitude = significand >> shift;
  return AlignedSample(magnitude, u32((magnitude << shift) != significand));
}
fn signedSample(bits: u32, magnitude: u32) -> i32 {
  return select(i32(magnitude), -i32(magnitude), (bits & 0x80000000u) != 0u);
}
fn encodeUpperBound(magnitude: u32, unitPower: i32) -> u32 {
  if (magnitude == 0u) { return 0u; }
  let shift = u32(max(0, max(i32(firstLeadingBit(magnitude)) - 23, -149 - unitPower)));
  let lower = magnitude >> shift;
  let rounded = lower + u32((lower << shift) != magnitude);
  let leading = i32(firstLeadingBit(rounded));
  let exponent = leading + unitPower + i32(shift);
  if (exponent > 127) { return 0x7f800000u; }
  if (exponent < -126) { return rounded << u32(unitPower + i32(shift) + 149); }
  let significand = (rounded << u32(max(0, 23 - leading))) >> u32(max(0, leading - 23));
  return (u32(exponent + 127) << 23u) | (significand & 0x7fffffu);
}
fn getMidpointError(first: u32, second: u32, midpoint: u32) -> u32 {
  let exponent = max(getSampleExponent(first), max(getSampleExponent(second), getSampleExponent(midpoint)));
  let firstAligned = alignSample(first, exponent);
  let secondAligned = alignSample(second, exponent);
  let midpointAligned = alignSample(midpoint, exponent);
  let residual = 2 * signedSample(midpoint, midpointAligned.magnitude) -
    signedSample(first, firstAligned.magnitude) - signedSample(second, secondAligned.magnitude);
  let uncertainty = 2u * midpointAligned.discarded + firstAligned.discarded + secondAligned.discarded;
  // Accounting for the guard bits and division by two gives this unit power.
  return encodeUpperBound(u32(abs(residual)) + uncertainty, i32(exponent) - 156);
}
fn addErrorBounds(first: u32, second: u32) -> u32 {
  if (first == 0u || second == 0u || max(first, second) == 0x7f800000u) {
    return max(first, second);
  }
  let exponent = getSampleExponent(max(first, second));
  let firstAligned = alignSample(first, exponent);
  let secondAligned = alignSample(second, exponent);
  return encodeUpperBound(firstAligned.magnitude + secondAligned.magnitude +
    firstAligned.discarded + secondAligned.discarded, i32(exponent) - 155);
}
`;function R(e,t){let{id:i,sampleCount:a,triangleSlots:o,splitLevelCount:s,width:c,sampleOffset:l,affine:u,elevation:d,validity:f,noDataValue:m,parameters:h,output:y}=t,b=E,x=[];function S(t,n){return p(e,`${i}-${t}`,`uint32`,n)}function C(t,n){x.push(r(e,{...n,id:`${i}-${t}`,operation:b}))}let w=S(`midpoint-errors`,a),D=S(`used-vertices`,a),O=S(`vertex-offsets`,a),k=S(`selected-triangles`,o),A=S(`triangle-offsets`,o),j=S(`invalid-samples`,a),M=S(`invalid-count`,1),P=S(`run-state`,2),R=S(`rounded-coordinates`,a*2),z=Number(u[0]*u[4]-u[1]*u[3]<0),B=T,V=S(`summary`,B.length),H=Array.from({length:s+1},(e,t)=>2**(t+1)),U=s>0?n(e,{id:`${i}-error-gate`,operation:b,shapes:H.slice(0,-1).map(e=>[e])}):void 0,W=m!==void 0&&!Number.isNaN(m),G=new Uint32Array(new Float32Array([m??NaN]).buffer)[0];C(`classify-samples`,{invocationCount:a,bindings:[{name:`elevation`,view:d,type:`u32`,access:`read`},...f?[{name:`mask`,view:f,type:`u32`,access:`read`}]:[],{name:`invalidSamples`,view:j,type:`u32`,access:`read_write`},{name:`errors`,view:w,type:`u32`,access:`read_write`},{name:`usedVertices`,view:D,type:`u32`,access:`read_write`}],...W?{declarations:`override NO_DATA: u32;`,constants:{NO_DATA:G}}:{},body:`
let bits = elevation[elevationOffset + index];
let magnitude = bits & 0x7fffffffu;
let missing = magnitude >= 0x7f800000u${f?` || mask[maskOffset + index] == 0u`:``}${W?` || bits == NO_DATA || (magnitude == 0u && (NO_DATA & 0x7fffffffu) == 0u)`:``};
invalidSamples[invalidSamplesOffset + index] = u32(missing);
errors[errorsOffset + index] = 0u;
usedVertices[usedVerticesOffset + index] = 0u;`}),x.push(...new g({id:`${i}-reduce-invalid`,input:j,output:M,operation:`sum`}).getCommandNodes(e));let K=Array.from(N(u)),q=Object.fromEntries(K.map((e,t)=>[`AFFINE_${t}`,e]));C(`initialize-selection`,{invocationCount:1,bindings:[{name:`parameters`,view:h,type:`u32`,access:`read`},{name:`invalidCount`,view:M,type:`u32`,access:`read`},{name:`runState`,view:P,type:`u32`,access:`read_write`},{name:`selected`,view:k,type:`u32`,access:`read_write`},...U?[U.binding]:[]],declarations:Object.keys(q).map(e=>`override ${e}: u32;`).join(`
`),constants:q,body:`
let maxErrorBits = parameters[parametersOffset + 12u];
let magnitude = maxErrorBits & 0x7fffffffu;
let goodTolerance = magnitude < 0x7f800000u && (maxErrorBits == magnitude || magnitude == 0u);
let valid = goodTolerance && invalidCount[invalidCountOffset] == 0u &&
  ${K.map((e,t)=>`parameters[parametersOffset + ${t}u] == AFFINE_${t}`).join(` &&
  `)};
// The reserved heap slots stay zero. The two roots start active on a usable tile.
selected[selectedOffset] = 0u;
selected[selectedOffset + 1u] = 0u;
selected[selectedOffset + 2u] = u32(valid);
selected[selectedOffset + 3u] = u32(valid);
runState[runStateOffset] = select(0xffffffffu, magnitude, valid);
runState[runStateOffset + 1u] = 0u;
${U?`${U.armWGSL}\nif (!valid) { ${U.disarmWGSL} }`:``}`});for(let e=s-1;e>=0;--e){let t=H[e];C(`error-level-${e}`,{...U?.getGate(e),invocationCount:t,bindings:[{name:`elevation`,view:d,type:`u32`,access:`read`},{name:`errors`,view:w,type:`atomic<u32>`,access:`read_write`}],declarations:`${I}${L}
override LEVEL_START: u32;
override HAS_CHILD_ERRORS: u32;`,constants:{GRID_WIDTH:c,LEVEL_START:t,HAS_CHILD_ERRORS:Number(e+1<s)},body:`
let triangle = getTriangle(LEVEL_START + index);
let midpoint = getSampleRow((triangle.first + triangle.second) / 2u);
let localError = getMidpointError(elevation[elevationOffset + getSampleRow(triangle.first)],
  elevation[elevationOffset + getSampleRow(triangle.second)], elevation[elevationOffset + midpoint]);
var childError = 0u;
if (HAS_CHILD_ERRORS != 0u) {
  let leftMidpoint = getSampleRow((triangle.first + triangle.apex) / 2u);
  let rightMidpoint = getSampleRow((triangle.second + triangle.apex) / 2u);
  childError = max(atomicLoad(&errors[errorsOffset + leftMidpoint]), atomicLoad(&errors[errorsOffset + rightMidpoint]));
}
atomicMax(&errors[errorsOffset + midpoint], addErrorBounds(localError, childError));`})}for(let[e,t]of H.entries())C(`count-level-${e}`,{invocationCount:t,bindings:[{name:`selected`,view:k,type:`u32`,access:`read_write`},{name:`errors`,view:w,type:`u32`,access:`read`},{name:`runState`,view:P,type:`u32`,access:`read`},{name:`usedVertices`,view:D,type:`atomic<u32>`,access:`read_write`}],declarations:`${I}
override LEVEL_START: u32;
override CAN_SPLIT: u32;`,constants:{GRID_WIDTH:c,LEVEL_START:t,CAN_SPLIT:Number(e<s)},body:`
let node = LEVEL_START + index;
let activeTriangle = selected[selectedOffset + node] != 0u;
var split = false;
if (CAN_SPLIT != 0u) {
  if (activeTriangle) {
    let triangle = getTriangle(node);
    let midpoint = getSampleRow((triangle.first + triangle.second) / 2u);
    split = errors[errorsOffset + midpoint] > runState[runStateOffset];
  }
  selected[selectedOffset + 2u * node] = u32(split);
  selected[selectedOffset + 2u * node + 1u] = u32(split);
}
let leaf = activeTriangle && !split;
selected[selectedOffset + node] = u32(leaf);
if (leaf) {
  let triangle = getTriangle(node);
  atomicStore(&usedVertices[usedVerticesOffset + getSampleRow(triangle.first)], 1u);
  atomicStore(&usedVertices[usedVerticesOffset + getSampleRow(triangle.second)], 1u);
  atomicStore(&usedVertices[usedVerticesOffset + getSampleRow(triangle.apex)], 1u);
}`});C(`project-vertices`,{invocationCount:a,bindings:[{name:`usedVertices`,view:D,type:`u32`,access:`read`},{name:`parameters`,view:h,type:`u32`,access:`read`},{name:`coordinates`,view:R,type:`u32`,access:`read_write`}],declarations:`${F}
override GRID_WIDTH: u32;
override TWICE_SAMPLE_OFFSET: u32;
fn getAffineCoefficient(index: u32) -> vec2u {
  let offset = parametersOffset + 2u * index;
  return vec2u(parameters[offset], parameters[offset + 1u]);
}`,constants:{GRID_WIDTH:c,TWICE_SAMPLE_OFFSET:2*l},body:`
if (usedVertices[usedVerticesOffset + index] == 0u) { return; }
let twicePosition = 2u * vec2u(index % GRID_WIDTH, index / GRID_WIDTH) + vec2u(TWICE_SAMPLE_OFFSET);
for (var axis = 0u; axis < 2u; axis++) {
  let first = 3u * axis;
  coordinates[coordinatesOffset + 2u * index + axis] = projectTerrainAxis(
    getAffineCoefficient(first), getAffineCoefficient(first + 1u),
    getAffineCoefficient(first + 2u), twicePosition);
}`}),C(`certify-winding`,{invocationCount:o,bindings:[{name:`selected`,view:k,type:`u32`,access:`read`},{name:`coordinates`,view:R,type:`u32`,access:`read`},{name:`runState`,view:P,type:`atomic<u32>`,access:`read_write`}],declarations:`${I}${v}
override FLIP_WINDING: u32;
fn getProjectedPoint(point: vec2u) -> vec2f {
  let coordinate = coordinatesOffset + 2u * getSampleRow(point);
  return vec2f(bitcast<f32>(coordinates[coordinate]), bitcast<f32>(coordinates[coordinate + 1u]));
}`,constants:{GRID_WIDTH:c,FLIP_WINDING:z},body:`
if (selected[selectedOffset + index] == 0u) { return; }
let triangle = getTriangle(index);
let first = getProjectedPoint(triangle.first);
let second = getProjectedPoint(triangle.second);
let apex = getProjectedPoint(triangle.apex);
if (orientSign(first, second, apex) != select(1, -1, FLIP_WINDING != 0u)) {
  atomicOr(&runState[runStateOffset + 1u], 1u);
}`}),x.push(...new _({id:`${i}-scan-triangles`,input:k,output:A}).getCommandNodes(e),...new _({id:`${i}-scan-vertices`,input:D,output:O}).getCommandNodes(e));let J={count:`select(min(requiredCount, TRIANGLE_CAPACITY), 0u, vertexOverflow)`,requiredCount:`requiredCount`,vertexCount:`min(requiredVertexCount, VERTEX_CAPACITY)`,requiredVertexCount:`requiredVertexCount`,overflow:`u32(overflow)`,complete:`u32(valid && !overflow)`,validity:`u32(valid)`,approximation:`u32(valid && requiredCount < (LAST_TRIANGLE + 1u) / 2u)`,invalidCount:`invalidCount[invalidCountOffset]`,iterationCount:`select(0u, LEVEL_COUNT, inputValid)`};C(`summarize`,{invocationCount:1,bindings:[{name:`selected`,view:k,type:`u32`,access:`read`},{name:`triangleOffsets`,view:A,type:`u32`,access:`read`},{name:`usedVertices`,view:D,type:`u32`,access:`read`},{name:`vertexOffsets`,view:O,type:`u32`,access:`read`},{name:`invalidCount`,view:M,type:`u32`,access:`read`},{name:`runState`,view:P,type:`u32`,access:`read`},{name:`summary`,view:V,type:`u32`,access:`read_write`}],declarations:`
override LAST_TRIANGLE: u32;
override LAST_VERTEX: u32;
override TRIANGLE_CAPACITY: u32;
override VERTEX_CAPACITY: u32;
override LEVEL_COUNT: u32;`,constants:{LAST_TRIANGLE:o-1,LAST_VERTEX:a-1,TRIANGLE_CAPACITY:y.triangles.length,VERTEX_CAPACITY:y.vertices.length,LEVEL_COUNT:s},body:`
let inputValid = runState[runStateOffset] != 0xffffffffu;
let valid = inputValid && runState[runStateOffset + 1u] == 0u;
let requiredCount = select(0u, triangleOffsets[triangleOffsetsOffset + LAST_TRIANGLE] + selected[selectedOffset + LAST_TRIANGLE], valid);
let requiredVertexCount = select(0u, vertexOffsets[vertexOffsetsOffset + LAST_VERTEX] + usedVertices[usedVerticesOffset + LAST_VERTEX], valid);
let vertexOverflow = requiredVertexCount > VERTEX_CAPACITY;
let overflow = vertexOverflow || requiredCount > TRIANGLE_CAPACITY;
${B.map((e,t)=>`summary[summaryOffset + ${t}u] = ${J[e]};`).join(`
`)}`}),y.vertices.length>0&&C(`write-vertices`,{invocationCount:a,bindings:[{name:`usedVertices`,view:D,type:`u32`,access:`read`},{name:`vertexOffsets`,view:O,type:`u32`,access:`read`},{name:`elevation`,view:d,type:`u32`,access:`read`},{name:`coordinates`,view:R,type:`u32`,access:`read`},{name:`vertices`,view:y.vertices,type:`u32`,access:`read_write`},{name:`sourceRows`,view:y.vertexSourceRows,type:`u32`,access:`read_write`},{name:`summary`,view:V,type:`u32`,access:`read`}],body:`
let vertex = vertexOffsets[vertexOffsetsOffset + index];
if (usedVertices[usedVerticesOffset + index] == 0u || vertex >= summary[summaryOffset + ${B.indexOf(`vertexCount`)}u]) { return; }
vertices[verticesOffset + 3u * vertex] = coordinates[coordinatesOffset + 2u * index];
vertices[verticesOffset + 3u * vertex + 1u] = coordinates[coordinatesOffset + 2u * index + 1u];
vertices[verticesOffset + 3u * vertex + 2u] = elevation[elevationOffset + index];
sourceRows[sourceRowsOffset + vertex] = index;`}),y.triangles.length>0&&y.vertices.length>0&&C(`write-triangles`,{invocationCount:o,bindings:[{name:`selected`,view:k,type:`u32`,access:`read`},{name:`triangleOffsets`,view:A,type:`u32`,access:`read`},{name:`vertexOffsets`,view:O,type:`u32`,access:`read`},{name:`triangles`,view:y.triangles,type:`u32`,access:`read_write`},{name:`summary`,view:V,type:`u32`,access:`read`}],declarations:`${I}\noverride FLIP_WINDING: u32;`,constants:{GRID_WIDTH:c,FLIP_WINDING:z},body:`
let destination = triangleOffsets[triangleOffsetsOffset + index];
if (selected[selectedOffset + index] == 0u || destination >= summary[summaryOffset + ${B.indexOf(`count`)}u]) { return; }
let triangle = getTriangle(index);
let first = vertexOffsets[vertexOffsetsOffset + getSampleRow(triangle.first)];
let second = vertexOffsets[vertexOffsetsOffset + getSampleRow(triangle.second)];
let apex = vertexOffsets[vertexOffsetsOffset + getSampleRow(triangle.apex)];
triangles[trianglesOffset + 3u * destination] = first;
triangles[trianglesOffset + 3u * destination + 1u] = select(second, apex, FLIP_WINDING != 0u);
triangles[trianglesOffset + 3u * destination + 2u] = select(apex, second, FLIP_WINDING != 0u);`});for(let e=0;e<B.length;e+=7){let t=B.slice(e,e+7);C(`publish-${e}`,{invocationCount:1,bindings:[{name:`summary`,view:V,type:`u32`,access:`read`},...t.map(e=>({name:`${e}Out`,view:y.status[e],type:`u32`,access:`read_write`}))],body:t.map((t,n)=>`${t}Out[${t}OutOffset] = summary[summaryOffset + ${e+n}u];`).join(`
`)})}return x}var z=[`vertices`,`vertexSourceRows`,`triangles`,`status`],B=[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`],V=4,H=class{id;estimatedCommandNodeCount;sampleCount;triangleSlots;splitLevelCount;affine;width;sampleOffset;elevation;validity;noDataValue;parameters;output;constructor(t){let n=m(t,[`id`,`grid`,`elevation`,`parameters`,`output`]),r=n.id??`terrain-adaptive-mesh`;e(r,n.grid!=null,`grid must supply raster metadata`);let i=m(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`]),c=M(r,i),p=i.width*i.height,h=2*(i.width-1)**2;e(r,n.elevation!=null,`elevation must supply a float32 buffer band`);let g=m(n.elevation,B),_=g.storage&&m(g.storage,[`kind`,`values`]);e(r,g.format===`float32`&&_?.kind===`buffer`,`elevation must have float32 buffer storage`),e(r,(g.scale===void 0||g.scale===1)&&(g.offset===void 0||g.offset===0),`elevation.scale and elevation.offset must be identity (1 and 0)`),g.noDataValue!==void 0&&!Number.isNaN(g.noDataValue)&&f(r,`elevation.noDataValue`,g.noDataValue),e(r,n.output!=null,`output must supply vertices, triangles and status`);let v=m(n.output,z);e(r,v.status!=null,`output.status must supply mesh status views`),o(r,v.status,T,e=>`output.status.${String(e)} is unsupported; supply only mesh status fields`);let y=m(v.status,T),b={...v,status:y},x=[[`parameters`,n.parameters,`float32`,13],[`elevation.storage.values`,_.values,`float32`,p],...g.validity===void 0?[]:[[`elevation.validity`,g.validity,`uint32`,p]]],S=[[`output.vertices`,b.vertices,`float32x3`,void 0],[`output.vertexSourceRows`,b.vertexSourceRows,`uint32`,b.vertices?.length],[`output.triangles`,b.triangles,`uint32x3`,void 0],...T.map(e=>[`output.status.${e}`,y[e],`uint32`,1])],C=new Map;for(let[t,n]of[[`read`,x],[`write`,S]])for(let[i,o,c,l]of n){u(o,[c],`${r} ${i}`),l!==void 0&&s(r,i,o,l);let n=a(o),d=C.get(n);t===`write`&&e(r,d===void 0,`${i} must use a distinct physical buffer; conflicts with ${d}`),d===void 0&&C.set(n,i)}l(r,`output.vertices capacity`,b.vertices.length,0,p),l(r,`output.triangles capacity`,b.triangles.length,0,h),this.id=r,this.sampleCount=p,this.triangleSlots=2*h,this.splitLevelCount=2*Math.log2(i.width-1),this.estimatedCommandNodeCount=10+2*this.splitLevelCount+V+10,d(r,this.estimatedCommandNodeCount),this.affine=c,this.width=i.width,this.sampleOffset=i.pixelInterpretation===`area`?.5:0,this.elevation=_.values,this.validity=g.validity,this.noDataValue=g.noDataValue,this.parameters=n.parameters,this.output=b}getCommandNodes(e){let{id:n,sampleCount:r,triangleSlots:a,splitLevelCount:o,width:s,sampleOffset:l,affine:u,elevation:d,validity:f,parameters:p,noDataValue:m,output:g}=this;return i(n,e,[d,f,p,g.vertices,g.vertexSourceRows,g.triangles,...Object.values(g.status)]),c(n,`mesh storage bindings per shader stage`,8,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),h(e,n,{elevation:d,validity:f,parameters:p,output:{status:g.status,...g.vertices.length>0?{vertices:g.vertices,vertexSourceRows:g.vertexSourceRows,...g.triangles.length>0?{triangles:g.triangles}:{}}:{}}},{"triangle selection and each triangle scan plane":a*4,"rounded sample XY":r*8,"error level indirect arguments":o*12}),t(e,{id:n,operation:E,bindings:[],invocationCount:a,workgroupSize:256}),R(e,{id:n,sampleCount:r,triangleSlots:a,splitLevelCount:o,width:s,sampleOffset:l,affine:u,elevation:d,validity:f,parameters:p,noDataValue:m,output:g})}},U=[17,33,65],W=S({parameters:w,caption:`Move across the tile to see how vertical tolerance changes the triangulation.`,createInputs:({world:e})=>e,rebuildOn:[`grid.width`],buildCache:U.length,build(e,t,n){let i=U[n[`grid.width`]],a=i**2,o=x({width:i,height:i,cellSize:[t.width/i,t.height/i],origin:[0,t.height]}),s=Float32Array.from({length:a},(e,t)=>{let n=(t%i+.5)/i,r=(Math.floor(t/i)+.5)/i,a=(n-.34-.07*Math.sin(7*r))/.13,o=Math.exp(-(a**2)-((r-.58)/.34)**2);return 18*n+22*r+o*(72+12*Math.cos(28*r+19*n))}),c=e.upload(`elevation`,`float32`,s),l=e.allocate(`parameters`,`float32`,13),u=e.allocate(`vertices`,`float32x3`,a),d=e.allocate(`triangles`,`uint32x3`,2*(i-1)**2),f=t=>e.allocate(t,`uint32`,1),p=f(`count`),m=f(`vertex-count`);e.graph.add(new H({grid:o,elevation:b(c.view,o),parameters:l.view,output:{vertices:u.view,vertexSourceRows:e.allocate(`vertex-source-rows`,`uint32`,a).view,triangles:d.view,status:{count:p.view,vertexCount:m.view,requiredCount:f(`required-count`).view,requiredVertexCount:f(`required-vertex-count`).view,overflow:f(`overflow`).view,complete:f(`complete`).view,validity:f(`validity`).view,approximation:f(`approximation`).view,invalidCount:f(`invalid-count`).view,iterationCount:f(`iteration-count`).view}}}));let h=e.allocate(`positions`,`float32x2`,a);return e.graph.add({getCommandNodes:e=>[r(e,{id:`terrain-mesh-plan-view`,operation:`TerrainAdaptiveMeshDisplay`,invocationCount:a,bindings:[{name:`vertices`,view:u.view,type:`f32`,access:`read`},{name:`vertexCount`,view:m.view,type:`u32`,access:`read`},{name:`positions`,view:h.view,type:`f32`,access:`read_write`}],body:`
if (index >= vertexCount[vertexCountOffset]) { return; }
let vertex = verticesOffset + 3u * index;
let position = positionsOffset + 2u * index;
positions[position] = vertices[vertex];
positions[position + 1u] = vertices[vertex + 1u];`})]}),{outputs:{side:i,elevation:c,positions:h,triangles:d,count:p},update:({maxError:e})=>l.write(P(o,e))}},interaction:C(w,{kind:`level`,hint:`adjust error tolerance`,x:`maxError`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.elevation,columns:e.side,rows:e.side,range:[0,110],ramp:`grey`,smoothing:!0},{layer:`triangles`,positions:e.positions,triangles:e.triangles,count:e.count}]});export{W as default};