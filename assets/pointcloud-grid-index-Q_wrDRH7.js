import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-sort-DJW-ayr2.js";import{C as r,N as i,O as a,_ as o,j as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as u}from"./exact-planar-squared-distance-wgsl-B6XHGgBv.js";import{n as d}from"./uint64-wgsl-j3I60ZlC.js";import{n as f}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{u as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as m}from"./wgsl-common-BKrfDSni.js";import{n as h,r as g}from"./pointcloud-limits-D7Eoz48I.js";function _(t){let n=`gpu-pointcloud-grid`,r=t.origin,i=t.cellSize,a=Array.isArray(r)?r.length:0,o=(a===2||a===3)&&Object.hasOwn(r,0)&&Object.hasOwn(r,1)&&(a===2||Object.hasOwn(r,2))?Array.from({length:a},(e,t)=>r[t]):void 0;return e(n,o!==void 0,`origin must hold two or three populated coordinates`),o.forEach((e,t)=>c(n,`origin[${t}]`,e)),c(n,`cellSize`,i),e(n,Math.fround(i)>0,`cellSize must be positive in float32`),Float32Array.of(o[0],o[1],o[2]??0,i)}function v(e,t){t&&(s(t,[`float32`],`${e} gridParameters`),i(e,`gridParameters`,t,4))}var y=`all((bitcast<vec3u>(position) & vec3u(0x7f800000u)) != vec3u(0x7f800000u))`,b=`
${d}
const POINT_CLOUD_GRID_OUTSIDE_COORDINATE: f32 = 0x1p+26f;

fn getPointCloudGridWideUnits(word: u32, unitExponent: u32) -> vec2u {
  let magnitude = word & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (exponent >= unitExponent) {
    return shiftLeftUint64(vec2u(0u, significand), exponent - unitExponent);
  }
  return vec2u(0u, significand >> min(unitExponent - max(exponent, 1u), 24u));
}

fn getPointCloudGridWideCoordinate(positionWord: u32, originWord: u32, cellSizeWord: u32) -> f32 {
  // A negative displacement of at least 2^127 cannot reach the grid within a legal cutoff.
  if ((positionWord & 0x80000000u) != 0u) { return -POINT_CLOUD_GRID_OUTSIDE_COORDINATE; }
  let sizeExponent = cellSizeWord >> 23u;
  // At least 2^127 apart, a size below 2^103 places the point past every legal axis.
  if (sizeExponent < ${254-Math.log2(h)}u) {
    return POINT_CLOUD_GRID_OUTSIDE_COORDINATE;
  }
  let sizeSignificand = (cellSizeWord & 0x7fffffu) | 0x800000u;
  // Use the last place of the cell size as the integer unit. The top-binade operand
  // is an integer in these units, so at most one operand has a fractional tail.
  // Dropping that tail preserves the comparison to every integer multiple of the size.
  let displacement = addUint64(
    getPointCloudGridWideUnits(positionWord, sizeExponent),
    getPointCloudGridWideUnits(originWord, sizeExponent)
  );
  // At most 49 bits of displacement and at least 24 bits in the divisor.
  var cell: u32;
  if (displacement.x == 0u) {
    cell = displacement.y / sizeSignificand;
  } else {
    cell = divideUint64ByUint32(displacement, sizeSignificand).quotient.y;
  }
  // Convert only exact cell indices to float32 for the shared membership and window code.
  if (cell > ${h}u) { return POINT_CLOUD_GRID_OUTSIDE_COORDINATE; }
  return f32(cell);
}

fn getPointCloudGridAxisCoordinate(position: f32, origin: f32, cellSize: f32, offset: f32) -> f32 {
  let positionWord = bitcast<u32>(position);
  let originWord = bitcast<u32>(origin);
  let cellSizeWord = bitcast<u32>(cellSize);
  let magnitude = max(positionWord & 0x7fffffffu, originWord & 0x7fffffffu);
  // A finite coordinate beyond any admitted axis, including the ICP window's one-cell pad.
  if (magnitude >= 0x7f800000u || cellSizeWord == 0u || cellSizeWord >= 0x7f800000u) {
    return POINT_CLOUD_GRID_OUTSIDE_COORDINATE;
  }

  if (((positionWord ^ originWord) & 0x80000000u) != 0u && magnitude >= 0x7f000000u) {
    // Apply the cutoff through the position-space bound in the window helper. Binning
    // the unshifted position here also retains its exact cell in that window.
    return getPointCloudGridWideCoordinate(positionWord, originWord, cellSizeWord);
  }
  let displacement = (position - origin) + offset;
  let displacementWord = bitcast<u32>(displacement);
  let displacementExponent = (displacementWord & 0x7fffffffu) >> 23u;
  let cellSizeExponent = cellSizeWord >> 23u;
  // This exponent gap guarantees a ratio beyond the grid, even with a
  // subnormal cell size. Stop before any unrepresentably large quotient is formed.
  if (displacementExponent > cellSizeExponent + 26u) {
    return select(
      POINT_CLOUD_GRID_OUTSIDE_COORDINATE,
      -POINT_CLOUD_GRID_OUTSIDE_COORDINATE,
      (displacementWord & 0x80000000u) != 0u
    );
  }
  return getScaledQuotient(displacement, cellSize, 1.0, 0);
}

fn getPointCloudGridCoordinate(position: vec3f, origin: vec3f, cellSize: f32, offset: f32) -> vec3f {
  return vec3f(
    getPointCloudGridAxisCoordinate(position.x, origin.x, cellSize, offset),
    getPointCloudGridAxisCoordinate(position.y, origin.y, cellSize, offset),
    getPointCloudGridAxisCoordinate(position.z, origin.z, cellSize, offset)
  );
}

fn getPointCloudGridMemberCoordinate(position: vec3f, origin: vec3f, cellSize: f32) -> vec3f {
  // A negative quotient can round to zero. Check the lower face in position units first.
  if (any(position < origin)) { return vec3f(-1.0); }
  return getPointCloudGridCoordinate(position, origin, cellSize, 0.0);
}

fn getPointCloudGridWindowCoordinate(position: vec3f, origin: vec3f, cellSize: f32, offset: f32) -> vec3f {
  let relativeBound = getPointCloudGridCoordinate(position, origin, cellSize, offset);
  // Moving the cutoff into position units first preserves a small origin term when the
  // position and cutoff cancel. The rounded sum still bounds every eligible float32
  // target coordinate: no representable target lies strictly between it and the exact sum.
  // The legal cutoff is smaller than the spacing of positions in the top binade.
  let cutoffOffset = select(vec3f(offset), vec3f(0.0), abs(position) >= vec3f(0x1p+127f));
  let cutoffPosition = position + cutoffOffset;
  let cutoffBound = getPointCloudGridCoordinate(cutoffPosition, origin, cellSize, 0.0);
  // Only expand the previous window. ICP still performs its inclusive distance test.
  if (offset < 0.0) { return min(relativeBound, cutoffBound); }
  return max(relativeBound, cutoffBound);
}
`,x=`
fn isUsablePointCloudRasterGrid(origin: vec2f, cellSize: f32) -> bool {
  let cellSizeWord = bitcast<u32>(cellSize);
  return isFiniteValue(origin.x) && isFiniteValue(origin.y) &&
    cellSizeWord != 0u && cellSizeWord < 0x7f800000u;
}
`,S=`
${d}
${u}
${x}
const POINT_CLOUD_RASTER_OUTSIDE: u32 = 0xffffffffu;

fn getRasterFaceLimb(significand: vec2u, exponent: u32, limb: u32) -> i32 {
  let shift = i32(limb * 16u) - i32(exponent);
  if (shift < -15i || shift >= 64i) { return 0i; }
  if (shift < 0i) { return i32((significand.y << u32(-shift)) & 0xffffu); }
  return i32(shiftRightUint64(significand, u32(shift)).y & 0xffffu);
}

// Compare point - origin - boundary * cellSize to zero as an exact integer in units of 2^-149.
// The cell multiplier is at most 2^24. The product needs at most 48 significand bits, with a
// shift of at most 253 bits. Nineteen 16-bit limbs cover even the largest possible face.
fn isAtOrAboveRasterFace(pointWord: u32, originWord: u32, sizeWord: u32, boundary: u32) -> bool {
  let pointExponent = getWordExponent(pointWord);
  let originExponent = getWordExponent(originWord);
  let sizeExponent = getWordExponent(sizeWord);
  let pointSignificand = getWordSignificand(pointWord);
  let originSignificand = getWordSignificand(originWord);
  let faceProduct = multiplyUint32Wide(getWordSignificand(sizeWord), boundary);
  let pointSign = select(1i, -1i, (pointWord & 0x80000000u) != 0u);
  let originSign = select(-1i, 1i, (originWord & 0x80000000u) != 0u);
  let firstBit = min(sizeExponent, min(
    select(pointExponent, sizeExponent, pointSignificand == 0u),
    select(originExponent, sizeExponent, originSignificand == 0u)));
  let endBit = max(sizeExponent + 48u, max(pointExponent, originExponent) + 24u);
  var carry = 0i;
  for (var limb = firstBit / 16u; limb < 19u; limb++) {
    if (limb * 16u >= endBit) { break; }
    let sum = carry + pointSign * getRasterFaceLimb(vec2u(0u, pointSignificand), pointExponent, limb)
      + originSign * getRasterFaceLimb(vec2u(0u, originSignificand), originExponent, limb)
      - getRasterFaceLimb(faceProduct, sizeExponent, limb);
    // The low 16 bits are the nonnegative residue. The signed carry is floor(sum / 2^16).
    carry = sum >> 16u;
  }
  return carry >= 0i;
}

fn getPointCloudRasterAxisCell(point: f32, origin: f32, cellSize: f32, count: u32) -> u32 {
  let pointWord = bitcast<u32>(point);
  let originWord = bitcast<u32>(origin);
  let sizeWord = bitcast<u32>(cellSize);
  let approximate = getScaledQuotient(point - origin, cellSize, 1.0, 0);
  let candidate = u32(clamp(select(0.0, approximate, isFiniteValue(approximate)), 0.0, f32(count - 1u)));
  if (isAtOrAboveRasterFace(pointWord, originWord, sizeWord, candidate)) {
    if (!isAtOrAboveRasterFace(pointWord, originWord, sizeWord, candidate + 1u)) { return candidate; }
    if (candidate + 1u == count) { return POINT_CLOUD_RASTER_OUTSIDE; }
  } else {
    if (candidate == 0u) { return POINT_CLOUD_RASTER_OUTSIDE; }
    if (isAtOrAboveRasterFace(pointWord, originWord, sizeWord, candidate - 1u)) { return candidate - 1u; }
  }

  // The quotient is only a hint. Search the exact faces if it missed by more than a cell.
  if (!isAtOrAboveRasterFace(pointWord, originWord, sizeWord, 0u) ||
      isAtOrAboveRasterFace(pointWord, originWord, sizeWord, count)) {
    return POINT_CLOUD_RASTER_OUTSIDE;
  }
  var lower = 0u;
  var upper = count;
  for (var step = 0u; step < 24u; step++) {
    if (lower + 1u == upper) { break; }
    let middle = lower + (upper - lower) / 2u;
    if (isAtOrAboveRasterFace(pointWord, originWord, sizeWord, middle)) { lower = middle; }
    else { upper = middle; }
  }
  return lower;
}

fn getExactPointCloudRasterCell(
  position: vec2f, origin: vec2f, cellSize: f32, dimensions: vec2u, south: bool
) -> vec2u {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y) ||
      !isUsablePointCloudRasterGrid(origin, cellSize)) {
    return vec2u(POINT_CLOUD_RASTER_OUTSIDE);
  }
  let column = getPointCloudRasterAxisCell(position.x, origin.x, cellSize, dimensions.x);
  let northRow = getPointCloudRasterAxisCell(position.y, origin.y, cellSize, dimensions.y);
  if (column == POINT_CLOUD_RASTER_OUTSIDE || northRow == POINT_CLOUD_RASTER_OUTSIDE) {
    return vec2u(POINT_CLOUD_RASTER_OUTSIDE);
  }
  return vec2u(column, select(northRow, dimensions.y - 1u - northRow, south));
}
`;function C(t,n,r){for(let i of[`origin`,`dimensions`]){let a=r[i];e(t,Array.isArray(a)&&a.length===3&&[0,1,2].every(e=>Object.hasOwn(a,e)),`${n}.${i} must hold exactly three populated entries`)}e(t,r.origin.every(e=>Number.isFinite(e)&&Number.isFinite(Math.fround(e))),`${n}.origin coordinates must remain finite when converted to float32`);for(let[e,i]of r.dimensions.entries())o(t,`${n}.dimensions[${e}]`,i,1,h);c(t,`${n}.cellSize`,r.cellSize),e(t,Math.fround(r.cellSize)>0,`${n}.cellSize must be positive in float32`),a(t,`${n} cell count`,r.dimensions.reduce((e,t)=>e*t,1),g)}function w(e){return e.rowDirection??`south`}function T(e,t,n,i,a){l(e,t,{positions:n,gridParameters:a});let o=i.reduce((e,t)=>e*t,1);for(let[i,a]of[[`grid cell offsets`,(o+1)*4],[`grid keys and indices`,Math.max(n.length,1)*4],[`grid sort scratch`,Math.max(2**Math.ceil(Math.log2(Math.max(n.length,1))),16*Math.ceil(n.length/256),1)*4]])r(e.device,t,i,a,`reduce the point count or grid dimensions`)}function E(e,r,i,a,o=!1,s=`north`,c,l=!1){C(r,`grid`,a),v(r,c),T(e,r,i,a.dimensions,c);let u=a.dimensions.reduce((e,t)=>e*t,1),d=(n,a=i.length)=>t(e,`${r}-${n}`,`uint32`,a),h=d(`keys`),g=d(`values`),_=d(`sorted-keys`),w=d(`sorted-indices`),E=d(`offsets`,u+1),D=o&&s===`south`,O=o&&l,k=c?`readGridParameters(3u)`:p(a.cellSize),A=c?`vec2f(readGridParameters(0u),readGridParameters(1u))`:`vec2f(${a.origin.slice(0,2).map(p).join(`,`)})`,j=c?`vec3f(readGridParameters(0u),readGridParameters(1u),readGridParameters(2u))`:`vec3f(${a.origin.map(p).join(`,`)})`,M=`getPointCloudQuotient2(position.xy-${A},${k})`,N=e=>o?`vec3f(${M},0.0)`:l?e===void 0?`getPointCloudGridMemberCoordinate(position,${j},${k})`:`getPointCloudGridWindowCoordinate(position,${j},${k},${e})`:`getPointCloudQuotient3(position-${j},${k})`,P=o&&c?x:``,F=o?m+(O?S:P):l?b:``,I=`all(coordinate>=vec3f(0.0))&&all(coordinate<${`vec3f(${a.dimensions.map(e=>`${e}.0`).join(`,`)})`})`,L=D?`vec3u(u32(floor(coordinate.x)),${a.dimensions[1]-1}u-u32(floor(coordinate.y)),u32(floor(coordinate.z)))`:`vec3u(floor(coordinate))`,R=o?`isFiniteValue(position.x)&&isFiniteValue(position.y)&&isFiniteValue(position.z)`:l?y:`all(abs(position)<=vec3f(3.402823e38))`,z=O?`let position = readPositions(index);
writeValues(index, index);
writeKeys(index, 0xffffffffu);
if (!isFiniteValue(position.z)) { return; }
let cell = getExactPointCloudRasterCell(position.xy, ${A}, ${k},
  vec2u(${a.dimensions[0]}u, ${a.dimensions[1]}u), ${D});
if (cell.x != POINT_CLOUD_RASTER_OUTSIDE) { writeKeys(index, cell.y * ${a.dimensions[0]}u + cell.x); }`:P?`let position=readPositions(index);writeValues(index,index);writeKeys(index,0xffffffffu);
if (!isUsablePointCloudRasterGrid(${A}, ${k})) { return; }
let coordinate=${N()};if(${R}&&${I}){let cell=${L};writeKeys(index,(cell.z*${a.dimensions[1]}u+cell.y)*${a.dimensions[0]}u+cell.x);}`:`let position=readPositions(index);let coordinate=${N()};writeValues(index,index);writeKeys(index,0xffffffffu);if(${R}&&${I}){let cell=${L};writeKeys(index,(cell.z*${a.dimensions[1]}u+cell.y)*${a.dimensions[0]}u+cell.x);}`,B=f(e,{id:`${r}-keys`,length:i.length,inputs:{positions:i,...c?{gridParameters:c}:{}},outputs:{keys:h,values:g},declarations:F,body:z});return B.push(...new n({id:`${r}-sort`,keys:h,values:g,outputKeys:_,outputValues:w,keyBits:Math.ceil(Math.log2(u+1))}).getCommandNodes(e)),B.push(...f(e,{id:`${r}-offsets`,length:u+1,inputs:{sortedKeys:_},outputs:{offsets:E},body:`var lower=0u;var upper=${i.length}u;while(lower<upper){let middle=lower+(upper-lower)/2u;if(readSortedKeys(middle)<index){lower=middle+1u;}else{upper=middle;}}writeOffsets(index,lower);`})),{nodes:B,sortedKeys:_,sortedIndices:w,offsets:E,getCoordinate:N,inside:I,declarations:F}}export{T as a,v as c,w as i,S as n,C as o,E as r,_ as s,y as t};