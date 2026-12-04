import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{d as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as i}from"./wgsl-common-BKrfDSni.js";import{x as a}from"./gpu-contributor-utils-OuVhDNj4.js";var o=`
alias VoxelMagnitude = array<u32, 71>;
struct VoxelSum {
  positive: VoxelMagnitude,
  negative: VoxelMagnitude,
}

// Factor words contain the exponent shift plus sign, and the unsigned significand.
fn getVoxelFactor(value: f32) -> vec2u {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 0xffu;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let signWord = select(0u, 0x100u, (bits & 0x80000000u) != 0u);
  return vec2u((max(exponent, 1u) - 1u) | signWord, significand);
}

// Multiply three binary32 significands as six base-4096 digits. All partial products and carries
// fit in u32. No floating-point arithmetic participates past the bitcasts.
fn addScaledVoxelProduct(sum: ptr<function, VoxelSum>, values: vec3f, multiplier: u32, subtract: bool) {
  let firstFactor = getVoxelFactor(values.x);
  let secondFactor = getVoxelFactor(values.y);
  let thirdFactor = getVoxelFactor(values.z);
  if (multiplier == 0u || firstFactor.y == 0u || secondFactor.y == 0u || thirdFactor.y == 0u) { return; }
  let firstLow = firstFactor.y & 0xfffu;
  let firstHigh = firstFactor.y >> 12u;
  let secondLow = secondFactor.y & 0xfffu;
  let secondHigh = secondFactor.y >> 12u;
  let thirdLow = thirdFactor.y & 0xfffu;
  let thirdHigh = thirdFactor.y >> 12u;

  let pairLow = firstLow * secondLow;
  let pairMiddle = firstHigh * secondLow + firstLow * secondHigh + (pairLow >> 12u);
  let pairHigh = firstHigh * secondHigh + (pairMiddle >> 12u);
  let pair = vec4u(pairLow & 0xfffu, pairMiddle & 0xfffu, pairHigh & 0xfffu, pairHigh >> 12u);
  let first = pair.x * thirdLow;
  let second = pair.y * thirdLow + pair.x * thirdHigh + (first >> 12u);
  let third = pair.z * thirdLow + pair.y * thirdHigh + (second >> 12u);
  let fourth = pair.w * thirdLow + pair.z * thirdHigh + (third >> 12u);
  let fifth = pair.w * thirdHigh + (fourth >> 12u);
  var digits = array<u32, 6>(
    first & 0xfffu, second & 0xfffu, third & 0xfffu,
    fourth & 0xfffu, fifth & 0xfffu, fifth >> 12u
  );

  let shift = (firstFactor.x & 0xffu) + (secondFactor.x & 0xffu) + (thirdFactor.x & 0xffu);
  let negative = (((firstFactor.x ^ secondFactor.x ^ thirdFactor.x) & 0x100u) != 0u) != subtract;
  let start = shift / 12u;
  let bit = shift % 12u;
  var multiplicationCarry = 0u;
  var carry = 0u;
  for (var slot = start; slot < 71u; slot++) {
    let relative = slot - start;
    var digit = 0u;
    if (relative < 6u) {
      digit = digits[relative];
    } else if ((carry | multiplicationCarry) == 0u) {
      break;
    }
    let scaled = digit * multiplier + multiplicationCarry;
    multiplicationCarry = scaled >> 12u;
    let term = (scaled & 0xfffu) << bit;
    let prior = select((*sum).positive[slot], (*sum).negative[slot], negative);
    let total = prior + term + carry;
    carry = total >> 12u;
    if (negative) {
      (*sum).negative[slot] = total & 0xfffu;
    } else {
      (*sum).positive[slot] = total & 0xfffu;
    }
  }
}

fn addVoxelProduct(sum: ptr<function, VoxelSum>, values: vec3f, subtract: bool) {
  addScaledVoxelProduct(sum, values, 1u, subtract);
}

fn voxelSumSign(sum: ptr<function, VoxelSum>) -> i32 {
  for (var remaining = 71u; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    let positive = (*sum).positive[word];
    let negative = (*sum).negative[word];
    if (positive != negative) { return select(-1, 1, positive > negative); }
  }
  return 0;
}
`,s=`
${o}
fn compareVoxelCoordinates(first: f32, second: f32) -> i32 {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let firstMagnitude = firstBits & 0x7fffffffu;
  let secondMagnitude = secondBits & 0x7fffffffu;
  let firstNegative = (firstBits & 0x80000000u) != 0u && firstMagnitude != 0u;
  let secondNegative = (secondBits & 0x80000000u) != 0u && secondMagnitude != 0u;
  if (firstNegative != secondNegative) { return select(1, -1, firstNegative); }
  if (firstMagnitude == secondMagnitude) { return 0; }
  return select(-1, 1, (firstMagnitude > secondMagnitude) != firstNegative);
}

// Sign of value - (origin + size * offset). The integer fallback covers near boundaries,
// subnormal coordinates and products or differences outside the finite f32 range.
fn compareVoxelPlane(value: f32, origin: f32, size: f32, offset: f32) -> i32 {
  if (offset == 0.0) {
    return compareVoxelCoordinates(value, origin);
  }
  if (max(max(abs(value), abs(origin)), size) < 1.0e30) {
    let displacement = size * offset;
    let distance = (value - origin) - displacement;
    let error = max(1.0e-30, 0.000002 * (abs(value) + abs(origin) + abs(displacement)));
    if (abs(distance) > error) { return select(-1, 1, distance > 0.0); }
  }
  var sum: VoxelSum;
  addVoxelProduct(&sum, vec3f(value, 1.0, 1.0), false);
  addVoxelProduct(&sum, vec3f(origin, 1.0, 1.0), true);
  addVoxelProduct(&sum, vec3f(size, offset, 1.0), true);
  return voxelSumSign(&sum);
}

// First grid plane at or beyond a coordinate, with optional half-cell shift and strict comparison.
// The maximum axis size is 8192, so fourteen bisections suffice including the terminal plane.
fn getVoxelThreshold(value: f32, origin: f32, size: f32, limit: u32,
    shift: f32, strictlyGreater: bool) -> u32 {
  var low = 0u;
  var high = limit;
  for (var iteration = 0u; iteration < 14u; iteration++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let offset = f32(middle) + shift;
    let order = compareVoxelPlane(value, origin, size, offset);
    if (order > 0 || (order == 0 && strictlyGreater)) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}

fn minimumVoxelCoordinate(first: f32, second: f32) -> f32 {
  return select(second, first, compareVoxelCoordinates(first, second) < 0);
}

fn maximumVoxelCoordinate(first: f32, second: f32) -> f32 {
  return select(second, first, compareVoxelCoordinates(first, second) > 0);
}

// Sign of orient2d(first, second, origin + size * offset). The determinant is affine in
// the query, so the exact fallback can use the grid's original factors separately.
fn orientVoxelGridProjection(first: vec2f, second: vec2f, origin: vec2f, size: f32, offset: vec2f) -> i32 {
  if (all(abs(first) < vec2f(1.0e10)) && all(abs(second) < vec2f(1.0e10)) &&
      all(abs(origin) < vec2f(1.0e10)) && size < 1.0e10) {
    let displacement = size * offset;
    let a = first - (origin + displacement);
    let b = second - (origin + displacement);
    let positive = a.x * b.y;
    let negative = a.y * b.x;
    let determinant = positive - negative;
    let pointError = 0.000001 * (abs(origin) + abs(displacement));
    let error = 0.000002 * (abs(positive) + abs(negative)) +
      dot(pointError, abs((second - first).yx));
    if (abs(determinant) > max(1.0e-20, error)) {
      return select(-1, 1, determinant > 0.0);
    }
  }
  var sum: VoxelSum;
  addVoxelProduct(&sum, vec3f(first.x, second.y, 1.0), false);
  addVoxelProduct(&sum, vec3f(first.y, second.x, 1.0), true);
  for (var axis = 0u; axis < 2u; axis++) {
    let other = 1u - axis;
    let reverse = axis == 1u;
    addVoxelProduct(&sum, vec3f(origin[axis], first[other], 1.0), reverse);
    addVoxelProduct(&sum, vec3f(origin[axis], second[other], 1.0), !reverse);
    addVoxelProduct(&sum, vec3f(size, offset[axis], first[other]), reverse);
    addVoxelProduct(&sum, vec3f(size, offset[axis], second[other]), !reverse);
  }
  return voxelSumSign(&sum);
}

fn getPointVoxelAxis(value: f32, origin: f32, size: f32, dimension: u32) -> i32 {
  if (compareVoxelPlane(value, origin, size, f32(dimension)) >= 0) { return -1; }
  return i32(getVoxelThreshold(value, origin, size, dimension, 0.0, true)) - 1;
}
`,c=8192,l=33554432,u=1048576,d=1048576,f=33554432,p=2**20;function m(t){let n=`getGPUVolumeVoxelizationParameterValues`;e(n,t!=null,`placement must be given`);let{origin:r,voxelSize:i}=t;e(n,r?.length===3,`origin must have exactly 3 coordinates`);let o=[r[0],r[1],r[2]];for(let[e,t]of o.entries())a(n,`origin[${e}]`,t);return a(n,`voxelSize`,i,2**-126),new Float32Array([...o,i])}var h=`GPUVolumeVoxelization`,g=`
${i}
fn isFinitePosition(position: vec3f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(position.z);
}
fn getOrigin() -> vec3f {
  return vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u]);
}
fn getVoxelSize() -> f32 {
  return parameters[parametersOffset + 3u];
}
`,_=`
${g}
${s}
const MAXIMUM_LOCAL_COORDINATE: f32 = ${p}.0;
struct LocalVoxelPosition {
  coordinates: vec3f,
  valid: bool,
}
fn isWithinLocalVoxelBounds(position: vec3f) -> bool {
  if (!isFinitePosition(position)) { return false; }
  let origin = getOrigin();
  let size = getVoxelSize();
  for (var axis = 0u; axis < 3u; axis++) {
    if (compareVoxelPlane(position[axis], origin[axis], size, MAXIMUM_LOCAL_COORDINATE) > 0 ||
        compareVoxelPlane(position[axis], origin[axis], size, -MAXIMUM_LOCAL_COORDINATE) < 0) {
      return false;
    }
  }
  return true;
}
fn halveLargeOperand(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) >= 0x01000000u) {
    // Adjust the exponent by bits to preserve the half-scale before subtracting.
    return bitcast<f32>(bits - 0x00800000u);
  }
  return 0.5 * value;
}
fn getLocalVoxelPosition(position: vec3f) -> LocalVoxelPosition {
  if (!isWithinLocalVoxelBounds(position)) { return LocalVoxelPosition(vec3f(0.0), false); }
  let origin = getOrigin();
  let size = getVoxelSize();
  var normalized = vec3f(0.0);
  for (var axis = 0u; axis < 3u; axis++) {
    let coordinate = position[axis];
    let corner = origin[axis];
    // The guard bounds the quotient. Only large opposite-sign subtraction can overflow.
    let oppositeSigns = ((bitcast<u32>(coordinate) ^ bitcast<u32>(corner)) >> 31u) != 0u;
    if (corner == 0.0 && size == 1.0) {
      normalized[axis] = coordinate;
    } else if (oppositeSigns && max(abs(coordinate), abs(corner)) > 8.50705917e37) {
      normalized[axis] = (halveLargeOperand(coordinate) - halveLargeOperand(corner)) / halveLargeOperand(size);
    } else {
      normalized[axis] = (coordinate - corner) / size;
    }
  }
  return LocalVoxelPosition(normalized, true);
}
`,v=`
override WIDTH: u32;
override HEIGHT: u32;
override DEPTH: u32;
fn getVolumeIndex(cell: vec3u) -> u32 {
  return cell.x + WIDTH * (cell.y + HEIGHT * cell.z);
}
`,y=`
fn markOccupied(voxel: u32) {
  atomicOr(&occupancy[occupancyOffset + voxel / 32u], 1u << (voxel % 32u));
}
`;function b(e){let[t,n,r]=e.dimensions;return{WIDTH:t,HEIGHT:n,DEPTH:r}}function x(e,i,a){let o=t(e,`${i}-diagnostics`,`uint32`,4);return{diagnostics:o,reset:r(e,{id:`${i}-reset-diagnostics`,operation:h,variant:`reset-diagnostics`,bindings:[n(`parameters`,a.parameters),n(`diagnostics`,o,`read_write`)],invocationCount:1,declarations:g,body:`let size = getVoxelSize();
  let sizeWord = bitcast<u32>(size);
  let validPlacement = isFinitePosition(getOrigin()) && sizeWord >= 0x00800000u && sizeWord < 0x7f800000u;
  diagnostics[diagnosticsOffset] = 0u;
  diagnostics[diagnosticsOffset + 1u] = 0u;
  diagnostics[diagnosticsOffset + 2u] = select(1u, 0u, validPlacement);
  diagnostics[diagnosticsOffset + 3u] = 0u;`})}}function S(e,t,i,a){return r(e,{id:`${t}-publish-status`,operation:h,variant:`publish-status`,bindings:[n(`diagnostics`,i),n(`invalidCount`,a.invalidCount,`read_write`),n(`candidateOverflow`,a.candidateOverflow,`read_write`),n(`complete`,a.complete,`read_write`)],invocationCount:1,body:`let invalidRows = diagnostics[diagnosticsOffset];
  let overflow = diagnostics[diagnosticsOffset + 1u];
  let invalidPlacement = diagnostics[diagnosticsOffset + 2u];
  invalidCount[invalidCountOffset] = invalidRows;
  candidateOverflow[candidateOverflowOffset] = overflow;
  complete[completeOffset] = select(0u, 1u, (invalidRows | overflow | invalidPlacement) == 0u);`})}function C(e,t,i,a,o){return r(e,{id:`${t}-publish-density`,operation:h,variant:`publish-binary-density`,bindings:[n(`diagnostics`,i),n(`occupancy`,o.occupancy,`read_write`),n(`density`,o.density,`read_write`)],invocationCount:o.occupancy.length,declarations:`override CELL_COUNT: u32;`,constants:{CELL_COUNT:a},body:`var bits = occupancy[occupancyOffset + index];
  if (diagnostics[diagnosticsOffset + 1u] != 0u) {
    bits = 0u;
    occupancy[occupancyOffset + index] = 0u;
  }
  for (var bit = 0u; bit < 32u; bit++) {
    let voxel = index * 32u + bit;
    if (voxel < CELL_COUNT) {
      density[densityOffset + voxel] = (bits >> bit) & 1u;
    }
  }`})}function w(e,t,i,a){return r(e,{id:`${t}-pack-occupancy`,operation:h,variant:`pack-point-occupancy`,bindings:[n(`density`,a.density),n(`occupancy`,a.occupancy,`read_write`)],invocationCount:a.occupancy.length,declarations:`override CELL_COUNT: u32;`,constants:{CELL_COUNT:i},body:`var bits = 0u;
  for (var bit = 0u; bit < 32u; bit++) {
    let voxel = index * 32u + bit;
    if (voxel < CELL_COUNT && density[densityOffset + voxel] != 0u) {
      bits |= 1u << bit;
    }
  }
  occupancy[occupancyOffset + index] = bits;`})}export{s as _,h as a,w as c,c as d,f,m as g,l as h,y as i,S as l,u as m,g as n,C as o,d as p,_ as r,x as s,v as t,b as u,o as v};