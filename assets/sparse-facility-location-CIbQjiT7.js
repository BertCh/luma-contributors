import{o as e,s as t,t as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{d as a,l as o,n as s}from"./construction-snapshot-DoJVhTks.js";import{C as c,D as l,I as u,N as d,O as f,_ as p,j as m,s as h,v as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as y,i as b,n as x,o as S,r as C,s as w}from"./gpu-location-allocation-MpdAJWCJ.js";import{t as T}from"./gpu-reduction-3lRYdrui.js";import{t as E}from"./gpu-sort-DJW-ayr2.js";import{t as D}from"./binary-search-wgsl-KqEjkes6.js";import{n as O,t as k}from"./point-neighbor-grid-index-VRPoS6gn.js";import{r as A}from"./scan-total-B7xJNn_n.js";import{t as ee}from"./sorted-segment-offsets-CEdZBaHs.js";import{t as j}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{p as M,r as N}from"./wgsl-common-BKrfDSni.js";import{r as P}from"./analysis-validation-error-CvcPbFHS.js";import{n as F}from"./define-run-CmSjKmXo.js";import{M as I,N as L,d as R,s as te}from"./pointer-overlay-BrluZLp7.js";import{r as ne}from"./display-Bh6QGL9b.js";import{Cu as z}from"./entry-preview-BpX85BBF.js";var B=`GPUSparseFacilityLocation`,re=2**39,ie=2**-126,V=2**-63,H=2**39,U=2**20,W=2**20,ae=2**24,G=2**24;function K(e){let{bounds:t,cutoffDistance:n}=e,[r,i,a,o]=t.map(Math.fround),s=e=>Math.abs(e)<ie?0:e,c=[Math.fround(a-r),Math.fround(o-i),Math.fround(s(a)-s(r)),Math.fround(s(o)-s(i))];P(B,[r,i,a,o].every(Number.isFinite)&&c.every(e=>Number.isFinite(e)&&e>=ie),`bounds must have finite float32 endpoints and finite float32 spans of at least 2^-126 after rounding and subnormal flushing`);let l=Math.fround(n);return P(B,l>=V&&l<=H,`cutoffDistance must be from ${V} through ${H}`),Float32Array.of(r,i,a,o,l)}var oe=`
const SUM_WORD_COUNT: u32 = 14u;
alias FacilitySum = array<u32, 14>;

fn addFacilitySum(first: FacilitySum, second: FacilitySum) -> FacilitySum {
  var result: FacilitySum;
  var carry = 0u;
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    let partial = first[word] + second[word];
    let withCarry = partial + carry;
    carry = select(0u, 1u, partial < first[word] || withCarry < partial);
    result[word] = withCarry;
  }
  return result;
}
fn subtractFacilitySum(first: FacilitySum, second: FacilitySum) -> FacilitySum {
  var result: FacilitySum;
  var borrow = 0u;
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    let partial = first[word] - second[word];
    let withBorrow = partial - borrow;
    borrow = select(0u, 1u, first[word] < second[word] || partial < borrow);
    result[word] = withBorrow;
  }
  return result;
}
fn getFacilitySignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}
fn getFacilityShift(bits: u32) -> u32 {
  return max(1u, (bits & 0x7fffffffu) >> 23u) - 1u;
}
fn encodeFacilityMagnitude(value: f32) -> FacilitySum {
  var result: FacilitySum;
  let bits = bitcast<u32>(value);
  let significand = getFacilitySignificand(bits);
  let shift = getFacilityShift(bits) + 149u;
  let word = shift / 32u;
  let bit = shift % 32u;
  result[word] = significand << bit;
  if (bit != 0u) {
    result[word + 1u] = significand >> (32u - bit);
  }
  return result;
}
fn encodeFacilityProduct(first: f32, second: f32) -> FacilitySum {
  var result: FacilitySum;
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let left = getFacilitySignificand(firstBits);
  let right = getFacilitySignificand(secondBits);
  // Multiply 24-bit integers in base 2^16, retaining all 48 product bits.
  let middle = (left >> 16u) * (right & 0xffffu) + (left & 0xffffu) * (right >> 16u);
  let lowProduct = (left & 0xffffu) * (right & 0xffffu);
  let low = lowProduct + (middle << 16u);
  let high = (left >> 16u) * (right >> 16u) + (middle >> 16u) + u32(low < lowProduct);
  let shift = getFacilityShift(firstBits) + getFacilityShift(secondBits);
  let word = shift / 32u;
  let bit = shift % 32u;
  result[word] = low << bit;
  result[word + 1u] = high << bit;
  if (bit != 0u) {
    result[word + 1u] |= low >> (32u - bit);
    if (word + 2u < SUM_WORD_COUNT) {
      result[word + 2u] = high >> (32u - bit);
    }
  }
  return result;
}
fn compareFacilitySum(first: FacilitySum, second: FacilitySum) -> i32 {
  var firstHigh = first[SUM_WORD_COUNT - 1u] ^ 0x80000000u;
  var secondHigh = second[SUM_WORD_COUNT - 1u] ^ 0x80000000u;
  for (var remaining = SUM_WORD_COUNT - 1u; remaining > 0u; remaining--) {
    if (firstHigh != secondHigh) { return select(-1, 1, firstHigh > secondHigh); }
    firstHigh = first[remaining - 1u];
    secondHigh = second[remaining - 1u];
  }
  if (firstHigh != secondHigh) { return select(-1, 1, firstHigh > secondHigh); }
  return 0;
}
`,se=`
fn roundFacilityMagnitude(value: FacilitySum) -> u32 {
  var leading = 0u;
  for (var remaining = SUM_WORD_COUNT; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (value[word] != 0u) {
      leading = 32u * word + firstLeadingBit(value[word]);
      break;
    }
  }
  var shift = max(172u, leading) - 23u;
  let word = shift / 32u;
  let bit = shift % 32u;
  var significand = value[word] >> bit;
  if (bit != 0u && word + 1u < SUM_WORD_COUNT) {
    significand |= value[word + 1u] << (32u - bit);
  }
  let roundWord = (shift - 1u) / 32u;
  let roundBit = (shift - 1u) % 32u;
  let halfway = (value[roundWord] & (1u << roundBit)) != 0u;
  var sticky = (value[roundWord] & ((1u << roundBit) - 1u)) != 0u;
  for (var lower = 0u; lower < roundWord; lower++) {
    sticky = sticky || value[lower] != 0u;
  }
  significand += u32(halfway && (sticky || (significand & 1u) != 0u));
  if (significand < 0x800000u) { return significand; }
  if (significand == 0x1000000u) {
    significand >>= 1u;
    shift++;
  }
  return ((shift - 148u) << 23u) | (significand & 0x7fffffu);
}
`,ce=`
${j}
fn getFacilityDistance(first: vec2f, second: vec2f) -> f32 {
  let difference = abs(first - second);
  if (min(difference.x, difference.y) == 0.0) {
    return max(difference.x, difference.y);
  }
  return convertPlanarDistanceValue(getPlanarDistanceVectorLength(getPlanarDistanceVector(first, second)));
}
`,le=`
${oe}
fn squareFacilityDifference(first: f32, second: f32) -> FacilitySum {
  var zero: FacilitySum;
  if (bitcast<u32>(first) == bitcast<u32>(second)) { return zero; }
  let squares = addFacilitySum(encodeFacilityProduct(first, first), encodeFacilityProduct(second, second));
  let cross = encodeFacilityProduct(first, second);
  let twiceCross = addFacilitySum(cross, cross);
  if (((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) == 0u) {
    return subtractFacilitySum(squares, twiceCross);
  }
  return addFacilitySum(squares, twiceCross);
}
fn isWithinFacilityCutoff(first: vec2f, second: vec2f, cutoff: f32) -> bool {
  let difference = abs(first - second);
  if (max(difference.x, difference.y) > cutoff) { return false; }

  // The largest relevant square is at most 2^78. Scale small radii up so flushing
  // subnormal squares cannot erase a term large enough to affect the comparison.
  let scale = select(1.0, 4294967296.0, cutoff < 1.0);
  let scaled = difference * scale;
  let radius = cutoff * scale;
  let squared = bitcast<u32>(scaled.x * scaled.x + scaled.y * scaled.y);
  let limit = bitcast<u32>(radius * radius);
  // Near equality, compare in integer arithmetic. This includes the bits rounded
  // away by coordinate subtraction as well as by squaring and addition.
  if (squared + 8u < limit) { return true; }
  if (squared > limit + 8u) { return false; }
  let squaredX = squareFacilityDifference(first.x, second.x);
  let squaredY = squareFacilityDifference(first.y, second.y);
  let exactSquared = addFacilitySum(squaredX, squaredY);
  return compareFacilitySum(exactSquared, encodeFacilityProduct(cutoff, cutoff)) <= 0;
}
fn canReachFacilityBounds(candidate: vec2f, minimum: vec2f, maximum: vec2f, cutoff: f32) -> bool {
  if (all(candidate >= minimum) && all(candidate <= maximum)) { return true; }
  return isWithinFacilityCutoff(candidate, clamp(candidate, minimum, maximum), cutoff);
}
`;function ue(e){return`
const COLUMNS: u32 = ${e[0]}u;
const ROWS: u32 = ${e[1]}u;
${M}
struct Lattice {
  minimum: vec2f,
  maximum: vec2f,
  cellSize: vec2f,
  cutoff: f32,
  boundsValid: bool,
  valid: bool
}
fn isFinitePoint(position: vec2f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}
fn flushFacilityGridBounds(bounds: vec2f) -> vec2f {
  let magnitudes = bitcast<vec2u>(bounds) & vec2u(0x7fffffffu);
  return select(vec2f(0.0), bounds, magnitudes >= vec2u(0x00800000u));
}
fn readLattice() -> Lattice {
  let minimum = vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let maximum = vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  let span = maximum - minimum;
  let portableSpan = flushFacilityGridBounds(maximum) - flushFacilityGridBounds(minimum);
  let minimumSpan = vec2f(${r(ie)});
  let cutoff = parameters[parametersOffset + 4u];
  let boundsValid = isFinitePoint(minimum) && isFinitePoint(maximum) &&
    isFinitePoint(span) && all(span >= minimumSpan) &&
    isFinitePoint(portableSpan) && all(portableSpan >= minimumSpan);
  let valid = boundsValid && isFiniteValue(cutoff) && cutoff >= ${r(V)} &&
    cutoff <= ${r(H)};
  var cellSize = vec2f(1.0);
  if (valid) {
    cellSize = max(span / vec2f(f32(COLUMNS), f32(ROWS)), vec2f(2.0 * cutoff));
  }
  return Lattice(minimum, maximum, cellSize, cutoff, boundsValid, valid);
}
fn getFacilityCell(value: f32, lower: f32, upper: f32, width: f32, count: u32) -> u32 {
  let relative = clamp(value, lower, upper) - lower;
  var coordinate = 0.0;
  // Keep the divisor in the normal range covered by WGSL's f32 division error bound.
  if (width > ${r(2**120)}) {
    if (relative < width) { return 0u; }
    // Both operands are large normal values here. Shift their exponents by the same amount.
    let exponentShift = 16u << 23u;
    let scaledRelative = bitcast<f32>(bitcast<u32>(relative) - exponentShift);
    let scaledWidth = bitcast<f32>(bitcast<u32>(width) - exponentShift);
    coordinate = scaledRelative / scaledWidth;
  } else {
    coordinate = relative / width;
  }
  return u32(clamp(floor(coordinate), 0.0, f32(count - 1u)));
}
fn getCellColumn(lattice: Lattice, value: f32) -> u32 {
  return getFacilityCell(value, lattice.minimum.x, lattice.maximum.x, lattice.cellSize.x, COLUMNS);
}
fn getCellRow(lattice: Lattice, value: f32) -> u32 {
  return getFacilityCell(value, lattice.minimum.y, lattice.maximum.y, lattice.cellSize.y, ROWS);
}
${k}
`}function q(e){return`
  let lattice = readLattice();
  if (workgroupIndex < FACILITY_COUNT && lattice.valid) {
    let candidate = vec2f(candidates[candidatesOffset + 2u * workgroupIndex],
      candidates[candidatesOffset + 2u * workgroupIndex + 1u]);
    if (isFinitePoint(candidate) &&
        canReachFacilityBounds(candidate, lattice.minimum, lattice.maximum, lattice.cutoff)) {
      let column = getCellColumn(lattice, candidate.x);
      let row = getCellRow(lattice, candidate.y);
      let firstColumn = max(column, 2u) - 2u;
      let lastColumn = min(column + 2u, COLUMNS - 1u);
      let firstRow = max(row, 2u) - 2u;
      let lastRow = min(row + 2u, ROWS - 1u);
      for (var rowOffset = 0u; rowOffset < 5u; rowOffset++) {
        let cellRow = firstRow + rowOffset;
        if (cellRow > lastRow) { break; }
        for (var columnOffset = 0u; columnOffset < 5u; columnOffset++) {
          let cellColumn = firstColumn + columnOffset;
          if (cellColumn > lastColumn) { break; }
          let cell = cellRow * COLUMNS + cellColumn;
          let begin = cellOffsets[cellOffsetsOffset + cell];
          let end = cellOffsets[cellOffsetsOffset + cell + 1u];
          // A cell's population is bounded by the input demand row limit. Lanes cooperate on
          // dense cells without insertion-sorting or repeatedly shifting any result.
          for (var item = begin + localInvocationIndex; item < end; item += WORKGROUP_SIZE) {
            let demandRow = indexedRows[indexedRowsOffset + item];
            let demand = vec2f(demands[demandsOffset + 2u * demandRow],
              demands[demandsOffset + 2u * demandRow + 1u]);
            if (isWithinFacilityCutoff(candidate, demand, lattice.cutoff)) {
              ${e}
            }
          }
        }
      }
    }
  }
`}function J(e,t){return{name:e,view:t,type:t.format===`uint32`?`u32`:`f32`,access:`read`}}function Y(e,t,n=!1){return{...J(e,t),...n?{type:`atomic<u32>`}:{},access:`read_write`}}var de=`allocationStatus[allocationStatusOffset + ${C.invalidCount}u] != 0u`,fe=`
const NONE: u32 = 0xffffffffu;
const UNREACHABLE_BITS: u32 = 0x7f800000u;
fn getUnreachableCost() -> f32 {
  var bits = UNREACHABLE_BITS;
  return bitcast<f32>(bits);
}
fn isReachable(cost: f32) -> bool {
  return (bitcast<u32>(cost) & 0x7fffffffu) < UNREACHABLE_BITS;
}
`;function pe(e,i,o){let{output:s,demandWeights:c,demandPositions:l,candidatePositions:u,parameters:d}=o,{coverage:f}=s,p=u.length,m=l.length,h=f.demandRows.length,g=(t,n)=>a(e,`${i}-${t}`,`uint32`,n),_=(t,n)=>a(e,`${i}-${t}`,`float32`,n),v=a(e,`${i}-unit-demand`,`float32x2`,m),y=g(`invalid-rows`,m+p),b=g(`invalid-row-count`,1),x=_(`usable-demand-weights`,m),S=g(`allocation-status`,C.length),w=g(`coverage-counts`,p),k=g(`coverage-starts`,p),j=g(`coverage-total`,1),M=g(`coverage-cursors`,p),N=g(`emitted-demands`,h),P=g(`edge-facilities`,h),F=g(`sorted-demands`,h),I=g(`facilities-by-demand`,h),L=g(`sorted-facilities`,h),R=g(`demand-offsets`,m+1),te=_(`demand-costs`,h),ne=ue(o.gridSize),z=[{name:`candidates`,view:u,type:`f32`,access:`read`},{name:`demands`,view:l,type:`f32`,access:`read`}],ie=t(e,{id:`${i}-map-demand-grid-and-count-invalid`,operation:B,variant:`map-demand-grid-and-count-invalid`,invocationCount:m+p,bindings:[...z,J(`parameters`,d),J(`demandWeights`,c),{name:`unitDemand`,view:v,type:`f32`,access:`read_write`},Y(`usableWeights`,x),Y(`invalidRows`,y)],declarations:ne,body:`let lattice = readLattice();
  var bad = 0u;
  if (index < ${m}u) {
    let demand = vec2f(demands[demandsOffset + 2u * index], demands[demandsOffset + 2u * index + 1u]);
    let positionValid = isFinitePoint(demand) &&
      (!lattice.boundsValid || (all(demand >= lattice.minimum) && all(demand <= lattice.maximum)));
    let weight = demandWeights[demandWeightsOffset + index];
    let weightBits = bitcast<u32>(weight);
    let weightValid = (weightBits & 0x7fffffffu) <=
      bitcast<u32>(${r(re)}) &&
      (weightBits <= 0x7fffffffu || weightBits == 0x80000000u);
    bad = select(1u, 0u, positionValid) + select(1u, 0u, weightValid);
    var unit = vec2f(-1.0);
    if (positionValid && lattice.valid) {
      unit = getGridUnitPosition(lattice, demand.x, demand.y);
    }
    unitDemand[unitDemandOffset + 2u * index] = unit.x;
    unitDemand[unitDemandOffset + 2u * index + 1u] = unit.y;
    usableWeights[usableWeightsOffset + index] = select(0.0, weight, weightValid);
  } else {
    let row = index - ${m}u;
    let candidate = vec2f(candidates[candidatesOffset + 2u * row], candidates[candidatesOffset + 2u * row + 1u]);
    bad = select(1u, 0u, isFinitePoint(candidate));
  }
  invalidRows[invalidRowsOffset + index] = bad;`}),V=O(e,{id:`${i}-grid`,positions:v,gridSize:o.gridSize,rowCount:m}),H=[...z,J(`parameters`,d),J(`cellOffsets`,V.cellOffsets),J(`indexedRows`,V.sortedRows)],U=`${ne}
${le}
const FACILITY_COUNT: u32 = ${p}u;
const WORKGROUP_SIZE: u32 = 64u;`,W={invocationCount:p*64,workgroupSize:64,guardIndex:!1},ae=(t,r,a)=>n(e,{id:`${i}-${t}`,operation:B,view:r,type:`u32`,value:a}),G=[ie,...V.nodes,...new T({id:`${i}-invalid-rows-sum`,input:y,output:b,operation:`sum`}).getCommandNodes(e),t(e,{id:`${i}-count-edges`,operation:B,variant:`count-edges`,...W,bindings:[...H,Y(`counts`,w)],declarations:`${U}
var<workgroup> countsByLane: array<u32, 64>;`,body:`var count = 0u;
${q(`count += 1u;`)}
  countsByLane[localInvocationIndex] = count;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride != 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      countsByLane[localInvocationIndex] += countsByLane[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && workgroupIndex < FACILITY_COUNT) {
    counts[countsOffset + workgroupIndex] = countsByLane[0];
  }`}),...A(e,{id:`${i}-coverage-scan`,operation:B,counts:w,offsets:k,rowCount:p,total:j}),t(e,{id:`${i}-publish-coverage-offsets`,operation:B,variant:`publish-coverage-offsets`,invocationCount:p+1,bindings:[J(`starts`,k),J(`total`,j),Y(`offsets`,f.offsets),Y(`count`,f.status.count),Y(`requiredCount`,f.status.requiredCount),Y(`overflow`,f.status.overflow)],body:`if (index < ${p}u) {
    offsets[offsetsOffset + index] = min(starts[startsOffset + index], ${h}u);
  } else {
    let required = total[totalOffset];
    let stored = min(required, ${h}u);
    offsets[offsetsOffset + index] = stored;
    count[countOffset] = stored;
    requiredCount[requiredCountOffset] = required;
    overflow[overflowOffset] = select(0u, 1u, required > stored);
  }`}),t(e,{id:`${i}-coverage-status`,operation:B,variant:`coverage-status`,invocationCount:1,bindings:[J(`parameters`,d),J(`invalidRows`,b),J(`overflow`,f.status.overflow),Y(`invalidCount`,s.status.invalidCount),Y(`allocationStatus`,S)],declarations:ne,body:`let invalid = invalidRows[invalidRowsOffset] + select(1u, 0u, readLattice().valid);
  invalidCount[invalidCountOffset] = invalid;
  allocationStatus[allocationStatusOffset + ${C.invalidCount}u] =
    select(0u, 1u, invalid != 0u || overflow[overflowOffset] != 0u);`}),ae(`clear-coverage-cursors`,M,`0u`),ae(`initialize-demand-keys`,N,`${m}u`),t(e,{id:`${i}-emit-edges`,operation:B,variant:`emit-edges`,...W,bindings:[...H,J(`offsets`,f.offsets),Y(`cursors`,M,!0),Y(`emittedDemands`,N)],declarations:U,body:`if (workgroupIndex >= FACILITY_COUNT) { return; }
  let coverageBegin = offsets[offsetsOffset + workgroupIndex];
  let coverageEnd = offsets[offsetsOffset + workgroupIndex + 1u];
  if (coverageBegin == coverageEnd) { return; }
${q(`let slot = atomicAdd(&cursors[cursorsOffset + workgroupIndex], 1u);
  if (slot < coverageEnd - coverageBegin) { emittedDemands[emittedDemandsOffset + coverageBegin + slot] = demandRow; }`)}`}),t(e,{id:`${i}-edge-facility-keys`,operation:B,variant:`edge-facility-keys`,invocationCount:h,bindings:[J(`offsets`,f.offsets),J(`count`,f.status.count),Y(`edgeFacilities`,P)],declarations:D(`offsets`),body:`var facility = ${p}u;
  if (index < count[countOffset]) {
    facility = upperBoundOffsets(1u, ${p+1}u, index) - 1u;
  }
  edgeFacilities[edgeFacilitiesOffset + index] = facility;`}),...new E({id:`${i}-sort-by-demand`,keys:N,values:P,outputKeys:F,outputValues:I,algorithm:`radix`,keyBits:m.toString(2).length}).getCommandNodes(e),ee(e,{id:`${i}-transpose-offsets`,operation:B,segmentCount:m,sortedKeys:F,segmentOffsets:R}),...new E({id:`${i}-sort-by-facility`,keys:I,values:F,outputKeys:L,outputValues:f.demandRows,algorithm:`radix`,keyBits:p.toString(2).length}).getCommandNodes(e)],K=(e,t)=>`getFacilityDistance(
    vec2f(candidates[candidatesOffset + 2u * ${e}],
      candidates[candidatesOffset + 2u * ${e} + 1u]),
    vec2f(demands[demandsOffset + 2u * ${t}],
      demands[demandsOffset + 2u * ${t} + 1u]))`;return G.push(t(e,{id:`${i}-demand-costs`,operation:B,variant:`demand-costs`,invocationCount:h,bindings:[...z,J(`demandKeys`,F),J(`facilityKeys`,I),J(`count`,f.status.count),Y(`costs`,te)],declarations:ce,body:`if (index >= count[countOffset]) { return; }
  let facility = facilityKeys[facilityKeysOffset + index];
  let demand = demandKeys[demandKeysOffset + index];
  costs[costsOffset + index] = ${K(`facility`,`demand`)};`}),t(e,{id:`${i}-publish-coverage-values`,operation:B,variant:`publish-coverage-values`,invocationCount:h,bindings:[...z,J(`demandRows`,f.demandRows),J(`edgeFacilities`,P),J(`demandWeights`,c),J(`count`,f.status.count),Y(`distances`,f.distances),Y(`weights`,f.weights)],declarations:ce,body:`if (index >= count[countOffset]) { return; }
  let facility = edgeFacilities[edgeFacilitiesOffset + index];
  let demand = demandRows[demandRowsOffset + index];
  distances[distancesOffset + index] = ${K(`facility`,`demand`)};
  weights[weightsOffset + index] = demandWeights[demandWeightsOffset + demand];`})),{nodes:G,sparseCosts:{offsets:R,facilities:I,costs:te},edgeFacilities:P,allocationStatus:S,usableDemandWeights:x}}var X=28,Z=X+1;function me(e){let t=[Math.ceil(e/64)];for(;t[t.length-1]>1;)t.push(Math.ceil(t[t.length-1]/64));return t}function he(e){return`
${fe}
${oe}
const WORKGROUP_SIZE: u32 = 64u;
struct FacilityScore { reach: FacilitySum, cost: FacilitySum }

fn addFacilityScore(first: FacilityScore, second: FacilityScore) -> FacilityScore {
  return FacilityScore(addFacilitySum(first.reach, second.reach), addFacilitySum(first.cost, second.cost));
}
fn compareFacilityScore(first: FacilityScore, second: FacilityScore) -> i32 {
  let reach = compareFacilitySum(first.reach, second.reach);
  if (reach != 0) { return reach; }
  return compareFacilitySum(first.cost, second.cost);
}
// Score increases when a row becomes served or its weighted distance falls.
fn accumulateFacilityChange(score: FacilityScore, before: f32, after: f32, weight: f32) -> FacilityScore {
  var result = score;
  if (bitcast<u32>(before) == bitcast<u32>(after) || (bitcast<u32>(weight) & 0x7fffffffu) == 0u) { return result; }
  let servedBefore = isReachable(before);
  let servedAfter = isReachable(after);
  if (servedBefore != servedAfter) {
    let contribution = encodeFacilityMagnitude(weight);
    if (servedAfter) {
      result.reach = addFacilitySum(result.reach, contribution);
    } else {
      result.reach = subtractFacilitySum(result.reach, contribution);
    }
  }
  ${e?`if (servedBefore) {
    result.cost = addFacilitySum(result.cost, encodeFacilityProduct(before, weight));
  }
  if (servedAfter) {
    result.cost = subtractFacilitySum(result.cost, encodeFacilityProduct(after, weight));
  }`:``}
  return result;
}
`}var ge=`
var<workgroup> facilityPartials: array<FacilityScore, 64>;
fn sumFacilityWorkgroup(lane: u32, score: FacilityScore) {
  facilityPartials[lane] = score;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride != 0u; stride /= 2u) {
    if (lane < stride) {
      facilityPartials[lane] = addFacilityScore(facilityPartials[lane], facilityPartials[lane + stride]);
    }
    workgroupBarrier();
  }
}
`;function Q(e,t){return`fn ${t}(base: u32) -> FacilityScore {
  var score: FacilityScore;
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    score.reach[word] = ${e}[${e}Offset + base + word];
    score.cost[word] = ${e}[${e}Offset + base + SUM_WORD_COUNT + word];
  }
  return score;
}`}function $(e,t){return`fn ${t}(base: u32, score: FacilityScore) {
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    ${e}[${e}Offset + base + word] = score.reach[word];
    ${e}[${e}Offset + base + SUM_WORD_COUNT + word] = score.cost[word];
  }
}`}var _e=`
struct FacilityMove { score: FacilityScore, pair: u32 }
var<workgroup> facilityMoves: array<FacilityMove, 64>;
fn selectFacilityMove(lane: u32, proposal: FacilityMove) {
  facilityMoves[lane] = proposal;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride != 0u; stride /= 2u) {
    if (lane < stride) {
      let first = facilityMoves[lane];
      let second = facilityMoves[lane + stride];
      if (second.pair != NONE) {
        let order = compareFacilityScore(second.score, first.score);
        if (first.pair == NONE || order > 0 || (order == 0 && second.pair < first.pair)) {
          facilityMoves[lane] = second;
        }
      }
    }
    workgroupBarrier();
  }
}
`,ve=1024;function ye(e){return Math.ceil(e/ve)}function be(e,n,r,i){let o=ye(r),s=o>1?a(e,`${n}-partials`,`uint32`,X*i*o):void 0,c={operation:B,workgroupSize:64,guardIndex:!1};return n=>{let a=[t(e,{...c,id:n.id,variant:`facility-demand-score-tiles`,invocationCount:i*o*64,...n.dispatch?.tiles,bindings:[...n.bindings,Y(`scoreOutput`,s??n.output)],declarations:`${n.declarations}
${n.tileDeclarations??``}
${ge}
${$(`scoreOutput`,`storeDemandScore`)}`,body:`let scoreGroup = workgroupIndex / ${o}u;
  var score: FacilityScore;
  if (scoreGroup < ${i}u) {
    let begin = (workgroupIndex % ${o}u) * ${ve}u;
    let end = min(begin + ${ve}u, ${r}u);
    ${n.prepare??``}
    for (var demand = begin + localInvocationIndex; demand < end; demand += WORKGROUP_SIZE) {
      ${n.body}
    }
  }
  sumFacilityWorkgroup(localInvocationIndex, score);
  if (localInvocationIndex == 0u && scoreGroup < ${i}u) {
    storeDemandScore(${X}u * workgroupIndex, facilityPartials[0]);
  }`})];return s&&a.push(t(e,{...c,id:`${n.id}-combine`,variant:`facility-demand-combine-tiles`,invocationCount:i*64,...n.dispatch?.combine,bindings:[J(`scoreInput`,s),Y(`scoreOutput`,n.output)],declarations:`${n.declarations}
${ge}
${Q(`scoreInput`,`loadDemandScore`)}
${$(`scoreOutput`,`storeDemandScore`)}`,body:`var score: FacilityScore;
  if (workgroupIndex < ${i}u) {
    let first = workgroupIndex * ${o}u;
    for (var tile = localInvocationIndex; tile < ${o}u; tile += WORKGROUP_SIZE) {
      score = addFacilityScore(score, loadDemandScore(${X}u * (first + tile)));
    }
  }
  sumFacilityWorkgroup(localInvocationIndex, score);
  if (localInvocationIndex == 0u && workgroupIndex < ${i}u) {
    storeDemandScore(${X}u * workgroupIndex, facilityPartials[0]);
  }`})),a}}function xe(e,r){let{id:i,props:o,coverage:s,start:c,startCount:l,selected:u,nearest:d}=r,{allocationStatus:f,sparseCosts:p}=s,{offsets:m,demandRows:h,distances:g,weights:_}=o.output.coverage,v=o.candidatePositions.length,y=o.demandPositions.length,b=`${he(o.objective===`p-median`)}
const SCORE_WORDS: u32 = ${X}u;
const RECORD_WORDS: u32 = ${Z}u;`,x=[v,...me(v)],C=x.map((t,n)=>a(e,`${i}-greedy-scores-${n}`,`uint32`,Z*t)),T=C[C.length-1],E=a(e,`${i}-chosen`,`uint32`,1),D=[n(e,{id:`${i}-clear-selection`,operation:B,view:u,type:`u32`,value:`0u`}),n(e,{id:`${i}-clear-nearest`,operation:B,view:d,type:`u32`,value:`0x7f800000u`})];for(let n=0;n<o.maximumFacilityCount;n++){let r=`${i}-greedy-${n}`;if(n===0&&c>0){let n=Math.floor((c-1)*v/(l-1));D.push(t(e,{id:`${r}-force-first`,operation:B,variant:`force-first`,invocationCount:1,bindings:[J(`seed`,o.seed),J(`allocationStatus`,f),Y(`chosen`,E),Y(`selected`,u)],declarations:fe,body:`chosen[chosenOffset] = NONE;
  if (${de}) { return; }
  let facility = (seed[seedOffset] % ${v}u + ${n}u) % ${v}u;
  selected[selectedOffset + facility] = 1u;
  chosen[chosenOffset] = facility;`}))}else{D.push(t(e,{id:`${r}-score-candidates`,operation:B,variant:`greedy-score-candidates`,invocationCount:v*64,workgroupSize:64,guardIndex:!1,bindings:[J(`offsets`,m),J(`demandRows`,h),J(`distances`,g),J(`weights`,_),J(`nearest`,d),J(`selected`,u),J(`allocationStatus`,f),Y(`scores`,C[0])],declarations:`${b}
${ge}
${$(`scores`,`storeGreedyScore`)}`,body:`let candidate = workgroupIndex;
  var score: FacilityScore;
  var choice = NONE;
  if (candidate < ${v}u && selected[selectedOffset + candidate] == 0u &&
      !(${de})) {
    choice = candidate;
    let begin = offsets[offsetsOffset + candidate];
    let end = offsets[offsetsOffset + candidate + 1u];
    for (var edge = begin + localInvocationIndex; edge < end; edge += WORKGROUP_SIZE) {
      let demand = demandRows[demandRowsOffset + edge];
      let before = nearest[nearestOffset + demand];
      let after = min(before, bitcast<u32>(distances[distancesOffset + edge]));
      score = accumulateFacilityChange(score, bitcast<f32>(before), bitcast<f32>(after),
        weights[weightsOffset + edge]);
    }
  }
  sumFacilityWorkgroup(localInvocationIndex, score);
  if (localInvocationIndex == 0u && candidate < ${v}u) {
    let base = RECORD_WORDS * candidate;
    storeGreedyScore(base, facilityPartials[0]);
    scores[scoresOffset + base + SCORE_WORDS] = choice;
  }`}));for(let n=1;n<C.length;n++)D.push(t(e,{id:`${r}-reduce-candidates-${n}`,operation:B,variant:`greedy-reduce-candidates`,invocationCount:x[n]*64,workgroupSize:64,guardIndex:!1,bindings:[J(`inputScores`,C[n-1]),Y(`scores`,C[n])],declarations:`${b}
${_e}
${Q(`inputScores`,`loadGreedyScore`)}
${$(`scores`,`storeGreedyScore`)}`,body:`var proposal: FacilityMove;
  proposal.pair = NONE;
  if (index < ${x[n-1]}u) {
    let base = RECORD_WORDS * index;
    proposal = FacilityMove(loadGreedyScore(base), inputScores[inputScoresOffset + base + SCORE_WORDS]);
  }
  selectFacilityMove(localInvocationIndex, proposal);
  if (localInvocationIndex == 0u && workgroupIndex < ${x[n]}u) {
    let base = RECORD_WORDS * workgroupIndex;
    let best = facilityMoves[0];
    storeGreedyScore(base, best.score);
    scores[scoresOffset + base + SCORE_WORDS] = best.pair;
  }`}));D.push(t(e,{id:`${r}-select`,operation:B,variant:`greedy-select`,invocationCount:1,bindings:[J(`winner`,T),Y(`chosen`,E),Y(`selected`,u)],declarations:fe,body:`let facility = winner[winnerOffset + ${X}u];
  chosen[chosenOffset] = facility;
  if (facility != NONE) { selected[selectedOffset + facility] = 1u; }`}))}n+1<o.maximumFacilityCount&&D.push(t(e,{id:`${r}-update-nearest`,operation:B,variant:`greedy-update-nearest`,invocationCount:y,bindings:[...w(p),J(`chosen`,E),Y(`nearest`,d)],declarations:`${fe}\n${S}`,body:`let facility = chosen[chosenOffset];
  if (facility == NONE) { return; }
  let cost = bitcast<u32>(getSparseRowCost(index, facility));
  nearest[nearestOffset + index] = min(nearest[nearestOffset + index], cost);`}))}return D}var Se=2048;function Ce(e,t){return Math.min(e,t)>Se?Math.ceil(t/Se):0}function we(n,r){let{id:i,props:o,coverage:s,selected:c,swapState:l,maximumIterations:u}=r,{allocationStatus:d,sparseCosts:f,usableDemandWeights:p,edgeFacilities:m}=s,{offsets:h,demandRows:g,distances:_}=o.output.coverage,v=o.candidatePositions.length,y=o.demandPositions.length,x=o.maximumFacilityCount,C=x*v,T=me(C),E=ye(y),D=Ce(y,g.length),O=2*D*x,k=(e,t)=>a(n,`${i}-${e}`,`uint32`,t),A=k(`selected-list`,x),ee=k(`slot-of-facility`,v),j=k(`demand-state`,3*y),M=k(`pair-partials`,X*(x+O)),N=be(n,`${i}-removal`,y,x),P=be(n,`${i}-verification`,y,1),F=T.map((e,t)=>k(`swap-block-scores-${t}`,Z*e)),I=F[F.length-1],L=k(`verified-score`,X),R=T.map(e=>[e*64,64]),[te,ne,z,re,ie,V,H]=[1,2,3,4,5,6,7],U=e(n,{id:`${i}-swap-dispatch`,operation:B,shapes:[[1],[y],[x*E*64,64],[x*64,64],[E*64,64],[64,64],[Math.max(1,O)*64,64],...R]}),W=b(n,{id:i,facilityCount:v,slots:x,selected:c,status:d,swapState:l,swapDispatch:U.view,selectedList:A,slotOfFacility:ee}),ae=`const FACILITY_COUNT: u32 = ${v}u;
const OPEN_COUNT: u32 = ${x}u;
const PAIR_COUNT: u32 = ${C}u;
const SCORE_WORDS: u32 = ${X}u;
const RECORD_WORDS: u32 = ${Z}u;`,G=`${ae}\n${he(o.objective===`p-median`)}`,K=[J(`demandState`,j),J(`weights`,p)],oe=`fn getRemainingCost(base: u32, removed: u32) -> f32 {
  return bitcast<f32>(select(demandState[base], demandState[base + 1u],
    demandState[base + 2u] == removed));
}`,se=[...K,J(`offsets`,h),J(`demandRows`,g),J(`distances`,_),J(`selected`,c)],ce=`const EDGE_TILE_SIZE: u32 = ${Se}u;
const EDGE_TILE_COUNT: u32 = ${D}u;
fn getEdgePartialBase(removal: u32, tile: u32, side: u32) -> u32 {
  return SCORE_WORDS * (OPEN_COUNT + 2u * (removal * EDGE_TILE_COUNT + tile) + side);
}`,le=`${oe}
fn accumulateSwapEdge(score: FacilityScore, edge: u32, removal: u32) -> FacilityScore {
  let demand = demandRows[demandRowsOffset + edge];
  let before = getRemainingCost(demandStateOffset + 3u * demand, removal);
  let after = bitcast<f32>(min(bitcast<u32>(before), bitcast<u32>(distances[distancesOffset + edge])));
  return accumulateFacilityChange(score, before, after, weights[weightsOffset + demand]);
}`,ue=`selectFacilityMove(localInvocationIndex, proposal);
  if (localInvocationIndex == 0u && workgroupIndex < BLOCK_COUNT) {
    let choice = facilityMoves[0];
    let outputBase = RECORD_WORDS * workgroupIndex;
    storeFacilityMove(outputBase, choice.score);
    blockOutput[blockOutputOffset + outputBase + SCORE_WORDS] = choice.pair;
  }`,q=[t(n,{id:`${i}-arm-swaps`,operation:B,variant:`arm-swaps`,invocationCount:1,bindings:[J(`allocationStatus`,d),Y(`swapState`,l),U.binding],body:`swapState[swapStateOffset] = 0u;
  swapState[swapStateOffset + 1u] = 0u;
  if (${de}) {
    ${U.disarmWGSL}
  } else {
    ${U.armWGSL}
  }`})];for(let e=0;e<u;e++){let r=`${i}-swap-${e}`;q.push(...W(e),t(n,{id:`${r}-prepare-demand`,operation:B,variant:`swap-prepare-demand`,invocationCount:y,...U.getGate(te),bindings:[...w(f),J(`selectedList`,A),Y(`demandState`,j)],declarations:`${ae}\n${fe}\n${S}`,body:`var first = UNREACHABLE_BITS;
  var second = UNREACHABLE_BITS;
  var slot = NONE;
  for (var openSlot = 0u; openSlot < OPEN_COUNT; openSlot++) {
    let facility = selectedList[selectedListOffset + openSlot];
    let distance = bitcast<u32>(getSparseRowCost(index, facility));
    if (distance < first) {
      second = first;
      first = distance;
      slot = openSlot;
    } else if (distance < second) {
      second = distance;
    }
  }
  let base = demandStateOffset + 3u * index;
  demandState[base] = first;
  demandState[base + 1u] = second;
  demandState[base + 2u] = slot;`}),...N({id:`${r}-removal-scores`,bindings:K,output:M,declarations:G,dispatch:{tiles:U.getGate(ne),combine:U.getGate(z)},body:`let base = demandStateOffset + 3u * demand;
    if (demandState[base + 2u] == scoreGroup) {
      score = accumulateFacilityChange(score, bitcast<f32>(demandState[base]),
        bitcast<f32>(demandState[base + 1u]), weights[weightsOffset + demand]);
    }`})),D>0&&q.push(t(n,{id:`${r}-long-row-tiles`,operation:B,variant:`swap-long-row-tiles`,invocationCount:O*64,workgroupSize:64,guardIndex:!1,...U.getGate(V),bindings:[...se,J(`edgeFacilities`,m),Y(`pairPartials`,M)],declarations:`${G}
${ce}
${le}
${ge}
${$(`pairPartials`,`storeEdgePartial`)}`,body:`let removal = workgroupIndex / (2u * EDGE_TILE_COUNT);
  let tile = (workgroupIndex / 2u) % EDGE_TILE_COUNT;
  let side = workgroupIndex % 2u;
  var activeTile = false;
  var score: FacilityScore;
  if (removal < OPEN_COUNT) {
    let first = tile * EDGE_TILE_SIZE;
    let last = min(first + EDGE_TILE_SIZE, ${g.length}u) - 1u;
    let firstCandidate = edgeFacilities[edgeFacilitiesOffset + first];
    let candidate = edgeFacilities[edgeFacilitiesOffset + select(first, last, side != 0u)];
    if (candidate < FACILITY_COUNT && (side == 0u || firstCandidate != candidate) &&
        selected[selectedOffset + candidate] == 0u) {
      let begin = offsets[offsetsOffset + candidate];
      let end = offsets[offsetsOffset + candidate + 1u];
      activeTile = end - begin > EDGE_TILE_SIZE;
      if (activeTile) {
        let tileEnd = min(end, last + 1u);
        for (var edge = max(begin, first) + localInvocationIndex; edge < tileEnd; edge += WORKGROUP_SIZE) {
          score = accumulateSwapEdge(score, edge, removal);
        }
      }
    }
  }
  sumFacilityWorkgroup(localInvocationIndex, score);
  if (localInvocationIndex == 0u && activeTile) {
    storeEdgePartial(getEdgePartialBase(removal, tile, side), facilityPartials[0]);
  }`})),q.push(t(n,{id:`${r}-score-pairs`,operation:B,variant:`swap-score-pairs`,invocationCount:R[0][0],workgroupSize:64,guardIndex:!1,...U.getGate(H),bindings:[...se,J(`pairPartials`,M),Y(`blockOutput`,F[0])],declarations:`${G}
${_e}
const BLOCK_COUNT: u32 = ${T[0]}u;
${ce}
${le}
${Q(`pairPartials`,`loadPairPartial`)}
${$(`blockOutput`,`storeFacilityMove`)}`,body:`var proposal: FacilityMove;
  proposal.pair = NONE;
  if (index < PAIR_COUNT) {
    let removal = index / FACILITY_COUNT;
    let candidate = index % FACILITY_COUNT;
    if (selected[selectedOffset + candidate] == 0u) {
      var score = loadPairPartial(SCORE_WORDS * removal);
      let begin = offsets[offsetsOffset + candidate];
      let end = offsets[offsetsOffset + candidate + 1u];
      ${D>0?`if (end - begin > EDGE_TILE_SIZE) {
        let firstTile = begin / EDGE_TILE_SIZE;
        let lastTile = (end - 1u) / EDGE_TILE_SIZE;
        // A row that starts inside the first tile occupies its right endpoint. All later
        // tiles start inside this row and read the left partial.
        for (var tile = firstTile; tile <= lastTile; tile++) {
          let side = u32(tile == firstTile && begin % EDGE_TILE_SIZE != 0u);
          score = addFacilityScore(score, loadPairPartial(getEdgePartialBase(removal, tile, side)));
        }
      } else`:``} {
        for (var edge = begin; edge < end; edge++) {
          score = accumulateSwapEdge(score, edge, removal);
        }
      }
      var zero: FacilityScore;
      if (compareFacilityScore(score, zero) > 0) { proposal = FacilityMove(score, index); }
    }
  }
  ${ue}`}));for(let e=1;e<T.length;e++)q.push(t(n,{id:`${r}-reduce-moves-${e}`,operation:B,variant:`swap-reduce-moves`,invocationCount:R[e][0],workgroupSize:64,guardIndex:!1,...U.getGate(H+e),bindings:[J(`blockInput`,F[e-1]),Y(`blockOutput`,F[e])],declarations:`${G}\n${_e}
const INPUT_COUNT: u32 = ${T[e-1]}u;
const BLOCK_COUNT: u32 = ${T[e]}u;
${Q(`blockInput`,`loadFacilityMove`)}
${$(`blockOutput`,`storeFacilityMove`)}`,body:`var proposal: FacilityMove;
  proposal.pair = NONE;
  if (index < INPUT_COUNT) {
    let base = RECORD_WORDS * index;
    proposal = FacilityMove(loadFacilityMove(base), blockInput[blockInputOffset + base + SCORE_WORDS]);
  }
  ${ue}`}));q.push(...P({id:`${r}-verify-changed-rows`,bindings:[...K,...w(f),J(`winner`,I)],output:L,declarations:G,tileDeclarations:`${S}
${oe}`,dispatch:{tiles:U.getGate(re),combine:U.getGate(ie)},prepare:`let pair = winner[winnerOffset + SCORE_WORDS];`,body:`if (pair != NONE) {
      let removal = pair / FACILITY_COUNT;
      let candidate = pair % FACILITY_COUNT;
      let base = demandStateOffset + 3u * demand;
      let before = bitcast<f32>(demandState[base]);
      let remaining = bitcast<u32>(getRemainingCost(base, removal));
      let addition = bitcast<u32>(getSparseRowCost(demand, candidate));
      let after = bitcast<f32>(min(remaining, addition));
      score = accumulateFacilityChange(score, before, after, weights[weightsOffset + demand]);
    }`}),t(n,{id:`${r}-apply-verified-move`,operation:B,variant:`swap-apply-verified-move`,invocationCount:1,bindings:[J(`winner`,I),J(`verified`,L),J(`selectedList`,A),Y(`selected`,c),Y(`swapState`,l),U.binding],declarations:`${G}
${Q(`winner`,`loadWinningScore`)}
${Q(`verified`,`loadVerifiedScore`)}`,body:`if (swapState[swapStateOffset] != 0u || dispatch[dispatchOffset] == 0u) { return; }
  let pair = winner[winnerOffset + SCORE_WORDS];
  if (pair == NONE) {
    swapState[swapStateOffset] = 1u;
    ${U.disarmWGSL}
    return;
  }
  let verified = loadVerifiedScore(0u);
  var zero: FacilityScore;
  if (compareFacilityScore(verified, zero) <= 0 ||
      compareFacilityScore(verified, loadWinningScore(0u)) != 0) {
    swapState[swapStateOffset] = 2u;
    ${U.disarmWGSL}
    return;
  }
  let removal = selectedList[selectedListOffset + pair / FACILITY_COUNT];
  selected[selectedOffset + removal] = 0u;
  selected[selectedOffset + pair % FACILITY_COUNT] = 1u;
  swapState[swapStateOffset + 1u] += 1u;`}))}return q}function Te(e,r){let{id:i,props:o,coverage:s,maximumIterations:c,startCount:l}=r,{allocationStatus:u,edgeFacilities:d,usableDemandWeights:f}=s,{output:p,maximumFacilityCount:m,objective:h}=o,{demandRows:g,distances:_,status:v}=p.coverage,y=o.candidatePositions.length,b=o.demandPositions.length,x=g.length,S=h===`p-median`,C=m<y,w=C&&c>0,T=(t,n)=>a(e,`${i}-${t}`,`uint32`,n),E=T(`start-selection`,y),D=T(`nearest`,b),O=be(e,`${i}-start-score`,b,1),k=T(`swap-state`,2),A=T(`start-score`,X),ee=T(`best-score`,X),j=T(`summary`,4),M=T(`replace-winner`,1),P=(t,r,i)=>n(e,{id:t,operation:B,view:r,type:`u32`,value:i}),F=[P(`${i}-clear-summary`,j,`0u`),P(`${i}-clear-selected-facilities`,p.selectedFacilities,`0u`)],I=[J(`count`,v.count),J(`edgeFacilities`,d),J(`demandRows`,g),J(`distances`,_)],L=(n,r)=>[P(`${n}-clear-nearest`,D,`0x7f800000u`),t(e,{id:`${n}-nearest`,operation:B,variant:`nearest-selected-cost`,invocationCount:x,bindings:[...I,J(`selected`,r),Y(`nearest`,D,!0)],body:`if (index >= count[countOffset]) { return; }
  let facility = edgeFacilities[edgeFacilitiesOffset + index];
  if (selected[selectedOffset + facility] != 0u) {
    let demand = demandRows[demandRowsOffset + index];
    atomicMin(&nearest[nearestOffset + demand], bitcast<u32>(distances[distancesOffset + index]));
  }`})],R=w?[J(`swapState`,k)]:[];for(let n=0;n<l;n++){let r=`${i}-start-${n}`;F.push(...xe(e,{id:r,props:o,coverage:s,start:n,startCount:l,selected:E,nearest:D})),w&&F.push(...we(e,{id:r,props:o,coverage:s,swapState:k,selected:E,maximumIterations:c})),F.push(...L(`${r}-evaluation`,E),...O({id:`${r}-exact-score`,bindings:[J(`nearest`,D),J(`demandWeights`,f)],output:A,declarations:he(S),body:`let distance = bitcast<f32>(nearest[nearestOffset + demand]);
    score = accumulateFacilityChange(score, getUnreachableCost(), distance, demandWeights[demandWeightsOffset + demand]);`}),t(e,{id:`${r}-compare`,operation:B,variant:`compare-start`,invocationCount:1,bindings:[J(`allocationStatus`,u),...R,Y(`summary`,j),Y(`replaceWinner`,M),J(`startScore`,A),Y(`bestScore`,ee)],declarations:`${he(S)}
${Q(`startScore`,`loadStartScore`)}
${Q(`bestScore`,`loadBestScore`)}
${$(`bestScore`,`storeBestScore`)}`,body:`replaceWinner[replaceWinnerOffset] = 0u;
  if (${de}) { return; }
  let score = loadStartScore(0u);
  if (summary[summaryOffset] == 0u || compareFacilityScore(score, loadBestScore(0u)) > 0) {
    storeBestScore(0u, score);
    summary[summaryOffset] = 1u;
    replaceWinner[replaceWinnerOffset] = 1u;
  }
  summary[summaryOffset + 1u] += ${w?`swapState[swapStateOffset + 1u]`:`0u`};
  summary[summaryOffset + 2u] |= ${w?`select(0u, 1u, swapState[swapStateOffset] != 1u)`:C?`1u`:`0u`};
  summary[summaryOffset + 3u] |= ${w?`select(0u, 1u, swapState[swapStateOffset] == 0u)`:C?`1u`:`0u`};`}),t(e,{id:`${r}-save-winner`,operation:B,variant:`save-winner`,invocationCount:y,bindings:[J(`replaceWinner`,M),J(`selected`,E),Y(`selectedFacilities`,p.selectedFacilities)],body:`if (replaceWinner[replaceWinnerOffset] != 0u) {
    selectedFacilities[selectedFacilitiesOffset + index] = selected[selectedOffset + index];
  }`}))}return F.push(...L(`${i}-winning`,p.selectedFacilities),P(`${i}-clear-assignment`,p.assignments,`0xffffffffu`),t(e,{id:`${i}-assign-demand`,operation:B,variant:`assign-nearest-selected`,invocationCount:x,bindings:[...I,J(`selected`,p.selectedFacilities),J(`nearest`,D),Y(`assignments`,p.assignments,!0)],body:`if (index >= count[countOffset]) { return; }
  let facility = edgeFacilities[edgeFacilitiesOffset + index];
  let demand = demandRows[demandRowsOffset + index];
  let distance = bitcast<u32>(distances[distancesOffset + index]);
  if (selected[selectedOffset + facility] != 0u && distance == nearest[nearestOffset + demand]) {
    atomicMin(&assignments[assignmentsOffset + demand], facility);
  }`}),t(e,{id:`${i}-publish-costs`,operation:B,variant:`publish-assigned-costs`,invocationCount:b,bindings:[J(`nearest`,D),Y(`assignedCosts`,p.assignedCosts)],body:`assignedCosts[assignedCostsOffset + index] = bitcast<f32>(nearest[nearestOffset + index]);`}),t(e,{id:`${i}-publish-objective`,operation:B,variant:`publish-objective`,invocationCount:1,bindings:[J(`summary`,j),J(`bestScore`,ee),Y(`objective`,p.objective),Y(`coveredWeight`,p.coveredWeight)],declarations:`${N}
${he(S)}
${se}
${Q(`bestScore`,`loadBestScore`)}`,body:`var reach = getNaN();
  var value = getNaN();
  if (summary[summaryOffset] != 0u) {
    ${S?`var zero: FacilitySum;`:``}
    let score = loadBestScore(0u);
    reach = bitcast<f32>(roundFacilityMagnitude(score.reach));
    value = ${S?`bitcast<f32>(roundFacilityMagnitude(subtractFacilitySum(zero, score.cost)))`:`reach`};
  }
  objective[objectiveOffset] = value;
  coveredWeight[coveredWeightOffset] = reach;`}),t(e,{id:`${i}-publish-search-status`,operation:B,variant:`publish-search-status`,invocationCount:1,bindings:[J(`summary`,j),Y(`complete`,p.status.complete),Y(`approximation`,p.status.approximation),Y(`iterationCount`,p.status.iterationCount),Y(`converged`,p.status.converged),Y(`iterationLimitReached`,p.status.iterationLimitReached)],body:`let completeSolution = summary[summaryOffset];
  let unproven = summary[summaryOffset + 2u];
  complete[completeOffset] = completeSolution;
  approximation[approximationOffset] = completeSolution;
  iterationCount[iterationCountOffset] = summary[summaryOffset + 1u];
  converged[convergedOffset] = select(0u, completeSolution, unproven == 0u);
  iterationLimitReached[iterationLimitReachedOffset] = completeSolution & summary[summaryOffset + 3u];`})),F}var Ee=[`count`,`requiredCount`,`overflow`],De=[`complete`,`invalidCount`,`approximation`,`iterationCount`,`converged`,`iterationLimitReached`],Oe=24;function ke(e){let{output:t}=e;return{inputs:{candidatePositions:e.candidatePositions,demandPositions:e.demandPositions,demandWeights:e.demandWeights,parameters:e.parameters,seed:e.seed},outputs:{"output.coverage.offsets":t.coverage.offsets,"output.coverage.demandRows":t.coverage.demandRows,"output.coverage.distances":t.coverage.distances,"output.coverage.weights":t.coverage.weights,"output.coverage.status.count":t.coverage.status.count,"output.coverage.status.requiredCount":t.coverage.status.requiredCount,"output.coverage.status.overflow":t.coverage.status.overflow,"output.selectedFacilities":t.selectedFacilities,"output.assignments":t.assignments,"output.assignedCosts":t.assignedCosts,"output.objective":t.objective,"output.coveredWeight":t.coveredWeight,"output.status.complete":t.status.complete,"output.status.invalidCount":t.status.invalidCount,"output.status.approximation":t.status.approximation,"output.status.iterationCount":t.status.iterationCount,"output.status.converged":t.status.converged,"output.status.iterationLimitReached":t.status.iterationLimitReached}}}var Ae=class{id;props;maximumIterations;startCount;estimatedCommandNodeCount;constructor(e){let t=s(e,[`id`,`candidatePositions`,`demandPositions`,`demandWeights`,`spatialContext`,`parameters`,`gridSize`,`objective`,`maximumFacilityCount`,`maximumIterations`,`startCount`,`seed`,`output`]),n=t.id??`sparse-facility-location`,r=(e,t)=>P(n,typeof t==`object`&&!!t&&!Array.isArray(t),`${e} must be an object`);r(`output`,t.output),P(n,Array.isArray(t.gridSize)&&t.gridSize.length===2,`gridSize must be a two-element [columns, rows] tuple`);let a=s(t.output,[`coverage`,`selectedFacilities`,`assignments`,`assignedCosts`,`objective`,`coveredWeight`,`status`]);r(`output.coverage`,a.coverage);let c=s(a.coverage,[`offsets`,`demandRows`,`distances`,`weights`,`status`]);r(`output.status`,a.status),r(`output.coverage.status`,c.status),o(n,a.status,De),o(n,c.status,Ee,`output.coverage.status`);let l=Object.freeze({...t,gridSize:Object.freeze([t.gridSize[0],t.gridSize[1]]),spatialContext:i(n,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),output:Object.freeze({...a,coverage:Object.freeze({...c,status:s(c.status,Ee)}),status:s(a.status,De)})});this.id=n,this.props=l,this.maximumIterations=l.maximumIterations??32,this.startCount=l.startCount??1;let{inputs:h,outputs:v}=ke(l);for(let[e,t]of Object.entries(h)){if(e===`seed`&&t===void 0)continue;let r=e.endsWith(`Positions`)?`float32x2`:e===`seed`?`uint32`:`float32`;m(t,[r],`${n} ${e}`,n)}let b=l.candidatePositions.length,S=l.demandPositions.length;p(n,`candidatePositions rows`,b,1,U),p(n,`demandPositions rows`,S,1,U),d(n,`demandWeights`,l.demandWeights,S),d(n,`parameters`,l.parameters,5),p(n,`gridSize columns`,l.gridSize[0],1,W),p(n,`gridSize rows`,l.gridSize[1],1,W),f(n,`gridSize cells`,l.gridSize[0]*l.gridSize[1],W),p(n,`maximumFacilityCount`,l.maximumFacilityCount,1,Math.min(b,64)),p(n,`maximumIterations`,this.maximumIterations,0,x),p(n,`startCount`,this.startCount,1,8),P(n,this.startCount===1||l.seed!==void 0,`seed must be a one-row uint32 view when startCount exceeds 1`),l.seed!==void 0&&d(n,`seed`,l.seed,1),P(n,l.objective===`maximum-coverage`||l.objective===`p-median`,`objective must be maximum-coverage or p-median`);let C=this.maximumIterations>0&&l.maximumFacilityCount<b;C&&f(n,`maximumFacilityCount * candidatePositions rows`,l.maximumFacilityCount*b,G);for(let[e,t]of Object.entries(v)){let r=e.endsWith(`.distances`)||e.endsWith(`.weights`)||e===`output.objective`||e===`output.coveredWeight`||e===`output.assignedCosts`;m(t,[r?`float32`:`uint32`],`${n} ${e}`,n),e.includes(`.status.`)&&d(n,e,t,1)}let w=c.demandRows.length;p(n,`output.coverage.demandRows capacity`,w,1,ae),d(n,`output.coverage.offsets`,c.offsets,b+1),d(n,`output.coverage.weights`,c.weights,w),d(n,`output.coverage.distances`,c.distances,w),d(n,`output.selectedFacilities`,a.selectedFacilities,b),d(n,`output.assignments`,a.assignments,S),d(n,`output.assignedCosts`,a.assignedCosts,S),d(n,`output.objective`,a.objective,1),d(n,`output.coveredWeight`,a.coveredWeight,1),_(n,v,h);let T=new Map;for(let[e,t]of Object.entries(v)){let r=u(t),i=T.get(r);P(n,i===void 0,`${e} must use a distinct output buffer from ${i}`),T.set(r,e)}let E=me(b).length,D=ye(S)>1,O=Ce(S,w)>0,k=C?5+2*Number(D)+Number(O)+me(l.maximumFacilityCount*b).length+2*y(b).length:0;this.estimatedCommandNodeCount=288+this.startCount*(Oe+l.maximumFacilityCount*(4+E)+this.maximumIterations*k),g(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,startCount:r,maximumIterations:i}=this,{inputs:a,outputs:o}=ke(n),s={...a,...o};l(t,e,Object.values(s)),v(e,t,s);let u=n.candidatePositions.length,d=n.demandPositions.length;f(t,`gridSize cells`,n.gridSize[0]*n.gridSize[1],h(e.device));let p=i>0&&n.maximumFacilityCount<u,{limits:m}=e.device;f(t,`workgroup size`,256,m.maxComputeWorkgroupSizeX),f(t,`workgroup invocations`,256,m.maxComputeInvocationsPerWorkgroup),f(t,`storage bindings per shader stage`,8,m.maxStorageBuffersPerShaderStage),f(t,`score workgroup storage bytes`,Z*4*64,m.maxComputeWorkgroupStorageSize);let g=n.gridSize[0]*n.gridSize[1],_=n.output.coverage.demandRows.length,[y]=me(n.maximumFacilityCount*u),b=ye(d),x=2*n.maximumFacilityCount*Ce(d,_),S=Math.max(u,b,p?Math.max(y,x,n.maximumFacilityCount*b):0,Math.ceil(Math.max(_,g+1,d+u)/32));f(t,`dispatch workgroups`,S,m.maxComputeWorkgroupsPerDimension**3);for(let[r,i]of[[`grid cell offsets`,4*(g+1)],[`normalized demand positions`,8*d],[`position and weight diagnostics`,4*(d+u)],[`coverage sort columns`,4*_],[`demand transpose offsets`,4*(d+1)],[`demand state`,(p?12:4)*d],[`candidate scores`,Z*4*u],[`demand score partials`,b>1?X*4*b*(p?n.maximumFacilityCount:1):0],[`swap removal and edge score partials`,p?X*4*(n.maximumFacilityCount+x):0],[`swap block scores`,p?Z*4*y:0]])c(e.device,t,r,i,`reduce the corresponding row or facility capacity`),f(t,`${r} bytes`,i,m.maxBufferSize);let C=pe(e,t,n),w=[...C.nodes,...Te(e,{id:t,props:n,startCount:r,maximumIterations:i,coverage:C})];return f(t,`actual command node count`,w.length,this.estimatedCommandNodeCount),w}},je=te(z,`cutoffDistance`),Me=[0,6,14,16,18,19,29,31],Ne=[5,6,7,9,10,15,16,21,27,31],Pe=[2,1,1,7,4,6,2,6,5,7],Fe=3,Ie=F({parameters:z,caption:`Large dots mark open sites. Lines connect served demand to its assigned site.`,createInputs({world:e}){let t=Math.min(e.width,2)/36,n=n=>e.width/2+(n-15.5)*t,r=Float32Array.from(Me.flatMap(e=>[n(e),.5]));return{candidates:r,demands:Float32Array.from(Ne.flatMap((e,r)=>{let i=(1.6+r%3*.65)*t;return[n(e-.3),.5-i,n(e+.3),.5+i]})),weights:Float32Array.from(Pe.flatMap(e=>[e/2,e/2])),totalWeight:Pe.reduce((e,t)=>e+t,0),scale:t,index:L(r),activeCandidate:Fe,width:e.width}},build(e,n,r){let i=e.upload(`candidate-positions`,`float32x2`,n.candidates),a=e.upload(`demand-positions`,`float32x2`,n.demands),o=e.upload(`demand-weights`,`float32`,n.weights),s=e.allocate(`parameters`,`float32`,5),c=e.allocate(`selected-facilities`,`uint32`,i.length),l=e.allocate(`assignments`,`uint32`,a.length),u=e.allocate(`covered-weight`,`float32`,1),d=i.length*a.length,f=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new Ae({candidatePositions:i.view,demandPositions:a.view,demandWeights:o.view,parameters:s.view,gridSize:[12,8],objective:`maximum-coverage`,maximumFacilityCount:r.maximumFacilityCount,maximumIterations:4,output:{coverage:{offsets:e.allocate(`coverage-offsets`,`uint32`,i.length+1).view,demandRows:e.allocate(`coverage-demand-rows`,`uint32`,d).view,distances:e.allocate(`coverage-distances`,`float32`,d).view,weights:e.allocate(`coverage-weights`,`float32`,d).view,status:{count:f(`coverage-count`),requiredCount:f(`coverage-required-count`),overflow:f(`coverage-overflow`)}},selectedFacilities:c.view,assignments:l.view,assignedCosts:e.allocate(`assigned-costs`,`float32`,a.length).view,objective:e.allocate(`objective`,`float32`,1).view,coveredWeight:u.view,status:{complete:f(`complete`),invalidCount:f(`invalid-count`),approximation:f(`approximation`),iterationCount:f(`iteration-count`),converged:f(`converged`),iterationLimitReached:f(`iteration-limit-reached`)}}}));let p=ne(e,{id:`selected`,flags:c,count:i.length}),m=e.allocate(`assignment-links`,`float32x4`,a.length);return e.graph.add(t(e.graph,{id:`draw-facility-assignments`,operation:`display-sparse-facility-location`,invocationCount:a.length,bindings:[{name:`demands`,view:a.view,type:`f32`,access:`read`},{name:`candidates`,view:i.view,type:`f32`,access:`read`},{name:`assignments`,view:l.view,type:`u32`,access:`read`},{name:`links`,view:m.view,type:`f32`,access:`read_write`}],body:`
  let facility = assignments[assignmentsOffset + index];
  var segment = vec4f(-10.0);
  if (facility < ${i.length}u) {
    let site = candidatesOffset + 2u * facility;
    let demand = demandsOffset + 2u * index;
    segment = vec4f(demands[demand], demands[demand + 1u], candidates[site], candidates[site + 1u]);
  }
  let slot = linksOffset + 4u * index;
  links[slot] = segment.x;
  links[slot + 1u] = segment.y;
  links[slot + 2u] = segment.z;
  links[slot + 3u] = segment.w;`})),{outputs:{candidates:i,demands:a,assignments:l,assignmentLinks:m,selectedIds:p,coveredWeight:u},update(e){s.write(K({bounds:[0,0,n.width,1],cutoffDistance:e.cutoffDistance*n.scale}))}}},rebuildOn:[`maximumFacilityCount`],interaction:{kind:`reach`,hint:`stretch the cutoff`,rest:({inputs:e,toUnit:t})=>t([e.candidates[6],.5+je.default*e.scale]),resolve(e,{inputs:t,outputs:n,peek:r}){let{candidates:i,index:a,scale:o,totalWeight:s}=t,c=I(a,e.x,e.y,t.activeCandidate,.03);t.activeCandidate=c;let l=[i[c*2],i[c*2+1]],u=a.distanceTo(c,e.x,e.y),d=R(je,u/o),f=r(n.coveredWeight)?.[0],p=f===void 0?``:` · ${Math.round(100*f/s)}% served`;return{values:{cutoffDistance:d},glyphs:[{shape:`ring`,at:l,radius:d*o,dashed:!0}],readout:`cutoffDistance ${d}${p}`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,context:!0,positions:e.demands,radius:5},{layer:`dots`,context:!0,positions:e.candidates,radius:3.5},{layer:`lines`,segments:e.assignmentLinks,radius:3.5,color:[...t.ink,.48]},{layer:`dots`,positions:e.demands,values:e.assignments,radius:9,fade:!0},{layer:`dots`,positions:e.candidates,values:e.selectedIds,radius:14,fade:!0}]});export{Ie as default};