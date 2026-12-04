import{b as e}from"./spatial-context-DmS4L1rK.js";import{C as t,I as n,N as r,_ as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,n as u}from"./construction-snapshot-DoJVhTks.js";import{a as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as f}from"./gpu-reduction-3lRYdrui.js";import{r as p}from"./analysis-validation-error-CvcPbFHS.js";import{n as m,t as h}from"./point-neighbor-grid-index-VRPoS6gn.js";import{p as g,r as _}from"./wgsl-common-BKrfDSni.js";import{d as ee,o as v,s as y,u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./addition-rounding-error-wgsl-JFCqC7qh.js";var S=131072,C=131072,w=`GPUPointLabelPlacement`,T=2**60,E=2**-60,D=.25;function te({gridOrigin:e=[0,0],cellSize:t,gap:n=0,refinementStep:r=0}){let i=w;return c(i,`gridOrigin[0]`,e[0],-T,T),c(i,`gridOrigin[1]`,e[1],-T,T),c(i,`cellSize`,t,E,T),c(i,`gap`,n,0,Math.fround(t)),c(i,`refinementStep`,r,0,D),new Float32Array([e[0],e[1],t,n,r])}function ne(e,t,n,r){return`
const LABEL_COUNT = ${e}u;
const CANDIDATE_COUNT = ${r.length}u;
const FOOTPRINT_EXACT = 0u;
const FOOTPRINT_ROUNDED = 1u;
const FOOTPRINT_UNENCODABLE = 2u;
const OBSTACLE_START = LABEL_COUNT * CANDIDATE_COUNT;
const GRID_SIZE = ${t}u;
const MAXIMUM_CELL_OCCUPANCY = ${n}u;
const POSITIONS = array<u32, CANDIDATE_COUNT>(${r.map(e=>`${e}u`).join(`, `)});
const PENDING = 0x100u;
const PRECISION_LIMITED = 0x200u;
const REJECTED = 8u;
const EXCLUDED = 9u;
const INVALID = 10u;
const NOT_PLACED = 0xffffffffu;
const MAXIMUM_COORDINATE = ${b(T)};
const MINIMUM_CELL_SIZE = ${b(E)};
const MAXIMUM_REFINEMENT_STEP = ${b(D)};

fn placementState(packed: u32) -> u32 { return packed & ~PRECISION_LIMITED; }
fn isPending(packed: u32) -> bool { return (packed & PENDING) != 0u; }
fn candidateBit(slot: u32) -> u32 { return 1u << slot; }
`}var O=`
${g}
struct Lattice {
  origin: vec2f,
  cellSize: f32,
}

fn getLattice() -> Lattice {
  return Lattice(vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]), parameters[parametersOffset + 2u]);
}

fn getGap() -> f32 { return parameters[parametersOffset + 3u]; }
fn getRefinementStep() -> f32 { return parameters[parametersOffset + 4u]; }

fn isUsablePoint(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) && all(abs(point) <= vec2f(MAXIMUM_COORDINATE));
}

fn parametersAreUsable(lattice: Lattice) -> bool {
  return isUsablePoint(lattice.origin) &&
    isFiniteValue(lattice.cellSize) && lattice.cellSize >= MINIMUM_CELL_SIZE && lattice.cellSize <= MAXIMUM_COORDINATE &&
    isFiniteValue(getGap()) && getGap() >= 0.0 && getGap() <= lattice.cellSize &&
    isFiniteValue(getRefinementStep()) && getRefinementStep() >= 0.0 && getRefinementStep() <= MAXIMUM_REFINEMENT_STEP;
}
`,k=`
const COLUMNS = GRID_SIZE;
const ROWS = GRID_SIZE;
// Two overlapping boxes' indexed minima differ by at most one cell side plus float32
// rounding. Both boxes can move by up to a quarter of a cell during refinement. A
// two-cell halo covers that 1.5-cell bound plus rounding at the supported grid scale.
const CELL_HALO = 2u;

fn getCellCoordinate(value: f32, origin: f32, cellSize: f32) -> u32 {
  return u32(clamp(floor((value - origin) / cellSize), 0.0, f32(GRID_SIZE - 1u)));
}
fn getCellColumn(lattice: Lattice, coordinate: f32) -> u32 {
  return getCellCoordinate(coordinate, lattice.origin.x, lattice.cellSize);
}
fn getCellRow(lattice: Lattice, coordinate: f32) -> u32 {
  return getCellCoordinate(coordinate, lattice.origin.y, lattice.cellSize);
}
${h}

fn getCellBounds(lattice: Lattice, corner: vec2f) -> vec4u {
  let center = vec2u(getCellColumn(lattice, corner.x), getCellRow(lattice, corner.y));
  return vec4u(max(center, vec2u(CELL_HALO)) - vec2u(CELL_HALO),
    min(center + vec2u(CELL_HALO), vec2u(GRID_SIZE - 1u)));
}

fn boxesOverlap(first: vec4f, second: vec4f) -> bool {
  return all(first.xy < second.zw) && all(second.xy < first.zw);
}
`;function A(e,t){return`
fn ${t}(row: u32) -> vec4f {
  let word = ${e}Offset + row * 4u;
  return vec4f(${e}[word], ${e}[word + 1u], ${e}[word + 2u], ${e}[word + 3u]);
}
`}function j(e,t){return`
fn ${t}(row: u32, box: vec4f) {
  let word = ${e}Offset + row * 4u;
  ${e}[word] = box.x;
  ${e}[word + 1u] = box.y;
  ${e}[word + 2u] = box.z;
  ${e}[word + 3u] = box.w;
}
`}var re=`
fn storeIndexPosition(row: u32, indexable: bool, box: vec4f, lattice: Lattice) {
  var position = vec2f(-1.0);
  if (indexable) { position = getGridUnitPosition(lattice, box.x, box.y); }
  let word = gridPositionsOffset + row * 2u;
  gridPositions[word] = position.x;
  gridPositions[word + 1u] = position.y;
}
`,ie=`
fn getAnchor(row: u32) -> vec2f {
  let word = anchorsOffset + row * 2u;
  return vec2f(anchors[word], anchors[word + 1u]);
}
`,M=`
${x}
fn isNormalOrZero(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  return magnitude == 0u || magnitude >= 0x00800000u;
}

fn spanFitsCell(minimum: f32, maximum: f32, cellSize: f32) -> bool {
  let span = maximum - minimum;
  if (span != cellSize) { return span < cellSize; }
  // At the limit the subtraction may have rounded down. If one endpoint accounts
  // for the entire rounded span, the other gives the error even below 2^-103.
  if (span == maximum) { return minimum >= 0.0; }
  if (span == -minimum) { return maximum <= 0.0; }
  return getAdditionRoundingError(maximum, -minimum, span) <= 0.0;
}

fn isUsableBox(box: vec4f, lattice: Lattice) -> bool {
  return isUsablePoint(box.xy) && isUsablePoint(box.zw) &&
    isNormalOrZero(box.x) && isNormalOrZero(box.y) &&
    isNormalOrZero(box.z) && isNormalOrZero(box.w) &&
    all(box.xy < box.zw) && spanFitsCell(box.x, box.z, lattice.cellSize) &&
    spanFitsCell(box.y, box.w, lattice.cellSize);
}

fn canTrackSum(first: f32, second: f32) -> bool {
  let firstMagnitude = bitcast<u32>(first) & 0x7fffffffu;
  let secondMagnitude = bitcast<u32>(second) & 0x7fffffffu;
  if (min(firstMagnitude, secondMagnitude) == 0u) {
    return isNormalOrZero(first) && isNormalOrZero(second);
  }
  // The rounding error may be subnormal below the shared helper's 2^-103 operand cutoff.
  return min(firstMagnitude, secondMagnitude) >= 0x0c000000u;
}

struct FootprintEdge {
  value: f32,
  accuracy: u32,
}

fn outwardSum(first: f32, second: f32, upper: bool) -> FootprintEdge {
  let sum = first + second;
  let error = getAdditionRoundingError(first, second, sum);
  let inwardError = select(-error, error, upper);
  if (inwardError > 0.0) {
    // Tracked, inexact sums are nonzero normal values. Advance one ulp outwards.
    let bits = bitcast<u32>(sum);
    let increment = upper == ((bits & 0x80000000u) == 0u);
    return FootprintEdge(bitcast<f32>(select(bits - 1u, bits + 1u, increment)), FOOTPRINT_ROUNDED);
  }
  return FootprintEdge(sum, select(FOOTPRINT_EXACT, FOOTPRINT_ROUNDED, error != 0.0));
}
`;function ae(e){return`
const VERTICAL_SIGN = ${e}.0;
const DIRECTIONS = array<vec2f, 8>(
  vec2f(1.0, VERTICAL_SIGN), vec2f(1.0, -VERTICAL_SIGN),
  vec2f(-1.0, VERTICAL_SIGN), vec2f(-1.0, -VERTICAL_SIGN),
  vec2f(1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0, VERTICAL_SIGN), vec2f(0.0, -VERTICAL_SIGN)
);
`}var oe=`
struct AxisFootprint {
  minimum: f32,
  maximum: f32,
  accuracy: u32,
}

fn getAxisFootprint(anchor: f32, size: f32, direction: f32, gap: f32) -> AxisFootprint {
  if (!isNormalOrZero(size) || (direction != 0.0 && !isNormalOrZero(gap))) {
    return AxisFootprint(0.0, 0.0, FOOTPRINT_UNENCODABLE);
  }
  // The factor is exactly 0, 0.5 or 1. Guard a half-size that could flush on a device.
  if (direction == 0.0 && (bitcast<u32>(size) & 0x7fffffffu) < 0x01000000u) {
    return AxisFootprint(0.0, 0.0, FOOTPRINT_UNENCODABLE);
  }
  let displacement = direction * gap;
  if (!canTrackSum(anchor, displacement)) { return AxisFootprint(0.0, 0.0, FOOTPRINT_UNENCODABLE); }
  let lowerAnchor = outwardSum(anchor, displacement, false);
  let upperAnchor = outwardSum(anchor, displacement, true);
  let lowerOffset = -(1.0 - direction) * 0.5 * size;
  let upperOffset = (1.0 + direction) * 0.5 * size;
  if (!canTrackSum(lowerAnchor.value, lowerOffset) || !canTrackSum(upperAnchor.value, upperOffset)) {
    return AxisFootprint(0.0, 0.0, FOOTPRINT_UNENCODABLE);
  }
  let minimum = outwardSum(lowerAnchor.value, lowerOffset, false);
  let maximum = outwardSum(upperAnchor.value, upperOffset, true);
  let accuracy = max(max(lowerAnchor.accuracy, upperAnchor.accuracy), max(minimum.accuracy, maximum.accuracy));
  return AxisFootprint(minimum.value, maximum.value, accuracy);
}

struct CandidateFootprint {
  box: vec4f,
  accuracy: u32,
}

fn getCandidateBox(anchor: vec2f, size: vec2f, slot: u32) -> CandidateFootprint {
  let direction = DIRECTIONS[POSITIONS[slot]];
  let gap = getGap();
  let horizontal = getAxisFootprint(anchor.x, size.x, direction.x, gap);
  let vertical = getAxisFootprint(anchor.y, size.y, direction.y, gap);
  return CandidateFootprint(
    vec4f(horizontal.minimum, vertical.minimum, horizontal.maximum, vertical.maximum),
    max(horizontal.accuracy, vertical.accuracy)
  );
}
`,N=`
fn getPriorityKey(row: u32) -> u32 {
  let bits = priorities[prioritiesOffset + row];
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn outranks(first: u32, second: u32) -> bool {
  let firstPriority = getPriorityKey(first);
  let secondPriority = getPriorityKey(second);
  return firstPriority > secondPriority || (firstPriority == secondPriority && first < second);
}
`,P=`
fn getCellSpan(column: u32, gridRow: u32) -> vec2u {
  let cell = cellOffsetsOffset + gridRow * GRID_SIZE + column;
  let start = cellOffsets[cell];
  // The grid occupancy check disarms all walks before this limit can drop a candidate.
  return vec2u(start, min(cellOffsets[cell + 1u], start + MAXIMUM_CELL_OCCUPANCY));
}
`,se=`
${P}

fn waitsForHigherPriority(row: u32, box: vec4f, lattice: Lattice) -> bool {
  let bounds = getCellBounds(lattice, box.xy);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let span = getCellSpan(column, gridRow);
      for (var cursor = span.x; cursor < span.y; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        if (other >= OBSTACLE_START) { continue; }
        let otherRow = other / CANDIDATE_COUNT;
        let otherState = states[statesOffset + otherRow];
        let otherSlot = other % CANDIDATE_COUNT;
        if (isPending(otherState) && (otherState & candidateBit(otherSlot)) != 0u &&
            outranks(otherRow, row) && boxesOverlap(box, loadBox(other))) { return true; }
      }
    }
  }
  return false;
}

fn choosePosition(row: u32, packed: u32, lattice: Lattice) -> u32 {
  let live = packed & 0xffu;
  let slot = firstTrailingBit(live);
  if (waitsForHigherPriority(row, loadBox(row * CANDIDATE_COUNT + slot), lattice)) {
    return packed;
  }
  return slot | (packed & PRECISION_LIMITED);
}
`;function F(e){return`
${P}

fn isBlocked(row: u32, box: vec4f, lattice: Lattice) -> bool {
  let bounds = getCellBounds(lattice, box.xy);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let span = getCellSpan(column, gridRow);
      for (var cursor = span.x; cursor < span.y; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        ${e?`if (other >= OBSTACLE_START) { continue; }
        let otherRow = other / CANDIDATE_COUNT;
        if (placementState(decisions[decisionsOffset + otherRow]) != other % CANDIDATE_COUNT ||
            !outranks(otherRow, row)) { continue; }`:`if (other < OBSTACLE_START) { continue; }`}
        if (boxesOverlap(box, loadBox(other))) { return true; }
      }
    }
  }
  return false;
}

fn retireCandidates(row: u32, packed: u32, lattice: Lattice) -> u32 {
  var live = packed & 0xffu;
  for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
    let bit = candidateBit(slot);
    if ((live & bit) != 0u && isBlocked(row, loadBox(row * CANDIDATE_COUNT + slot), lattice)) {
      live &= ~bit;
    }
  }
  return select(REJECTED, PENDING | live, live != 0u) | (packed & PRECISION_LIMITED);
}
`}var ce=`
${P}

fn isPlacedOrObstacle(boxIndex: u32, row: u32) -> bool {
  if (boxIndex >= OBSTACLE_START) { return true; }
  let otherRow = boxIndex / CANDIDATE_COUNT;
  let otherSlot = boxIndex % CANDIDATE_COUNT;
  return row != otherRow && placementState(states[statesOffset + otherRow]) == otherSlot;
}

fn getRepulsion(box: vec4f, other: vec4f, radius: f32) -> vec4f {
  let projection = min(box.zw, other.zw) - max(box.xy, other.xy);
  let positiveGaps = box.xy - other.zw;
  let negativeGaps = other.xy - box.zw;
  let facing = projection.yx > vec2f(0.0);
  let gaps = vec4f(positiveGaps, negativeGaps);
  let weights = vec4f(1.0) - clamp(gaps / radius, vec4f(0.0), vec4f(1.0));
  let facingWeights = select(vec4f(0.0), weights, vec4<bool>(facing, facing));
  return select(vec4f(0.0), facingWeights, gaps >= vec4f(0.0));
}

fn preservesAxisGap(minimum: f32, maximum: f32, anchor: f32, direction: f32, gap: f32) -> bool {
  if (direction == 0.0) { return true; }
  // Round the clearance threshold away from the anchor so comparisons enforce the full gap.
  let positive = direction > 0.0;
  let threshold = outwardSum(anchor, direction * gap, positive);
  if (positive) { return minimum >= threshold.value; }
  return maximum <= threshold.value;
}

fn proposeBox(row: u32, box: vec4f, anchor: vec2f, slot: u32, lattice: Lattice) -> vec4f {
  let bounds = getCellBounds(lattice, box.xy);
  let radius = lattice.cellSize * MAXIMUM_REFINEMENT_STEP;
  // Each side uses the strongest nearby pressure, independent of the index's scatter order.
  var pressure = vec4f(0.0);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let span = getCellSpan(column, gridRow);
      for (var cursor = span.x; cursor < span.y; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        if (isPlacedOrObstacle(other, row)) {
          pressure = max(pressure, getRepulsion(box, loadBox(other), radius));
        }
      }
    }
  }
  let center = box.xy + (box.zw - box.xy) * 0.5;
  let spring = clamp((anchor - center) / lattice.cellSize, vec2f(-1.0), vec2f(1.0));
  let force = clamp(spring + pressure.xy - pressure.zw, vec2f(-1.0), vec2f(1.0));
  let shift = force * (lattice.cellSize * getRefinementStep());
  let proposal = box + vec4f(shift, shift);
  // A rounded edge can change the box size, including when the other edge rounds the
  // opposite way at a large origin. Accept only rigid translations of the stored box.
  if (!canTrackSum(box.x, shift.x) || !canTrackSum(box.z, shift.x) ||
      !canTrackSum(box.y, shift.y) || !canTrackSum(box.w, shift.y) ||
      getAdditionRoundingError(box.x, shift.x, proposal.x) != 0.0 ||
      getAdditionRoundingError(box.z, shift.x, proposal.z) != 0.0 ||
      getAdditionRoundingError(box.y, shift.y, proposal.y) != 0.0 ||
      getAdditionRoundingError(box.w, shift.y, proposal.w) != 0.0) { return box; }
  let direction = DIRECTIONS[POSITIONS[slot]];
  let gap = getGap();
  if (!isUsableBox(proposal, lattice) ||
      !preservesAxisGap(proposal.x, proposal.z, anchor.x, direction.x, gap) ||
      !preservesAxisGap(proposal.y, proposal.w, anchor.y, direction.y, gap) ||
      any(abs(proposal - box) > vec4f(radius))) {
    return box;
  }
  return proposal;
}
`,le=`
${P}

fn canMove(row: u32, original: vec4f, proposal: vec4f, lattice: Lattice) -> bool {
  let bounds = getCellBounds(lattice, original.xy);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let span = getCellSpan(column, gridRow);
      for (var cursor = span.x; cursor < span.y; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        if (other >= OBSTACLE_START) {
          if (boxesOverlap(proposal, loadBox(other))) { return false; }
          continue;
        }
        let otherRow = other / CANDIDATE_COUNT;
        if (otherRow == row) { continue; }
        let otherState = placementState(states[statesOffset + otherRow]);
        if (otherState == other % CANDIDATE_COUNT) {
          // A neighbor might keep its old box. If two proposed moves conflict, only
          // the greater priority can move, even if it subsequently keeps its old box.
          if (boxesOverlap(proposal, loadBox(other)) ||
              (outranks(otherRow, row) && boxesOverlap(proposal, loadProposal(otherRow)))) {
            return false;
          }
        }
        if (otherState == REJECTED && outranks(row, otherRow)) {
          let otherBox = loadBox(other);
          if (boxesOverlap(original, otherBox) && !boxesOverlap(proposal, otherBox)) { return false; }
        }
      }
    }
  }
  return true;
}
`;function I(e,t){let{id:n,inputs:r,output:i,candidateIndices:a,verticalSign:o,gridSize:s,maximumIterations:c,maximumCellOccupancy:u}=t,{anchors:d,labelSizes:h,priorities:g,mask:b,obstacleBoxes:x,parameters:S}=r,{status:C}=i,T=d.length,E=x?.length??0,D=T*a.length+E,te=s*s,P=ne(T,s,u,a),I=l(e,`${n}-states`,`uint32`,T),L=l(e,`${n}-decisions`,`uint32`,T),R=l(e,`${n}-row-flags`,`uint32`,T),z=l(e,`${n}-candidate-boxes`,`float32x4`,D),B=l(e,`${n}-grid-positions`,`float32x2`,D),V=l(e,`${n}-pending-count`,`uint32`,1),H=l(e,`${n}-invalid-obstacle-count`,`uint32`,1),U=l(e,`${n}-invalid-label-count`,`uint32`,1),ue=l(e,`${n}-obstacle-flags`,`uint32`,E),de=C.approximation??l(e,`${n}-precision-limited`,`uint32`,1),fe=l(e,`${n}-cell-sizes`,`uint32`,te),pe=l(e,`${n}-largest-cell`,`uint32`,1),W=l(e,`${n}-control`,`uint32`,4),G=ee,K=(e,t)=>ee(e,t,`read_write`),q={name:`priorities`,view:g,type:`u32`,access:`read`},J=t=>y(e,{...t,id:t.suffix===void 0?`${n}-${t.variant}`:`${n}-${t.variant}-${t.suffix}`,operation:w,declarations:P+(t.declarations??``)}),Y=(t,r,i,a=`sum`)=>new f({id:`${n}-${t}`,input:r,output:i,operation:a}).getCommandNodes(e),X=[];T>0&&X.push(J({variant:`prepare-labels`,invocationCount:T,bindings:[G(`anchors`,d),G(`labelSizes`,h),q,G(`parameters`,S),...b?[G(`labelMask`,b)]:[],K(`boxes`,z),K(`gridPositions`,B),K(`decisions`,L)],declarations:O+k+re+ie+M+ae(o)+oe+j(`boxes`,`storeBox`),body:`
let lattice = getLattice();
let include = ${b?`labelMask[labelMaskOffset + index] != 0u`:`true`};
let usableParameters = parametersAreUsable(lattice);
let anchor = getAnchor(index);
let word = labelSizesOffset + index * 2u;
let size = vec2f(labelSizes[word], labelSizes[word + 1u]);
let widthBits = bitcast<u32>(size.x);
let heightBits = bitcast<u32>(size.y);
let cellSizeBits = bitcast<u32>(lattice.cellSize);
let usable = include && usableParameters && isUsablePoint(anchor) &&
  widthBits > 0u && widthBits <= cellSizeBits && heightBits > 0u && heightBits <= cellSizeBits &&
  (priorities[prioritiesOffset + index] & 0x7fffffffu) < 0x7f800000u;
if (!usable) {
  for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
    storeIndexPosition(index * CANDIDATE_COUNT + slot, false, vec4f(0.0), lattice);
  }
  let unavailable = select(INVALID, PENDING, !usableParameters);
  decisions[decisionsOffset + index] = select(EXCLUDED, unavailable, include);
  return;
}
var live = 0u;
var precisionLoss = false;
for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
  let boxIndex = index * CANDIDATE_COUNT + slot;
  let candidate = getCandidateBox(anchor, size, slot);
  let box = candidate.box;
  let eligible = candidate.accuracy != FOOTPRINT_UNENCODABLE && isUsableBox(box, lattice);
  precisionLoss = precisionLoss || candidate.accuracy != FOOTPRINT_EXACT;
  if (eligible) { live |= candidateBit(slot); }
  storeBox(boxIndex, box);
  storeIndexPosition(boxIndex, eligible, box, lattice);
}
let state = select(INVALID, PENDING | live, live != 0u);
decisions[decisionsOffset + index] = state | select(0u, PRECISION_LIMITED, precisionLoss);`})),x&&E>0&&X.push(J({variant:`prepare-obstacles`,invocationCount:E,bindings:[G(`obstacles`,x),G(`parameters`,S),K(`boxes`,z),K(`gridPositions`,B),K(`obstacleFlags`,ue)],declarations:O+M+k+re+A(`obstacles`,`loadObstacle`)+j(`boxes`,`storeBox`),body:`
let lattice = getLattice();
let box = loadObstacle(index);
let usableParameters = parametersAreUsable(lattice);
let usableBox = isUsableBox(box, lattice);
let boxIndex = OBSTACLE_START + index;
storeBox(boxIndex, box);
storeIndexPosition(boxIndex, usableParameters && usableBox, box, lattice);
obstacleFlags[obstacleFlagsOffset + index] = select(0u, 1u, usableParameters && !usableBox);`}));let Z=m(e,{id:`${n}-box-grid`,positions:B,gridSize:[s,s],rowCount:D}),Q=[G(`cellOffsets`,Z.cellOffsets),G(`objectIds`,Z.sortedRows)];X.push(...Z.nodes,J({variant:`cell-sizes`,invocationCount:te,bindings:[Q[0],K(`cellSizes`,fe)],body:`cellSizes[cellSizesOffset + index] = cellOffsets[cellOffsetsOffset + index + 1u] - cellOffsets[cellOffsetsOffset + index];`}),...Y(`largest-cell-reduction`,fe,pe,`max`),...Y(`invalid-obstacle-reduction`,ue,H),J({variant:`begin-frame`,invocationCount:1,bindings:[G(`parameters`,S),G(`largestCell`,pe),G(`gridOverflow`,Z.gridOverflow),G(`invalidObstacles`,H),K(`control`,W),K(`validity`,C.validity)],declarations:O,body:`
let usable = parametersAreUsable(getLattice()) && invalidObstacles[invalidObstaclesOffset] == 0u;
let overflow = largestCell[largestCellOffset] > MAXIMUM_CELL_OCCUPANCY || gridOverflow[gridOverflowOffset] != 0u;
validity[validityOffset] = select(0u, 1u, usable);
control[controlOffset] = select(0u, 1u, usable);
control[controlOffset + 1u] = select(0u, 1u, overflow);
control[controlOffset + 2u] = 0u;
control[controlOffset + 3u] = 0u;`}),J({variant:`initial-candidates`,invocationCount:T,bindings:[G(`decisions`,L),K(`states`,I),K(`rowFlags`,R),...E>0?[G(`parameters`,S),G(`boxes`,z),...Q,G(`control`,W)]:[]],declarations:E>0?O+k+A(`boxes`,`loadBox`)+F(!1):``,body:`
var packed = decisions[decisionsOffset + index];
${E>0?`if (isPending(packed) && control[controlOffset] != 0u && control[controlOffset + 1u] == 0u) {
  packed = retireCandidates(index, packed, getLattice());
}`:``}
states[statesOffset + index] = packed;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, isPending(packed));`}),...Y(`initial-pending-reduction`,R,V));let me=[];for(let e=T;e>0&&(me.push([e,256]),!(e<=256));e=Math.ceil(e/256));me.push([2,2]);let $=v(e,{id:`${n}-round-dispatch`,operation:w,shapes:[[T],...me]}),he=$.getGate(0);X.push(J({variant:`begin-rounds`,invocationCount:1,bindings:[G(`pendingCount`,V),K(`control`,W),$.binding],body:`
let shouldRun = control[controlOffset] != 0u && control[controlOffset + 1u] == 0u &&
  pendingCount[pendingCountOffset] > 0u;
control[controlOffset + 3u] = select(0u, 1u, shouldRun);
if (shouldRun) { ${$.armWGSL} } else { ${$.disarmWGSL} }`}));for(let e=0;T>0&&e<c;e++)X.push(J({variant:`resolve-candidates`,suffix:e,invocationCount:T,...he,bindings:[G(`parameters`,S),q,G(`states`,I),G(`boxes`,z),...Q,K(`decisions`,L)],declarations:O+k+N+A(`boxes`,`loadBox`)+se,body:`
var packed = states[statesOffset + index];
if (isPending(packed)) { packed = choosePosition(index, packed, getLattice()); }
decisions[decisionsOffset + index] = packed;`}),J({variant:`retire-candidates`,suffix:e,invocationCount:T,...he,bindings:[G(`parameters`,S),q,G(`decisions`,L),G(`boxes`,z),...Q,K(`states`,I),K(`rowFlags`,R)],declarations:O+k+N+A(`boxes`,`loadBox`)+F(!0),body:`
var packed = decisions[decisionsOffset + index];
if (isPending(packed)) { packed = retireCandidates(index, packed, getLattice()); }
states[statesOffset + index] = packed;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, isPending(packed));`}),...Y(`remaining-${e}`,R,V).map((e,t)=>{p(n,e.type===`compute`,`pending GPUReduction must produce compute nodes`);let{condition:r,extraResources:i}=$.getGate(t+1);return{...e,condition:r,resources:[...e.resources??[],...i]}}),J({variant:`advance-rounds`,suffix:e,invocationCount:1,bindings:[G(`pendingCount`,V),K(`control`,W),$.binding],body:`
let ran = control[controlOffset + 3u];
if (ran == 0u) { return; }
control[controlOffset + 2u] += ran;
if (pendingCount[pendingCountOffset] == 0u) {
  control[controlOffset + 3u] = 0u;
  ${$.disarmWGSL}
}`}));if(X.push(J({variant:`publish-discrete`,invocationCount:T,bindings:[G(`states`,I),G(`boxes`,z),K(`chosenOutput`,i.chosenPositions),K(`boxOutput`,i.boxes),K(`rowFlags`,R)],declarations:_+A(`boxes`,`loadBox`)+j(`boxOutput`,`storeOutputBox`),body:`
let state = placementState(states[statesOffset + index]);
var chosen = NOT_PLACED;
var box = vec4f(getNaN());
if (state < CANDIDATE_COUNT) {
  chosen = POSITIONS[state];
  box = loadBox(index * CANDIDATE_COUNT + state);
}
chosenOutput[chosenOutputOffset + index] = chosen;
storeOutputBox(index, box);
rowFlags[rowFlagsOffset + index] = select(0u, 1u, chosen != NOT_PLACED);`}),...Y(`placed-reduction`,R,C.count),J({variant:`invalid-label-flags`,invocationCount:T,bindings:[G(`states`,I),K(`rowFlags`,R)],body:`rowFlags[rowFlagsOffset + index] = select(0u, 1u, placementState(states[statesOffset + index]) == INVALID);`}),...Y(`invalid-label-reduction`,R,U),J({variant:`precision-flags`,invocationCount:T,bindings:[G(`states`,I),K(`rowFlags`,R)],body:`rowFlags[rowFlagsOffset + index] = select(0u, 1u, (states[statesOffset + index] & PRECISION_LIMITED) != 0u);`}),...Y(`precision-reduction`,R,de,`max`),J({variant:`publish-counts`,invocationCount:1,bindings:[G(`pendingCount`,V),G(`invalidLabels`,U),G(`invalidObstacles`,H),G(`placedCount`,C.count),K(`unplacedCount`,C.unplacedCount),K(`unresolvedCount`,C.unresolvedCount),K(`invalidCount`,C.invalidCount)],body:`
unplacedCount[unplacedCountOffset] = LABEL_COUNT - placedCount[placedCountOffset];
unresolvedCount[unresolvedCountOffset] = pendingCount[pendingCountOffset];
invalidCount[invalidCountOffset] = invalidLabels[invalidLabelsOffset] + invalidObstacles[invalidObstaclesOffset];`}),J({variant:`publish-status`,invocationCount:1,bindings:[G(`control`,W),G(`pendingCount`,V),K(`candidateOverflow`,C.candidateOverflow),K(`iterationCount`,C.iterationCount),K(`converged`,C.converged),K(`iterationLimitReached`,C.iterationLimitReached)],body:`
let canSolve = control[controlOffset] != 0u && control[controlOffset + 1u] == 0u;
let finished = pendingCount[pendingCountOffset] == 0u;
candidateOverflow[candidateOverflowOffset] = control[controlOffset + 1u];
iterationCount[iterationCountOffset] = control[controlOffset + 2u];
converged[convergedOffset] = select(0u, 1u, canSolve && finished);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, canSolve && !finished);`}),J({variant:`publish-completeness`,invocationCount:1,bindings:[G(`converged`,C.converged),G(`invalidCount`,C.invalidCount),G(`precisionLimited`,de),K(`complete`,C.complete)],body:`
let certified = converged[convergedOffset] != 0u && invalidCount[invalidCountOffset] == 0u &&
  precisionLimited[precisionLimitedOffset] == 0u;
complete[completeOffset] = select(0u, 1u, certified);`})),T>0){let t=l(e,`${n}-refinement-proposals`,`float32x4`,T),r=v(e,{id:`${n}-refinement-dispatch`,operation:w,shapes:[[T]]}),a=r.getGate(0);X.push(J({variant:`begin-refinement`,invocationCount:1,bindings:[G(`parameters`,S),G(`converged`,C.converged),G(`placedCount`,C.count),r.binding],declarations:O,body:`
if (converged[convergedOffset] != 0u && placedCount[placedCountOffset] != 0u && getRefinementStep() > 0.0) {
  ${r.armWGSL}
} else { ${r.disarmWGSL} }`}),J({variant:`propose-refinement`,invocationCount:T,...a,bindings:[G(`parameters`,S),G(`anchors`,d),G(`states`,I),G(`boxes`,z),...Q,K(`proposals`,t)],declarations:O+k+ie+M+ae(o)+ce+A(`boxes`,`loadBox`)+j(`proposals`,`storeProposal`),body:`
let state = placementState(states[statesOffset + index]);
if (state >= CANDIDATE_COUNT) { return; }
let box = loadBox(index * CANDIDATE_COUNT + state);
storeProposal(index, proposeBox(index, box, getAnchor(index), state, getLattice()));`}),J({variant:`accept-refinement`,invocationCount:T,...a,bindings:[G(`parameters`,S),q,G(`states`,I),G(`boxes`,z),...Q,G(`proposals`,t),K(`boxOutput`,i.boxes)],declarations:O+k+N+le+A(`boxes`,`loadBox`)+A(`proposals`,`loadProposal`)+j(`boxOutput`,`storeOutputBox`),body:`
let state = placementState(states[statesOffset + index]);
if (state >= CANDIDATE_COUNT) { return; }
let box = loadBox(index * CANDIDATE_COUNT + state);
let proposal = loadProposal(index);
if (any(proposal != box) && canMove(index, box, proposal, getLattice())) {
  storeOutputBox(index, proposal);
}`}))}return X}var L=Object.freeze([`upper-right`,`lower-right`,`upper-left`,`lower-left`,`right`,`left`,`above`,`below`]),R=4294967295,z=[`count`,`unplacedCount`,`unresolvedCount`,`invalidCount`,`validity`,`candidateOverflow`,`iterationCount`,`converged`,`iterationLimitReached`,`complete`],B=[...z,`approximation`],V=[`overflow`,`requiredCount`,`uncertainCount`],H=[`anchors`,`labelSizes`,`priorities`,`mask`,`obstacleBoxes`,`parameters`];function U(e,t,n,i,o){a(n,[i],`${e} ${t}`),o!==void 0&&r(e,t,n,o)}var ue=class{id;spatialContext;estimatedCommandNodeCount;inputs;output;candidateIndices;verticalSign;gridSize;maximumCellOccupancy;maximumIterations;constructor(t){let r=u(t,[`id`,`coordinateUnits`,`spatialContext`,`candidatePositions`,`gridSize`,`maximumCellOccupancy`,`maximumIterations`,`output`]);this.inputs=u(t,H);let a=r.id??`point-label-placement`;this.id=a,p(a,r.candidatePositions===void 0||Array.isArray(r.candidatePositions),`candidatePositions must be an ordered array of positions`);let c=r.candidatePositions===void 0?L:Object.freeze([...r.candidatePositions]);p(a,r.output!=null,`output must contain boxes, chosenPositions and status`);let l=u(r.output,[`chosenPositions`,`boxes`,`status`]);p(a,l.status!=null,`output.status must contain the named uint32 scalar views`);let d=new Set([...Object.getOwnPropertyNames(l.status),...V.filter(e=>e in l.status)]);for(let e of d)p(a,B.some(t=>t===e),`output.status.${e} is unsupported; accepted fields are ${B.join(`, `)}`);this.output=Object.freeze({...l,status:u(l.status,B)}),p(a,r.coordinateUnits===`screen`||r.coordinateUnits===`map`,`coordinateUnits must be 'screen' or 'map'`),this.spatialContext=e(`${a} spatialContext`,r.spatialContext),p(a,r.coordinateUnits===`map`||this.spatialContext.frame===void 0&&this.spatialContext.units!==`meters`&&this.spatialContext.units!==`kilometers`,`spatialContext must be native and unframed for screen coordinateUnits`),this.verticalSign=r.coordinateUnits===`screen`?-1:1,i(a,`candidatePositions length`,c.length,1,L.length),this.candidateIndices=Object.freeze(c.map(e=>L.indexOf(e))),p(a,this.candidateIndices.every(e=>e>=0)&&new Set(this.candidateIndices).size===c.length,`candidatePositions must be a unique ordered subset of ${L.join(`, `)}`),this.gridSize=r.gridSize??64,i(a,`gridSize`,this.gridSize,1,256),this.maximumCellOccupancy=r.maximumCellOccupancy??128,i(a,`maximumCellOccupancy`,this.maximumCellOccupancy,1,256),this.maximumIterations=r.maximumIterations??32,i(a,`maximumIterations`,this.maximumIterations,0,256);let{anchors:f,labelSizes:m,priorities:h,mask:g,obstacleBoxes:_,parameters:ee}=this.inputs;U(a,`anchors`,f,`float32x2`);let v=f.length;i(a,`anchors length`,v,0,S),U(a,`labelSizes`,m,`float32x2`,v),U(a,`priorities`,h,`float32`,v),g!==void 0&&U(a,`mask`,g,`uint32`,v),_!==void 0&&(U(a,`obstacleBoxes`,_,`float32x4`),i(a,`obstacleBoxes length`,_.length,0,C)),U(a,`parameters`,ee,`float32`,5),U(a,`output.chosenPositions`,l.chosenPositions,`uint32`,v),U(a,`output.boxes`,l.boxes,`float32x4`,v);for(let e of z)U(a,`output.status.${e}`,this.output.status[e],`uint32`,1);let y=this.output.status.approximation;y!==void 0&&U(a,`output.status.approximation`,y,`uint32`,1);let b=this.getOutputViews();s(a,b,this.inputs);let x=new Map;for(let[e,t]of Object.entries(b)){let r=n(t);p(a,!x.has(r),`${e} must use a distinct output buffer from ${x.get(r)}`),x.set(r,e)}this.estimatedCommandNodeCount=72+this.maximumIterations*7,o(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,inputs:r,output:a,gridSize:o,maximumCellOccupancy:s,maximumIterations:c,candidateIndices:l,verticalSign:u}=this,f=r.anchors.length,p=r.obstacleBoxes?.length??0,m=f*l.length+p,h=o*o;d(e,n,{...r,...this.getOutputViews()});let g={"candidate and obstacle boxes":Math.max(1,m)*16,"grid positions":Math.max(1,m)*8,"grid IDs and ranks":Math.max(1,m)*4,"grid cell offsets":(h+1)*4,"refinement proposals":Math.max(1,f)*16};for(let[r,a]of Object.entries(g))t(e.device,n,r,a,`reduce input row counts or gridSize`),i(n,`${r} buffer byteLength`,a,0,e.device.limits.maxBufferSize);return I(e,{id:n,inputs:r,output:a,gridSize:o,maximumCellOccupancy:s,maximumIterations:c,candidateIndices:l,verticalSign:u})}getOutputViews(){return{"output.chosenPositions":this.output.chosenPositions,"output.boxes":this.output.boxes,...Object.fromEntries(z.map(e=>[`output.status.${e}`,this.output.status[e]])),...this.output.status.approximation?{"output.status.approximation":this.output.status.approximation}:{}}}};export{E as _,M as a,k as c,ne as d,ae as f,T as g,j as h,ie as i,O as l,F as m,R as n,oe as o,A as p,L as r,re as s,ue as t,se as u,te as v};