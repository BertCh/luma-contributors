import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,s as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as r}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{d as i,n as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{b as s,s as c,u as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as u,N as d,_ as f,j as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as g}from"./regression-output-dispatches-BS2cuspK.js";import{a as _,m as v,r as y,u as b}from"./wgsl-common-BKrfDSni.js";import{s as x}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as S}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as C,t as w}from"./philox-random-CF1QEW4n.js";import{t as ee}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{t as te}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{n as ne}from"./uint64-wgsl-j3I60ZlC.js";import{b as re}from"./spatial-context-DmS4L1rK.js";function ie(e){let t=new DataView(new ArrayBuffer(8));t.setFloat64(0,e,!0);let n=t.getBigUint64(0,!0),r=Number(n>>52n&2047n),i=n&(1n<<52n)-1n|(r===0?0n:1n<<52n),a=2*(r===0?-1074:r-1023-52)+298;return a<0?i*i>>BigInt(-a):i*i<<BigInt(a)}function T(e){let t=ie(e);return`
const VALIDATION_CONFIGURED_RADIUS_SQUARED: array<u32, 36> = array<u32, 36>(${Array.from({length:36},(e,n)=>`${Number(t>>BigInt(n*16)&65535n)}u`).join(`, `)});
fn validationSameCoordinate(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first); let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}
fn validationMagnitude(bits: u32) -> array<u32, 18> {
  var words: array<u32, 18>;
  let exponent = (bits >> 23u) & 255u;
  let mantissa = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = select(0u, exponent - 1u, exponent != 0u);
  for (var bit = 0u; bit < 24u; bit++) {
    let destination = shift + bit;
    words[destination / 16u] |= ((mantissa >> bit) & 1u) << (destination % 16u);
  }
  return words;
}
fn validationDifference(first: f32, second: f32) -> array<u32, 18> {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let firstMagnitude = firstBits & 0x7fffffffu;
  let secondMagnitude = secondBits & 0x7fffffffu;
  let larger = validationMagnitude(max(firstMagnitude, secondMagnitude));
  let smaller = validationMagnitude(min(firstMagnitude, secondMagnitude));
  let add = ((firstBits ^ secondBits) & 0x80000000u) != 0u;
  var difference: array<u32, 18>;
  var carry = 0u;
  for (var limb = 0u; limb < 18u; limb++) {
    if (add) {
      let total = larger[limb] + smaller[limb] + carry;
      difference[limb] = total & 65535u;
      carry = total >> 16u;
    } else {
      let subtrahend = smaller[limb] + carry;
      difference[limb] = (larger[limb] - subtrahend) & 65535u;
      carry = u32(larger[limb] < subtrahend);
    }
  }
  return difference;
}
fn validationSquare(value: array<u32, 18>) -> array<u32, 36> {
  var result: array<u32, 36>;
  for (var first = 0u; first < 18u; first++) {
    var carry = 0u;
    for (var second = 0u; second < 18u; second++) {
      let product = value[first] * value[second];
      let low = (product & 65535u) + result[first + second] + (carry & 65535u);
      result[first + second] = low & 65535u;
      carry = (product >> 16u) + (carry >> 16u) + (low >> 16u);
    }
    result[first + 18u] = carry;
  }
  return result;
}
fn isWithinValidationRadius(first: vec2<f32>, second: vec2<f32>, adaptiveRadius: f32) -> bool {
  ${e===0?`if ((bitcast<u32>(adaptiveRadius) & 0x7fffffffu) == 0u) {
    return validationSameCoordinate(first.x, second.x) && validationSameCoordinate(first.y, second.y);
  }`:``}
  let radius = max(adaptiveRadius, ${Math.fround(e)===0?`0.0`:`${Math.fround(e)}f`});
  let difference = first - second;
  let squared = dot(difference, difference);
  let threshold = radius * radius;
  // Only use normal, finite arithmetic here. The integer fallback also covers zero, overflow
  // and subnormal products. The margin covers both subtractions, products and the addition.
  let squaredBits = bitcast<u32>(squared);
  let thresholdBits = bitcast<u32>(threshold);
  let horizontalSafe = validationSameCoordinate(first.x, second.x) || (bitcast<u32>(difference.x) & 0x7fffffffu) >= 0x20000000u;
  let verticalSafe = validationSameCoordinate(first.y, second.y) || (bitcast<u32>(difference.y) & 0x7fffffffu) >= 0x20000000u;
  if (horizontalSafe && verticalSafe && squaredBits >= 0x00800000u && squaredBits < 0x7f800000u &&
      thresholdBits >= 0x00800000u && thresholdBits < 0x7f800000u) {
    if (squared < threshold * 0.9999990463256836) { return true; }
    if (squared > threshold * 1.0000009536743164) { return false; }
  }
  let horizontal = validationSquare(validationDifference(first.x, second.x));
  let vertical = validationSquare(validationDifference(first.y, second.y));
  var limit = validationSquare(validationMagnitude(bitcast<u32>(adaptiveRadius) & 0x7fffffffu));
  for (var remaining = 36u; remaining > 0u; remaining--) {
    let limb = remaining - 1u;
    if (limit[limb] != VALIDATION_CONFIGURED_RADIUS_SQUARED[limb]) {
      if (limit[limb] < VALIDATION_CONFIGURED_RADIUS_SQUARED[limb]) {
        for (var copy = 0u; copy < 36u; copy++) { limit[copy] = VALIDATION_CONFIGURED_RADIUS_SQUARED[copy]; }
      }
      break;
    }
  }
  var total: array<u32, 36>;
  var carry = 0u;
  for (var limb = 0u; limb < 36u; limb++) {
    let sum = horizontal[limb] + vertical[limb] + carry;
    total[limb] = sum & 65535u;
    carry = sum >> 16u;
  }
  for (var remaining = 36u; remaining > 0u; remaining--) {
    let limb = remaining - 1u;
    if (total[limb] != limit[limb]) { return total[limb] < limit[limb]; }
  }
  return true;
}
fn validationDistanceSquare(first: vec2<f32>, second: vec2<f32>) -> array<u32, 36> {
  let horizontal = validationSquare(validationDifference(first.x, second.x));
  let vertical = validationSquare(validationDifference(first.y, second.y));
  var result: array<u32, 36>; var carry = 0u;
  for (var limb = 0u; limb < 36u; limb++) {
    let total = horizontal[limb] + vertical[limb] + carry;
    result[limb] = total & 65535u; carry = total >> 16u;
  }
  return result;
}
fn isWithinValidationNeighbor(point: vec2<f32>, center: vec2<f32>, neighbor: vec2<f32>) -> bool {
  if (validationSameCoordinate(point.x, neighbor.x) && validationSameCoordinate(point.y, neighbor.y)) { return true; }
  let squared = validationDistanceSquare(point, center);
  let limit = validationDistanceSquare(neighbor, center);
  for (var remaining = 36u; remaining > 0u; remaining--) {
    let limb = remaining - 1u;
    if (squared[limb] != limit[limb]) { return squared[limb] < limit[limb]; }
  }
  return true;
}
fn isValidationNeighborCloser(point: vec2<f32>, center: vec2<f32>, neighbor: vec2<f32>) -> bool {
  let first=distance(point,center);let second=distance(neighbor,center);
  if(first>1e-18 && second>1e-18 && first<1e18 && second<1e18){
    if(first<second*(1.0-0.000001)){return true;}
    if(first>second*(1.0+0.000001)){return false;}
  }
  let squared=validationDistanceSquare(point,center);
  let limit=validationDistanceSquare(neighbor,center);
  for(var remaining=36u;remaining>0u;remaining--){
    let limb=remaining-1u;
    if(squared[limb]!=limit[limb]){return squared[limb]<limit[limb];}
  }
  return false;
}
`}function ae(e,t,n,r,i,a){let o=`
${b}
${y}
${C}
const ROW_COUNT = ${e}u;
const FOLD_COUNT = ${t}u;
const STRATUM_COUNT = ${n}u;
const MISSING = 0xffffffffu;
${i?`
${_}
fn responseKey(value: f32) -> u32 {
  return select(getOrderedKey(value), 0x80000000u, (bitcast<u32>(value) & 0x7fffffffu) == 0u);
}`:``}

fn hasResponse(row: u32) -> bool {
  return isFiniteBits(positions[positionsOffset + 2u * row]) &&
    isFiniteBits(positions[positionsOffset + 2u * row + 1u]) &&
    blocks[blocksOffset + row] != MISSING &&
    ${i?`isFiniteBits(response[responseOffset + row])`:`response[responseOffset + row] < STRATUM_COUNT`}
    ${a?`&& mask[maskOffset + row] != 0u`:``};
}`,s=i?`
var sortedResponse: array<u32, ROW_COUNT>;
var usableCount = 0u;
for (var row = 0u; row < ROW_COUNT; row++) {
  if (!hasResponse(row)) { continue; }
  let value = responseKey(response[responseOffset + row]);
  var insertion = usableCount;
  while (insertion > 0u) {
    if (sortedResponse[insertion - 1u] <= value) { break; }
    sortedResponse[insertion] = sortedResponse[insertion - 1u];
    insertion--;
  }
  sortedResponse[insertion] = value;
  usableCount++;
}
var edges: array<u32, STRATUM_COUNT - 1u>;
if (usableCount > 0u) {
  for (var boundary = 1u; boundary < STRATUM_COUNT; boundary++) {
    let rank = (boundary * usableCount + STRATUM_COUNT - 1u) / STRATUM_COUNT;
    edges[boundary - 1u] = sortedResponse[rank - 1u];
  }
}`:``,c=i?`
  let value = responseKey(response[responseOffset + row]);
  var stratum = 0u;
  while (stratum + 1u < STRATUM_COUNT) {
    if (value <= edges[stratum]) { break; }
    stratum++;
  }`:`  let stratum = response[responseOffset + row];`;return{declarations:o,body:`
state[stateOffset] = 0.0;
state[stateOffset + 1u] = 0.0;
state[stateOffset + 2u] = getNaN();
state[stateOffset + 3u] = getNaN();
${s}
var representatives: array<u32, ROW_COUNT>;
var blockSizes: array<u32, ROW_COUNT>;
var blockKeys: array<u32, ROW_COUNT>;
var blockHistogram: array<u32, ROW_COUNT * STRATUM_COUNT>;
var stratumTotals: array<u32, STRATUM_COUNT>;
var blockCount = 0u;
for (var row = 0u; row < ROW_COUNT; row++) {
  folds[foldsOffset + row] = MISSING;
  representatives[row] = MISSING;
  if (!hasResponse(row)) { continue; }
  let block = blocks[blocksOffset + row];
  var representative = row;
  for (var previous = 0u; previous < row; previous++) {
    if (representatives[previous] != MISSING && blocks[blocksOffset + previous] == block) {
      representative = representatives[previous];
      break;
    }
  }
  if (representative == row) {
    blockCount++;
    blockKeys[row] = philox4x32(vec4<u32>(block, 0u, 0u, 0u),
      vec2<u32>(${r}u, ${w.spatialCrossValidationBlockOrder.id}u)).x;
  }
${c}
  representatives[row] = representative;
  blockSizes[representative]++;
  blockHistogram[representative * STRATUM_COUNT + stratum]++;
  stratumTotals[stratum]++;
}
state[stateOffset + 1u] = f32(blockCount);
if (blockCount < FOLD_COUNT) { state[stateOffset] = 2.0; return; }

var blockFolds: array<u32, ROW_COUNT>;
var foldLoads: array<u32, FOLD_COUNT>;
var foldHistogram: array<u32, FOLD_COUNT * STRATUM_COUNT>;
for (var assigned = 0u; assigned < blockCount; assigned++) {
  var selected = MISSING;
  var selectedSize = 0u;
  var selectedKey = 0u;
  var selectedBlock = 0u;
  for (var row = 0u; row < ROW_COUNT; row++) {
    let size = blockSizes[row];
    if (size == 0u) { continue; }
    let key = blockKeys[row];
    let block = blocks[blocksOffset + row];
    if (size > selectedSize || (size == selectedSize &&
      (key < selectedKey || (key == selectedKey && block < selectedBlock)))) {
      selected = row;
      selectedSize = size;
      selectedKey = key;
      selectedBlock = block;
    }
  }
  blockSizes[selected] = 0u;
  var destination = assigned;
  if (assigned >= FOLD_COUNT) {
    var best = MISSING;
    var bestLoad = MISSING;
    for (var fold = 0u; fold < FOLD_COUNT; fold++) {
      var cost = 0u;
      for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
        cost += blockHistogram[selected * STRATUM_COUNT + stratum] *
          foldHistogram[fold * STRATUM_COUNT + stratum];
      }
      if (cost < best || (cost == best && foldLoads[fold] < bestLoad)) {
        destination = fold;
        best = cost;
        bestLoad = foldLoads[fold];
      }
    }
  }
  blockFolds[selected] = destination;
  foldLoads[destination] += selectedSize;
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    foldHistogram[destination * STRATUM_COUNT + stratum] +=
      blockHistogram[selected * STRATUM_COUNT + stratum];
  }
}
var squaredImbalance = 0u;
for (var fold = 0u; fold < FOLD_COUNT; fold++) {
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    let difference = i32(FOLD_COUNT * foldHistogram[fold * STRATUM_COUNT + stratum]) -
      i32(stratumTotals[stratum]);
    squaredImbalance += u32(difference * difference);
  }
}
state[stateOffset + 2u] = f32(squaredImbalance);
for (var row = 0u; row < ROW_COUNT; row++) {
  let representative = representatives[row];
  if (representative != MISSING) { folds[foldsOffset + row] = blockFolds[representative]; }
}`}}function E(e,t,n){return{declarations:`
${b}
${ee}
const ROW_COUNT = ${e}u;
const FOLD_COUNT = ${t}u;
const CANDIDATE_COUNT = ${n.length}u;
const CUT_SIZES = array<u32, CANDIDATE_COUNT>(${n.map(e=>`${e}u`).join(`, `)});
const MISSING = 0xffffffffu;

fn readPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn scalePosition(position: vec2<f32>, exponent: i32) -> vec2<f32> {
  return vec2<f32>(ldexp(position.x, exponent), ldexp(position.y, exponent));
}`,body:`
var origins: array<vec2<f32>, ROW_COUNT>;
var residuals: array<vec2<f32>, ROW_COUNT>;
var owners: array<u32, ROW_COUNT>;
var sizes: array<u32, ROW_COUNT>;
var largestPosition = 0.0;
for (var row = 0u; row < ROW_COUNT; row++) {
  let position = readPosition(row);
  if (!isFiniteBits(position.x) || !isFiniteBits(position.y)) {
    for (var entry = 0u; entry < ROW_COUNT * CANDIDATE_COUNT; entry++) {
      candidates[candidatesOffset + entry] = MISSING;
    }
    return;
  }
  largestPosition = max(largestPosition, max(abs(position.x), abs(position.y)));
}
// Scale the stored coordinates without translating them. Each live cluster then keeps its
// representative coordinate and a residual centroid, so a remote first row cannot erase
// separations among nearby rows.
let positionExponent = min(126, -frexp(largestPosition).exp);
var minimumPosition = scalePosition(readPosition(0u), positionExponent);
var maximumPosition = minimumPosition;
for (var row = 0u; row < ROW_COUNT; row++) {
  origins[row] = scalePosition(readPosition(row), positionExponent);
  minimumPosition = min(minimumPosition, origins[row]);
  maximumPosition = max(maximumPosition, origins[row]);
  owners[row] = row;
  sizes[row] = 1u;
}
let spread = maximumPosition - minimumPosition;
let scatterExponent = min(126, -frexp(max(spread.x, spread.y)).exp);
var scatter = vec3<f32>(0.0);
// Pair differences form ROW_COUNT times the centered scatter matrix and have the same axes.
for (var firstRow = 0u; firstRow < ROW_COUNT; firstRow++) {
  for (var secondRow = firstRow + 1u; secondRow < ROW_COUNT; secondRow++) {
    let difference = scalePosition(origins[secondRow] - origins[firstRow], scatterExponent);
    scatter += vec3<f32>(difference.x * difference.x, difference.x * difference.y,
      difference.y * difference.y);
  }
}
let axis = getSmallestSymmetricEigen2(-scatter.x, -scatter.y, -scatter.z).vector;

var candidate = CANDIDATE_COUNT - 1u;
for (var liveCount = ROW_COUNT; liveCount >= FOLD_COUNT; liveCount--) {
  if (liveCount == CUT_SIZES[candidate]) {
    var ordered: array<u32, ROW_COUNT>;
    var orderedCount = 0u;
    for (var cluster = 0u; cluster < ROW_COUNT; cluster++) {
      if (sizes[cluster] == 0u) { continue; }
      var insertion = orderedCount;
      while (insertion > 0u) {
        let previous = ordered[insertion - 1u];
        let difference = (origins[cluster] - origins[previous]) +
          (residuals[cluster] - residuals[previous]);
        if (dot(axis, difference) >= 0.0) { break; }
        ordered[insertion] = previous;
        insertion--;
      }
      ordered[insertion] = cluster;
      orderedCount++;
    }
    var clusterFolds: array<u32, ROW_COUNT>;
    if (liveCount == FOLD_COUNT) {
      for (var ordinal = 0u; ordinal < liveCount; ordinal++) {
        clusterFolds[ordered[ordinal]] = ordinal;
      }
    } else {
      var reservedCount = 0u;
      for (var ordinal = 0u; ordinal < liveCount; ordinal++) {
        let cluster = ordered[ordinal];
        if (sizes[cluster] * FOLD_COUNT >= ROW_COUNT) {
          clusterFolds[cluster] = reservedCount;
          reservedCount++;
        }
      }
      var smallerRank = 0u;
      for (var ordinal = 0u; ordinal < liveCount; ordinal++) {
        let cluster = ordered[ordinal];
        if (sizes[cluster] * FOLD_COUNT < ROW_COUNT) {
          clusterFolds[cluster] = reservedCount + smallerRank % (FOLD_COUNT - reservedCount);
          smallerRank++;
        }
      }
    }
    for (var row = 0u; row < ROW_COUNT; row++) {
      candidates[candidatesOffset + candidate * ROW_COUNT + row] = clusterFolds[owners[row]];
    }
    if (candidate > 0u) { candidate--; }
  }
  if (liveCount == FOLD_COUNT) { break; }

  var best = 3.402823e38;
  var first = MISSING;
  var second = MISSING;
  var bestDifference = vec2<f32>(0.0);
  for (var left = 0u; left < ROW_COUNT; left++) {
    if (sizes[left] == 0u) { continue; }
    for (var right = left + 1u; right < ROW_COUNT; right++) {
      if (sizes[right] == 0u) { continue; }
      let difference = (origins[right] - origins[left]) + (residuals[right] - residuals[left]);
      let weight = f32(sizes[left] * sizes[right]) / f32(sizes[left] + sizes[right]);
      let component = max(abs(difference.x), abs(difference.y));
      // Compare the square root of the Ward cost to preserve small nonzero offsets.
      var cost = 0.0;
      if (component > 0.0) {
        let normalized = difference / component;
        cost = component * sqrt(weight * dot(normalized, normalized));
      }
      if (cost < best) {
        best = cost;
        first = left;
        second = right;
        bestDifference = difference;
      }
    }
  }
  let combinedSize = sizes[first] + sizes[second];
  residuals[first] += bestDifference * (f32(sizes[second]) / f32(combinedSize));
  sizes[first] = combinedSize;
  sizes[second] = 0u;
  for (var row = 0u; row < ROW_COUNT; row++) {
    if (owners[row] == second) { owners[row] = first; }
  }
}`}}function oe(e,t,n,r,i,a){return c(e,{id:`${t}-balanced-blocks`,operation:`GPUSpatialCrossValidation`,variant:`balanced-blocks`,invocationCount:1,workgroupSize:2,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`blocks`,view:n.blocks,type:`u32`,access:`read`},{name:`response`,view:r.response,type:r.responseKind===`classes`?`u32`:`f32`,access:`read`},...n.mask?[{name:`mask`,view:n.mask,type:`u32`,access:`read`}]:[],{name:`folds`,view:i,type:`u32`,access:`read_write`},{name:`state`,view:a,type:`f32`,access:`read_write`}],...ae(n.positions.length,n.foldCount,r.responseKind===`quantiles`?r.quantileCount:r.classCount,n.seed??0,r.responseKind===`quantiles`,!!n.mask)})}function se(e,t,n,r,i,a){return c(e,{id:`${t}-hierarchical-blocks`,operation:`GPUSpatialCrossValidation`,variant:`hierarchical-blocks`,invocationCount:1,workgroupSize:2,bindings:[{name:`positions`,view:n,type:`f32`,access:`read`},{name:`candidates`,view:r,type:`u32`,access:`read_write`}],...E(n.length,i,a)})}var ce=64,le=256,D=16,ue=16,de=8;function fe(e,t,n,r){f(e,`design rows`,n,2,le),f(e,`foldCount`,r,2,D),pe(e,t,ue)}function pe(t,n,r=4294967295){e(t,n.responseKind===`classes`||n.responseKind===`quantiles`,`design.responseKind must be classes or quantiles`),n.responseKind===`classes`?f(t,`design.classCount`,n.classCount,1,r):f(t,`design.quantileCount`,n.quantileCount,2,r)}function me(t,n,r){e(t,n===void 0||n===`lloyd`||n===`hierarchical`,`design.candidateMethod must be lloyd or hierarchical`),e(t,n!==`hierarchical`||!r,`design.candidates must be omitted with design.candidateMethod hierarchical`)}function O(e,t,n){return n??Math.min(de,k(e,t))}function k(e,t){return Math.max(t,e-2)-t+1}function he(e,t,n){let r=[t];if(n===1)return r;let i=Math.max(t,e-2),a=Math.log(i/t);for(let e=1;e<n-1;e++){let o=Math.round(t*Math.exp(a*e/(n-1))),s=i-(n-1-e);r.push(Math.min(s,Math.max(r[e-1]+1,o)))}return r.push(i),r}function A(t,n,r=.8){e(t,r>1/n&&r<1,`design.maximumFoldFraction must be in (1 / foldCount, 1)`)}function j(e,t=.8){return Math.floor(e*t)}function ge(e,t,n,r){f(e,`design rows`,t,2,ce),f(e,`foldCount`,n,2,Math.min(t,D)),f(e,`design.candidateCount`,O(t,n,r),1,k(t,n))}var _e=64,ve=16,M=33,N=129,P=2**24,F=2**-100,I=0xde0b6b000000000,ye=2**24,L=[`iterationCount`,`converged`,`iterationLimitReached`,`approximation`],R={outcome:0,iterationCount:1,objective:2,range:3,ksStatistic:4,ksPValue:5,converged:6,iterationLimitReached:7,approximation:8};function be(t,n,r,i,a,o,s){e(t,!o&&s===void 0,`design.candidates and design.candidateCount must be omitted with design.candidateMethod continuous-range`),f(t,`design rows`,r,2),f(t,`foldCount`,i,2,r),A(t,i,a),e(t,!!n,`design.rangeSearch must supply minimumRange and maximumRange with design.candidateMethod continuous-range`),xe(t,n),f(t,`design.rangeSearch.maximumIterations`,n.maximumIterations??M,2,P)}function xe(t,{minimumRange:n,maximumRange:r,rangeTolerance:i}){h(t,`design.rangeSearch.minimumRange`,n,F,I),h(t,`design.rangeSearch.maximumRange`,r,F,I),e(t,r>=n,`design.rangeSearch.maximumRange must be greater than or equal to design.rangeSearch.minimumRange`),i!==void 0&&h(t,`design.rangeSearch.rangeTolerance`,i,F,I)}function Se(e,t,n,r){f(e,`design rows`,t,2,_e),f(e,`foldCount`,n,2,Math.min(t,ve)),f(e,`design.rangeSearch.maximumIterations`,r??M,2,N)}function Ce(e,t,n,r){let i=Math.fround(e.minimumRange),a=Math.fround(e.maximumRange);return{minimumRange:i,maximumRange:a,rangeTolerance:Math.fround(e.rangeTolerance??Math.max(F,Math.fround(a-i)/32)),seed:n,maximumFoldSize:j(t,r),maximumIterations:e.maximumIterations??M}}function we(e){let t=new Uint32Array(5);return new Float32Array(t.buffer,0,3).set([e.minimumRange,e.maximumRange,e.rangeTolerance]),t[3]=e.seed,t[4]=e.maximumFoldSize,t}var Te=429496729,z=[`count`,`requiredCount`,`overflow`,`complete`,`unresolvedCount`],B=[`featureOffsets`,`polygonOffsets`,`ringOffsets`],V=[`sourceFeatureRows`,`foldIds`];function Ee(e,t,n){f(e,`design.polygons.capacity`,t,1,Math.min(n,Te))}function De(t,n,r){Ee(t,n.capacity,r);let i={id:t,contributor:`GPUSpatialCrossValidation`};e(i,typeof n.status==`object`&&n.status!==null,`design.polygons.status must supply five uint32 scalars`),e(i,n.geometry?.kind===`polygons`,`design.polygons.geometry.kind must be polygons`);let{geometry:a,capacity:o}=n;for(let[t,r,s,c]of[[`geometry.positions`,a.positions,`float32x2`,5*o],...B.map(e=>[`geometry.${e}`,a[e],`uint32`,o+1]),[`sourceFeatureRows`,n.sourceFeatureRows,`uint32`,o],[`foldIds`,n.foldIds,`uint32`,o],...z.map(e=>[`status.${e}`,n.status[e],`uint32`,1])]){let n=`design.polygons.${t}`;e(i,r!==void 0,`${n} must supply a packed ${s} view`),p(r,[s],i,n),d(i,n,r,c)}}var H=z.length,U=H+2,W=4294967295;function G(e){return U+4*e}var K=`
fn readPosition(row: u32) -> vec2f {
  let offset = positionsOffset + 2u * row;
  return vec2f(positions[offset], positions[offset + 1u]);
}
`;function Oe(e){return{declarations:`
${y}
${b}
${te}
${K}
const ROW_COUNT = ${e}u;
fn isFinitePosition(point: vec2f) -> bool {
  return isFiniteBits(point.x) && isFiniteBits(point.y);
}
fn coordinateKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}
`,body:`
let query = index / ROW_COUNT;
let reference = readPosition(index % ROW_COUNT);
var point: vec2f;
if (query < ROW_COUNT) {
  point = readPosition(query);
} else {
  let offset = predictionPositionsOffset + 2u * (query - ROW_COUNT);
  point = vec2f(predictionPositions[offset], predictionPositions[offset + 1u]);
}
var separation = getNaN();
if (isFinitePosition(point) && isFinitePosition(reference)) {
  let difference = getPlanarDistanceVector(point, reference);
  separation = convertPlanarDistanceValue(getPlanarDistanceVectorLength(difference));
  if (separation == 0.0 &&
    (coordinateKey(point.x) != coordinateKey(reference.x) ||
      coordinateKey(point.y) != coordinateKey(reference.y))) {
    separation = getNaN();
  }
}
distances[distancesOffset + index] = separation;
`}}function ke(e,t,n,r,i,a=!1){return{declarations:`
${y}
${b}
${C}
${ne}
${K}
const ROW_COUNT = ${e}u;
const PREDICTION_COUNT = ${t}u;
const FOLD_COUNT = ${n}u;
const MAXIMUM_ITERATIONS = ${r}u;
const POOLED_COUNT = ROW_COUNT + PREDICTION_COUNT;
const CDF_DENOMINATOR = f32(ROW_COUNT * PREDICTION_COUNT);
const MAXIMUM_DISTANCE = bitcast<f32>(0x7f7fffffu);
const MISSING_FOLD = 0xffffffffu;
const MINIMUM_RANGE = ${l(F)};
const MAXIMUM_RANGE = ${l(I)};

alias RowDistances = array<f32, ROW_COUNT>;
alias PredictionDistances = array<f32, PREDICTION_COUNT>;
alias FoldAssignments = array<u32, ROW_COUNT>;
alias GridOffsets = array<vec2f, ROW_COUNT>;
alias TieGroupEnds = array<u32, POOLED_COUNT>;
${a?`alias RangeCells = array<vec2u, ROW_COUNT>;`:``}

fn insertRowDistance(values: ptr<function, RowDistances>, count: u32, value: f32) {
  var insertion = count;
  while (insertion > 0u) {
    if ((*values)[insertion - 1u] <= value) { break; }
    (*values)[insertion] = (*values)[insertion - 1u];
    insertion--;
  }
  (*values)[insertion] = value;
}

fn insertPredictionDistance(values: ptr<function, PredictionDistances>, count: u32, value: f32) {
  var insertion = count;
  while (insertion > 0u) {
    if ((*values)[insertion - 1u] <= value) { break; }
    (*values)[insertion] = (*values)[insertion - 1u];
    insertion--;
  }
  (*values)[insertion] = value;
}

fn cdfNumerator(counts: vec2u) -> i32 {
  return i32(counts.x * PREDICTION_COUNT) - i32(counts.y * ROW_COUNT);
}

fn advanceCDF(
  first: ptr<function, RowDistances>,
  second: ptr<function, PredictionDistances>,
  counts: ptr<function, vec2u>
) -> f32 {
  var distance = MAXIMUM_DISTANCE;
  if ((*counts).x < ROW_COUNT) { distance = (*first)[(*counts).x]; }
  if ((*counts).y < PREDICTION_COUNT) { distance = min(distance, (*second)[(*counts).y]); }
  while ((*counts).x < ROW_COUNT) {
    if ((*first)[(*counts).x] != distance) { break; }
    (*counts).x += 1u;
  }
  while ((*counts).y < PREDICTION_COUNT) {
    if ((*second)[(*counts).y] != distance) { break; }
    (*counts).y += 1u;
  }
  return distance;
}

// Every feasible prefix can extend to a full labeling, so its count is bounded by
// C(320, 64) <= (5e)^64 < 2^242. Eight words suffice even after multiplying by 20.
const KS_COUNT_WORDS = 8u;
alias PermutationCount = array<u32, KS_COUNT_WORDS>;

struct KSPathCounts {
  below: PermutationCount,
  crossed: PermutationCount,
}

struct KSTail {
  pValue: f32,
  useFallback: bool,
}

fn addPermutationCounts(first: PermutationCount, second: PermutationCount) -> PermutationCount {
  var sum: PermutationCount;
  var carry = 0u;
  for (var word = 0u; word < KS_COUNT_WORDS; word++) {
    let low = first[word] + second[word];
    sum[word] = low + carry;
    carry = u32(low < first[word] || sum[word] < low);
  }
  return sum;
}

fn scalePermutationCountForThreshold(count: PermutationCount) -> PermutationCount {
  var scaled: PermutationCount;
  var carry = 0u;
  for (var word = 0u; word < KS_COUNT_WORDS; word++) {
    let product = addUint64(multiplyUint32Wide(count[word], 20u), vec2u(0u, carry));
    scaled[word] = product.y;
    carry = product.x;
  }
  return scaled;
}

fn permutationCountAtLeast(first: PermutationCount, second: PermutationCount) -> bool {
  for (var remaining = KS_COUNT_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (first[word] != second[word]) { return first[word] > second[word]; }
  }
  return true;
}

fn getPermutationCountScale(count: PermutationCount) -> vec2f {
  for (var remaining = KS_COUNT_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (count[word] != 0u) {
      var significand = f32(count[word]);
      if (word > 0u) { significand += ldexp(f32(count[word - 1u]), -32); }
      return vec2f(significand, f32(32u * word));
    }
  }
  return vec2f(0.0);
}

fn getKSTail(ends: ptr<function, TieGroupEnds>, groupCount: u32, observed: i32) -> KSTail {
  if (observed == 0) { return KSTail(1.0, true); }
  var paths: array<KSPathCounts, ROW_COUNT + 1u>;
  paths[0].below[0] = 1u;
  var rank = 0u;
  for (var group = 0u; group < groupCount; group++) {
    let pooledEnd = (*ends)[group];
    while (rank < pooledEnd) {
      rank++;
      let lower = rank - min(rank, PREDICTION_COUNT);
      // Descending counts keep both predecessors live until read. Each path labels
      // the next rank as a member of one sample and contributes one distinct labeling.
      for (var first = min(ROW_COUNT, rank); ; first--) {
        let second = rank - first;
        var current: KSPathCounts;
        if (first > 0u) {
          current = paths[first - 1u];
        }
        if (second > 0u) {
          current.below = addPermutationCounts(current.below, paths[first].below);
          current.crossed = addPermutationCounts(current.crossed, paths[first].crossed);
        }
        if (rank == pooledEnd && cdfNumerator(vec2u(first, second)) >= observed) {
          current.crossed = addPermutationCounts(current.crossed, current.below);
          current.below = PermutationCount();
        }
        paths[first] = current;
        if (first == lower) { break; }
      }
    }
  }
  let tail = paths[ROW_COUNT].crossed;
  let total = addPermutationCounts(tail, paths[ROW_COUNT].below);
  let tailScale = getPermutationCountScale(tail);
  let totalScale = getPermutationCountScale(total);
  let pValue = ldexp(tailScale.x / totalScale.x, i32(tailScale.y - totalScale.y));
  return KSTail(pValue, permutationCountAtLeast(scalePermutationCountForThreshold(tail), total));
}

fn getObjective(
  assigned: ptr<function, FoldAssignments>,
  predictions: ptr<function, PredictionDistances>
) -> f32 {
  var nearest: RowDistances;
  for (var row = 0u; row < ROW_COUNT; row++) {
    var distance = MAXIMUM_DISTANCE;
    for (var other = 0u; other < ROW_COUNT; other++) {
      if ((*assigned)[row] != (*assigned)[other]) {
        distance = min(distance, distances[distancesOffset + row * ROW_COUNT + other]);
      }
    }
    insertRowDistance(&nearest, row, distance);
  }
  var counts = vec2u(0u);
  var previous = 0.0;
  var objective = 0.0;
  while (counts.x + counts.y < POOLED_COUNT) {
    let fraction = f32(abs(cdfNumerator(counts))) / CDF_DENOMINATOR;
    let distance = advanceCDF(&nearest, predictions, &counts);
    objective += fraction * (distance - previous);
    previous = distance;
  }
  return objective;
}

fn precedesCell(first: vec2u, second: vec2u) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}

fn assignRangeFolds(
  offsets: ptr<function, GridOffsets>,
  range: f32,
  maximumFoldSize: u32,
  assigned: ptr<function, FoldAssignments>${a?`, selectedCells: ptr<function, RangeCells>, selectedOwners: ptr<function, FoldAssignments>`:``}
) -> bool {
  var cells: array<vec2u, ROW_COUNT>;
  var owners: array<u32, ROW_COUNT>;
  var sizes: array<u32, ROW_COUNT>;
  var blockCount = 0u;
  for (var row = 0u; row < ROW_COUNT; row++) {
    let cell = vec2u(floor((*offsets)[row] / range));
    cells[row] = cell;
    var owner = row;
    for (var other = 0u; other < row; other++) {
      if (all(cells[other] == cell)) {
        owner = other;
        break;
      }
    }
    owners[row] = owner;
    sizes[owner]++;
    blockCount += u32(owner == row);
  }
  if (blockCount < FOLD_COUNT) { return false; }
  var loads: array<u32, FOLD_COUNT>;
  var blockFolds: array<u32, ROW_COUNT>;
  for (var placed = 0u; placed < blockCount; placed++) {
    var chosen = 0u;
    var chosenSize = 0u;
    for (var row = 0u; row < ROW_COUNT; row++) {
      let size = sizes[row];
      if (size > chosenSize ||
        (size == chosenSize && size > 0u && precedesCell(cells[row], cells[chosen]))) {
        chosen = row;
        chosenSize = size;
      }
    }
    var lightest = 0u;
    for (var fold = 1u; fold < FOLD_COUNT; fold++) {
      if (loads[fold] < loads[lightest]) { lightest = fold; }
    }
    loads[lightest] += chosenSize;
    if (loads[lightest] > maximumFoldSize) { return false; }
    blockFolds[chosen] = lightest;
    sizes[chosen] = 0u;
  }
  for (var row = 0u; row < ROW_COUNT; row++) {
    (*assigned)[row] = blockFolds[owners[row]];
  }
  ${a?`(*selectedCells) = cells; (*selectedOwners) = owners;`:``}
  return true;
}

fn publishFolds(assigned: ptr<function, FoldAssignments>) {
  for (var row = 0u; row < ROW_COUNT; row++) {
    folds[foldsOffset + row] = (*assigned)[row];
  }
}
`,body:`
state[stateOffset + ${R.outcome}u] = 1.0;
state[stateOffset + ${R.iterationCount}u] = 0.0;
state[stateOffset + ${R.objective}u] = getNaN();
state[stateOffset + ${R.range}u] = getNaN();
state[stateOffset + ${R.ksStatistic}u] = getNaN();
state[stateOffset + ${R.ksPValue}u] = getNaN();
state[stateOffset + ${R.converged}u] = 0.0;
state[stateOffset + ${R.iterationLimitReached}u] = 0.0;
state[stateOffset + ${R.approximation}u] = 0.0;
for (var row = 0u; row < ROW_COUNT; row++) {
  folds[foldsOffset + row] = MISSING_FOLD;
}
let minimumRange = bitcast<f32>(parameters[parametersOffset]);
let maximumRange = bitcast<f32>(parameters[parametersOffset + 1u]);
let rangeTolerance = bitcast<f32>(parameters[parametersOffset + 2u]);
let maximumFoldSize = parameters[parametersOffset + 4u];
if (!isFiniteBits(minimumRange) || !isFiniteBits(maximumRange) || !isFiniteBits(rangeTolerance) ||
  minimumRange < MINIMUM_RANGE || maximumRange > MAXIMUM_RANGE || minimumRange > maximumRange ||
  rangeTolerance < MINIMUM_RANGE || rangeTolerance > MAXIMUM_RANGE ||
  maximumFoldSize == 0u || maximumFoldSize >= ROW_COUNT) { return; }
${i?`
for (var row = 0u; row < ROW_COUNT; row++) {
  if (mask[maskOffset + row] == 0u) { return; }
}
`:``}

var leaveOneOut: RowDistances;
var predictions: PredictionDistances;
for (var query = 0u; query < POOLED_COUNT; query++) {
  var nearest = MAXIMUM_DISTANCE;
  for (var other = 0u; other < ROW_COUNT; other++) {
    let separation = distances[distancesOffset + query * ROW_COUNT + other];
    if (!isFiniteBits(separation)) { return; }
    if (other != query) { nearest = min(nearest, separation); }
  }
  if (query < ROW_COUNT) {
    insertRowDistance(&leaveOneOut, query, nearest);
  } else {
    insertPredictionDistance(&predictions, query - ROW_COUNT, nearest);
  }
}
var ends: TieGroupEnds;
var groupCount = 0u;
var counts = vec2u(0u);
var observed = 0;
while (counts.x + counts.y < POOLED_COUNT) {
  advanceCDF(&leaveOneOut, &predictions, &counts);
  ends[groupCount] = counts.x + counts.y;
  groupCount++;
  observed = max(observed, cdfNumerator(counts));
}
let tail = getKSTail(&ends, groupCount, observed);
state[stateOffset + ${R.ksStatistic}u] = f32(observed) / CDF_DENOMINATOR;
state[stateOffset + ${R.ksPValue}u] = tail.pValue;

state[stateOffset + ${R.outcome}u] = 2.0;
if ((ROW_COUNT + FOLD_COUNT - 1u) / FOLD_COUNT > maximumFoldSize) { return; }
var assigned: FoldAssignments;
if (tail.useFallback) {
  let seed = parameters[parametersOffset + 3u];
  var keys: array<u32, ROW_COUNT>;
  for (var row = 0u; row < ROW_COUNT; row++) {
    keys[row] = philox4x32(vec4u(row, 0u, 0u, 0u),
      vec2u(seed, ${w.spatialCrossValidationBlockOrder.id}u)).x;
  }
  for (var row = 0u; row < ROW_COUNT; row++) {
    var rank = 0u;
    for (var other = 0u; other < ROW_COUNT; other++) {
      rank += u32(keys[other] < keys[row] || (keys[other] == keys[row] && other < row));
    }
    assigned[row] = rank % FOLD_COUNT;
  }
  let objective = getObjective(&assigned, &predictions);
  if (!isFiniteBits(objective)) { state[stateOffset + ${R.outcome}u] = 1.0; return; }
  publishFolds(&assigned);
  state[stateOffset + ${R.outcome}u] = 0.0;
  state[stateOffset + ${R.objective}u] = objective;
  state[stateOffset + ${R.converged}u] = 1.0;
  return;
}

var origin = readPosition(0u);
for (var row = 1u; row < ROW_COUNT; row++) {
  origin = min(origin, readPosition(row));
}
var offsets: GridOffsets;
for (var row = 0u; row < ROW_COUNT; row++) {
  let offset = readPosition(row) - origin;
  if (any(offset / minimumRange >= vec2f(${ye}.0))) {
    state[stateOffset + ${R.outcome}u] = 1.0;
    return;
  }
  offsets[row] = offset;
}

let span = maximumRange - minimumRange;
var iterationCount = 0u;
var intervalCount = 1u;
var interval = 0u;
var best = MAXIMUM_DISTANCE;
var bestRange = 0.0;
var bestFolds: FoldAssignments;
${a?`
var candidateCells: RangeCells;
var candidateOwners: FoldAssignments;
var bestCells: RangeCells;
var bestOwners: FoldAssignments;
`:``}
for (var evaluation = 0u; evaluation < MAXIMUM_ITERATIONS; evaluation++) {
  var range = minimumRange;
  if (evaluation == 1u) {
    if (span == 0.0) { break; }
    range = maximumRange;
  } else if (evaluation > 1u) {
    if (span / f32(intervalCount) <= rangeTolerance) { break; }
    let fraction = f32(2u * interval + 1u) / f32(2u * intervalCount);
    range = min(maximumRange, minimumRange + span * fraction);
    interval++;
    if (interval == intervalCount) {
      intervalCount *= 2u;
      interval = 0u;
    }
  }
  iterationCount++;
  if (!assignRangeFolds(&offsets, range, maximumFoldSize, &assigned${a?`, &candidateCells, &candidateOwners`:``})) { continue; }
  let objective = getObjective(&assigned, &predictions);
  if (!isFiniteBits(objective)) {
    state[stateOffset + ${R.outcome}u] = 1.0;
    state[stateOffset + ${R.iterationCount}u] = f32(iterationCount);
    return;
  }
  if (bestRange == 0.0 || objective < best || (objective == best && range < bestRange)) {
    best = objective;
    bestRange = range;
    bestFolds = assigned;
    ${a?`bestCells = candidateCells; bestOwners = candidateOwners;`:``}
  }
}
let converged = span / f32(intervalCount) <= rangeTolerance;
state[stateOffset + ${R.iterationCount}u] = f32(iterationCount);
state[stateOffset + ${R.converged}u] = f32(converged);
state[stateOffset + ${R.iterationLimitReached}u] = f32(!converged);
state[stateOffset + ${R.approximation}u] = f32(span > 0.0);
if (bestRange != 0.0) {
  publishFolds(&bestFolds);
  state[stateOffset + ${R.outcome}u] = 0.0;
  state[stateOffset + ${R.objective}u] = best;
  state[stateOffset + ${R.range}u] = bestRange;
  ${a?`
  polygonScratch[polygonScratchOffset + ${H}u] = bitcast<u32>(origin.x);
  polygonScratch[polygonScratchOffset + ${H+1}u] = bitcast<u32>(origin.y);
  for (var row = 0u; row < ROW_COUNT; row++) {
    let base = polygonScratchOffset + ${U}u + 4u * row;
    polygonScratch[base] = bestCells[row].x;
    polygonScratch[base + 1u] = bestCells[row].y;
    polygonScratch[base + 2u] = select(${W}u, bestFolds[row], bestOwners[row] == row);
    polygonScratch[base + 3u] = bestOwners[row];
  }
  `:``}
}
`}}function Ae(e,t,n,r,i,a){let o=n.length;return[c(e,{id:`${t}-internal-range-polygons`,operation:`GPUSpatialCrossValidation`,variant:`continuous-range-polygons`,invocationCount:1,workgroupSize:2,bindings:[{name:`state`,view:r,type:`f32`,access:`read`},{name:`polygonScratch`,view:i,type:`u32`,access:`read_write`},{name:`samplePositions`,view:n,type:`f32`,access:`read`},{name:`positions`,view:a.geometry.positions,type:`f32`,access:`read_write`},{name:`sourceFeatureRows`,view:a.sourceFeatureRows,type:`u32`,access:`read_write`},{name:`foldIds`,view:a.foldIds,type:`u32`,access:`read_write`}],declarations:`
${b}
fn writeVertex(vertex: u32, east: f32, north: f32) {
  positions[positionsOffset + 2u * vertex] = east;
  positions[positionsOffset + 2u * vertex + 1u] = north;
}
`,body:`
let success = state[stateOffset + ${R.outcome}u] == 0.0;
let range = state[stateOffset + ${R.range}u];
var requiredCount = 0u;
var unresolvedCount = 0u;
if (success && isFiniteBits(range) && range > 0.0) {
  let origin = vec2f(
    bitcast<f32>(polygonScratch[polygonScratchOffset + ${H}u]),
    bitcast<f32>(polygonScratch[polygonScratchOffset + ${H+1}u])
  );
  for (var row = 0u; row < ${o}u; row++) {
    let base = polygonScratchOffset + ${U}u + 4u * row;
    let fold = polygonScratch[base + 2u];
    if (fold == ${W}u) { continue; }
    let cell = vec2u(polygonScratch[base], polygonScratch[base + 1u]);
    // Using the same lattice expression at both ends makes adjacent cells share an edge.
    let lower = fma(vec2f(cell), vec2f(range), origin);
    let upper = fma(vec2f(cell + vec2u(1u)), vec2f(range), origin);
    if (!isFiniteBits(lower.x) || !isFiniteBits(lower.y) ||
      !isFiniteBits(upper.x) || !isFiniteBits(upper.y) || any(upper <= lower)) {
      unresolvedCount++;
      continue;
    }
    var containsMembers = true;
    // An owner is the first row assigned to its cell. Test the original samples against
    // the exact f32 values that would be written, even when this cell is beyond capacity.
    for (var member = row; member < ${o}u; member++) {
      let ownerOffset = polygonScratchOffset + ${U+3}u +
        4u * member;
      if (polygonScratch[ownerOffset] != row) { continue; }
      let positionOffset = samplePositionsOffset + 2u * member;
      let point = vec2f(samplePositions[positionOffset], samplePositions[positionOffset + 1u]);
      if (!all(point >= lower) || !all(point < upper)) {
        containsMembers = false;
        break;
      }
    }
    if (!containsMembers) {
      unresolvedCount++;
      continue;
    }
    let slot = requiredCount;
    requiredCount++;
    if (slot >= ${a.capacity}u) { continue; }
    let vertex = 5u * slot;
    writeVertex(vertex, lower.x, lower.y);
    writeVertex(vertex + 1u, upper.x, lower.y);
    writeVertex(vertex + 2u, upper.x, upper.y);
    writeVertex(vertex + 3u, lower.x, upper.y);
    writeVertex(vertex + 4u, lower.x, lower.y);
    sourceFeatureRows[sourceFeatureRowsOffset + slot] = row;
    foldIds[foldIdsOffset + slot] = fold;
  }
}
let count = min(requiredCount, ${a.capacity}u);
for (var slot = count; slot < ${a.capacity}u; slot++) {
  sourceFeatureRows[sourceFeatureRowsOffset + slot] = ${W}u;
  foldIds[foldIdsOffset + slot] = ${W}u;
}
let overflow = requiredCount > ${a.capacity}u;
${z.map((e,t)=>`polygonScratch[polygonScratchOffset + ${t}u] = ${{count:`count`,requiredCount:`requiredCount`,overflow:`u32(overflow)`,complete:`u32(success && !overflow && unresolvedCount == 0u)`,unresolvedCount:`unresolvedCount`}[e]};`).join(`
`)}
`}),c(e,{id:`${t}-internal-range-polygon-offsets`,operation:`GPUSpatialCrossValidation`,variant:`continuous-range-polygon-offsets`,invocationCount:a.capacity+1,bindings:[{name:`polygonScratch`,view:i,type:`u32`,access:`read`},...B.map(e=>({name:e,view:a.geometry[e],type:`u32`,access:`read_write`}))],body:`
let liveOffset = min(index, polygonScratch[polygonScratchOffset + ${z.indexOf(`count`)}u]);
featureOffsets[featureOffsetsOffset + index] = liveOffset;
polygonOffsets[polygonOffsetsOffset + index] = liveOffset;
ringOffsets[ringOffsetsOffset + index] = 5u * liveOffset;
`}),c(e,{id:`${t}-internal-range-polygon-status`,operation:`GPUSpatialCrossValidation`,variant:`continuous-range-polygon-status`,invocationCount:1,workgroupSize:2,bindings:[{name:`polygonScratch`,view:i,type:`u32`,access:`read`},...z.map(e=>({name:e,view:a.status[e],type:`u32`,access:`read_write`}))],body:z.map((e,t)=>`${e}[${e}Offset] = polygonScratch[polygonScratchOffset + ${t}u];`).join(`
`)})]}function je(e,t,r,a,o){let l=r.positions.length,u=a.predictionPositions.length,d=a.polygons?s(e,`${t}-internal-range-polygon-scratch`,`uint32`,G(l)):void 0,f=Ce(a.rangeSearch,l,r.seed??0,a.maximumFoldFraction),{parameters:p,nodes:m}=n(e,`${t}-range-parameters`,a.parameters??we(f)),h=(l+u)*l,g=i(e,`${t}-range-distances`,`float32`,h),_=i(e,`${t}-range-state`,`float32`,9),v={name:`positions`,view:r.positions,type:`f32`,access:`read`},y=[...m,c(e,{id:`${t}-range-distances`,operation:`GPUSpatialCrossValidation`,variant:`continuous-range-distances`,invocationCount:h,bindings:[v,{name:`predictionPositions`,view:a.predictionPositions,type:`f32`,access:`read`},{name:`distances`,view:g,type:`f32`,access:`read_write`}],...Oe(l)}),c(e,{id:`${t}-range-search`,operation:`GPUSpatialCrossValidation`,variant:`continuous-range`,invocationCount:1,workgroupSize:2,bindings:[v,{name:`distances`,view:g,type:`f32`,access:`read`},{name:`parameters`,view:p,type:`u32`,access:`read`},...r.mask?[{name:`mask`,view:r.mask,type:`u32`,access:`read`}]:[],{name:`folds`,view:o,type:`u32`,access:`read_write`},{name:`state`,view:_,type:`f32`,access:`read_write`},...d?[{name:`polygonScratch`,view:d,type:`u32`,access:`read_write`}]:[]],...ke(l,u,r.foldCount,f.maximumIterations,!!r.mask,!!d)})],b=[{name:`state`,view:_,type:`f32`,access:`read`}],x=[];a.diagnostics&&(b.push({name:`diagnostics`,view:a.diagnostics,type:`f32`,access:`read_write`}),x.push(`if (index < 6u) {
  diagnostics[diagnosticsOffset + index] = state[stateOffset + index];
}`));for(let e of L){let t=a.status?.[e];t&&(b.push({name:e,view:t,type:`u32`,access:`read_write`}),x.push(`if (index == 0u) {
  ${e}[${e}Offset] = u32(state[stateOffset + ${R[e]}u]);
}`))}return x.length&&y.push(c(e,{id:`${t}-range-publish`,operation:`GPUSpatialCrossValidation`,variant:`continuous-range-publish`,invocationCount:a.diagnostics?6:1,bindings:b,body:x.join(`
`)})),a.polygons&&d&&y.push(...Ae(e,t,r.positions,_,d,a.polygons)),{nodes:y,state:_}}var Me=[`id`,`rowCount`,`spatialContext`,`positions`,`blocks`,`mask`,`design`,`foldCount`,`seed`,`bufferDistance`,`output`];function Ne(e,t){return a(e,t)}function q(t){let n=a(t,Me),r=n.output?a(n.output,[`folds`,`training`,`testing`,`counts`,`status`]):void 0,i=n.spatialContext?x(n.spatialContext):void 0,s=n.design&&Ne(n.design,[`mode`,`features`,`featureCount`,`standardize`,`maximumIterations`,`predictionPositions`,`predictionRowCount`,`maximumDistance`,`minimumTrainingFraction`,`candidates`,`candidateCount`,`candidateMethod`,`maximumFoldFraction`,`responseKind`,`response`,`classCount`,`quantileCount`,`diagnostics`,`rangeSearch`,`parameters`,`status`,`polygons`]),c=n.id??`spatial-cross-validation`,l=s&&`polygons`in s?s.polygons:void 0;l!==void 0&&(e(c,s?.mode===`knndm`&&s.candidateMethod===`continuous-range`,`design.polygons requires design.candidateMethod continuous-range with design.mode knndm`),e(c,typeof l==`object`&&!!l,`design.polygons must supply a polygon output object`));let u=l?a(l??{},[`capacity`,`geometry`,...V,`status`]):void 0;return u?.geometry!==void 0&&e(c,typeof u.geometry==`object`&&u.geometry!==null,`design.polygons.geometry must supply a polygons port`),u?.status!==void 0&&e(c,typeof u.status==`object`&&u.status!==null,`design.polygons.status must supply a status record`),s&&(`rangeSearch`in s&&s.rangeSearch!==void 0||`parameters`in s&&s.parameters!==void 0||`status`in s&&s.status!==void 0)&&e(c,s.mode===`knndm`&&s.candidateMethod===`continuous-range`,`design.rangeSearch, design.parameters and design.status require design.candidateMethod continuous-range with design.mode knndm`),Object.freeze({...n,...r?{output:r}:{},...i?{spatialContext:i}:{},...s?{design:s.mode===`knndm`&&s.candidateMethod===`continuous-range`?Object.freeze({...s,...s.rangeSearch?{rangeSearch:a(s.rangeSearch,[`minimumRange`,`maximumRange`,`rangeTolerance`,`maximumIterations`])}:{},...`status`in s&&s.status?{status:o(c,s.status,L,`design.status`,`resource-names`)}:{},...u?{polygons:Object.freeze({...u,...u.geometry?{geometry:a(u.geometry,[`kind`,`positions`,...B])}:{},...u.status?{status:o(c,u.status,z,`design.polygons.status`,`resource-names`)}:{}})}:{}}):s}:{}})}var Pe=8,J=16,Fe=1024,Ie=64,Le=64;function Y(e){return!e||e.mode===`groups`?[]:e.mode===`balanced-blocks`?[e.response]:e.mode===`environmental`?[e.features]:[e.predictionPositions,...e.mode===`knndm`&&e.candidates?[e.candidates]:[],...e.mode===`knndm`&&e.parameters?[e.parameters]:[]]}function X(t,n){e(t,typeof n==`string`&&[`groups`,`environmental`,`nndm`,`knndm`,`balanced-blocks`].includes(n),`design.mode must be groups, environmental, nndm, knndm or balanced-blocks; received ${String(n)}`)}function Z(e){if(e?.mode!==`knndm`||e.candidateMethod!==`continuous-range`)return{};let t=e.polygons;return Object.fromEntries([...L.map(t=>[`design.status.${t}`,e.status?.[t]]),...t?[[`design.polygons.geometry.positions`,t.geometry?.positions],...B.map(e=>[`design.polygons.geometry.${e}`,t.geometry?.[e]]),...V.map(e=>[`design.polygons.${e}`,t[e]]),...z.map(e=>[`design.polygons.status.${e}`,t.status?.[e]])]:[]])}function Re(e,t){let n=t.design;if(!n)return;X(e,n.mode);let r=t.positions.length,i={id:e,contributor:`GPUSpatialCrossValidation`};if(n.mode===`knndm`){if(n.candidateMethod===`continuous-range`){Se(e,r,t.foldCount,n.rangeSearch?.maximumIterations),be(e,n.rangeSearch,r,t.foldCount,n.maximumFoldFraction,n.candidates!==void 0,n.candidateCount),p(n.predictionPositions,[`float32x2`],i,`design.predictionPositions`),f(e,`design.predictionPositions rows`,n.predictionPositions.length,1,256),n.parameters!==void 0&&(p(n.parameters,[`uint32`],i,`design.parameters`),d(e,`design.parameters`,n.parameters,5)),n.diagnostics&&(p(n.diagnostics,[`float32`],i,`design.diagnostics`),d(e,`design.diagnostics`,n.diagnostics,6));for(let t of L){let r=n.status?.[t];if(r===void 0)continue;let a=`design.status.${t}`;p(r,[`uint32`],i,a),d(e,a,r,1)}n.polygons&&De(e,n.polygons,r);let a={...t.output,"design.diagnostics":n.diagnostics,...Z(n)};g(e,a,[[`design.diagnostics`,...L.map(e=>`design.status.${e}`)],...n.polygons?[[`design.polygons.geometry.positions`,...V.map(e=>`design.polygons.${e}`)],B.map(e=>`design.polygons.geometry.${e}`),z.map(e=>`design.polygons.status.${e}`)]:[]]),m(e,a,{positions:t.positions,blocks:t.blocks,mask:t.mask,"design.predictionPositions":n.predictionPositions,"design.parameters":n.parameters});return}me(e,n.candidateMethod,n.candidates!==void 0)}let a=n.mode===`knndm`&&n.candidateMethod===`hierarchical`;if(!a&&n.mode!==`balanced-blocks`&&f(e,`design rows`,r,2,256),n.mode===`balanced-blocks`&&(fe(e,n,r,t.foldCount),p(n.response,[n.responseKind===`classes`?`uint32`:`float32`],i,`design.response`),d(e,`design.response`,n.response,r)),n.mode===`environmental`&&(f(e,`featureCount`,n.featureCount,1,Pe),f(e,`cluster count`,t.foldCount,2,J),f(e,`maximumIterations`,n.maximumIterations??100,1,Fe),p(n.features,[`float32`],e),n.features.length!==r*n.featureCount))throw Error(`${e}: feature shape mismatch`);if(n.mode===`nndm`||n.mode===`knndm`){if(a?p(n.predictionPositions,[`float32x2`],i,`design.predictionPositions`):p(n.predictionPositions,[`float32x2`],e),f(e,a?`design.predictionPositions rows`:`prediction rows`,n.predictionPositions.length,1,256),n.mode===`nndm`){if(r>Ie||t.foldCount!==r||!Number.isFinite(n.maximumDistance)||n.maximumDistance<0||n.maximumDistance>0xde0b6b3a7640000||!(n.minimumTrainingFraction===void 0||n.minimumTrainingFraction>0&&n.minimumTrainingFraction<1))throw Error(`${e}: invalid NNDM bounds`)}else if(a)ge(e,r,t.foldCount,n.candidateCount),A(e,t.foldCount,n.maximumFoldFraction);else if(f(e,`candidateCount`,n.candidateCount??8,1,Le),n.candidates||f(e,`generated cluster count`,t.foldCount,2,J),n.candidates&&p(n.candidates,[`uint32`],e),n.candidates&&n.candidates.length!==r*(n.candidateCount??8)||!((n.maximumFoldFraction??.8)>1/t.foldCount&&(n.maximumFoldFraction??.8)<1))throw Error(`${e}: invalid kNNDM candidates or balance limit`)}if(n.diagnostics){if(n.mode===`balanced-blocks`||a)p(n.diagnostics,[`float32`],i,`design.diagnostics`),d(e,`design.diagnostics`,n.diagnostics,4);else if(p(n.diagnostics,[`float32`],e),n.diagnostics.length!==4+(n.mode===`nndm`?r:0))throw Error(`${e}: diagnostics shape mismatch`);g(e,{...t.output,diagnostics:n.diagnostics},[])}n.mode===`balanced-blocks`||a?m(e,{...t.output,"design.diagnostics":n.diagnostics},{positions:t.positions,blocks:n.mode===`balanced-blocks`?t.blocks:void 0,mask:t.mask,"design.response":n.mode===`balanced-blocks`?n.response:void 0,"design.predictionPositions":n.mode===`knndm`?n.predictionPositions:void 0}):m(e,[...Object.values(t.output),n.diagnostics],[...Y(n),t.positions,n.mode===`groups`?t.blocks:void 0,t.mask])}function Q(e,t,r){let a=t.design,o=t.positions.length;if(a.mode===`knndm`&&a.candidateMethod===`continuous-range`)return je(e,r,t,a,t.output.folds);if(a.mode===`knndm`&&!a.candidates){let n=a.candidateMethod===`hierarchical`?O(o,t.foldCount,a.candidateCount):a.candidateCount??8,s=i(e,`${r}-generated-candidates`,`uint32`,o*n),c=[];if(a.candidateMethod===`hierarchical`)c.push(se(e,r,t.positions,s,t.foldCount,he(o,t.foldCount,n)));else{let i=e.createDataView(t.positions.buffer,{format:`float32`,length:o*2,byteOffset:t.positions.byteOffset});for(let a=0;a<n;a++){let n=e.createDataView(s.buffer,{format:`uint32`,length:o,byteOffset:4*a*o});c.push(...Q(e,{...t,seed:(t.seed??0)+a*2654435761>>>0,design:{mode:`environmental`,features:i,featureCount:2,standardize:!1},output:{...t.output,folds:n}},`${r}-candidate-${a}`).nodes)}}let l=Q(e,{...t,design:{...a,candidates:s,candidateCount:n}},`${r}-match`);return{state:l.state,nodes:[...c,...l.nodes]}}let s=a.diagnostics??i(e,`${r}-design-state`,`float32`,4+(a.mode===`nndm`?o:0));if(u(r,e,[...Y(a),s]),a.mode===`balanced-blocks`)return{state:s,nodes:[oe(e,r,t,a,t.output.folds,s)]};let d=a.mode===`knndm`&&a.candidateMethod===`hierarchical`,f=`${y}\n${b}
fn location(row: u32) -> vec2<f32> { return vec2<f32>(positions[positionsOffset+2u*row], positions[positionsOffset+2u*row+1u]); }
fn valid(row: u32) -> bool { let point=location(row); return isFiniteBits(point.x)&&isFiniteBits(point.y)${t.mask?`&&mask[maskOffset+row]!=0u`:``}; }
${d?`
fn spatialMatchDistance(first: vec2<f32>, second: vec2<f32>) -> f32 {
  let separation = distance(first, second);
  // Below 2^-63 the squared norm can enter the subnormal range or round to zero.
  // Distinguish exact coincidences, including signed zeros, from underflow.
  let firstBits = bitcast<vec2<u32>>(first);
  let secondBits = bitcast<vec2<u32>>(second);
  let changed = firstBits ^ secondBits;
  let magnitudes = (firstBits | secondBits) & vec2<u32>(0x7fffffffu);
  if (separation < 1.0842021724855044e-19 &&
    ((changed.x != 0u && magnitudes.x != 0u) || (changed.y != 0u && magnitudes.y != 0u))) {
    return getNaN();
  }
  return separation;
}`:``}
fn rowDistance(first:u32,second:u32)->f32 { return ${d?`spatialMatchDistance`:`distance`}(location(first),location(second)); }`,p=[{name:`positions`,view:t.positions,type:`f32`,access:`read`},...t.mask?[{name:`mask`,view:t.mask,type:`u32`,access:`read`}]:[],{name:`folds`,view:t.output.folds,type:`u32`,access:`read_write`},{name:`state`,view:s,type:`f32`,access:`read_write`}],m=`state[stateOffset]=0.0; state[stateOffset+1u]=0.0; state[stateOffset+2u]=getNaN(); state[stateOffset+3u]=getNaN(); for(var row=0u;row<${o}u;row++){folds[foldsOffset+row]=0xffffffffu;}`,h=``,g=[],_=[],x;if(a.mode===`groups`)p.push({name:`groups`,view:t.blocks,type:`u32`,access:`read`}),m+=`var ordered:array<u32,${o}>;var count=0u;
for(var row=0u;row<${o}u;row++){if(!valid(row)){continue;}let group=groups[groupsOffset+row];var index=count;loop{if(index==0u){break;}if(ordered[index-1u]<=group){break;}ordered[index]=ordered[index-1u];index--;}ordered[index]=group;count++;}
for(var row=0u;row<${o}u;row++){if(!valid(row)){continue;}let group=groups[groupsOffset+row];var rank=0u;for(var other=0u;other<count;other++){if(ordered[other]>=group){break;}if(other==0u){rank++;}else if(ordered[other]!=ordered[other-1u]){rank++;}}folds[foldsOffset+row]=rank%${t.foldCount}u;}`;else if(a.mode===`environmental`){let s=a.featureCount,l=t.foldCount,u=n(e,`${r}-rounding-zero`,Uint32Array.of(0));g.push(...u.nodes);let d=i(e,`${r}-centered-features`,`float32`,o*s);g.push(c(e,{id:`${r}-center-features`,operation:`GPUSpatialCrossValidation`,variant:`center-environmental-features`,invocationCount:s,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},...t.mask?[{name:`mask`,view:t.mask,type:`u32`,access:`read`}]:[],{name:`features`,view:a.features,type:`f32`,access:`read`},{name:`roundingZero`,view:u.parameters,type:`u32`,access:`read`},{name:`centeredFeatures`,view:d,type:`f32`,access:`read_write`}],declarations:`${f}
${S}
fn complete(row:u32)->bool{if(!valid(row)){return false;}for(var column=0u;column<${s}u;column++){if(!isFiniteBits(features[featuresOffset+row*${s}u+column])){return false;}}return true;}`,body:`var origin=0.0;var minimum=0.0;var found=false;
// Retain the previous first-value shift if it is reversible. Otherwise try the
// minimum value, then raw coordinates. Recovery proves no input distinction was lost.
for(var row=0u;row<${o}u;row++){if(complete(row)){let value=features[featuresOffset+row*${s}u+index];if(!found){origin=value;minimum=value;found=true;}minimum=min(minimum,value);}}
for(var attempt=0u;attempt<2u;attempt++){
  var lossless=true;
  for(var row=0u;row<${o}u;row++){
    if(!complete(row)){continue;}
    let raw=features[featuresOffset+row*${s}u+index];
    let shifted=getRoundedDifference(raw,origin,roundingZero[roundingZeroOffset]);
    let restored=getRoundedDifference(shifted,-origin,roundingZero[roundingZeroOffset]);
    if(bitcast<u32>(restored)!=bitcast<u32>(raw)){lossless=false;break;}
  }
  if(lossless){break;}
  origin=select(minimum,0.0,attempt==1u);
}
for(var row=0u;row<${o}u;row++){
  var value=getNaN();
  if(complete(row)){let raw=features[featuresOffset+row*${s}u+index];value=raw;if(origin!=0.0){value=getRoundedDifference(raw,origin,roundingZero[roundingZeroOffset]);}}
  centeredFeatures[centeredFeaturesOffset+row*${s}u+index]=value;
}`})),p.push({name:`roundingZero`,view:u.parameters,type:`u32`,access:`read`}),p.push({name:`centeredFeatures`,view:d,type:`f32`,access:`read`}),h=`${S}
${v}
fn complete(row:u32)->bool{if(!valid(row)){return false;}for(var column=0u;column<${s}u;column++){if(isNanBits(centeredFeatures[centeredFeaturesOffset+row*${s}u+column])){return false;}}return true;}
fn featureDifference(row:u32,column:u32,origin:f32,center:f32,scale:f32)->f32 {
  let offset=getRoundedDifference(centeredFeatures[centeredFeaturesOffset+row*${s}u+column],origin,roundingZero[roundingZeroOffset]);
  return getRoundedDifference(offset,center,roundingZero[roundingZeroOffset])/scale;
}
fn featureDistance(row:u32,cluster:u32,origins:array<f32,${l*s}>,centers:array<f32,${l*s}>,scales:array<f32,${s}>)->f32 {
  var differences:array<f32,${s}>;var maximum=0.0;
  for(var column=0u;column<${s}u;column++){
    let difference=featureDifference(row,column,origins[cluster*${s}u+column],centers[cluster*${s}u+column],scales[column]);
    differences[column]=difference;maximum=max(maximum,abs(difference));
  }
  if((bitcast<u32>(maximum)&0x7fffffffu)==0u){return 0.0;}
  var squared=0.0;
  for(var column=0u;column<${s}u;column++){let normalized=differences[column]/maximum;squared+=normalized*normalized;}
  return maximum*sqrt(squared);
}`,m+=`var means:array<f32,${s}>;var scales:array<f32,${s}>;var origins:array<f32,${l*s}>;var centers:array<f32,${l*s}>;var assignments:array<u32,${o}>;var sampleCount=0u;
for(var row=0u;row<${o}u;row++){assignments[row]=0xffffffffu;if(!complete(row)){continue;}sampleCount++;for(var column=0u;column<${s}u;column++){let value=centeredFeatures[centeredFeaturesOffset+row*${s}u+column];let difference=value-means[column];means[column]+=difference/f32(sampleCount);scales[column]+=difference*(value-means[column]);}}
if(sampleCount<${l}u){state[stateOffset]=1.0;return;}
for(var column=0u;column<${s}u;column++){scales[column]=${a.standardize===!1?`1.0;means[column]=0.0`:`select(1.0,sqrt(scales[column]/f32(sampleCount-1u)),scales[column]>0.0)`};}
var seedRow=${(t.seed??0)%o}u;for(var offset=0u;offset<${o}u;offset++){let row=(seedRow+offset)%${o}u;if(complete(row)){seedRow=row;break;}}
for(var cluster=0u;cluster<${l}u;cluster++){
 if(cluster>0u){var farthest=-1.0;for(var row=0u;row<${o}u;row++){if(!complete(row)){continue;}var nearest=3.402823e38;for(var previous=0u;previous<cluster;previous++){let squared=featureDistance(row,previous,origins,centers,scales);if(!isFiniteBits(squared)){state[stateOffset]=1.0;return;}nearest=min(nearest,squared);}if(nearest>farthest){farthest=nearest;seedRow=row;}}if(!(farthest>0.0)){state[stateOffset]=2.0;return;}}
 for(var column=0u;column<${s}u;column++){origins[cluster*${s}u+column]=centeredFeatures[centeredFeaturesOffset+seedRow*${s}u+column];}}
// Keep a fixed cluster-local origin and a separate residual centroid, so fractional
// updates do not round back into the much larger origin. Compare scaled norms before
// squaring for the objective: a nonzero separation may have an unrepresentable square.
// Accumulate offsets from the current centroid, including on the raw-coordinate
// fallback. A constant cluster then has an exactly zero update even when division
// uses an approximate reciprocal; summing repeated large coordinates does not.
var converged=false;var objective=0.0;
for(var iteration=0u;iteration<${a.maximumIterations??100}u;iteration++){var sums:array<f32,${l*s}>;var counts:array<u32,${l}>;var changed=false;objective=0.0;
for(var row=0u;row<${o}u;row++){if(!complete(row)){continue;}var nearest=3.402823e38;var selected=0u;for(var cluster=0u;cluster<${l}u;cluster++){let squared=featureDistance(row,cluster,origins,centers,scales);if(!isFiniteBits(squared)){state[stateOffset]=1.0;return;}if(squared<nearest){nearest=squared;selected=cluster;}}
changed=changed||assignments[row]!=selected;assignments[row]=selected;objective+=nearest*nearest;counts[selected]++;for(var column=0u;column<${s}u;column++){sums[selected*${s}u+column]+=featureDifference(row,column,origins[selected*${s}u+column],centers[selected*${s}u+column],1.0);}}
for(var cluster=0u;cluster<${l}u;cluster++){if(counts[cluster]==0u){state[stateOffset]=2.0;return;}for(var column=0u;column<${s}u;column++){centers[cluster*${s}u+column]+=sums[cluster*${s}u+column]/f32(counts[cluster]);}}
state[stateOffset+1u]=f32(iteration+1u);if(!changed){converged=true;break;}}
if(!isFiniteBits(objective)){state[stateOffset]=1.0;return;}state[stateOffset]=select(3.0,0.0,converged);state[stateOffset+2u]=objective;if(converged){for(var row=0u;row<${o}u;row++){folds[foldsOffset+row]=assignments[row];}}`}else{let n=a.predictionPositions.length;if(p.push({name:`prediction`,view:a.predictionPositions,type:`f32`,access:`read`}),a.mode===`nndm`&&(m+=`for(var row=0u;row<${o}u;row++){state[stateOffset+row+4u]=0.0;}`),m+=`var predictionDistances:array<f32,${n}>; for(var row=0u;row<${o}u;row++){if(!valid(row)){state[stateOffset]=1.0;return;}}
for(var sample=0u;sample<${n}u;sample++){let point=vec2<f32>(prediction[predictionOffset+sample*2u],prediction[predictionOffset+sample*2u+1u]);if(!isFiniteBits(point.x)||!isFiniteBits(point.y)){state[stateOffset]=1.0;return;}var nearest=3.402823e38;for(var row=0u;row<${o}u;row++){let separation=${d?`spatialMatchDistance`:`distance`}(point,location(row));if(!isFiniteBits(separation)){state[stateOffset]=1.0;return;}nearest=min(nearest,separation);}predictionDistances[sample]=nearest;}`,a.mode===`nndm`){h=`${T(0)}
fn nearer(row:u32,candidate:u32,current:u32)->bool{if(current==0xffffffffu){return true;}return isValidationNeighborCloser(location(candidate),location(row),location(current));}`;let u=i(e,`${r}-nndm-distances`,`float32`,o*o);p.push({name:`distances`,view:u,type:`f32`,access:`read_write`}),x=i(e,`${r}-adaptive-neighbors`,`uint32`,o),_.push(c(e,{id:`${r}-adaptive-neighbors`,operation:`GPUSpatialCrossValidation`,variant:`adaptive-neighbors`,invocationCount:o,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`distances`,view:u,type:`f32`,access:`read`},{name:`designState`,view:s,type:`f32`,access:`read`},{name:`adaptiveNeighbors`,view:x,type:`u32`,access:`read_write`}],declarations:`${T(0)}
fn location(row:u32)->vec2<f32>{return vec2<f32>(positions[positionsOffset+2u*row],positions[positionsOffset+2u*row+1u]);}`,body:`var selected = 0xffffffffu;
  if (designState[designStateOffset] == 0.0) {
    for (var other = 0u; other < ${o}u; other++) {
      let value = distances[distancesOffset + index * ${o}u + other];
      if(value>=0.0){if(selected==0xffffffffu){selected=other;}else if(isValidationNeighborCloser(location(other),location(index),location(selected))){selected=other;}}
    }
  }
  adaptiveNeighbors[adaptiveNeighborsOffset + index] = selected;`})),m+=`var nearest:array<f32,${o}>;var neighbors:array<u32,${o}>;var remaining:array<u32,${o}>;
for(var row=0u;row<${o}u;row++){nearest[row]=3.402823e38;neighbors[row]=0xffffffffu;remaining[row]=${o-1}u;for(var other=0u;other<${o}u;other++){let value=select(rowDistance(row,other),-1.0,row==other);if(!isFiniteBits(value)){state[stateOffset]=1.0;return;}distances[distancesOffset+row*${o}u+other]=value;if(value>=0.0&&nearer(row,other,neighbors[row])){nearest[row]=value;neighbors[row]=other;}}}
var radius=3.402823e38;var chosen=0u;for(var row=0u;row<${o}u;row++){if(nearest[row]<radius){radius=nearest[row];chosen=row;}}
for(var iteration=0u;iteration<${o*o+o}u&&radius<=${l(a.maximumDistance)};iteration++){
var trainingBelow=0u;var predictionBelow=0u;for(var row=0u;row<${o}u;row++){trainingBelow+=u32(nearest[row]<=radius);}for(var sample=0u;sample<${n}u;sample++){predictionBelow+=u32(predictionDistances[sample]<=radius);}
let remove=f32(trainingBelow-1u)/${l(o)}>=f32(predictionBelow)/${l(n)}&&f32(remaining[chosen])/${l(o)}>${l(a.minimumTrainingFraction??.05)};
if(remove){distances[distancesOffset+chosen*${o}u+neighbors[chosen]]=-1.0;remaining[chosen]--;nearest[chosen]=3.402823e38;neighbors[chosen]=0xffffffffu;for(var other=0u;other<${o}u;other++){let value=distances[distancesOffset+chosen*${o}u+other];if(value>=0.0&&nearer(chosen,other,neighbors[chosen])){nearest[chosen]=value;neighbors[chosen]=other;}}}else if(trainingBelow==${o}u){break;}
var next=3.402823e38;for(var row=0u;row<${o}u;row++){if(select(nearest[row]>radius,nearest[row]>=radius,remove)&&nearest[row]<next){next=nearest[row];chosen=row;}}radius=next;state[stateOffset+1u]=f32(iteration+1u);}
for(var row=0u;row<${o}u;row++){folds[foldsOffset+row]=row;state[stateOffset+row+4u]=nearest[row];}`}else{p.push({name:`candidates`,view:a.candidates,type:`u32`,access:`read`});let e=d?`counts[fold]<=${j(o,a.maximumFoldFraction)}u`:`f32(counts[fold])<=${l((a.maximumFoldFraction??.8)*o)}`;m+=`var nearest:array<f32,${o}>;var best=3.402823e38;var selected=0xffffffffu;
for(var candidate=0u;candidate<${a.candidateCount??8}u;candidate++){var counts:array<u32,${t.foldCount}>;var validCandidate=true;for(var row=0u;row<${o}u;row++){let fold=candidates[candidatesOffset+candidate*${o}u+row];if(fold>=${t.foldCount}u){validCandidate=false;break;}counts[fold]++;var value=3.402823e38;for(var other=0u;other<${o}u;other++){if(candidates[candidatesOffset+candidate*${o}u+other]!=fold){let separation=rowDistance(row,other);if(!isFiniteBits(separation)){state[stateOffset]=1.0;return;}value=min(value,separation);}}nearest[row]=value;}
for(var fold=0u;fold<${t.foldCount}u;fold++){validCandidate=validCandidate&&counts[fold]>0u&&${e};}if(!validCandidate){continue;}
var previous=0.0;var objective=0.0;for(var step=0u;step<${o+n}u;step++){var next=3.402823e38;var trainBelow=0u;var predictionBelow=0u;for(var row=0u;row<${o}u;row++){trainBelow+=u32(nearest[row]<=previous);if(nearest[row]>previous){next=min(next,nearest[row]);}}for(var sample=0u;sample<${n}u;sample++){predictionBelow+=u32(predictionDistances[sample]<=previous);if(predictionDistances[sample]>previous){next=min(next,predictionDistances[sample]);}}if(next==3.402823e38){break;}objective+=abs(f32(trainBelow)/${l(o)}-f32(predictionBelow)/${l(n)})*(next-previous);previous=next;}
if(objective<best){best=objective;selected=candidate;}}
state[stateOffset+1u]=${l(a.candidateCount??8)};if(selected==0xffffffffu){state[stateOffset]=2.0;return;}state[stateOffset+2u]=best;state[stateOffset+3u]=f32(selected);for(var row=0u;row<${o}u;row++){folds[foldsOffset+row]=candidates[candidatesOffset+selected*${o}u+row];}`}}return{state:s,adaptiveNeighbors:x,nodes:[...g,c(e,{id:`${r}-design`,operation:`GPUSpatialCrossValidation`,variant:a.mode,invocationCount:1,bindings:p,declarations:`${f}\n${h}`,body:m}),..._]}}function ze(e){return{positions:e.positions,blocks:!e.design||e.design.mode===`groups`||e.design.mode===`balanced-blocks`?e.blocks:void 0,mask:e.mask,...e.output,...Object.fromEntries(Y(e.design).map((e,t)=>[`design input ${t}`,e])),...Z(e.design),designDiagnostics:e.design?.diagnostics}}function Be(e){let t=e.positions.length,n=e.design;return n?n.mode===`knndm`&&n.candidateMethod===`continuous-range`?{...n.parameters?{}:{"range search parameters":5},"range search state":9,"range search distances":(t+n.predictionPositions.length)*t,...n.polygons?{"range polygon scratch":G(t)}:{}}:n.mode===`knndm`&&n.candidateMethod===`hierarchical`?{"design state":4,"hierarchical kNNDM candidates":t*O(t,e.foldCount,n.candidateCount)}:{"design state":4+(n.mode===`nndm`?t:0),...n.mode===`environmental`?{"environmental centered features":t*n.featureCount,"environmental rounding zero":1}:{},...n.mode===`nndm`?{"NNDM distances":t*t}:{},...n.mode===`knndm`&&!n.candidates?{"generated kNNDM candidates":t*(n.candidateCount??8),"generated kNNDM centered features":t*2,"generated kNNDM rounding zero":1}:{}}:{"block order":2*t}}function $(e,n,i){t(e,n,ze(i)),r(e.device,n,Be(i))}var Ve=65536,He=64,Ue=class{id;spatialContext;props;constructor(e){e=q(e),this.props=e,this.id=e.id??`spatial-cross-validation`,this.spatialContext=re(this.id,e.spatialContext);let t=e.positions.length;if(Re(this.id,e),f(this.id,`rows`,t,1,Ve),f(this.id,`foldCount`,e.foldCount,2,He),!Number.isInteger(e.seed??0)||(e.seed??0)<0||(e.seed??0)>4294967295||!Number.isFinite(e.bufferDistance??0)||(e.bufferDistance??0)<0||(e.bufferDistance??0)>0xde0b6b3a7640000)throw Error(`${this.id}: invalid seed or distance`);for(let[n,r,i]of[[e.positions,`float32x2`,t],[e.blocks,`uint32`,t],[e.mask,`uint32`,t],[e.output.folds,`uint32`,t],[e.output.training,`uint32`,t*e.foldCount],[e.output.testing,`uint32`,t*e.foldCount],[e.output.counts,`uint32`,3*e.foldCount],[e.output.status,`uint32`,e.foldCount]])if(n&&(p(n,[r],this.id),n.length!==i))throw Error(`${this.id}: shape mismatch`);let n=e.design?.mode===`knndm`&&e.design.candidateMethod===`continuous-range`?[]:[`diagnostics`];g(this.id,{...e.output,diagnostics:e.design?.diagnostics},[[`folds`,...n],{read:[`folds`,...n],write:[`training`,`testing`]},{read:[`folds`,`training`,`testing`],write:[`counts`,`status`]}]),m(this.id,Object.values(e.output),[e.positions,...!e.design||e.design.mode===`groups`||e.design.mode===`balanced-blocks`?[e.blocks]:[],...e.mask?[e.mask]:[]])}getCommandNodes(e){let{props:t,id:n}=this;$(e,n,t);let r=t.positions.length;u(n,e,[t.positions,!t.design||t.design.mode===`groups`||t.design.mode===`balanced-blocks`?t.blocks:void 0,t.mask,...Object.values(t.output)]),(t.design?.mode===`balanced-blocks`||t.design?.mode===`knndm`&&(t.design.candidateMethod===`hierarchical`||t.design.candidateMethod===`continuous-range`))&&u(n,e,[...Y(t.design),...Object.values(Z(t.design)),t.design.diagnostics]);let a=t.design?Q(e,t,n):void 0,o=a?void 0:i(e,`${n}-block-order`,`uint32`,2*r),s=`${b}
fn isUsableRow(row: u32) -> bool {
  return isFiniteBits(positions[positionsOffset + row * 2u]) &&
    isFiniteBits(positions[positionsOffset + row * 2u + 1u])${t.mask?` && mask[maskOffset + row] != 0u`:``};
}`,l=[{name:`positions`,view:t.positions,type:`f32`,access:`read`},...t.mask?[{name:`mask`,view:t.mask,type:`u32`,access:`read`}]:[]];return[...a?.nodes??[c(e,{id:`${n}-block-order`,operation:`GPUSpatialCrossValidation`,variant:`block-order`,invocationCount:r,bindings:[...l,{name:`blocks`,view:t.blocks,type:`u32`,access:`read`},{name:`blockOrder`,view:o,type:`u32`,access:`read_write`}],declarations:`${s}
fn philoxMulHiLo(a: u32, b: u32) -> vec2<u32> {
  let aLow = a & 0xffffu;
  let aHigh = a >> 16u;
  let bLow = b & 0xffffu;
  let bHigh = b >> 16u;
  let lowLow = aLow * bLow;
  let highLow = aHigh * bLow;
  let lowHigh = aLow * bHigh;
  let highHigh = aHigh * bHigh;
  let middle = (lowLow >> 16u) + (highLow & 0xffffu) + (lowHigh & 0xffffu);
  let high = highHigh + (highLow >> 16u) + (lowHigh >> 16u) + (middle >> 16u);
  return vec2<u32>(high, a * b);
}

// The low word below (2^32 mod bound) belongs to a short residue interval. The caller
// retries with a fresh address when the result is bound. Requires a positive bound.
fn philoxBelow(word: u32, bound: u32) -> u32 {
  let product = philoxMulHiLo(word, bound);
  let threshold = (0u - bound) % bound;
  return select(product.x, bound, product.y < threshold);
}

fn philoxRound(counter: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let product0 = philoxMulHiLo(3528531795u, counter.x);
  let product1 = philoxMulHiLo(3449720151u, counter.z);
  return vec4<u32>(
    product1.x ^ counter.y ^ key.x,
    product1.y,
    product0.x ^ counter.w ^ key.y,
    product0.y
  );
}

fn philox4x32(counterIn: vec4<u32>, keyIn: vec2<u32>) -> vec4<u32> {
  var counter = counterIn;
  var key = keyIn;
  for (var roundIndex = 0u; roundIndex < 9u; roundIndex = roundIndex + 1u) {
    counter = philoxRound(counter, key);
    key = key + vec2<u32>(2654435769u, 3144134277u);
  }
  return philoxRound(counter, key);
}

fn philoxUnitFloat(word: u32) -> f32 {
  return f32(word >> 8u) * (1.0 / 16777216.0);
}

// Uniform in the open interval (0, 1), for log() and inverse-CDF draws. The top 23 bits plus one
// half are exact in f32, so the result lies in [2^-24, 1 - 2^-24] and neither end is reachable.
// (The 24-bit form (f32(word >> 8u) + 0.5) / 16777216.0 rounds to exactly 1.0 for the largest word.)
fn philoxOpenUnitFloat(word: u32) -> f32 {
  return (f32(word >> 9u) + 0.5) * (1.0 / 8388608.0);
}
`,body:`var key = 0u;
var representative = 0u;
if (isUsableRow(index)) {
  let blockId = blocks[blocksOffset + index];
  let random = philox4x32(vec4<u32>(blockId, 0u, 0u, 0u), vec2<u32>(${t.seed??0}u, ${w.spatialCrossValidationBlockOrder.id}u));
  key = random.x;
  representative = 1u;
  for (var other = 0u; other < index; other++) {
    if (blocks[blocksOffset + other] == blockId && isUsableRow(other)) { representative = 0u; break; }
  }
}
blockOrder[blockOrderOffset + 2u * index] = key;
blockOrder[blockOrderOffset + 2u * index + 1u] = representative;`}),c(e,{id:`${n}-assign`,operation:`GPUSpatialCrossValidation`,variant:`assign`,invocationCount:r,bindings:[...l,{name:`blocks`,view:t.blocks,type:`u32`,access:`read`},{name:`blockOrder`,view:o,type:`u32`,access:`read`},{name:`folds`,view:t.output.folds,type:`u32`,access:`read_write`}],declarations:s,body:`var fold = 0xffffffffu;
if (isUsableRow(index)) {
  let blockId = blocks[blocksOffset + index];
  let key = blockOrder[blockOrderOffset + 2u * index];
  // Rank of this block among the blocks that hold a usable row, by (key, block id).
  var rank = 0u;
  for (var other = 0u; other < ${r}u; other++) {
    if (blockOrder[blockOrderOffset + 2u * other + 1u] != 0u) {
      let otherKey = blockOrder[blockOrderOffset + 2u * other];
      if (otherKey < key || (otherKey == key && blocks[blocksOffset + other] < blockId)) { rank++; }
    }
  }
  fold = rank % ${t.foldCount}u;
}
folds[foldsOffset + index] = fold;`})],c(e,{id:`${n}-masks`,operation:`GPUSpatialCrossValidation`,variant:`buffered-masks`,declarations:T(t.bufferDistance??0),invocationCount:r*t.foldCount,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`folds`,view:t.output.folds,type:`u32`,access:`read`},...a?.adaptiveNeighbors?[{name:`adaptiveNeighbors`,view:a.adaptiveNeighbors,type:`u32`,access:`read`}]:[],...a?[{name:`designState`,view:a.state,type:`f32`,access:`read`}]:[],{name:`training`,view:t.output.training,type:`u32`,access:`read_write`},{name:`testing`,view:t.output.testing,type:`u32`,access:`read_write`}],body:`let fold = index / ${r}u;
let row = index % ${r}u;
let assigned = folds[foldsOffset + row];
let test = assigned == fold;
var train = assigned < ${t.foldCount}u && !test;
${a?`train = train && designState[designStateOffset] == 0.0;`:``}
if (train) {
  let position = vec2<f32>(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
  for (var other = 0u; other < ${r}u; other++) {
    if (folds[foldsOffset + other] == fold) {
      let otherPosition = vec2<f32>(positions[positionsOffset + other * 2u], positions[positionsOffset + other * 2u + 1u]);
      if (isWithinValidationRadius(position, otherPosition, 0.0)) { train = false; break; }
      ${a?.adaptiveNeighbors?`let neighbor = adaptiveNeighbors[adaptiveNeighborsOffset + other];
      if (neighbor == 0xffffffffu) { train = false; break; }
      let boundary = vec2<f32>(positions[positionsOffset + neighbor * 2u], positions[positionsOffset + neighbor * 2u + 1u]);
      if (isWithinValidationNeighbor(position, otherPosition, boundary)) { train = false; break; }`:``}
    }
  }
}
training[trainingOffset + index] = select(0u, 1u, train);
testing[testingOffset + index] = select(0u, 1u, test);`}),c(e,{id:`${n}-counts`,operation:`GPUSpatialCrossValidation`,variant:`counts`,invocationCount:t.foldCount,bindings:[{name:`folds`,view:t.output.folds,type:`u32`,access:`read`},{name:`training`,view:t.output.training,type:`u32`,access:`read`},{name:`testing`,view:t.output.testing,type:`u32`,access:`read`},{name:`counts`,view:t.output.counts,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],body:`var train = 0u; var test = 0u; var valid = 0u;
for (var row = 0u; row < ${r}u; row++) {
 train += training[trainingOffset + index * ${r}u + row]; test += testing[testingOffset + index * ${r}u + row]; valid += select(0u, 1u, folds[foldsOffset + row] < ${t.foldCount}u);
}
counts[countsOffset + 3u * index] = train;
counts[countsOffset + 3u * index + 1u] = test;
counts[countsOffset + 3u * index + 2u] = valid - train - test;
status[statusOffset + index] = select(0u, 1u, train == 0u) | select(0u, 2u, test == 0u);`})]}};export{q as a,Y as i,$ as n,Z as r,Ue as t};