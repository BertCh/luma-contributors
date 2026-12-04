import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as r,O as i,_ as a,d as o,j as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as u,d,n as f,v as p}from"./construction-snapshot-DoJVhTks.js";import{t as m}from"./gpu-bvh-Wy3tTKzy.js";import{t as h}from"./gpu-sort-DJW-ayr2.js";import{o as g,s as _,u as ee,x as te}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as v,a as ne,p as y}from"./wgsl-common-BKrfDSni.js";import{t as b}from"./exact-float32-product-wgsl-xcsNQi7t.js";import{n as x}from"./uint64-wgsl-j3I60ZlC.js";import{n as re,t as S}from"./exact-geometry-wgsl-CRlROAfp.js";import{n as C}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as w}from"./gpu-scan-DYqXBYCv.js";import{b as T}from"./spatial-context-DmS4L1rK.js";function ie(t,n,r,i){e(t,n>=1,`needs at least one segment row; received ${n}`),e(t,r>=1,`output.ringOffsets needs at least two rows (one ring); received ${r+1}`),e(t,i>=1,`output.positions must not be empty; received ${i}`)}function E(e,t,r){n(e,Object.fromEntries(D(t)),{separateDispatches:!0});let i=(t,r)=>{n(e,r),c(e,Object.values(r),t)};i([],{segmentRings:t.segmentRings,segmentVertices:t.segmentVertices,segmentFlags:r?t.segmentFlags:void 0}),i([t.segmentVertices],{positions:t.positions}),i([t.positions,t.ringOffsets],{ringAreas:t.ringAreas,ringIsHole:t.ringIsHole}),i([t.positions,t.ringOffsets],{ringShells:t.ringShells}),t.polygons&&(i([t.ringGroups],{shellGroups:t.polygons.shellGroups}),i([],{"polygons.ringOffsets":t.polygons.ringOffsets,"polygons.polygonOffsets":t.polygons.polygonOffsets,"polygons.featureOffsets":t.polygons.featureOffsets}),i([t.positions,t.ringOffsets,t.polygons.ringOffsets],{"polygons.positions":t.polygons.positions})),i([],{"status.count":t.status.count,"status.overflow":t.status.overflow,"status.requiredCount":t.status.requiredCount}),i([t.segmentFlags],{"status.candidateOverflow":t.status.candidateOverflow}),i([t.status.candidateOverflow,t.status.overflow],{"status.complete":t.status.complete}),i([t.polygons?.featureOffsets],{"status.polygonCount":t.status.polygonCount}),i([],{"status.openSegmentCount":t.status.openSegmentCount,"status.touchingSegmentCount":t.status.touchingSegmentCount})}function D(e){let{kind:t,...n}=e.polygons??{},{status:r,polygons:i,...a}=e;return[...Object.entries(a).map(([e,t])=>[`output.${e}`,t]),...Object.entries(n).map(([e,t])=>[`output.polygons.${e}`,t]),...Object.entries(r).map(([e,t])=>[`output.status.${e}`,t])]}function O(e){return D(e).map(([,e])=>e)}var ae=2**-149;function oe(t){return e(t.id??`segment-ring-assembly`,!t.count||!t.segmentStatus||t.count===t.segmentStatus.count,`count and segmentStatus.count must identify the same view`),e(t.id??`segment-ring-assembly`,!t.output.status.polygonCount||!!t.output.polygons,`output.status.polygonCount requires output.polygons`),e(t.id??`segment-ring-assembly`,!t.segmentStatus||!!(t.segmentStatus.count&&t.segmentStatus.overflow),`segmentStatus must supply count and overflow views`),Object.freeze({...f(t,[`id`,`endpoints`,`count`,`segmentStatus`,`groups`,`pairedOpposites`,`vertexTolerance`,`interiorSide`,`normalizeWinding`,`spatialContext`,`cancelOpposingSegments`,`splitTouchingRings`,`output`]),count:t.count??t.segmentStatus?.count,segmentStatus:t.segmentStatus&&f(t.segmentStatus,[`count`,`overflow`,`candidateOverflow`]),spatialContext:t.spatialContext&&u(t.spatialContext),output:Object.freeze({...f(t.output,[`ringOffsets`,`positions`,`ringAreas`,`ringIsHole`,`ringShells`,`ringGroups`,`segmentRings`,`segmentVertices`,`segmentFlags`,`polygons`,`status`]),status:f(t.output.status,[`count`,`overflow`,`requiredCount`,`candidateOverflow`,`complete`,`polygonCount`,`openSegmentCount`,`touchingSegmentCount`]),polygons:t.output.polygons&&f(t.output.polygons,[`kind`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`shellGroups`])})})}function k(e,t){let{output:n}=t;s(t.endpoints,[`float32x4`],`${e} endpoints`);let r=t.endpoints.length;if(ie(e,r,n.ringOffsets.length-1,n.positions.length),t.vertexTolerance!==void 0&&l(e,`vertexTolerance`,t.vertexTolerance,ae),t.interiorSide!==void 0&&![`left`,`right`].includes(t.interiorSide))throw Error(`${e} interiorSide must be 'left' or 'right'`);for(let[r,i]of[[`count`,t.count],[`segmentStatus.count`,t.segmentStatus?.count],[`segmentStatus.overflow`,t.segmentStatus?.overflow],[`segmentStatus.candidateOverflow`,t.segmentStatus?.candidateOverflow],[`output.status.candidateOverflow`,n.status.candidateOverflow],[`output.status.complete`,n.status.complete],[`output.status.polygonCount`,n.status.polygonCount],[`output.status.count`,n.status.count],[`output.status.overflow`,n.status.overflow],[`output.status.requiredCount`,n.status.requiredCount],[`output.status.openSegmentCount`,n.status.openSegmentCount],[`output.status.touchingSegmentCount`,n.status.touchingSegmentCount]])if(i&&(p(i,`${e} ${r}`),i.length<1))throw Error(`${e} ${r} must contain one uint32 row`);if(t.groups&&(p(t.groups,`${e} groups`),t.groups.length!==r))throw Error(`${e} groups length must equal the segment row count`);if(n.ringGroups&&!t.groups)throw Error(`${e} output.ringGroups needs the groups input`);p(n.ringOffsets,`${e} output.ringOffsets`),s(n.positions,[`float32x2`],`${e} output.positions`);let i=n.ringOffsets.length-1;for(let[t,r]of[[`ringIsHole`,n.ringIsHole],[`ringShells`,n.ringShells],[`ringGroups`,n.ringGroups]])if(r&&(p(r,`${e} output.${t}`),r.length!==i))throw Error(`${e} output.${t} length must equal the ring capacity`);if(n.ringAreas&&(s(n.ringAreas,[`float32`],`${e} output.ringAreas`),n.ringAreas.length!==i))throw Error(`${e} output.ringAreas length must equal the ring capacity`);if(n.polygons){let{polygons:r}=n;if(s(r.positions,[`float32x2`],`${e} output.polygons.positions`),r.positions.length!==n.positions.length)throw Error(`${e} output.polygons.positions must match output.positions length`);if(r.shellGroups){if(!t.groups)throw Error(`${e} output.polygons.shellGroups needs the groups input`);if(p(r.shellGroups,`${e} output.polygons.shellGroups`),r.shellGroups.length!==i)throw Error(`${e} output.polygons.shellGroups must have ${i} rows (the ring capacity)`)}for(let[t,n,a]of[[`ringOffsets`,r.ringOffsets,i+1],[`polygonOffsets`,r.polygonOffsets,i+1],[`featureOffsets`,r.featureOffsets,i+1]])if(p(n,`${e} output.polygons.${t}`),n.length!==a)throw Error(`${e} output.polygons.${t} must have ${a} rows`)}for(let[t,i]of[[`segmentRings`,n.segmentRings],[`segmentVertices`,n.segmentVertices],[`segmentFlags`,n.segmentFlags]])if(i&&(p(i,`${e} output.${t}`),i.length!==r))throw Error(`${e} output.${t} length must equal the segment row count`);E(e,n,!!t.pairedOpposites),c(e,O(n),[t.endpoints,t.count,t.segmentStatus?.overflow,t.segmentStatus?.candidateOverflow,t.groups])}var A=`
const RING_FULL_EXPONENT_BITS: u32 = 0x7f000000u; // 2^127

fn ringCoordinateMagnitude(value: f32) -> u32 {
  return bitcast<u32>(value) & 0x7fffffffu;
}

fn ringNeedsExactPoint(point: vec2f) -> bool {
  return ringNeedsExactWord(bitcast<u32>(point.x)) || ringNeedsExactWord(bitcast<u32>(point.y));
}

fn ringNeedsExactWord(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return (magnitude != 0u && magnitude < 0x00800000u) ||
    (magnitude >= 1451229184u && magnitude < 0x7f800000u);
}

fn ringFullExponentPoint(point: vec2f) -> bool {
  return max(ringCoordinateMagnitude(point.x), ringCoordinateMagnitude(point.y)) >= RING_FULL_EXPONENT_BITS;
}

fn ringAxisNeedsScaling(first: f32, second: f32) -> bool {
  let opposite = ((bitcast<u32>(first) ^ bitcast<u32>(second)) >> 31u) != 0u;
  let large = max(ringCoordinateMagnitude(first), ringCoordinateMagnitude(second)) >= RING_FULL_EXPONENT_BITS;
  return opposite && large;
}

fn ringExtentNeedsScaling(first: vec2f, second: vec2f) -> bool {
  return ringAxisNeedsScaling(first.x, second.x) || ringAxisNeedsScaling(first.y, second.y);
}

// Shift the exponent for normal results so the compiler cannot reassociate the subtraction
// before scaling. A tiny component cannot affect the maximum on this route.
fn ringQuarterCoordinate(value: f32) -> f32 {
  if (ringCoordinateMagnitude(value) < 0x01800000u) { return value * 0.25; }
  return bitcast<f32>(bitcast<u32>(value) - 0x01000000u);
}

fn ringQuarterPoint(point: vec2f) -> vec2f {
  return vec2f(ringQuarterCoordinate(point.x), ringQuarterCoordinate(point.y));
}
`,se=`
${ne}
fn ringWideOrderedBits(value: f32) -> u32 {
  if ((bitcast<u32>(value) & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return getOrderedKey(value);
}

fn ringWideCompare(first: f32, second: f32) -> i32 {
  let firstKey = ringWideOrderedBits(first);
  let secondKey = ringWideOrderedBits(second);
  return select(select(0, -1, firstKey < secondKey), 1, firstKey > secondKey);
}

fn ringWidePointsEqual(first: vec2f, second: vec2f) -> bool {
  return ringWideCompare(first.x, second.x) == 0 && ringWideCompare(first.y, second.y) == 0;
}

fn ringWideMinimum(first: f32, second: f32) -> f32 {
  return select(second, first, ringWideCompare(first, second) < 0);
}

fn ringWideMaximum(first: f32, second: f32) -> f32 {
  return select(second, first, ringWideCompare(first, second) > 0);
}

fn ringWideMinimumPoint(first: vec2f, second: vec2f) -> vec2f {
  return vec2f(ringWideMinimum(first.x, second.x), ringWideMinimum(first.y, second.y));
}

fn ringWideMaximumPoint(first: vec2f, second: vec2f) -> vec2f {
  return vec2f(ringWideMaximum(first.x, second.x), ringWideMaximum(first.y, second.y));
}

fn ringWidenSubnormalBound(value: f32, lower: bool) -> f32 {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x00800000u) { return value; }
  let negative = (bitcast<u32>(value) >> 31u) != 0u;
  if (lower) { return bitcast<f32>(select(0u, 0x80800000u, negative)); }
  return bitcast<f32>(select(0x00800000u, 0u, negative));
}
`,ce=`
${se}
${x}
${b(19)}
const RING_WIDE_WORDS: u32 = 19u;
alias RingWideSum = array<u32, 19>;

fn ringWideSign(sum: ptr<function, RingWideSum>) -> i32 {
  if (((*sum)[RING_WIDE_WORDS - 1u] >> 31u) != 0u) { return -1; }
  for (var word = 0u; word < RING_WIDE_WORDS; word++) {
    if ((*sum)[word] != 0u) { return 1; }
  }
  return 0;
}

fn ringWideAddProduct(sum: ptr<function, RingWideSum>, first: u32, second: u32, subtract: bool) {
  addExactFloat32Product(sum, first, second, 1u, subtract);
}

fn ringWideAddEdge(sum: ptr<function, RingWideSum>, first: vec2f, second: vec2f, subtract: bool) {
  ringWideAddProduct(sum, bitcast<u32>(first.x), bitcast<u32>(second.y), subtract);
  ringWideAddProduct(sum, bitcast<u32>(first.y), bitcast<u32>(second.x), !subtract);
}

fn ringWideAddOrientation(sum: ptr<function, RingWideSum>, first: vec2f, vertex: vec2f, last: vec2f) {
  ringWideAddEdge(sum, first, vertex, false);
  ringWideAddEdge(sum, vertex, last, false);
  ringWideAddEdge(sum, last, first, false);
}

fn ringWideCross(first: vec2f, second: vec2f, third: vec2f, fourth: vec2f) -> i32 {
  var sum: RingWideSum;
  // cross(second - first, fourth - third), expanded before subtracting.
  ringWideAddEdge(&sum, second, fourth, false);
  ringWideAddEdge(&sum, second, third, true);
  ringWideAddEdge(&sum, first, fourth, true);
  ringWideAddEdge(&sum, first, third, false);
  return ringWideSign(&sum);
}

fn ringWideDistanceWithin(first: f32, second: f32, toleranceBits: u32) -> bool {
  let order = ringWideCompare(first, second);
  if (order == 0) { return true; }
  if (toleranceBits == 0u) { return false; }
  var difference: RingWideSum;
  let oneBits = 0x3f800000u;
  ringWideAddProduct(&difference, bitcast<u32>(first), oneBits, order < 0);
  ringWideAddProduct(&difference, bitcast<u32>(second), oneBits, order > 0);
  ringWideAddProduct(&difference, toleranceBits, oneBits, true);
  return ringWideSign(&difference) <= 0;
}
`,le=`
fn ringWideMerge(sum: ptr<function, RingWideSum>, other: ptr<function, RingWideSum>) {
  var carry = 0u;
  for (var word = 0u; word < RING_WIDE_WORDS; word++) {
    let previous = (*sum)[word];
    let partial = previous + (*other)[word];
    let total = partial + carry;
    (*sum)[word] = total;
    carry = select(0u, 1u, partial < previous || total < partial);
  }
}

fn ringWideMakeMagnitude(sum: ptr<function, RingWideSum>) -> u32 {
  let sign = (*sum)[RING_WIDE_WORDS - 1u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    for (var word = 0u; word < RING_WIDE_WORDS; word++) {
      let total = ~(*sum)[word] + carry;
      (*sum)[word] = total;
      carry = select(0u, 1u, total == 0u && carry != 0u);
    }
  }
  return sign;
}

// Converts sum in place to its unsigned magnitude. Returns the signed binary32 area bits and
// a flag when the exact magnitude exceeds FLOAT32_MAX.
fn ringWideArea(sum: ptr<function, RingWideSum>) -> vec2u {
  let sign = ringWideMakeMagnitude(sum);
  var word = RING_WIDE_WORDS;
  loop {
    if (word == 0u) { return vec2u(0u); }
    word--;
    if ((*sum)[word] != 0u) { break; }
  }
  // The sum is twice the area: word zero's least bit has area weight 2^-299.
  let highestBit = word * 32u + u32(firstLeadingBit((*sum)[word]));
  if (highestBit < 173u) { return vec2u(sign | 0x00800000u, 0u); }
  if (highestBit > 426u) { return vec2u(sign | 0x7f7fffffu, 1u); }
  let shift = highestBit - 23u;
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var significand = (*sum)[firstWord] >> bit;
  if (bit != 0u) { significand |= (*sum)[firstWord + 1u] << (32u - bit); }
  significand &= 0x00ffffffu;
  let halfway = shift - 1u;
  let halfwayWord = halfway / 32u;
  let halfwayMask = 1u << (halfway % 32u);
  let halfwaySet = ((*sum)[halfwayWord] & halfwayMask) != 0u;
  let atMaximum = highestBit == 426u && significand == 0x00ffffffu;
  var sticky = false;
  if (halfwaySet || atMaximum) {
    sticky = ((*sum)[halfwayWord] & (halfwayMask - 1u)) != 0u;
    for (var lowerWord = 0u; lowerWord < halfwayWord; lowerWord++) {
      sticky = sticky || (*sum)[lowerWord] != 0u;
    }
  }
  if (atMaximum && (halfwaySet || sticky)) { return vec2u(sign | 0x7f7fffffu, 1u); }
  significand += select(0u, 1u, halfwaySet && (sticky || (significand & 1u) != 0u));
  // Adding the rounded mantissa allows its carry to increment the exponent.
  let exponent = highestBit - 172u;
  let magnitude = ((exponent - 1u) << 23u) + significand;
  return vec2u(sign | magnitude, 0u);
}
`;function j(e){let t=4294967295;return`
const RING_SHELL_INTERNAL_NODE_COUNT: u32 = ${e}u;
const RING_SHELL_TRAVERSAL_END: u32 = ${t}u;

// Inclusive bounds in (minX, minY, maxX, maxY) order.
fn boundsContain(outer: vec4f, inner: vec4f) -> bool {
  return outer.x <= inner.x && outer.y <= inner.y && outer.z >= inner.z && outer.w >= inner.w;
}

fn findShell(startNode: u32, holeBounds: vec4f) -> vec2u {
  var node = startNode;
  while (node != ${t}u) {
    let minimum = vec2f(nodeMinima[nodeMinimaOffset + 2u * node], nodeMinima[nodeMinimaOffset + 2u * node + 1u]);
    let maximum = vec2f(nodeMaxima[nodeMaximaOffset + 2u * node], nodeMaxima[nodeMaximaOffset + 2u * node + 1u]);
    let contains = boundsContain(vec4f(minimum, maximum), holeBounds);
    if (contains && node < RING_SHELL_INTERNAL_NODE_COUNT) {
      node = 2u * node + 1u;
      continue;
    }
    var shell = RING_SHELL_TRAVERSAL_END;
    if (contains) { shell = leafIds[leafIdsOffset + node - RING_SHELL_INTERNAL_NODE_COUNT]; }
    // Ascend through completed right children to the next subtree.
    loop {
      if (node == 0u || (node & 1u) == 1u) { break; }
      node = (node - 1u) / 2u;
    }
    node = select(node + 1u, RING_SHELL_TRAVERSAL_END, node == 0u);
    if (shell != RING_SHELL_TRAVERSAL_END) { return vec2u(shell, node); }
  }
  return vec2u(RING_SHELL_TRAVERSAL_END);
}
`}function ue(e,t){let{id:n,operation:r}=t,i=t.isHole.length,a=2**Math.ceil(Math.log2(i)),o=2*a-1,s=(t,r)=>te(`${n}-${t}`,t=>d(e,t,`uint32`,r),`${n}-internal-${t}`),c=t.records??s(`records`,i*3),l=t=>d(e,`${n}-${t}`,`uint32`,i),u=l(`low-keys`),f=l(`high-keys`),p=l(`rows`),g=l(`sorted-low-keys`),ee=l(`low-rows`),y=l(`ordered-high-keys`),b=l(`sorted-high-keys`),x=l(`sorted-rows`),re=d(e,`${n}-minima`,`float32x2`,i),S=d(e,`${n}-maxima`,`float32x2`,i),C=[_(e,{id:`${n}-records`,operation:r,variant:`shell-records`,bindings:[{name:`areas`,view:t.areas,type:`f32`,access:`read`},{name:`isHole`,view:t.isHole,type:`u32`,access:`read`},{name:`count`,view:t.count,type:`u32`,access:`read`},...t.groups?[{name:`groups`,view:t.groups,type:`u32`,access:`read`}]:[],{name:`records`,view:c,type:`u32`,access:`read_write`}],invocationCount:i,body:`let base = recordsOffset + 3u * index;
  records[base] = bitcast<u32>(areas[areasOffset + index]);
  records[base + 1u] = select(2u, isHole[isHoleOffset + index], index < count[countOffset]);
  records[base + 2u] = ${t.groups?`groups[groupsOffset + index]`:`0u`};`}),_(e,{id:`${n}-keys`,operation:r,variant:`shell-keys`,bindings:[{name:`bounds`,view:t.bounds,type:`f32`,access:`read`},{name:`records`,view:c,type:`u32`,access:`read`},{name:`lowKeys`,view:u,type:`u32`,access:`read_write`},{name:`highKeys`,view:f,type:`u32`,access:`read_write`},{name:`rows`,view:p,type:`u32`,access:`read_write`}],invocationCount:i,declarations:`${ne}\n${v}\n${A}`,body:`let base = recordsOffset + 3u * index;
  var low = 0xffffffffu;
  var high = 0xffffffffu;
  if ((records[base + 1u] & 3u) == 0u) {
    // Near the float32 ceiling, make the scaling explicit in the bits so fast math cannot
    // reassociate the two unscaled bounds into an overflowing sum.
    let boundsBase = boundsOffset + 4u * index;
    let minimum = vec2f(bounds[boundsBase], bounds[boundsBase + 1u]);
    let maximum = vec2f(bounds[boundsBase + 2u], bounds[boundsBase + 3u]);
    var center = vec2f(0.0);
    if (ringFullExponentPoint(minimum) || ringFullExponentPoint(maximum)) {
      center = (ringQuarterPoint(minimum) + ringQuarterPoint(maximum)) * 2.0;
    } else {
      center = 0.5 * minimum + 0.5 * maximum;
    }
    let coordinateKeyX = getOrderedKey(center.x);
    let coordinateKeyY = getOrderedKey(center.y);
    low = spreadBits(coordinateKeyX & 0xffffu) | (spreadBits(coordinateKeyY & 0xffffu) << 1u);
    high = spreadBits(coordinateKeyX >> 16u) | (spreadBits(coordinateKeyY >> 16u) << 1u);
  }
  lowKeys[lowKeysOffset + index] = low;
  highKeys[highKeysOffset + index] = high;
  rows[rowsOffset + index] = index;`}),...new h({id:`${n}-sort-low`,keys:u,values:p,outputKeys:g,outputValues:ee,algorithm:`radix`}).getCommandNodes(e),_(e,{id:`${n}-order-high-keys`,operation:r,variant:`shell-order-high-keys`,bindings:[{name:`highKeys`,view:f,type:`u32`,access:`read`},{name:`rows`,view:ee,type:`u32`,access:`read`},{name:`orderedKeys`,view:y,type:`u32`,access:`read_write`}],invocationCount:i,body:`orderedKeys[orderedKeysOffset + index] = highKeys[highKeysOffset + rows[rowsOffset + index]];`}),...new h({id:`${n}-sort-high`,keys:y,values:ee,outputKeys:b,outputValues:x,algorithm:`radix`}).getCommandNodes(e),_(e,{id:`${n}-gather`,operation:r,variant:`shell-gather`,bindings:[{name:`bounds`,view:t.bounds,type:`f32`,access:`read`},{name:`records`,view:c,type:`u32`,access:`read`},{name:`rows`,view:x,type:`u32`,access:`read`},{name:`minima`,view:re,type:`f32`,access:`read_write`},{name:`maxima`,view:S,type:`f32`,access:`read_write`}],invocationCount:i,declarations:se,body:`let ring = rows[rowsOffset + index];
  let kind = records[recordsOffset + 3u * ring + 1u] & 3u;
  let unused = kind != 0u;
  let base = boundsOffset + 4u * ring;
  // Widen only the pruning boxes where BVH float arithmetic could flush a subnormal bound.
  minima[minimaOffset + 2u * index] = select(ringWidenSubnormalBound(bounds[base], true), 3.402823466e+38, unused);
  minima[minimaOffset + 2u * index + 1u] = select(ringWidenSubnormalBound(bounds[base + 1u], true), 3.402823466e+38, unused);
  maxima[maximaOffset + 2u * index] = select(ringWidenSubnormalBound(bounds[base + 2u], false), -3.402823466e+38, unused);
  maxima[maximaOffset + 2u * index + 1u] = select(ringWidenSubnormalBound(bounds[base + 3u], false), -3.402823466e+38, unused);`})],w=new m({id:`${n}-bvh`,minima:re,maxima:S,sourceIds:x,leafCapacity:a,nodeMinima:d(e,`${n}-node-minima`,`float32x2`,o),nodeMaxima:d(e,`${n}-node-maxima`,`float32x2`,o),nodeChildren:d(e,`${n}-node-children`,`uint32x2`,o),leafIds:t.leafIds??s(`leaf-ids`,a),count:d(e,`${n}-count`,`uint32`,1),overflow:d(e,`${n}-overflow`,`uint32`,1)});return C.push(...w.getCommandNodes(e)),{records:c,bvh:w,nodes:C,candidateTraversalWGSL:j(w.internalNodeCount)}}function M(e,t,n,i){r(e,t,n,i,`reduce the segment or ring capacity`),a(t,`${n} byteLength`,i,0,e.limits.maxBufferSize)}function N(e,t,n,r,a,s={records:`shell records`,bounds:`shell bounds`,hierarchy:`shell BVH nodes`}){let c=o(r),l=r*3,u=Uint32Array.BYTES_PER_ELEMENT;M(e,t,s.records,l*u),M(e,t,s.bounds,r*4*u),M(e,t,s.hierarchy,(2*c-1)*2*u);let d=Math.min(r,Math.floor(Math.min(n,a-1)/3)),f=[],p=d===r;if(r<3||d<2)return{leafCapacity:c,partitions:f,indexByRing:p};let m=Math.min(4294967295,Math.floor(Math.min(e.limits.maxStorageBufferBindingSize,e.limits.maxBufferSize)/u)),h=[[`records`,l],[`ringOffsets`,r+1],[`leafIds`,c]],g=d*19;i(t,`shell exact area key words`,g,4294967295);let _=0;for(let[e,t]of h){let n=Math.min(g,_+Math.max(0,m-t));n!==_&&(f.push({binding:e,prefixWords:t,firstWord:_,endWord:n,wordCount:t+n-_}),_=n)}return i(t,`shell exact area key words`,g,_,`device binding and buffer sizes`),{leafCapacity:c,partitions:f,indexByRing:p}}function de(e,n,r){let{output:i}=r;t(e,n,{endpoints:r.endpoints,count:r.count,segmentOverflow:r.segmentStatus?.overflow,segmentCandidateOverflow:r.segmentStatus?.candidateOverflow,groups:r.groups,...Object.fromEntries(O(i).map((e,t)=>[`output ${t}`,e]))});let a=r.endpoints.length,o=i.ringOffsets.length-1,s=i.positions.length,{device:c}=e;return M(c,n,`ring counters scratch`,9*Uint32Array.BYTES_PER_ELEMENT),M(c,n,`segment word scratch`,a*Uint32Array.BYTES_PER_ELEMENT),M(c,n,`ring word scratch`,o*Uint32Array.BYTES_PER_ELEMENT),{segments:a,ringCapacity:o,vertexCapacity:s,shellScratch:i.ringShells||i.polygons?N(c,n,a,o,s):void 0}}function fe(e,t){let{id:n,output:r,ringScan:i,ringCount:a,counters:o,segments:s}=t,c=[],l=(e,t)=>({name:e,view:t,type:`u32`,access:`read`}),u=(e,t)=>({name:e,view:t,type:`u32`,access:`read_write`}),d=(t,r,i,a)=>_(e,{id:`${n}-${t}`,operation:`GPUSegmentRingAssembly`,variant:t,bindings:r,invocationCount:i,body:a});return c.push(d(`publish`,[l(`ringScan`,i),l(`ringCount`,a),l(`counters`,o),u(`outCount`,r.status.count),u(`outOverflow`,r.status.overflow),...r.status.requiredCount?[u(`outTotal`,r.status.requiredCount)]:[]],1,`let total = ringScan[ringScanOffset + ${s-1}u];
  let written = ringCount[ringCountOffset];
  outCount[outCountOffset] = written;
  outOverflow[outOverflowOffset] = select(0u, 1u, written < total || counters[countersOffset + 3u] != 0u);
  ${r.status.requiredCount?`outTotal[outTotalOffset] = total;`:``}`)),(r.status.openSegmentCount||r.status.touchingSegmentCount)&&c.push(d(`publish-counters`,[l(`counters`,o),...r.status.openSegmentCount?[u(`outOpen`,r.status.openSegmentCount)]:[],...r.status.touchingSegmentCount?[u(`outTouching`,r.status.touchingSegmentCount)]:[]],1,`${r.status.openSegmentCount?`outOpen[outOpenOffset] = counters[countersOffset] - counters[countersOffset + 2u];`:``}
  ${r.status.touchingSegmentCount?`outTouching[outTouchingOffset] = counters[countersOffset + 1u];`:``}`)),c}var pe=`${C}
${S}
fn ringExactTurnClass(origin: vec2f, vertex: vec2f, end: vec2f, side: i32) -> i32 {
  // Positive toward the interior side.
  let toward = side * SIDE_ORDER;
  if (toward < 0) { return 0; }
  if (toward > 0) { return 2; }
  // Collinear: behind the vertex (dot product negative) is the u-turn.
  var behind = false;
  if (vertex.x != origin.x) {
    behind = (vertex.x > origin.x && end.x < vertex.x) || (vertex.x < origin.x && end.x > vertex.x);
  } else if (vertex.y != origin.y) {
    behind = (vertex.y > origin.y && end.y < vertex.y) || (vertex.y < origin.y && end.y > vertex.y);
  }
  return select(1, 2, behind);
}
// Bit patterns of the two factors of term 'term' of
// cross(b - a, d - c) = bx dy - bx cy - ax dy + ax cy - by dx + by cx + ay dx - ay cx.
// The sign of the term is folded into the first factor.
fn ringCrossFactors(term: u32, a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> vec2u {
  let negate = 0x80000000u;
  switch (term) {
    case 0u: { return vec2u(bitcast<u32>(b.x), bitcast<u32>(d.y)); }
    case 1u: { return vec2u(bitcast<u32>(b.x) ^ negate, bitcast<u32>(c.y)); }
    case 2u: { return vec2u(bitcast<u32>(a.x) ^ negate, bitcast<u32>(d.y)); }
    case 3u: { return vec2u(bitcast<u32>(a.x), bitcast<u32>(c.y)); }
    case 4u: { return vec2u(bitcast<u32>(b.y) ^ negate, bitcast<u32>(d.x)); }
    case 5u: { return vec2u(bitcast<u32>(b.y), bitcast<u32>(c.x)); }
    case 6u: { return vec2u(bitcast<u32>(a.y), bitcast<u32>(d.x)); }
    default: { return vec2u(bitcast<u32>(a.y) ^ negate, bitcast<u32>(c.x)); }
  }
}

// One term as an exact 48-bit product times 2^exponent; 'present' is false for a zero term.
struct RingCrossTerm {
  low: u32,
  high: u32,
  exponent: i32,
  negative: bool,
  present: bool,
}

fn ringCrossTerm(term: u32, a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> RingCrossTerm {
  let factors = ringCrossFactors(term, a, b, c, d);
  var result = RingCrossTerm(0u, 0u, 0, false, false);
  let firstMagnitude = factors.x & 0x7fffffffu;
  let secondMagnitude = factors.y & 0x7fffffffu;
  if (firstMagnitude == 0u || secondMagnitude == 0u) { return result; }
  let firstExponentBits = firstMagnitude >> 23u;
  let secondExponentBits = secondMagnitude >> 23u;
  let firstFraction = firstMagnitude & 0x7fffffu;
  let secondFraction = secondMagnitude & 0x7fffffu;
  let firstSignificand = select(0x800000u | firstFraction, firstFraction, firstExponentBits == 0u);
  let secondSignificand = select(0x800000u | secondFraction, secondFraction, secondExponentBits == 0u);
  let firstExponent = select(i32(firstExponentBits) - 150, -149, firstExponentBits == 0u);
  let secondExponent = select(i32(secondExponentBits) - 150, -149, secondExponentBits == 0u);
  let product = multiply24(firstSignificand, secondSignificand);
  result.low = product.x;
  result.high = product.y;
  result.exponent = firstExponent + secondExponent;
  result.negative = ((factors.x ^ factors.y) >> 31u) == 1u;
  result.present = true;
  return result;
}

fn ringCrossExact(a: vec2f, b: vec2f, c: vec2f, d: vec2f) -> i32 {
  var minimumExponent = 100000;
  var maximumExponent = -100000;
  for (var term = 0u; term < 8u; term++) {
    let value = ringCrossTerm(term, a, b, c, d);
    if (!value.present) { continue; }
    minimumExponent = min(minimumExponent, value.exponent);
    maximumExponent = max(maximumExponent, value.exponent);
  }
  if (minimumExponent > maximumExponent) { return 0; }
  if (maximumExponent - minimumExponent > ORIENT_MAXIMUM_SPAN) { return 2; }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var term = 0u; term < 8u; term++) {
    let value = ringCrossTerm(term, a, b, c, d);
    if (!value.present) { continue; }
    let shift = u32(value.exponent - minimumExponent);
    if (value.negative) {
      accumulateShifted(&negative, value.low, value.high, shift);
    } else {
      accumulateShifted(&positive, value.low, value.high, shift);
    }
  }
  for (var slot = 8u; slot > 0u; slot--) {
    let plus = positive[slot - 1u];
    let minus = negative[slot - 1u];
    if (plus != minus) { return select(-1, 1, plus > minus); }
  }
  return 0;
}

// Exact sign of cross(b - a, d - c) for four f32 points: -1, 0, 1, or 2 when it cannot be
// certified (non-finite coordinates, or terms that span more than 200 binary orders).
fn ringCrossSign(a: vec2f, b: vec2f, c: vec2f, d: vec2f, wide: bool) -> i32 {
  if (!(orientIsFinite(a.x) && orientIsFinite(a.y) && orientIsFinite(b.x) && orientIsFinite(b.y) &&
        orientIsFinite(c.x) && orientIsFinite(c.y) && orientIsFinite(d.x) && orientIsFinite(d.y))) {
    return 2;
  }
  if (wide) { return ringWideCross(a, b, c, d); }
  // Each difference is rounded once and each product once, so the float determinant is within
  // 2.5e-7 of the magnitude sum of the exact one; the bound keeps a factor of two. Products near
  // the smallest f32 values lose more than that and go to the exact sum.
  let first = b - a;
  let second = d - c;
  let detLeft = first.x * second.y;
  let detRight = first.y * second.x;
  let det = detLeft - detRight;
  let magnitude = abs(detLeft) + abs(detRight);
  let bound = 5.0e-7 * magnitude;
  if (magnitude > 1.0e-30) {
    if (det > bound) { return 1; }
    if (-det > bound) { return -1; }
  }
  return ringCrossExact(a, b, c, d);
}

// The same classes for the turn from segment origin -> vertex to segment start -> end (neither
// of zero length), by the exact sign of the cross product of their directions.
fn ringSegmentTurnClass(origin: vec2f, vertex: vec2f, start: vec2f, end: vec2f, side: i32, wide: bool) -> i32 {
  // Positive toward the interior side.
  let toward = side * SIDE_ORDER;
  if (toward < 0) { return 0; }
  if (toward > 0) { return 2; }
  if (wide) {
    let incomingX = ringWideCompare(vertex.x, origin.x);
    if (incomingX != 0) { return select(1, 2, incomingX != ringWideCompare(end.x, start.x)); }
    return select(1, 2, ringWideCompare(vertex.y, origin.y) != ringWideCompare(end.y, start.y));
  }
  // Parallel: opposite signs of a non-zero component are the u-turn. A component of one
  // direction is zero exactly when it is zero in the other.
  var behind = false;
  if (vertex.x != origin.x) {
    behind = (vertex.x > origin.x) != (end.x > start.x);
  } else {
    behind = (vertex.y > origin.y) != (end.y > start.y);
  }
  return select(1, 2, behind);
}
`;function me(e,t){let{id:n,input:r,output:i,counters:a,segmentFlags:o}=t,s=r?[{name:`upstreamOverflow`,view:r.overflow,type:`u32`,access:`read`},...r.candidateOverflow?[{name:`upstreamCandidate`,view:r.candidateOverflow,type:`u32`,access:`read`}]:[]]:[],c=r?`upstreamOverflow[upstreamOverflowOffset] != 0u${r.candidateOverflow?` || upstreamCandidate[upstreamCandidateOffset] != 0u`:``}`:`false`,l=[];if(i.status.candidateOverflow||i.status.complete){let t=i.status.candidateOverflow??d(e,`${n}-candidate-incomplete`,`uint32`,1);l.push(_(e,{id:`${n}-input-completeness`,operation:`GPUSegmentRingAssembly`,variant:`input-completeness`,invocationCount:1,bindings:[...s,{name:`counters`,view:a,type:`u32`,access:`read`},{name:`candidate`,view:t,type:`u32`,access:`read_write`}],body:`candidate[candidateOffset] = select(0u, 1u, ${c} || counters[countersOffset] > counters[countersOffset + 2u]);`})),l.push(_(e,{id:`${n}-conflict-completeness`,operation:`GPUSegmentRingAssembly`,variant:`conflict-completeness`,invocationCount:o.length,bindings:[{name:`flags`,view:o,type:`u32`,access:`read`},{name:`counters`,view:a,type:`u32`,access:`read`},{name:`candidate`,view:t,type:`atomic<u32>`,access:`read_write`}],body:`if (index < counters[countersOffset + 5u] && (flags[flagsOffset + index] & 4u) != 0u) { atomicMax(&candidate[candidateOffset], 1u); }`})),i.status.complete&&l.push(_(e,{id:`${n}-complete`,operation:`GPUSegmentRingAssembly`,variant:`complete`,invocationCount:1,bindings:[{name:`candidate`,view:t,type:`u32`,access:`read`},{name:`overflow`,view:i.status.overflow,type:`u32`,access:`read`},{name:`complete`,view:i.status.complete,type:`u32`,access:`read_write`}],body:`complete[completeOffset] = select(0u, 1u, candidate[candidateOffset] == 0u && overflow[overflowOffset] == 0u);`}))}else if(r){let t=[i.status.count,i.ringOffsets,i.polygons?.ringOffsets,i.polygons?.polygonOffsets,i.polygons?.featureOffsets];for(let[r,i]of t.entries())i&&l.push(_(e,{id:`${n}-suppress-incomplete-${r}`,operation:`GPUSegmentRingAssembly`,variant:`suppress-incomplete`,invocationCount:r===0?1:i.length,bindings:[...s,{name:`table`,view:i,type:`u32`,access:`read_write`}],body:`if (${c}) { table[tableOffset + index] = 0u; }`}));for(let[t,r]of[i.segmentRings,i.segmentVertices,i.polygons?.shellGroups].entries())r&&l.push(_(e,{id:`${n}-suppress-incomplete-mapping-${t}`,operation:`GPUSegmentRingAssembly`,variant:`suppress-incomplete-mapping`,invocationCount:r.length,bindings:[...s,{name:`mapping`,view:r,type:`u32`,access:`read_write`}],body:`if (${c}) { mapping[mappingOffset + index] = 0xffffffffu; }`}))}return i.status.polygonCount&&i.polygons&&l.push(_(e,{id:`${n}-polygon-count`,operation:`GPUSegmentRingAssembly`,variant:`polygon-count`,invocationCount:1,bindings:[{name:`offsets`,view:i.polygons.featureOffsets,type:`u32`,access:`read`},{name:`count`,view:i.status.polygonCount,type:`u32`,access:`read_write`}],body:`count[countOffset] = offsets[offsetsOffset + ${i.polygons.featureOffsets.length-1}u];`})),l}var P=1073741824,F=2**-21;function he(e,t,n,r,i=!1){let a=Float32Array.of(Number(e)),o=new Uint32Array(a.buffer)[0]&2147483647,s=e=>t?`atomicLoad(&counters[countersOffset + ${e}u])`:`counters[countersOffset + ${e}u]`,c=`ringFrameExtent() * ${F}`,l=r===void 0?c:`max(${c}, bitcast<f32>(${s(r)}) * ${4*F})`;return`${y}
const TOLERANCE_BITS: u32 = ${o}u;
const CELL_BIAS: u32 = ${P}u;
// Kept for the ring assembly and contact-peeling callers' shared signature.
fn ringOrigin() -> vec2f { return ${i?`vec2f(bitcast<f32>(endpoints[endpointsOffset]), bitcast<f32>(endpoints[endpointsOffset + 1u]))`:`vec2f(endpoints[endpointsOffset], endpoints[endpointsOffset + 1u])`}; }
fn ringFrameExtent() -> f32 { return bitcast<f32>(${s(n)}); }
fn ringDefaultTolerance() -> f32 { return ${l}; }
fn ringCellToleranceBits() -> u32 {
  if (TOLERANCE_BITS != 0u) { return TOLERANCE_BITS; }
  return bitcast<u32>(ringDefaultTolerance());
}
fn ringQuantize(value: f32, _origin: f32) -> u32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  if (exponent == 255u) { return 0xffffffffu; }
  let negative = (bits >> 31u) != 0u;
  let cellExponent = (ringCellToleranceBits() >> 23u) + 1u;
  let sparseExponent = cellExponent + 23u;
  var magnitudeCell = 0u;
  if (exponent >= sparseExponent) {
    // Pack two consecutive coordinates per cell where the float32 step is wide.
    // The negative boundary cell also contains the preceding dense coordinate.
    let sparseRank = magnitude - (sparseExponent << 23u) + select(0u, 1u, negative);
    magnitudeCell = 0x00800000u + (sparseRank >> 1u);
  } else {
    let significand = (magnitude & 0x007fffffu) | select(0u, 0x00800000u, exponent != 0u);
    let shift = sparseExponent - max(exponent, 1u);
    if (shift < 24u) {
      magnitudeCell = significand >> shift;
      if (negative && (magnitudeCell << shift) != significand) { magnitudeCell++; }
    } else if (negative && significand != 0u) {
      magnitudeCell = 1u;
    }
  }
  return select(CELL_BIAS + magnitudeCell, CELL_BIAS - magnitudeCell, negative);
}
fn ringHash(qx: u32, qy: u32, group: u32) -> u32 {
  var h = qx * 0x9E3779B1u;
  h = h ^ (h >> 15u);
  h = (h + qy * 0x85EBCA77u) * 0xC2B2AE3Du;
  h = h ^ (h >> 13u);
  h = (h + group * 0x27D4EB2Fu) * 0x165667B1u;
  h = h ^ (h >> 16u);
  return select(h, 0xfffffffeu, h == 0xffffffffu);
}`}var ge=`
fn ringWideProbeAbove(probe: ExactProbe, height: f32) -> bool {
  let firstOrder = ringWideCompare(height, probe.start.y);
  let secondOrder = ringWideCompare(height, probe.end.y);
  if (firstOrder >= 0 && secondOrder >= 0 && (firstOrder != 0 || secondOrder != 0)) { return true; }
  if (firstOrder <= 0 && secondOrder <= 0 && (firstOrder != 0 || secondOrder != 0)) { return false; }
  var order = 0;
  if (firstOrder != 0) {
    var heightDifference: RingWideSum;
    let oneBits = 0x3f800000u;
    let heightBits = bitcast<u32>(height);
    ringWideAddProduct(&heightDifference, heightBits, 0x40000000u, false);
    ringWideAddProduct(&heightDifference, bitcast<u32>(probe.start.y), oneBits, true);
    ringWideAddProduct(&heightDifference, bitcast<u32>(probe.end.y), oneBits, true);
    order = ringWideSign(&heightDifference);
  }
  if (order != 0) { return order > 0; }
  return probe.side * ringWideCompare(probe.end.x, probe.start.x) <= 0;
}

fn ringWideQuarterTurn(point: vec2f) -> vec2f {
  // A CCW rotation, with a bitwise sign change to retain a subnormal component.
  return vec2f(bitcast<f32>(bitcast<u32>(point.y) ^ 0x80000000u), point.x);
}

fn ringWideProbeSide(probe: ExactProbe, first: vec2f, second: vec2f) -> i32 {
  // Twice the determinant of the true midpoint, by linearity in the third point.
  var sum: RingWideSum;
  ringWideAddOrientation(&sum, first, second, probe.start);
  ringWideAddOrientation(&sum, first, second, probe.end);
  let side = ringWideSign(&sum);
  if (side != 0) { return side; }
  // cross(edge, rotated probe edge) is dot(edge, probe edge), giving the side
  // of the infinitesimal normal when the midpoint lies exactly on the edge line.
  let normalSide = ringWideCross(
    first, second, ringWideQuarterTurn(probe.start), ringWideQuarterTurn(probe.end)
  );
  if (normalSide != 0) { return normalSide * probe.side; }
  let horizontalOrder = ringWideCompare(second.x, first.x);
  return select(ringWideCompare(second.y, first.y), -horizontalOrder, horizontalOrder != 0);
}

fn ringWideContainsProbe(probe: ExactProbe, first: u32, last: u32) -> bool {
  if (last < first + 3u) { return false; }
  var inside = false;
  var previous = getRingVertex(last - 1u);
  var previousAbove = ringWideProbeAbove(probe, previous.y);
  for (var row = first; row < last; row++) {
    let current = getRingVertex(row);
    let currentAbove = ringWideProbeAbove(probe, current.y);
    if (currentAbove != previousAbove) {
      let side = ringWideProbeSide(probe, previous, current);
      let upward = ringWideCompare(current.y, previous.y) > 0;
      if ((upward && side > 0) || (!upward && side < 0)) { inside = !inside; }
    }
    previous = current;
    previousAbove = currentAbove;
  }
  return inside;
}

fn ringWideBoundsContain(outer: vec4f, inner: vec4f) -> bool {
  return ringWideCompare(outer.x, inner.x) <= 0 && ringWideCompare(outer.y, inner.y) <= 0 &&
    ringWideCompare(outer.z, inner.z) >= 0 && ringWideCompare(outer.w, inner.w) >= 0;
}
`;function _e(e,t){if(!e.length)return{store:``,compare:``};let n=`
fn ringWideShellAreaSlot(ring: u32, firstVertex: u32) -> u32 {
  return ${t?`ring`:`(firstVertex - ring) / 3u`};
}`,r=(e,t)=>`${t}Offset + ${e.prefixWords}u + (address - ${e.firstWord}u)`;return{store:`${n}
fn ringWideStoreShellAreaWord(address: u32, value: u32) {
  ${e.map((e,t)=>`
  if (address < ${e.endWord}u) {
    areaKeys${t}[${r(e,`areaKeys${t}`)}] = value;
    return;
  }`).join(``)}
}

fn ringWideStoreShellArea(ring: u32, firstVertex: u32, sum: ptr<function, RingWideSum>) {
  let base = ringWideShellAreaSlot(ring, firstVertex) * RING_WIDE_WORDS;
  for (var word = 0u; word < RING_WIDE_WORDS; word++) {
    ringWideStoreShellAreaWord(base + word, (*sum)[word]);
  }
}`,compare:`${n}
fn ringWideShellAreaWord(address: u32) -> u32 {
  ${e.map(e=>`
  if (address < ${e.endWord}u) {
    return ${e.binding}[${r(e,e.binding)}];
  }`).join(``)}
  return 0u;
}

fn ringWideCompareShellAreas(first: u32, second: u32) -> i32 {
  let firstBase = ringWideShellAreaSlot(first, ringOffsets[ringOffsetsOffset + first]) * RING_WIDE_WORDS;
  let secondBase = ringWideShellAreaSlot(second, ringOffsets[ringOffsetsOffset + second]) * RING_WIDE_WORDS;
  for (var remaining = RING_WIDE_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    let firstWord = ringWideShellAreaWord(firstBase + word);
    let secondWord = ringWideShellAreaWord(secondBase + word);
    if (firstWord < secondWord) { return -1; }
    if (firstWord > secondWord) { return 1; }
  }
  return 0;
}
`}}var I={coordinateSpaces:[`planar`,`longitude-latitude`],metrics:[`none`,`native`]},L=`GPUSegmentRingAssembly`,R=64,ve=4294967295,ye=class{id;props;spatialContext;constructor(e){e=oe(e),this.id=e.id??`segment-ring-assembly`,this.spatialContext=u(T(this.id,e.spatialContext,I)),this.props=e,k(this.id,e)}getCommandNodes(e){let{id:t,props:n}=this,{output:r}=n,{segments:i,ringCapacity:a,vertexCapacity:o,shellScratch:s}=de(e,t,n),c=n.vertexTolerance??0,l=n.interiorSide??`left`,u=!!n.normalizeWinding&&l===`right`,f=n.normalizeWinding||l===`left`?1:-1,p=this.spatialContext.coordinateSpace===`longitude-latitude`,m=!!n.groups,v=`${ve}u`,ne=(n,r,i)=>d(e,`${t}-${n}`,r,i),y=(e,t=i)=>ne(e,`uint32`,t),b=`${t}-shell-index`,x=s?.partitions??[],T=x.map(({binding:n,wordCount:r})=>{let i=`${t}-internal-shell-area-${n}`,a={records:`${b}-records`,ringOffsets:i,leafIds:`${b}-leaf-ids`};return{binding:n,view:te(a[n],t=>d(e,t,`uint32`,r),i)}}),ie=T.find(({binding:e})=>e===`records`)?.view,E=T.find(({binding:e})=>e===`ringOffsets`)?.view,D=T.find(({binding:e})=>e===`leafIds`)?.view,O=_e(x,s?.indexByRing??!1),ae=y(`keys`),oe=y(`ids`),k=y(`sorted-keys`),j=y(`sorted-ids`),M=n.pairedOpposites?y(`duplicate-owner`):void 0,N=y(`claim`),P=!!n.cancelOpposingSegments,F=y(`counters`,9),I=y(`next`),ye=y(`alternatives`),be=y(`swapped`),z=r.segmentFlags??y(`flags`),B=y(`leader`),xe=y(`leader-flags`),Se=y(`leader-vertices`),V=y(`ring-scan`),H=y(`vertex-scan`),Ce=y(`ring-starts`),we=y(`ring-leaders`),U=y(`ring-count`,1),Te=r.segmentRings??y(`segment-rings`),Ee=r.segmentVertices??y(`segment-vertices`),De=y(`close-vertices`),W=[y(`pointer-a`),y(`pointer-b`)],G=[y(`value-a`),y(`value-b`)],Oe=ee(c),ke=n.vertexTolerance===void 0?`fn ringTolerance() -> f32 { return ringDefaultTolerance(); }`:`fn ringTolerance() -> f32 { return ${Oe}; }`,Ae=he(Oe,!1,4,6,!0),je=he(Oe,!0,4,6,!0),K=`
fn ringEndpointWords(relative: u32) -> vec2u {
  return vec2u(endpoints[endpointsOffset + relative], endpoints[endpointsOffset + relative + 1u]);
}
fn ringEndpointValue(words: vec2u) -> vec2f {
  return vec2f(bitcast<f32>(words.x), bitcast<f32>(words.y));
}
fn ringStart(row: u32) -> vec2f { return ringEndpointValue(ringEndpointWords(4u * row)); }
fn ringEnd(row: u32) -> vec2f { return ringEndpointValue(ringEndpointWords(4u * row + 2u)); }
fn ringEndpointFinite(words: vec2u) -> bool {
  return (words.x & 0x7f800000u) != 0x7f800000u && (words.y & 0x7f800000u) != 0x7f800000u;
}
fn ringSegmentFinite(row: u32) -> bool {
  return ringEndpointFinite(ringEndpointWords(4u * row)) && ringEndpointFinite(ringEndpointWords(4u * row + 2u));
}`,Me=`
fn ringPointsEqual(first: vec2f, second: vec2f) -> bool {
  return ringWidePointsEqual(first, second);
}
fn ringMatchWithin(first: vec2f, second: vec2f) -> bool {
  let toleranceBits = ringCellToleranceBits();
  if (ringNeedsExactPoint(first) || ringNeedsExactPoint(second) ||
      (toleranceBits != 0u && toleranceBits < 0x00800000u)) {
    return ringWideDistanceWithin(first.x, second.x, toleranceBits) &&
      ringWideDistanceWithin(first.y, second.y, toleranceBits);
  }
  return abs(first.x - second.x) <= ringTolerance() && abs(first.y - second.y) <= ringTolerance();
}`,Ne=e=>`min(${e}[${e}Offset], ${i}u)`,q=n.count?[{name:`rowCount`,view:n.count,type:`u32`,access:`read`}]:[],J=n.groups?[{name:`groups`,view:n.groups,type:`u32`,access:`read`}]:[],Y=n.count?Ne(`rowCount`):`${i}u`,Pe=e=>m?`groups[groupsOffset + ${e}]`:`0u`,X=(n,r,i,a,o=``)=>_(e,{id:`${t}-${n}`,operation:L,variant:n,bindings:r,invocationCount:i,declarations:o,body:a}),Z=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),Q=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),$=[];$.push(X(`quantize-init`,[...q,Q(`counters`,F)],1,`counters[countersOffset] = 0u;
  counters[countersOffset + 1u] = 0u;
  counters[countersOffset + 2u] = 0u;
  counters[countersOffset + 3u] = 0u;
  counters[countersOffset + 4u] = 0u;
  counters[countersOffset + 5u] = ${Y};
  counters[countersOffset + 6u] = 0u;
  counters[countersOffset + 7u] = 0u;
  counters[countersOffset + 8u] = ${v};`),...n.vertexTolerance===void 0?[X(`quantize-origin`,[Z(`endpoints`,n.endpoints),...q,{name:`counters`,view:F,type:`atomic<u32>`,access:`read_write`}],i,`if (index >= ${Y}) { return; }
  // A finite row zero wins outright. Only invalid prefixes need the parallel minimum.
  if (index != 0u && ringSegmentFinite(0u)) { return; }
  if (ringSegmentFinite(index)) { atomicMin(&counters[countersOffset + 8u], index); }`,K)]:[],X(`quantize-extent`,[Z(`endpoints`,n.endpoints),...q,{name:`counters`,view:F,type:`atomic<u32>`,access:`read_write`}],i,`if (index >= ${Y}) { return; }
  let startWords = ringEndpointWords(4u * index);
  let endWords = ringEndpointWords(4u * index + 2u);
  if (!ringEndpointFinite(startWords) || !ringEndpointFinite(endWords)) {
    atomicAdd(&counters[countersOffset + 3u], 1u);
    return;
  }
  if (ringNeedsExactWord(startWords.x) || ringNeedsExactWord(startWords.y) ||
      ringNeedsExactWord(endWords.x) || ringNeedsExactWord(endWords.y)) {
    atomicOr(&counters[countersOffset + 7u], 1u);
  }
  ${n.vertexTolerance===void 0?`let originRow = atomicLoad(&counters[countersOffset + 8u]);
  if (originRow == ${v}) { return; }`:`let originRow = 0u;`}
  let originWords = ringEndpointWords(4u * originRow);
  if (!ringEndpointFinite(originWords)) { return; }
  let origin = ringEndpointValue(originWords);
  let start = ringEndpointValue(startWords);
  let end = ringEndpointValue(endWords);
  if (ringExtentNeedsScaling(origin, start) || ringExtentNeedsScaling(origin, end)) {
    let scaledOrigin = ringQuarterPoint(origin);
    let scaled = max(abs(ringQuarterPoint(start) - scaledOrigin), abs(ringQuarterPoint(end) - scaledOrigin));
    atomicMax(&counters[countersOffset + 6u], bitcast<u32>(max(scaled.x, scaled.y)));
    return;
  }
  let relativeStart = start - origin;
  let relativeEnd = end - origin;
  let extent = max(max(abs(relativeStart.x), abs(relativeStart.y)), max(abs(relativeEnd.x), abs(relativeEnd.y)));
  atomicMax(&counters[countersOffset + 4u], bitcast<u32>(extent));`,`${A}\n${K}`)),$.push(X(`hash`,[Z(`endpoints`,n.endpoints),...q,...J,Q(`keys`,ae),Q(`ids`,oe),Q(`claim`,N),Z(`counters`,F)],i,`ids[idsOffset + index] = index;
  claim[claimOffset + index] = 0xffffffffu;
  var key = 0xffffffffu;
  if (index < ${Y}) {
    let start = ringStart(index);
    let origin = ringOrigin();
    key = ringHash(ringQuantize(start.x, origin.x), ringQuantize(start.y, origin.y), ${Pe(`index`)});
  }
  keys[keysOffset + index] = key;`,`${Ae}
${K}`)),$.push(...new h({id:`${t}-sort`,keys:ae,values:oe,outputKeys:k,outputValues:j}).getCommandNodes(e)),M&&$.push(X(`duplicate-owners`,[Z(`endpoints`,n.endpoints),Z(`counters`,F),...J,Z(`sortedKeys`,k),Z(`sortedIds`,j),Q(`duplicateOwner`,M)],i,`duplicateOwner[duplicateOwnerOffset + index] = index;
  let valid = min(counters[countersOffset + 5u], ${i}u);
  if (index >= valid) { return; }
  if (!ringSegmentFinite(index)) { return; }
  let start = ringStart(index);
  let end = ringEnd(index);
  let group = ${Pe(`index`)};
  let cellOrigin = ringOrigin();
  let cellX = ringQuantize(start.x, cellOrigin.x);
  let cellY = ringQuantize(start.y, cellOrigin.y);
  var seen = array<u32, 9>();
  var seenCount = 0u;
  var owner = index;
  for (var deltaY = -1; deltaY <= 1; deltaY++) {
    for (var deltaX = -1; deltaX <= 1; deltaX++) {
      let hash = ringHash(cellX + bitcast<u32>(deltaX), cellY + bitcast<u32>(deltaY), group);
      var duplicateHash = false;
      for (var seenIndex = 0u; seenIndex < seenCount; seenIndex++) {
        duplicateHash = duplicateHash || seen[seenIndex] == hash;
      }
      if (duplicateHash) { continue; }
      seen[seenCount] = hash;
      seenCount++;
      var low = 0u;
      var high = ${i}u;
      while (low < high) {
        let middle = low + (high - low) / 2u;
        if (sortedKeys[sortedKeysOffset + middle] < hash) { low = middle + 1u; } else { high = middle; }
      }
      var position = low;
      while (position < ${i}u && sortedKeys[sortedKeysOffset + position] == hash) {
        let candidate = sortedIds[sortedIdsOffset + position];
        position++;
        if (candidate >= valid || candidate >= owner) { continue; }
        if (${m?`groups[groupsOffset + candidate] != group`:`false`}) { continue; }
        if (!ringSegmentFinite(candidate)) { continue; }
        let candidateStart = ringStart(candidate);
        let candidateEnd = ringEnd(candidate);
        // Exact stored-coordinate equality makes owner identity transitive, so propagation never
        // depends on another duplicate being written in the same dispatch.
        if (!ringWidePointsEqual(candidateStart, start) || !ringWidePointsEqual(candidateEnd, end)) { continue; }
        owner = candidate;
      }
    }
  }
  duplicateOwner[duplicateOwnerOffset + index] = owner;`,`${Ae}
${se}
${K}`)),P&&$.push(X(`cancel`,[Z(`endpoints`,n.endpoints),...q,...J,Z(`sortedKeys`,k),Z(`sortedIds`,j),Q(`flags`,z),{name:`counters`,view:F,type:`atomic<u32>`,access:`read_write`}],i,`flags[flagsOffset + index] = 0u;
  if (index >= ${Y}) { return; }
  let partner = findReverse(index);
  if (partner != ${v} && findReverse(partner) == index) {
    flags[flagsOffset + index] = 8u;
    atomicAdd(&counters[countersOffset + 2u], 1u);
  }`,`${je}
${A}
${ce}
${ke}
${Me}
${K}
// Lowest segment that starts where 'index' ends and ends where it starts.
fn findReverse(index: u32) -> u32 {
  let valid = ${Y};
  if (!ringSegmentFinite(index)) { return ${v}; }
  let origin = ringStart(index);
  let vertex = ringEnd(index);
  let group = ${Pe(`index`)};
  let cellOrigin = ringOrigin();
  let qx = ringQuantize(vertex.x, cellOrigin.x);
  let qy = ringQuantize(vertex.y, cellOrigin.y);
  var seen = array<u32, 9>();
  var seenCount = 0u;
  var best = ${v};
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let hash = ringHash(qx + bitcast<u32>(dx), qy + bitcast<u32>(dy), group);
      var duplicate = false;
      for (var j = 0u; j < seenCount; j++) { duplicate = duplicate || seen[j] == hash; }
      if (duplicate) { continue; }
      seen[seenCount] = hash;
      seenCount++;
      var low = 0u;
      var high = ${i}u;
      while (low < high) {
        let middle = low + (high - low) / 2u;
        if (sortedKeys[sortedKeysOffset + middle] < hash) { low = middle + 1u; } else { high = middle; }
      }
      var position = low;
      while (position < ${i}u && sortedKeys[sortedKeysOffset + position] == hash) {
        let candidate = sortedIds[sortedIdsOffset + position];
        position++;
        if (candidate >= valid || candidate == index) { continue; }
        if (!ringSegmentFinite(candidate)) { continue; }
        let candidateStart = ringStart(candidate);
        let candidateEnd = ringEnd(candidate);
        if (!ringMatchWithin(candidateStart, vertex) || !ringMatchWithin(candidateEnd, origin)) { continue; }
        if (${m?`groups[groupsOffset + candidate] != group`:`false`}) { continue; }
        best = min(best, candidate);
      }
    }
  }
  return best;
}`)),M&&$.push(X(`mark-duplicate-owners`,[Z(`duplicateOwner`,M),Q(`flags`,z)],i,`if (duplicateOwner[duplicateOwnerOffset + index] != index ${P?`&& (flags[flagsOffset + index] & 8u) == 0u`:``}) {
    flags[flagsOffset + index] = ${P?`flags[flagsOffset + index] | `:``}0x80000000u;
  } ${P?``:`else { flags[flagsOffset + index] = 0u; }`}`));let Fe=l===`left`?`1.0`:`-1.0`;$.push(X(`match`,[Z(`endpoints`,n.endpoints),Z(`counters`,F),...J,Z(`sortedKeys`,k),Z(`sortedIds`,j),Q(`next`,I),{name:`flags`,view:z,type:`atomic<u32>`,access:`read_write`},Q(`alt`,ye)],i,`next[nextOffset + index] = ${v};
  alt[altOffset + index] = ${v};
  ${P?`let carried = atomicLoad(&flags[flagsOffset + index]) & 8u;
  let duplicateMarker = atomicLoad(&flags[flagsOffset + index]) & ${M?`0x80000000u`:`0u`};
  atomicStore(&flags[flagsOffset + index], carried | duplicateMarker);
  if (carried != 0u || duplicateMarker != 0u) { return; }`:`if ((atomicLoad(&flags[flagsOffset + index]) & ${M?`0x80000000u`:`0u`}) != 0u) { return; }
  atomicStore(&flags[flagsOffset + index], 0u);`}
  let valid = min(counters[countersOffset + 5u], ${i}u);
  if (index >= valid) { return; }
  if (!ringSegmentFinite(index)) {
    atomicStore(&flags[flagsOffset + index], 2u);
    return;
  }
  let origin = ringStart(index);
  let vertex = ringEnd(index);
  let wideIncoming = ringNeedsExactPoint(origin) || ringNeedsExactPoint(vertex);
  // A zero-length segment has no direction, so no turn can be ordered against it: it takes no
  // continuation here and is no candidate below. Left in, it reads as straight on, and with a
  // lower index than the real segment into its vertex it takes that segment's continuation.
  if (ringPointsEqual(origin, vertex)) {
    atomicStore(&flags[flagsOffset + index], 2u);
    return;
  }
  let group = ${Pe(`index`)};
  var incoming = vec2f(0.0);
  if (!wideIncoming) { incoming = ringScaled(vertex - origin, vertex.y); }
  let cellOrigin = ringOrigin();
  let qx = ringQuantize(vertex.x, cellOrigin.x);
  let qy = ringQuantize(vertex.y, cellOrigin.y);
  var seen = array<u32, 9>();
  var seenCount = 0u;
  var best = ${v};
  var bestTurn = 0.0;
  var matches = 0u;
  var first = ${v};
  var second = ${v};
  // Exact choice, used when every candidate starts exactly at this segment's end vertex.
  // The wide direction predicate covers both shared and tolerance-matched endpoints.
  var exactUsable = !wideIncoming;
  var exactBest = ${v};
  var exactBestClass = 0;
  var exactBestEnd = vec2f(0.0);
  // The same choice on the exact directions of the segments, used when a candidate starts
  // within the tolerance of this segment's end vertex but not on it.
  var directionCertified = true;
  var directionBest = ${v};
  var directionBestClass = 0;
  var directionBestStart = vec2f(0.0);
  var directionBestEnd = vec2f(0.0);
  var wideBest = false;
  var wideTurn = wideIncoming;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let hash = ringHash(qx + bitcast<u32>(dx), qy + bitcast<u32>(dy), group);
      var duplicate = false;
      for (var j = 0u; j < seenCount; j++) { duplicate = duplicate || seen[j] == hash; }
      if (duplicate) { continue; }
      seen[seenCount] = hash;
      seenCount++;
      var low = 0u;
      var high = ${i}u;
      while (low < high) {
        let middle = low + (high - low) / 2u;
        if (sortedKeys[sortedKeysOffset + middle] < hash) { low = middle + 1u; } else { high = middle; }
      }
      var position = low;
      while (position < ${i}u && sortedKeys[sortedKeysOffset + position] == hash) {
        let candidate = sortedIds[sortedIdsOffset + position];
        position++;
        if (candidate >= valid || candidate == index) { continue; }
        ${M?`if ((atomicLoad(&flags[flagsOffset + candidate]) & 0x80000000u) != 0u) { continue; }`:``}
        ${P?`if ((atomicLoad(&flags[flagsOffset + candidate]) & 8u) != 0u) { continue; }`:``}
        if (!ringSegmentFinite(candidate)) { continue; }
        let candidateStart = ringStart(candidate);
        let turnEnd = ringEnd(candidate);
        if (!ringMatchWithin(candidateStart, vertex) || ringPointsEqual(turnEnd, candidateStart)) { continue; }
        ${n.pairedOpposites?`if (ringMatchWithin(turnEnd, origin)) { continue; }`:``}
        if (${m?`groups[groupsOffset + candidate] != group`:`false`}) { continue; }
        matches++;
        if (first == ${v}) { first = candidate; } else if (second == ${v}) { second = candidate; }
        let wideCandidate = ringNeedsExactPoint(candidateStart) || ringNeedsExactPoint(turnEnd);
        wideTurn = wideTurn || wideCandidate;
        if (wideCandidate) { exactUsable = false; }
        if (!wideIncoming && !wideCandidate) {
          let outgoing = ringScaled(turnEnd - candidateStart, vertex.y);
          let turn = ringTurnKey(SIDE * (incoming.x * outgoing.y - incoming.y * outgoing.x), dot(incoming, outgoing));
          if (best == ${v} || turn > bestTurn || (turn == bestTurn && candidate < best)) {
            best = candidate;
            bestTurn = turn;
          }
        }
        if (exactUsable) {
          // Both exact decisions share one call chain. The second sign is evaluated only when
          // the classes tie, preserving the original uncertainty and fallback choices.
          var turnClass = -1;
          var candidateSide = 0;
          var orientationStep = 0u;
          loop {
            var signStart = origin;
            var signEnd = vertex;
            var signPoint = turnEnd;
            if (orientationStep == 1u) {
              signStart = vertex;
              signEnd = turnEnd;
              signPoint = exactBestEnd;
            }
            let exact = exactOrientSigns(
              1u,
              array<vec2f, 4>(signStart, vec2f(0.0), vec2f(0.0), vec2f(0.0)),
              array<vec2f, 4>(signEnd, vec2f(0.0), vec2f(0.0), vec2f(0.0)),
              array<vec2f, 4>(signPoint, vec2f(0.0), vec2f(0.0), vec2f(0.0))
            );
            if (exact.uncertain) { exactUsable = false; break; }
            if (orientationStep == 1u) { candidateSide = exact.signs.x; break; }
            turnClass = ringExactTurnClass(origin, vertex, turnEnd, exact.signs.x);
            if (!ringPointsEqual(candidateStart, vertex) || exactBest == ${v} || turnClass != exactBestClass || turnClass == 1) { break; }
            orientationStep = 1u;
          }
          if (!ringPointsEqual(candidateStart, vertex) || !exactUsable) {
            exactUsable = false;
          } else if (exactBest == ${v}) {
            exactBest = candidate;
            exactBestClass = turnClass;
            exactBestEnd = turnEnd;
          } else {
            var order = turnClass - exactBestClass;
            if (order == 0 && turnClass != 1) {
              // Same half-plane: the direction further round toward the interior side turns
              // further (counter-clockwise for the interior on the left).
              order = -candidateSide * SIDE_ORDER;
            }
            if (order > 0 || (order == 0 && candidate < exactBest)) {
              exactBest = candidate;
              exactBestClass = turnClass;
              exactBestEnd = turnEnd;
            }
          }
        }
        let wideDirection = wideIncoming || wideCandidate;
        var turnSide = ringCrossSign(origin, vertex, candidateStart, turnEnd, wideDirection);
        if (turnSide == 2) {
          directionCertified = false;
          turnSide = ringWideCross(origin, vertex, candidateStart, turnEnd);
        }
        let turnClass = ringSegmentTurnClass(origin, vertex, candidateStart, turnEnd, turnSide, wideDirection);
        var order = turnClass - directionBestClass;
        if (directionBest != ${v} && order == 0 && turnClass != 1) {
          // Same half-plane: the direction further round toward the interior side turns further.
          var side = ringCrossSign(candidateStart, turnEnd, directionBestStart, directionBestEnd, wideDirection || wideBest);
          if (side == 2) {
            directionCertified = false;
            side = ringWideCross(candidateStart, turnEnd, directionBestStart, directionBestEnd);
          }
          order = -side * SIDE_ORDER;
        }
        if (directionBest == ${v} || order > 0 || (order == 0 && candidate < directionBest)) {
          directionBest = candidate;
          directionBestClass = turnClass;
          directionBestStart = candidateStart;
          directionBestEnd = turnEnd;
          wideBest = wideCandidate;
        }
      }
    }
  }
  // Keep the ordinary f32 fallback when the bounded predicate cannot certify the sign.
  // The exact orders hold for longitude/latitude input too: the cos(latitude)
  // scale of the longitude differences is positive and changes no orientation sign.
  if (exactUsable && exactBest != ${v}) {
    best = exactBest;
  } else if ((directionCertified || wideTurn) && directionBest != ${v}) {
    best = directionBest;
  }
  next[nextOffset + index] = best;
  if (matches == 2u) { alt[altOffset + index] = select(first, second, best == first); }
  var flagBits = 0u;
  if (matches > 1u) { flagBits = 1u; }
  if (matches == 0u) { flagBits = 2u; }
  atomicStore(&flags[flagsOffset + index], flagBits);`,`${Ae}
${A}
${ce}
${ke}
${Me}
const SIDE: f32 = ${Fe};
const SIDE_ORDER: i32 = ${l===`left`?1:-1};
// Monotone in the turn angle from the incoming to the outgoing direction, positive toward the
// interior side: 'cross' is the cross product times SIDE, so the key of a scene with the interior
// on the right is the key of its mirror image with the interior on the left, and the u-turn is
// at +2 for both. atan2 is avoided: it misbehaves on signed zeros under fast math.
fn ringTurnKey(cross: f32, dot: f32) -> f32 {
  let denominator = abs(cross) + abs(dot);
  if (denominator == 0.0) { return 0.0; }
  let ratio = cross / denominator;
  if (dot >= 0.0) { return ratio; }
  return select(-2.0, 2.0, cross >= 0.0) - ratio;
}
${K}
fn ringScaled(delta: vec2f, latitude: f32) -> vec2f {
  ${p?`return vec2f(delta.x * max(cos(radians(latitude)), 0.01), delta.y);`:`return delta;`}
}
${pe}`)),$.push(_(e,{id:`${t}-claim`,operation:L,variant:`claim`,bindings:[Z(`next`,I),{name:`claim`,view:N,type:`atomic<u32>`,access:`read_write`}],invocationCount:i,body:`let claimed = next[nextOffset + index];
  if (claimed != ${v}) { atomicMin(&claim[claimOffset + claimed], index); }`}),_(e,{id:`${t}-resolve`,operation:L,variant:`resolve`,bindings:[Q(`next`,I),Z(`claim`,N),Q(`flags`,z),{name:`counters`,view:F,type:`atomic<u32>`,access:`read_write`}],invocationCount:i,body:`let claimed = next[nextOffset + index];
  if (claimed != ${v} && claim[claimOffset + claimed] != index) {
    next[nextOffset + index] = ${v};
    flags[flagsOffset + index] = flags[flagsOffset + index] | 4u;
  }
  if ((flags[flagsOffset + index] & 1u) != 0u) {
    atomicAdd(&counters[countersOffset + 1u], 1u);
  }`}));let Ie=Math.max(1,Math.ceil(Math.log2(i))),Le=(n,r,a)=>{$.push(X(`jump-init-${n}`,[Z(`next`,r),Q(`pointer`,W[0]),Q(`value`,G[0])],i,`pointer[pointerOffset + index] = next[nextOffset + index];
  value[valueOffset + index] = index;`));let o=0;for(let e=0;e<Ie;e++)$.push(Xe(`min`,`${n}-${e}`,o)),o=1-o;let s=1-o;$.push(_(e,{id:`${t}-cut-${n}`,operation:L,variant:`cut`,bindings:[Z(`next`,r),Z(`pointerIn`,W[o]),Z(`valueIn`,G[o]),...q,Q(`leader`,B),Q(`pointerOut`,W[s]),Q(`valueOut`,G[s]),{name:`counters`,view:F,type:`atomic<u32>`,access:`read_write`}],invocationCount:i,body:`let valid = ${Y};
  var leaderIndex = ${v};
  var tail = ${v};
  var hopCount = 0u;
  if (index < valid) {
    if (pointerIn[pointerInOffset + index] != ${v}) {
      leaderIndex = valueIn[valueInOffset + index];
      tail = next[nextOffset + index];
      if (tail == leaderIndex) { tail = ${v}; }
      if (tail != ${v}) { hopCount = 1u; }
    } else {
      ${a?`atomicAdd(&counters[countersOffset], 1u);`:``}
    }
  }
  leader[leaderOffset + index] = leaderIndex;
  pointerOut[pointerOutOffset + index] = tail;
  valueOut[valueOutOffset + index] = hopCount;`})),o=s;for(let e=0;e<Ie;e++)$.push(Xe(`sum`,`${n}-${e}`,o)),o=1-o;return G[o]},Re=Le(1,I,n.splitTouchingRings===!1);n.splitTouchingRings!==!1&&($.push(X(`split-touching`,[Z(`next`,I),Z(`alt`,ye),Z(`claim`,N),Z(`leader`,B),Q(`swapped`,be)],i,`let chosen = next[nextOffset + index];
  var result = chosen;
  let other = alt[altOffset + index];
  if (chosen != ${v} && other != ${v}) {
    let partner = claim[claimOffset + other];
    if (partner != ${v} && partner != index &&
        alt[altOffset + partner] == chosen && next[nextOffset + partner] == other &&
        leader[leaderOffset + index] != ${v} &&
        leader[leaderOffset + index] == leader[leaderOffset + partner]) {
      result = other;
    }
  }
  swapped[swappedOffset + index] = result;`)),Re=Le(2,be,!0)),$.push(X(`leaders`,[Z(`leader`,B),Z(`hops`,Re),Q(`leaderFlags`,xe),Q(`leaderVertices`,Se)],i,`let isLeader = leader[leaderOffset + index] == index;
  leaderFlags[leaderFlagsOffset + index] = select(0u, 1u, isLeader);
  leaderVertices[leaderVerticesOffset + index] = select(0u, hops[hopsOffset + index] + 2u, isLeader);`),...new w({id:`${t}-ring-scan`,input:xe,output:V,mode:`inclusive`}).getCommandNodes(e),...new w({id:`${t}-vertex-scan`,input:Se,output:H,mode:`inclusive`}).getCommandNodes(e),X(`ring-starts`,[Z(`leader`,B),Z(`hops`,Re),Z(`ringScan`,V),Z(`vertexScan`,H),Q(`ringStarts`,Ce),Q(`ringLeaders`,we)],i,`if (leader[leaderOffset + index] != index) { return; }
  let ring = ringScan[ringScanOffset + index] - 1u;
  ringStarts[ringStartsOffset + ring] = vertexScan[vertexScanOffset + index] - (hops[hopsOffset + index] + 2u);
  ringLeaders[ringLeadersOffset + ring] = index;`),X(`ring-count`,[Z(`ringScan`,V),Z(`vertexScan`,H),Z(`ringStarts`,Ce),Q(`ringCount`,U)],1,`let total = ringScan[ringScanOffset + ${i-1}u];
  let vertices = vertexScan[vertexScanOffset + ${i-1}u];
  var low = 0u;
  var high = min(total, ${a}u);
  while (low < high) {
    let middle = low + (high - low + 1u) / 2u;
    var end = vertices;
    if (middle < total) { end = ringStarts[ringStartsOffset + middle]; }
    if (end <= ${o}u) { low = middle; } else { high = middle - 1u; }
  }
  ringCount[ringCountOffset] = low;`)),$.push(X(`place`,[Z(`leader`,B),Z(`hops`,Re),Z(`ringScan`,V),Z(`vertexScan`,H),Z(`ringCount`,U),Q(`segmentRings`,Te),Q(`segmentVertices`,Ee),Q(`closeVertices`,De)],i,`segmentRings[segmentRingsOffset + index] = ${v};
  segmentVertices[segmentVerticesOffset + index] = ${v};
  closeVertices[closeVerticesOffset + index] = ${v};
  let head = leader[leaderOffset + index];
  if (head == ${v}) { return; }
  let ring = ringScan[ringScanOffset + head] - 1u;
  if (ring >= ringCount[ringCountOffset]) { return; }
  let ringLength = hops[hopsOffset + head] + 1u;
  let start = vertexScan[vertexScanOffset + head] - (ringLength + 1u);
  let position = hops[hopsOffset + head] - hops[hopsOffset + index];
  ${u?`let slot = (ringLength - position) % ringLength;`:`let slot = position;`}
  segmentRings[segmentRingsOffset + index] = ring;
  segmentVertices[segmentVerticesOffset + index] = start + slot;
  if (position == 0u) { closeVertices[closeVerticesOffset + index] = start + ringLength; }`),...M?[X(`propagate-duplicate-owners`,[Z(`duplicateOwner`,M),Z(`leader`,B),Q(`segmentRings`,Te),Q(`segmentVertices`,Ee),Q(`flags`,z),{name:`counters`,view:F,type:`atomic<u32>`,access:`read_write`}],i,`let owner = duplicateOwner[duplicateOwnerOffset + index];
  let originalFlags = flags[flagsOffset + index];
  // Cancelled rows already contribute to the cancellation counter; leave their flags and open
  // summary untouched so the final counter subtraction accounts for them exactly once.
  if ((originalFlags & 8u) != 0u) { return; }
  if (owner != index) {
    segmentRings[segmentRingsOffset + index] = segmentRings[segmentRingsOffset + owner];
    segmentVertices[segmentVerticesOffset + index] = segmentVertices[segmentVerticesOffset + owner];
    flags[flagsOffset + index] = flags[flagsOffset + owner];
    let ownerFlags = flags[flagsOffset + owner];
    // Trace counted each duplicate with no successor as open; the owner leader still identifies a
    // closed cycle even when ring or vertex capacity prevented writing its output slots.
    if (leader[leaderOffset + owner] != ${v} ||
        (ownerFlags & 8u) != 0u) {
      atomicSub(&counters[countersOffset], 1u);
    }
    if ((flags[flagsOffset + owner] & 1u) != 0u) {
      atomicAdd(&counters[countersOffset + 1u], 1u);
    }
  }`)]:[],X(`write`,[Z(`endpoints`,n.endpoints),...M?[Z(`duplicateOwner`,M)]:[],Z(`segmentVertices`,Ee),Z(`closeVertices`,De),Q(`positions`,r.positions)],i,`let slot = segmentVertices[segmentVerticesOffset + index];
  ${M?`if (duplicateOwner[duplicateOwnerOffset + index] != index) { return; }`:``}
  if (slot == ${v}) { return; }
  let x = endpoints[endpointsOffset + 4u * index];
  let y = endpoints[endpointsOffset + 4u * index + 1u];
  positions[positionsOffset + 2u * slot] = x;
  positions[positionsOffset + 2u * slot + 1u] = y;
  let close = closeVertices[closeVerticesOffset + index];
  if (close != ${v}) {
    positions[positionsOffset + 2u * close] = x;
    positions[positionsOffset + 2u * close + 1u] = y;
  }`),X(`offsets`,[Z(`ringStarts`,Ce),Z(`ringScan`,V),Z(`vertexScan`,H),Z(`ringCount`,U),Q(`ringOffsets`,r.ringOffsets),...E?[Q(`shellOffsets`,E)]:[]],a+1,`let total = ringScan[ringScanOffset + ${i-1}u];
  let written = min(index, ringCount[ringCountOffset]);
  var offset = vertexScan[vertexScanOffset + ${i-1}u];
  if (written < total) { offset = ringStarts[ringStartsOffset + written]; }
  ringOffsets[ringOffsetsOffset + index] = offset;
  ${E?`shellOffsets[shellOffsetsOffset + index] = offset;`:``}`));let ze=r.ringAreas??ne(`ring-areas`,`float32`,a),Be=r.ringIsHole??y(`ring-is-hole`,a),Ve=!!(r.ringShells??r.polygons),He=y(`ring-lowest-vertices`,a),Ue=te(`${t}-internal-wide-rings`,t=>d(e,t,`uint32`,a)),We=Ve?d(e,`${t}-ring-bounds`,`float32`,a*4):void 0;$.push(_(e,{id:`${t}-ring-stats`,operation:L,variant:`ring-stats`,bindings:[Z(`ringOffsets`,r.ringOffsets),Z(`positions`,r.positions),Z(`ringCount`,U),Q(`areas`,ze,`f32`),Q(`lowestVertices`,He),Q(`wideRings`,Ue),...We?[Q(`bounds`,We,`f32`)]:[]],invocationCount:Math.ceil(a/R)*R,workgroupSize:R,guardIndex:!1,declarations:`const RING_CAPACITY: u32 = ${a}u;
const RING_LANES: u32 = ${R}u;
const BOUNDS_LARGE: f32 = 3.402823466e38;
${A}
${se}
var<workgroup> largeBits: array<atomic<u32>, 2>;
var<workgroup> largeBitsCopy: array<u32, 2>;
var<workgroup> largeFirst: array<u32, ${R}>;
var<workgroup> largeLast: array<u32, ${R}>;
var<workgroup> partialSum: array<f32, ${R}>;
var<workgroup> partialMinimum: array<vec2f, ${R}>;
var<workgroup> partialMaximum: array<vec2f, ${R}>;
var<workgroup> partialLowest: array<u32, ${R}>;
var<workgroup> partialWide: array<u32, ${R}>;
fn getVertex(vertex: u32) -> vec2f {
  return vec2f(bitcast<f32>(positions[positionsOffset + 2u * vertex]), bitcast<f32>(positions[positionsOffset + 2u * vertex + 1u]));
}
fn ringVertexNeedsExact(vertex: u32) -> bool {
  return ringNeedsExactWord(positions[positionsOffset + 2u * vertex]) ||
    ringNeedsExactWord(positions[positionsOffset + 2u * vertex + 1u]);
}
// Lexicographic (y, x, row) order of vertex rows: the lowest vertex is an extreme point of the ring.
fn isLowerVertex(vertex: u32, other: u32) -> bool {
  let p = getVertex(vertex);
  let q = getVertex(other);
  return p.y < q.y || (p.y == q.y && (p.x < q.x || (p.x == q.x && vertex < other)));
}
fn ringBoundsMinimum(first: vec2f, second: vec2f) -> vec2f {
  if (ringNeedsExactPoint(first) || ringNeedsExactPoint(second)) { return ringWideMinimumPoint(first, second); }
  return min(first, second);
}
fn ringBoundsMaximum(first: vec2f, second: vec2f) -> vec2f {
  if (ringNeedsExactPoint(first) || ringNeedsExactPoint(second)) { return ringWideMaximumPoint(first, second); }
  return max(first, second);
}
fn publishRing(ring: u32, sum: f32, minimum: vec2f, maximum: vec2f, lowest: u32, wide: u32) {
  let area = 0.5 * sum;
  areas[areasOffset + ring] = area;
  lowestVertices[lowestVerticesOffset + ring] = lowest;
  wideRings[wideRingsOffset + ring] = wide;
  ${We?`bounds[boundsOffset + 4u * ring] = minimum.x; bounds[boundsOffset + 4u * ring + 1u] = minimum.y; bounds[boundsOffset + 4u * ring + 2u] = maximum.x; bounds[boundsOffset + 4u * ring + 3u] = maximum.y;`:``}
}`,body:`let lane = localInvocationIndex;
  let ringBase = workgroupIndex * RING_LANES;
  let ownRing = ringBase + lane;
  // Phase 1: this lane's own ring, serially when small; larger rings are queued for phase 2.
  if (ownRing < RING_CAPACITY) {
    if (ownRing >= ringCount[ringCountOffset]) {
      publishRing(ownRing, 0.0, vec2f(0.0), vec2f(0.0), 0u, 0u);
    } else {
      let first = ringOffsets[ringOffsetsOffset + ownRing];
      let last = ringOffsets[ringOffsetsOffset + ownRing + 1u];
      if (last - first <= RING_LANES) {
        let origin = getVertex(first);
        var wide = ringVertexNeedsExact(first);
        var sum = 0.0;
        var minimum = origin;
        var maximum = origin;
        var lowest = first;
        for (var vertex = first; vertex + 1u < last; vertex++) {
          let p = getVertex(vertex);
          let q = getVertex(vertex + 1u);
          minimum = ringBoundsMinimum(minimum, q);
          maximum = ringBoundsMaximum(maximum, q);
          if (isLowerVertex(vertex + 1u, lowest)) { lowest = vertex + 1u; }
          wide = wide || ringVertexNeedsExact(vertex) || ringVertexNeedsExact(vertex + 1u);
          if (!wide) {
            let a = p - origin;
            let b = q - origin;
            sum += a.x * b.y - b.x * a.y;
          }
        }
        publishRing(ownRing, sum, minimum, maximum, lowest, select(0u, 1u, wide));
      } else {
        largeFirst[lane] = first;
        largeLast[lane] = last;
        atomicOr(&largeBits[lane / 32u], 1u << (lane % 32u));
      }
    }
  }
  workgroupBarrier();
  if (lane == 0u) {
    largeBitsCopy[0] = atomicLoad(&largeBits[0]);
    largeBitsCopy[1] = atomicLoad(&largeBits[1]);
  }
  // Phase 2: every barrier below is in workgroup-uniform control flow (the queue is read through
  // workgroupUniformLoad), and the queued rings are visited in ascending order.
  for (var word = 0u; word < 2u; word++) {
    var pending = workgroupUniformLoad(&largeBitsCopy[word]);
    while (pending != 0u) {
      let slot = word * 32u + firstTrailingBit(pending);
      pending = pending & (pending - 1u);
      let first = workgroupUniformLoad(&largeFirst[slot]);
      let last = workgroupUniformLoad(&largeLast[slot]);
      let origin = getVertex(first);
      var wide = ringVertexNeedsExact(first);
      var sum = 0.0;
      var minimum = vec2f(BOUNDS_LARGE);
      var maximum = vec2f(-BOUNDS_LARGE);
      var lowest = first;
      for (var vertex = first + lane; vertex + 1u < last; vertex += RING_LANES) {
        let p = getVertex(vertex);
        let q = getVertex(vertex + 1u);
        minimum = ringBoundsMinimum(minimum, q);
        maximum = ringBoundsMaximum(maximum, q);
        if (isLowerVertex(vertex + 1u, lowest)) { lowest = vertex + 1u; }
        wide = wide || ringVertexNeedsExact(vertex) || ringVertexNeedsExact(vertex + 1u);
        if (!wide) {
          let a = p - origin;
          let b = q - origin;
          sum += a.x * b.y - b.x * a.y;
        }
      }
      partialSum[lane] = sum;
      partialMinimum[lane] = minimum;
      partialMaximum[lane] = maximum;
      partialLowest[lane] = lowest;
      partialWide[lane] = select(0u, 1u, wide);
      workgroupBarrier();
      for (var stride = RING_LANES / 2u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
          partialSum[lane] += partialSum[lane + stride];
          partialMinimum[lane] = ringBoundsMinimum(partialMinimum[lane], partialMinimum[lane + stride]);
          partialMaximum[lane] = ringBoundsMaximum(partialMaximum[lane], partialMaximum[lane + stride]);
          partialWide[lane] |= partialWide[lane + stride];
          if (isLowerVertex(partialLowest[lane + stride], partialLowest[lane])) {
            partialLowest[lane] = partialLowest[lane + stride];
          }
        }
        workgroupBarrier();
      }
      if (lane == 0u) {
        publishRing(ringBase + slot, partialSum[0], ringBoundsMinimum(partialMinimum[0], origin), ringBoundsMaximum(partialMaximum[0], origin), partialLowest[0], partialWide[0]);
      }
    }
  }`}));let Ge=Math.min(a,Math.floor(4294967295/R)),Ke=Ge*R,qe=g(e,{id:`${t}-internal-wide-area-dispatch`,operation:L,shapes:[[Ke,R]]});$.push(X(`arm-wide-area`,[Z(`counters`,F),qe.binding],1,`${qe.armWGSL}
  if (counters[countersOffset + 7u] == 0u) { ${qe.disarmWGSL} }`),_(e,{id:`${t}-ring-wide-area`,operation:L,variant:`ring-wide-area`,bindings:[Z(`ringOffsets`,r.ringOffsets),Z(`positions`,r.positions),Z(`wideRings`,Ue),Q(`areas`,ze,`f32`),{name:`counters`,view:F,type:`atomic<u32>`,access:`read_write`},...T.map(({view:e},t)=>Q(`areaKeys${t}`,e))],invocationCount:Ke,workgroupSize:R,guardIndex:!1,...qe.getGate(0),declarations:`${ce}
${le}
${O.store}
const RING_LANES: u32 = ${R}u;
const RING_CAPACITY: u32 = ${a}u;
const AREA_WORKGROUPS: u32 = ${Ge}u;
var<workgroup> areaRange: vec2u;
var<workgroup> areaSums: array<RingWideSum, ${R}>;
fn getVertex(vertex: u32) -> vec2f {
  return bitcast<vec2f>(vec2u(positions[positionsOffset + 2u * vertex], positions[positionsOffset + 2u * vertex + 1u]));
}`,body:`let lane = localInvocationIndex;
  if (workgroupIndex >= AREA_WORKGROUPS) { return; }
  for (var ring = workgroupIndex; ring < RING_CAPACITY; ring += AREA_WORKGROUPS) {
    if (lane == 0u) {
      areaRange = vec2u(0u);
      if (wideRings[wideRingsOffset + ring] != 0u) {
        areaRange = vec2u(ringOffsets[ringOffsetsOffset + ring], ringOffsets[ringOffsetsOffset + ring + 1u]);
      }
    }
    let vertexRange = workgroupUniformLoad(&areaRange);
    if (vertexRange.x == vertexRange.y) {
      if (RING_CAPACITY - ring <= AREA_WORKGROUPS) { break; }
      continue;
    }
    var sum: RingWideSum;
    for (var relative = lane; relative + 1u < vertexRange.y - vertexRange.x; relative += RING_LANES) {
      let vertex = vertexRange.x + relative;
      ringWideAddEdge(&sum, getVertex(vertex), getVertex(vertex + 1u), false);
    }
    areaSums[lane] = sum;
    workgroupBarrier();
    for (var stride = RING_LANES / 2u; stride > 0u; stride /= 2u) {
      if (lane < stride) {
        var other = areaSums[lane + stride];
        ringWideMerge(&sum, &other);
        areaSums[lane] = sum;
      }
      workgroupBarrier();
    }
    if (lane == 0u) {
      let area = ringWideArea(&sum);
      ${O.store?`// Zero sums have no ordering ambiguity and need no key.
      if (area.x != 0u) { ringWideStoreShellArea(ring, vertexRange.x, &sum); }`:``}
      areas[areasOffset + ring] = bitcast<f32>(area.x);
      if (area.y != 0u) { atomicOr(&counters[countersOffset + 3u], 1u); }
    }
    if (RING_CAPACITY - ring <= AREA_WORKGROUPS) { break; }
  }`})),$.push(X(`ring-orientation`,[Z(`ringOffsets`,r.ringOffsets),Z(`positions`,r.positions,`f32`),Z(`ringCount`,U),Q(`areas`,ze,`f32`),Z(`lowestVertices`,He),Q(`wideRings`,Ue),Q(`isHole`,Be)],a,`isHole[isHoleOffset + index] = 0u;
  if (index >= ringCount[ringCountOffset]) { return; }
  let first = ringOffsets[ringOffsetsOffset + index];
  let last = ringOffsets[ringOffsetsOffset + index + 1u];
  let area = areas[areasOffset + index];
  var orientation = i32(sign(area));
  if (wideRings[wideRingsOffset + index] != 0u) {
    let hole = select(0u, 1u, orientation * ${f} < 0);
    isHole[isHoleOffset + index] = hole;
    // The area pass has consumed the flag. Reuse its word to carry the shell-record kind.
    wideRings[wideRingsOffset + index] = hole | 4u;
    return;
  }
  // Closed ring: rows [first, last - 1) are its distinct vertex slots, row last - 1 repeats first.
  if (last >= first + 4u) {
    let slots = last - first - 1u;
    var lowest = lowestVertices[lowestVerticesOffset + index];
    if (lowest == last - 1u) { lowest = first; }
    let vertex = getRingVertex(lowest);
    var previous = lowest;
    var next = lowest;
    for (var step = 1u; step < slots; step++) {
      previous = select(previous - 1u, last - 2u, previous == first);
      if (any(getRingVertex(previous) != vertex)) { break; }
    }
    for (var step = 1u; step < slots; step++) {
      next = select(next + 1u, first, next == last - 2u);
      if (any(getRingVertex(next) != vertex)) { break; }
    }
    let turn = exactOrientSigns(
      1u,
      array<vec2f, 4>(getRingVertex(previous), vec2f(0.0), vec2f(0.0), vec2f(0.0)),
      array<vec2f, 4>(vertex, vec2f(0.0), vec2f(0.0), vec2f(0.0)),
      array<vec2f, 4>(getRingVertex(next), vec2f(0.0), vec2f(0.0), vec2f(0.0))
    ).signs.x;
    if (turn != 0) { orientation = turn; }
    // A ring that turns at a lowest vertex it passes once encloses area, whatever the f32 sum
    // says: a face thinner than one f32 step can sum to exactly 0, and a ring of area 0 is
    // read downstream as an empty walk and left out of the polygons. Such a ring gets the smallest
    // normal float with the sign of its exact turn. (A walk out and back along one path has no
    // turn at a tip, and passes any other lowest vertex twice: it stays 0.)
    if (area == 0.0 && turn != 0) {
      var passes = 0u;
      var before = getRingVertex(last - 2u);
      for (var row = first; row + 1u < last; row++) {
        let current = getRingVertex(row);
        if (all(current == vertex) && any(before != vertex)) { passes++; }
        before = current;
      }
      if (passes == 1u) { areas[areasOffset + index] = f32(turn) * 1.17549435e-38; }
    }
  }
  let hole = select(0u, 1u, orientation * ${f} < 0);
  isHole[isHoleOffset + index] = hole;
  wideRings[wideRingsOffset + index] = hole;`,`${C}
${S}
fn getRingVertex(row: u32) -> vec2f {
  return vec2f(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`));let Je=r.ringGroups??(m?y(`ring-groups`,a):void 0);Je&&n.groups&&$.push(X(`ring-groups`,[Z(`ringLeaders`,we),Z(`ringCount`,U),...J,Q(`ringGroups`,Je)],a,`ringGroups[ringGroupsOffset + index] = 0u;
  if (index < ringCount[ringCountOffset]) {
    ringGroups[ringGroupsOffset + index] = groups[groupsOffset + ringLeaders[ringLeadersOffset + index]];
  }`));let Ye=r.ringShells??(r.polygons?y(`ring-shells`,a):void 0);if(Ye){let t=ue(e,{id:b,operation:L,bounds:We,areas:ze,isHole:Ue,count:U,groups:Je,records:ie,leafIds:D&&s?e.createDataView(D.buffer,{format:`uint32`,length:s.leafCapacity}):void 0}),{bvh:n}=t;$.push(...t.nodes,X(`ring-shells`,[Z(`ringOffsets`,E??r.ringOffsets),Z(`positions`,r.positions),Z(`ringBounds`,We,`f32`),Z(`records`,t.records),Z(`nodeMinima`,n.nodeMinima,`f32`),Z(`nodeMaxima`,n.nodeMaxima,`f32`),Z(`leafIds`,D??n.leafIds),Q(`shells`,Ye)],a,`shells[shellsOffset + index] = ${v};
  // The records pass marks rows beyond the live count, freeing the count binding for bounds.
  let packedKind = records[recordsOffset + RECORD_WORDS * index + 1u];
  let kind = packedKind & 3u;
  if (kind == 2u) { return; }
  if (kind == 0u) {
    shells[shellsOffset + index] = index;
    return;
  }
  let first = ringOffsets[ringOffsetsOffset + index];
  let a = getRingVertex(first);
  let b = getRingVertex(first + 1u);
  // The probe is the symbolic point infinitesimally beside the midpoint of the hole's first edge,
  // on the side away from the hole's interior (left of a clockwise hole), so it lies in the face
  // the hole bounds even when that edge runs along another ring.
  // Holes wind against the shells (exact orientation), so a hole is clockwise exactly when shells
  // are counter-clockwise.
  let holeBounds = getRingBounds(index);
  let wideHole = (packedKind & 4u) != 0u;
  var probe = ExactProbe(vec2f(0.0), a, b, ${f>0?1:-1});
  if (!wideHole) { probe.point = 0.5 * (a + b); }
  var best = ${v};
  var bestArea = 0.0;
  var bestBounds = vec4f(0.0);
  var bestWide = false;
  var node = 0u;
  loop {
    let hit = findShell(node, holeBounds);
    let shell = hit.x;
    if (shell == ${v}) { break; }
    node = hit.y;
    if (shell >= RING_CAPACITY) { continue; }
    let shellKind = records[recordsOffset + RECORD_WORDS * shell + 1u];
    if ((shellKind & 3u) != 0u) { continue; }
    if (records[recordsOffset + RECORD_WORDS * shell + 2u] != records[recordsOffset + RECORD_WORDS * index + 2u]) { continue; }
    // A shell around the hole is around the hole's bounding box. The boxes are exact (minima and
    // maxima of stored vertices), where the f32 areas of a thin shell and its hole can come out
    // equal or in the wrong order. A bidirected boundary produces a reverse walk of the same box
    // for the unbounded side: the probe, which lies outside that walk, keeps it from owning itself.
    let shellBounds = getRingBounds(shell);
    let wideShell = (shellKind & 4u) != 0u;
    let wideProbe = wideHole || wideShell;
    if (wideProbe) {
      if (!ringWideBoundsContain(shellBounds, holeBounds)) { continue; }
    } else if (!boundsContain(shellBounds, holeBounds)) { continue; }
    let area = abs(bitcast<f32>(records[recordsOffset + RECORD_WORDS * shell]));
    if (best != ${v}) {
      // Two shells around one point of a planar boundary are nested, and the inner one has its box
      // inside the other's. Only shells whose boxes are equal or do not nest are ordered by their
      // published area (smaller first). Two wide shells with equal published magnitudes use
      // their exact area magnitudes before falling back to ring index.
      var insideBest = boundsContain(bestBounds, shellBounds);
      var aroundBest = boundsContain(shellBounds, bestBounds);
      if (wideShell || bestWide) {
        insideBest = ringWideBoundsContain(bestBounds, shellBounds);
        aroundBest = ringWideBoundsContain(shellBounds, bestBounds);
      }
      if (aroundBest && !insideBest) { continue; }
      if (insideBest == aroundBest) {
        if (area > bestArea) { continue; }
        ${O.compare?`if (area == bestArea && area != 0.0 && wideShell && bestWide) {
          let areaOrder = ringWideCompareShellAreas(shell, best);
          if (areaOrder > 0 || (areaOrder == 0 && shell > best)) { continue; }
        } else `:``}if (area == bestArea && shell > best) { continue; }
      }
    }
    // A probe outside the shell's bounding box (or left of it, where a closed ring crosses the ray
    // an even number of times) cannot be inside: skip the vertex walk.
    let point = probe.point;
    if (!wideProbe && (point.y < shellBounds.y || point.y > shellBounds.w || point.x < shellBounds.x || point.x > shellBounds.z)) { continue; }
    let shellFirst = ringOffsets[ringOffsetsOffset + shell];
    let shellLast = ringOffsets[ringOffsetsOffset + shell + 1u];
    var inside = false;
    if (wideProbe) {
      inside = ringWideContainsProbe(probe, shellFirst, shellLast);
    } else {
      inside = (getShellWinding(probe, shellFirst, shellLast).x & 1) != 0;
    }
    if (inside) {
      best = shell;
      bestArea = area;
      bestBounds = shellBounds;
      bestWide = wideShell;
    }
  }
  shells[shellsOffset + index] = best;`,`const RECORD_WORDS: u32 = 3u;
const RING_CAPACITY: u32 = ${a}u;
${t.candidateTraversalWGSL}
${C}
${S}
${ce}
${ge}
${O.compare}
fn getRingVertex(row: u32) -> vec2f {
  return vec2f(bitcast<f32>(positions[positionsOffset + 2u * row]), bitcast<f32>(positions[positionsOffset + 2u * row + 1u]));
}
// (minimum x, minimum y, maximum x, maximum y) of a ring's vertices.
fn getRingBounds(ring: u32) -> vec4f {
  return vec4f(
    ringBounds[ringBoundsOffset + 4u * ring], ringBounds[ringBoundsOffset + 4u * ring + 1u],
    ringBounds[ringBoundsOffset + 4u * ring + 2u], ringBounds[ringBoundsOffset + 4u * ring + 3u]);
}
${re(`getShellWinding`,`getRingVertex`)}`))}if(r.polygons&&Ye){let{polygons:n}=r,i=y(`polygon-keys`,a),s=y(`polygon-ids`,a),c=y(`sorted-polygon-keys`,a),l=y(`sorted-polygon-ids`,a),u=y(`polygon-lengths`,a),d=y(`polygon-shell-flags`,a),f=y(`polygon-length-scan`,a),p=y(`polygon-shell-scan`,a),m=y(`polygon-starts`,a),g=y(`polygon-valid-rings`,1);$.push(X(`polygon-keys`,[Z(`ringCount`,U),Z(`areas`,ze,`f32`),Z(`isHole`,Be),Z(`shells`,Ye),Q(`keys`,i),Q(`ids`,s)],a,`ids[idsOffset + index] = index;
  var key = ${v};
  if (index < ringCount[ringCountOffset] && abs(areas[areasOffset + index]) > 0.0 && shells[shellsOffset + index] != ${v}) {
    key = shells[shellsOffset + index] * 2u + isHole[isHoleOffset + index];
  }
  keys[keysOffset + index] = key;`),...new h({id:`${t}-polygon-sort`,keys:i,values:s,outputKeys:c,outputValues:l}).getCommandNodes(e),X(`polygon-lengths`,[Z(`ringOffsets`,r.ringOffsets),Z(`sortedKeys`,c),Z(`sortedIds`,l),Q(`lengths`,u),Q(`shellFlags`,d)],a,`let key = sortedKeys[sortedKeysOffset + index];
  let ring = sortedIds[sortedIdsOffset + index];
  let isValid = key != ${v};
  lengths[lengthsOffset + index] = select(0u, ringOffsets[ringOffsetsOffset + ring + 1u] - ringOffsets[ringOffsetsOffset + ring] - 1u, isValid);
  shellFlags[shellFlagsOffset + index] = select(0u, 1u, isValid && (key & 1u) == 0u);`),...new w({id:`${t}-polygon-length-scan`,input:u,output:f,mode:`inclusive`}).getCommandNodes(e),...new w({id:`${t}-polygon-shell-scan`,input:d,output:p,mode:`inclusive`}).getCommandNodes(e),X(`polygon-starts`,[Z(`shellFlags`,d),Z(`shellScan`,p),Q(`polygonStarts`,m)],a,`if (shellFlags[shellFlagsOffset + index] != 0u) {
    polygonStarts[polygonStartsOffset + shellScan[shellScanOffset + index] - 1u] = index;
  }`),...n.shellGroups&&Je?[X(`polygon-groups`,[Z(`shellScan`,p),Z(`polygonStarts`,m),Z(`sortedIds`,l),Z(`ringGroups`,Je),Q(`sourceIds`,n.shellGroups)],a,`var group = ${v};
  if (index < shellScan[shellScanOffset + ${a-1}u]) {
    group = ringGroups[ringGroupsOffset + sortedIds[sortedIdsOffset + polygonStarts[polygonStartsOffset + index]]];
  }
  sourceIds[sourceIdsOffset + index] = group;`)]:[],X(`polygon-counts`,[Z(`sortedKeys`,c),Q(`validRings`,g)],1,`var low = 0u;
  var high = ${a}u;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] == ${v}) { high = middle; } else { low = middle + 1u; }
  }
  validRings[validRingsOffset] = low;`),X(`polygon-offsets`,[Z(`lengthScan`,f),Z(`shellScan`,p),Z(`polygonStarts`,m),Z(`validRings`,g),Q(`ringOffsetsOut`,n.ringOffsets),Q(`polygonOffsetsOut`,n.polygonOffsets),Q(`featureOffsets`,n.featureOffsets)],a+1,`let polygonCount = shellScan[shellScanOffset + ${a-1}u];
  // Identity feature table: one feature per polygon, padded flat with the polygon count.
  featureOffsets[featureOffsetsOffset + index] = min(index, polygonCount);
  var ringOffset = 0u;
  if (index > 0u) { ringOffset = lengthScan[lengthScanOffset + index - 1u]; }
  ringOffsetsOut[ringOffsetsOutOffset + index] = ringOffset;
  var polygonOffset = validRings[validRingsOffset];
  if (index < polygonCount) { polygonOffset = polygonStarts[polygonStartsOffset + index]; }
  polygonOffsetsOut[polygonOffsetsOutOffset + index] = polygonOffset;`),X(`polygon-gather`,[Z(`sortedIds`,l),Z(`ringOffsets`,r.ringOffsets),Z(`positions`,r.positions),Z(`ringOffsetsOut`,n.ringOffsets),Q(`positionsOut`,n.positions)],o,`if (index >= ringOffsetsOut[ringOffsetsOutOffset + ${a}u]) { return; }
  var low = 0u;
  var high = ${a}u;
  while (low + 1u < high) {
    let middle = low + (high - low) / 2u;
    if (ringOffsetsOut[ringOffsetsOutOffset + middle] <= index) { low = middle; } else { high = middle; }
  }
  let ring = sortedIds[sortedIdsOffset + low];
  let source = ringOffsets[ringOffsetsOffset + ring] + (index - ringOffsetsOut[ringOffsetsOutOffset + low]);
  positionsOut[positionsOutOffset + 2u * index] = positions[positionsOffset + 2u * source];
  positionsOut[positionsOutOffset + 2u * index + 1u] = positions[positionsOffset + 2u * source + 1u];`))}return $.push(...fe(e,{id:t,output:r,ringScan:V,ringCount:U,counters:F,segments:i})),$.push(...me(e,{id:t,input:n.segmentStatus,output:r,counters:F,segmentFlags:z})),$;function Xe(n,r,a){let o=1-a;return _(e,{id:`${t}-${n}-jump-${r}`,operation:L,variant:`${n}-jump`,bindings:[Z(`pointerIn`,W[a]),Z(`valueIn`,G[a]),Q(`pointerOut`,W[o]),Q(`valueOut`,G[o])],invocationCount:i,body:`let successor = pointerIn[pointerInOffset + index];
  var value = valueIn[valueInOffset + index];
  var pointer = successor;
  if (successor != ${v}) {
    value = ${n===`min`?`min(value, valueIn[valueInOffset + successor])`:`value + valueIn[valueInOffset + successor]`};
    pointer = pointerIn[pointerInOffset + successor];
  }
  pointerOut[pointerOutOffset + index] = pointer;
  valueOut[valueOutOffset + index] = value;`})}}};export{ue as a,N as i,ve as n,E as o,he as r,ie as s,ye as t};