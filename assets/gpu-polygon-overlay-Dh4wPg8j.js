import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,v as r}from"./construction-snapshot-DoJVhTks.js";import{A as i,C as a,D as o,O as s,_ as c,d as l,j as u,l as d,w as ee,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as m,s as h,t as g}from"./gpu-segment-ring-assembly-BxzljRMn.js";import{b as _,y as v}from"./spatial-context-DmS4L1rK.js";import{n as y,t as te}from"./gpu-snap-rounded-noding-D7UFzj9W.js";import{n as b}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{b as ne,s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as S}from"./gpu-scan-DYqXBYCv.js";import{t as C}from"./validate-outline-output-passes-BsmPd4Rg.js";import{t as re}from"./common-BvC4CAOY.js";import{t as ie}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as ae}from"./segment-bvh-DZr3zTR3.js";import{n as w}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as T}from"./exact-geometry-wgsl-CRlROAfp.js";function E(t,n,i){if(i.kind!==`polygons`)throw Error(`${t} ${n}.kind must be polygons`);u(i.positions,[`float32x2`],`${t} ${n}.positions`);for(let[e,a]of[[`featureOffsets`,i.featureOffsets],[`polygonOffsets`,i.polygonOffsets],[`ringOffsets`,i.ringOffsets]])if(r(a,`${t} ${n}.${e}`),a.length<2)throw Error(`${t} ${n}.${e} must contain at least two entries`);if(i.sourceIds&&(r(i.sourceIds,`${t} ${n}.sourceIds`),e(t,i.sourceIds.length>=i.featureOffsets.length-1,`${n}.sourceIds must hold at least ${i.featureOffsets.length-1} feature identities`)),i.featureOffsets.length-1>=2147483648)throw Error(`${t} ${n} has too many features for packed overlay provenance`)}function D(e,t,n){for(let[i,a]of Object.entries(n))if(a&&(r(a,`${e} ${t}.${i}`),a.length<1))throw Error(`${e} ${t}.${i} must contain one row`)}function O(t,n,r){e(t,[`intersection`,`union`,`difference`,`symmetric-difference`,`dissolve`].includes(n),`operation must be intersection, union, difference, symmetric-difference or dissolve; received ${n}`),e(t,r===void 0||[`even-odd`,`positive`,`negative`,`nonzero`].includes(r),`fillRule must be even-odd, positive, negative or nonzero; received ${r}`)}function k(t,n){let r=[`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`uncertainCount`,`requiredCount`,`ringCount`,`requiredRingCount`,`nodedSegmentRequiredCount`],i=[];for(let[a,o,s]of[[`output.status`,n.status,[`count`,`overflow`,`candidateOverflow`,`ringCount`,`requiredRingCount`,`uncertainCount`,`nodedSegmentRequiredCount`]],[`output.boundary.status`,n.boundary.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`]]]){let n=new Set([...s,...r,...Object.getOwnPropertyNames(o)]),c={};for(let r of n){if(!(r in o))continue;let n=o[r];e(t,n===void 0||s.includes(r),`${a}.${r} is unsupported because this pipeline does not publish it; omit the view and use the documented count and overflow diagnostics`),s.includes(r)&&(c[r]=n)}i.push(Object.freeze(c))}return{status:i[0],boundaryStatus:i[1]}}function A(e,t,n){j(e.device,t,n)}function j(e,t,n){let r=n.expandedVertexCount+n.intersections,i=Math.max(n.nodedSegments+n.expandedVertexCount,2*r),o=Math.max(2,l(n.nodedSegments));for(let[s,l]of Object.entries({combinedPositions:n.expandedVertexCount*8,combinedOffsets:(n.inputRingCount+1)*4,hotPixelSegmentTables:r*128,crossingTerms:n.intersections*8*4,candidateListsAndScan:i*2*4,nodedLatticeAndGroups:n.nodedSegments*16,groupHierarchy:(2*o-1)*8,latticeBoundary:n.boundaryCapacity*16,ringPositions:n.outputVertexCapacity*8,ringOffsets:(n.outputRingCapacity+1)*4,boundsPartials:Math.min(256,Math.max(1,Math.ceil(Math.max(4*r,n.nodedSegments,n.outputRingCapacity)/4096)))*16,...n.leafCapacity?{requestedHierarchy:(2*n.leafCapacity-1)*8}:{}})){let n=Math.max(4,l);a(e,t,s,n,`reduce capacities or split input features`),c(t,`${s} byteLength`,n,4,e.limits.maxBufferSize)}m(e,t,n.boundaryCapacity,n.outputRingCapacity,n.outputVertexCapacity,{records:`ringShellRecords`,bounds:`ringBounds`,hierarchy:`ringShellHierarchy`})}function M(e){return[...d(e.geometry),...d(e.boundary),...d(e.status),...d(e.featureSources??{})]}function oe(e,t,n){let{left:r,right:i,output:a}=n;return p(e,t,Object.fromEntries([r.positions,r.featureOffsets,r.polygonOffsets,r.ringOffsets,r.sourceIds,i?.positions,i?.featureOffsets,i?.polygonOffsets,i?.ringOffsets,i?.sourceIds,...M(a)].map((e,t)=>[`binding.${t}`,e]))),o(t,e,[r.positions,r.featureOffsets,r.polygonOffsets,r.ringOffsets,i?.positions,i?.featureOffsets,i?.polygonOffsets,i?.ringOffsets,a.geometry.positions,a.geometry.featureOffsets,a.geometry.polygonOffsets,a.geometry.ringOffsets,a.boundary.endpoints,a.boundary.operandIds,a.boundary.sourceFeatureIds,...Object.values(a.boundary.status),...Object.values(a.status)]),N(e.device,{id:t,operation:n.operation,fillRule:n.fillRule,vertexTolerance:n.vertexTolerance,spatialContext:n.spatialContext,rightSpatialContext:n.rightSpatialContext,left:{vertexCount:r.positions.length,ringCount:r.ringOffsets.length-1},right:i&&{vertexCount:i.positions.length,ringCount:i.ringOffsets.length-1},capacity:n.capacity,leafCapacity:n.leafCapacity,output:{vertexCapacity:a.geometry.positions.length,ringCapacity:a.geometry.ringOffsets.length-1,boundaryCapacity:a.boundary.endpoints.length}})}function N(t,n){let r=n.id??`polygon-overlay`;O(r,n.operation,n.fillRule),e(r,n.operation===`dissolve`?!n.right:!!n.right,n.operation===`dissolve`?`dissolve accepts only the left operand`:`${n.operation} requires the right operand`);let a=_(r,n.spatialContext);e(r,n.rightSpatialContext===void 0||!!n.right,`rightSpatialContext needs right`),v(r,`right`,n.rightSpatialContext,a),f(r,`vertexTolerance`,n.vertexTolerance,0,2**127),f(r,`vertexTolerance converted to float32`,Math.fround(n.vertexTolerance),2**-126,2**127);for(let[e,t]of[[`left`,n.left],[`right`,n.right]])t&&(c(r,`${e}.vertexCount`,t.vertexCount,0),c(r,`${e}.ringCount`,t.ringCount,1));c(r,`capacity.intersections`,n.capacity.intersections),c(r,`capacity.nodedSegments`,n.capacity.nodedSegments);for(let[e,t]of Object.entries(n.output))c(r,`output.${e}`,t,0);n.leafCapacity!==void 0&&i(`${r}-noding`,`leafCapacity`,n.leafCapacity),h(`${r}-assemble`,n.output.boundaryCapacity,n.output.ringCapacity,n.output.vertexCapacity);let o=n.left.ringCount+(n.right?.ringCount??0),l=n.left.vertexCount+(n.right?.vertexCount??0)+o;return j(t,r,{expandedVertexCount:l,inputRingCount:o,intersections:n.capacity.intersections,nodedSegments:n.capacity.nodedSegments,boundaryCapacity:n.output.boundaryCapacity,outputRingCapacity:n.output.ringCapacity,outputVertexCapacity:n.output.vertexCapacity,leafCapacity:n.leafCapacity}),s(r,`left + right positions rows + rings`,l,b(t)),s(r,`left + right positions rows + rings + capacity.intersections`,l+n.capacity.intersections,y(t,0)),Object.freeze({expandedVertexCount:l,inputRingCount:o,hotPixelCapacity:l+n.capacity.intersections,nodedSegmentCapacity:n.capacity.nodedSegments,boundaryCapacity:n.output.boundaryCapacity,outputRingCapacity:n.output.ringCapacity,outputVertexCapacity:n.output.vertexCapacity})}function se(e,t){return x(e,{id:`${t.id}-assembly-completeness`,operation:`GPUPolygonOverlay`,variant:`assembly-completeness`,invocationCount:Math.max(1,t.segmentFlags.length),bindings:[{name:`flags`,view:t.segmentFlags,type:`u32`,access:`read`},{name:`count`,view:t.segmentCount,type:`u32`,access:`read`},{name:`openCount`,view:t.openSegmentCount,type:`u32`,access:`read`},{name:`candidateOverflow`,view:t.candidateOverflow,type:`atomic<u32>`,access:`read_write`}],body:`if (index == 0u && openCount[openCountOffset] != 0u) {
    atomicMax(&candidateOverflow[candidateOverflowOffset], 1u);
  }
  if (index < count[countOffset] && (flags[flagsOffset + index] & 4u) != 0u) {
    atomicMax(&candidateOverflow[candidateOverflowOffset], 1u);
  }`})}function ce(e,n){let{id:r,output:i}=n,a=n.ringShells.length,o=t(e,`${r}-source-shell-flags`,`uint32`,a),s=t(e,`${r}-source-shell-ranks`,`uint32`,a),c=t(e,`${r}-source-minimum`,`uint32`,a),l=t(e,`${r}-source-maximum`,`uint32`,a);return[x(e,{id:`${r}-source-shells`,operation:`GPUPolygonOverlay`,variant:`feature-source-shells`,invocationCount:a,bindings:[{name:`shells`,view:n.ringShells,type:`u32`,access:`read`},{name:`areas`,view:n.ringAreas,type:`f32`,access:`read`},{name:`ringCount`,view:n.ringCount,type:`u32`,access:`read`},{name:`flags`,view:o,type:`u32`,access:`read_write`},{name:`minimum`,view:c,type:`u32`,access:`read_write`},{name:`maximum`,view:l,type:`u32`,access:`read_write`}],body:`flags[flagsOffset + index] = select(0u, 1u, index < ringCount[ringCountOffset] && shells[shellsOffset + index] == index && abs(areas[areasOffset + index]) > 0.0);
minimum[minimumOffset + index] = 0xffffffffu;
maximum[maximumOffset + index] = 0u;`}),...new S({id:`${r}-source-shell-scan`,input:o,output:s,mode:`exclusive`}).getCommandNodes(e),x(e,{id:`${r}-reduce-feature-sources`,operation:`GPUPolygonOverlay`,variant:`reduce-feature-sources`,invocationCount:n.segmentRings.length,bindings:[{name:`segmentRings`,view:n.segmentRings,type:`u32`,access:`read`},{name:`shells`,view:n.ringShells,type:`u32`,access:`read`},{name:`ranks`,view:s,type:`u32`,access:`read`},{name:`boundaryCount`,view:n.boundaryCount,type:`u32`,access:`read`},{name:`sourceRows`,view:n.sourceRows,type:`u32`,access:`read`},{name:`operandIds`,view:n.operandIds,type:`u32`,access:`read`},{name:`minimum`,view:c,type:`atomic<u32>`,access:`read_write`},{name:`maximum`,view:l,type:`atomic<u32>`,access:`read_write`}],body:`if (index >= boundaryCount[boundaryCountOffset]) { return; }
let ring = segmentRings[segmentRingsOffset + index];
if (ring == 0xffffffffu) { return; }
let shell = shells[shellsOffset + ring];
if (shell == 0xffffffffu) { return; }
let feature = ranks[ranksOffset + shell];
let owner = (operandIds[operandIdsOffset + index] << 31u) | sourceRows[sourceRowsOffset + index];
atomicMin(&minimum[minimumOffset + feature], owner);
atomicMax(&maximum[maximumOffset + feature], owner);`}),x(e,{id:`${r}-publish-feature-sources`,operation:`GPUPolygonOverlay`,variant:`publish-feature-sources`,invocationCount:a,bindings:[{name:`minimum`,view:c,type:`u32`,access:`read`},{name:`maximum`,view:l,type:`u32`,access:`read`},{name:`sourceRows`,view:i.sourceRows,type:`u32`,access:`read_write`},{name:`operandIds`,view:i.operandIds,type:`u32`,access:`read_write`},{name:`mixed`,view:i.mixed,type:`u32`,access:`read_write`}],body:`let owner = minimum[minimumOffset + index];
sourceRows[sourceRowsOffset + index] = select(owner & 0x7fffffffu, 0xffffffffu, owner == 0xffffffffu);
operandIds[operandIdsOffset + index] = select(owner >> 31u, 0xffffffffu, owner == 0xffffffffu);
mixed[mixedOffset + index] = select(0u, 1u, owner != 0xffffffffu && owner != maximum[maximumOffset + index]);`})]}function P(t,n){let r=n.geometry.ringOffsets.length-1;if(n.featureSources){for(let[i,a]of Object.entries(n.featureSources))u(a,[`uint32`],t),e(t,a.length===r,`output.featureSources.${i}.length must equal ring capacity`);C(t,{positions:n.geometry.positions,featureOffsets:n.geometry.featureOffsets,polygonOffsets:n.geometry.polygonOffsets,ringOffsets:n.geometry.ringOffsets,...Object.fromEntries(Object.entries(n.status).map(([e,t])=>[`status.${e}`,t])),...Object.fromEntries(Object.entries(n.boundary).filter(([e])=>e!==`status`)),...Object.fromEntries(Object.entries(n.boundary.status).map(([e,t])=>[`boundary.status.${e}`,t])),...Object.fromEntries(Object.entries(n.featureSources).map(([e,t])=>[`featureSources.${e}`,t]))},[[`featureSources.sourceRows`,`featureSources.operandIds`,`featureSources.mixed`]])}}function le(e,n){if(!n.leftIds&&!n.rightIds)return[];let r=t(e,`${n.id}-mapped-source-identities`,`uint32`,n.rows.length);return[x(e,{id:`${n.id}-source-feature-ids`,operation:n.operation,variant:`source-feature-ids`,invocationCount:n.rows.length,bindings:[{name:`sources`,view:n.rows,type:`u32`,access:`read`},{name:`operands`,view:n.operands,type:`u32`,access:`read`},{name:`count`,view:n.count,type:`u32`,access:`read`},...n.leftIds?[{name:`leftIds`,view:n.leftIds,type:`u32`,access:`read`}]:[],...n.rightIds?[{name:`rightIds`,view:n.rightIds,type:`u32`,access:`read`}]:[],{name:`mapped`,view:r,type:`u32`,access:`read_write`}],body:`let row=sources[sourcesOffset+index];
mapped[mappedOffset+index]=row;
if(index>=count[countOffset]){return;}
if(operands[operandsOffset+index]==0u){
${n.leftIds?`mapped[mappedOffset+index]=leftIds[leftIdsOffset+row];`:``}
}else{
${n.rightIds?`mapped[mappedOffset+index]=rightIds[rightIdsOffset+row];`:``}
}`}),x(e,{id:`${n.id}-publish-source-feature-ids`,operation:n.operation,variant:`publish-source-feature-ids`,invocationCount:n.rows.length,bindings:[{name:`mapped`,view:r,type:`u32`,access:`read`},{name:`identities`,view:n.rows,type:`u32`,access:`read_write`}],body:`identities[identitiesOffset+index]=mapped[mappedOffset+index];`})]}var ue=`
fn wideSetInteger(destination: ptr<function, array<u32, 6>>, value: i32) {
  let bits = bitcast<u32>(value);
  let extension = select(0u, 0xffffu, value < 0);
  (*destination)[0] = bits & 0xffffu;
  (*destination)[1] = (bits >> 16u) & 0xffffu;
  for (var limb = 2u; limb < 6u; limb++) {
    (*destination)[limb] = extension;
  }
}

// product = left * right modulo 2^96 (two's complement, limbs in [0, 65535]).
fn wideMultiply(
  left: ptr<function, array<u32, 6>>,
  right: ptr<function, array<u32, 6>>,
  product: ptr<function, array<u32, 6>>
) {
  var columns: array<u32, 7>;
  for (var i = 0u; i < 6u; i++) {
    for (var j = 0u; i + j < 6u; j++) {
      let partial = (*left)[i] * (*right)[j];
      columns[i + j] = columns[i + j] + (partial & 0xffffu);
      columns[i + j + 1u] = columns[i + j + 1u] + ((partial >> 16u) & 0xffffu);
    }
  }
  var carry = 0u;
  for (var limb = 0u; limb < 6u; limb++) {
    let total = columns[limb] + carry;
    (*product)[limb] = total & 0xffffu;
    carry = (total >> 16u) & 0xffffu;
  }
}

fn wideAdd(
  left: ptr<function, array<u32, 6>>,
  right: ptr<function, array<u32, 6>>,
  sum: ptr<function, array<u32, 6>>
) {
  var carry = 0u;
  for (var limb = 0u; limb < 6u; limb++) {
    let total = (*left)[limb] + (*right)[limb] + carry;
    (*sum)[limb] = total & 0xffffu;
    carry = (total >> 16u) & 0xffffu;
  }
}

fn wideSubtract(
  left: ptr<function, array<u32, 6>>,
  right: ptr<function, array<u32, 6>>,
  difference: ptr<function, array<u32, 6>>
) {
  var carry = 1u;
  for (var limb = 0u; limb < 6u; limb++) {
    let total = (*left)[limb] + ((*right)[limb] ^ 0xffffu) + carry;
    (*difference)[limb] = total & 0xffffu;
    carry = (total >> 16u) & 0xffffu;
  }
}

fn wideSign(value: ptr<function, array<u32, 6>>) -> i32 {
  if ((*value)[5] >= 0x8000u) { return -1; }
  for (var limb = 0u; limb < 6u; limb++) {
    if ((*value)[limb] != 0u) { return 1; }
  }
  return 0;
}

// N = 2 lo.x dy + (2 Y - 2 lo.y) dx, so that x(Y) = N / (2 dy).
fn crossingNumerator(edge: vec4f, doubledHeight: i32, numerator: ptr<function, array<u32, 6>>) {
  let lowX = i32(edge.x);
  let lowY = i32(edge.y);
  let deltaX = i32(edge.z) - lowX;
  let deltaY = i32(edge.w) - lowY;
  var factorA: array<u32, 6>;
  var factorB: array<u32, 6>;
  var factorC: array<u32, 6>;
  var factorD: array<u32, 6>;
  var termOne: array<u32, 6>;
  var termTwo: array<u32, 6>;
  wideSetInteger(&factorA, 2 * lowX);
  wideSetInteger(&factorB, deltaY);
  wideSetInteger(&factorC, doubledHeight - 2 * lowY);
  wideSetInteger(&factorD, deltaX);
  wideMultiply(&factorA, &factorB, &termOne);
  wideMultiply(&factorC, &factorD, &termTwo);
  wideAdd(&termOne, &termTwo, numerator);
}

fn compareCrossings(first: vec4f, second: vec4f, doubledHeight: i32, offsetSign: i32) -> i32 {
  var numeratorOne: array<u32, 6>;
  var numeratorTwo: array<u32, 6>;
  var heightOne: array<u32, 6>;
  var heightTwo: array<u32, 6>;
  var productOne: array<u32, 6>;
  var productTwo: array<u32, 6>;
  var difference: array<u32, 6>;
  crossingNumerator(first, doubledHeight, &numeratorOne);
  crossingNumerator(second, doubledHeight, &numeratorTwo);
  wideSetInteger(&heightOne, i32(first.w) - i32(first.y));
  wideSetInteger(&heightTwo, i32(second.w) - i32(second.y));
  wideMultiply(&numeratorOne, &heightTwo, &productOne);
  wideMultiply(&numeratorTwo, &heightOne, &productTwo);
  wideSubtract(&productOne, &productTwo, &difference);
  let order = wideSign(&difference);
  if (order != 0) { return order; }
  // Same x at height Y: the order at Y +- e follows the slopes dx/dy.
  var slopeOne: array<u32, 6>;
  var slopeTwo: array<u32, 6>;
  wideSetInteger(&slopeOne, i32(first.z) - i32(first.x));
  wideSetInteger(&slopeTwo, i32(second.z) - i32(second.x));
  wideMultiply(&slopeOne, &heightTwo, &productOne);
  wideMultiply(&slopeTwo, &heightOne, &productTwo);
  wideSubtract(&productOne, &productTwo, &difference);
  return offsetSign * wideSign(&difference);
}
`;function F(e){return`
const INTERNAL_NODE_COUNT: u32 = ${e.internalNodeCount}u;
const COUNT_ROW: u32 = ${e.countRow}u;
const NO_GROUP: u32 = 0xffffffffu;
const FAR_X: f32 = 3.0e38;
${w}
${T}
${ue}
fn readGroup(group: u32) -> vec4f {
  let base = groupLatticeOffset + group * 4u;
  return vec4f(groupLattice[base], groupLattice[base + 1u], groupLattice[base + 2u], groupLattice[base + 3u]);
}
// Whether the box of 'node' can hold an edge that the ray from (rayX, rayY) toward +x meets before
// an edge whose largest x is 'limitX'. All values are exact lattice numbers.
fn nodeMeetsRay(node: u32, rayX: f32, rayY: f32, limitX: f32) -> bool {
  let component = node * 2u;
  let minimum = vec2f(nodeMinima[nodeMinimaOffset + component], nodeMinima[nodeMinimaOffset + component + 1u]);
  let maximum = vec2f(nodeMaxima[nodeMaximaOffset + component], nodeMaxima[nodeMaximaOffset + component + 1u]);
  return minimum.y <= rayY && rayY <= maximum.y && rayX <= maximum.x && minimum.x <= limitX;
}`}function de(e){return`var parent = NO_GROUP;
  let groupCount = counts[countsOffset + COUNT_ROW];
  if (index < groupCount) {
    let edge = readGroup(index);
    let probe = ExactProbe(0.5 * (edge.xy + edge.zw), edge.xy, edge.zw, -1);
    let rayHeight = probe.point.y;
    let doubledHeight = i32(2.0 * rayHeight);
    // The probe sits at Y + o with o infinitesimal: negative exactly when a vertex at height Y
    // counts as above the probe.
    let offsetSign = select(1, -1, exactProbeAbove(probe, probe.point));
    ${e.samePolygon?`let polygon = groupPolygons[groupPolygonsOffset + index];`:``}
    var bestEdge = vec4f(0.0);
    var node = 0u;
    loop {
      let limitX = select(max(bestEdge.x, bestEdge.z), FAR_X, parent == NO_GROUP);
      if (nodeMeetsRay(node, probe.point.x, rayHeight, limitX)) {
        if (node < INTERNAL_NODE_COUNT) {
          node = node * 2u + 1u;
          continue;
        }
        let other = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
        if (other < groupCount${e.samePolygon?` && groupPolygons[groupPolygonsOffset + other] == polygon`:``}) {
          let candidate = readGroup(other);
          if (exactProbeCrossing(probe, candidate.xy, candidate.zw).x == 1) {
            // Both edges are crossed: keep the one meeting the ray at the smaller x.
            if (parent == NO_GROUP || compareCrossings(candidate, bestEdge, doubledHeight, offsetSign) < 0) {
              parent = other;
              bestEdge = candidate;
            }
          }
        }
      }
      // Climb while the node is a right child, then step to the right sibling.
      loop {
        if (node == 0u || (node & 1u) == 1u) { break; }
        node = (node - 1u) / 2u;
      }
      if (node == 0u) { break; }
      node = node + 1u;
    }
  }
  parents[parentsOffset + index] = parent;`}function fe(e){return`fn insideWinding(winding: i32) -> bool { return ${e===`even-odd`?`(winding & 1) != 0`:e===`positive`?`winding > 0`:e===`negative`?`winding < 0`:`winding != 0`}; }`}function pe(e,n){let{id:r,operation:i,componentCount:a}=n,o=n.parents.length,s={parents:t(e,`${r}-parents-alternate`,`uint32`,o),values:t(e,`${r}-values-alternate`,`uint32`,o*a)},c={parents:n.parents,values:n.values},l=s,u=[];for(let t=0;t<n.rounds;t++)u.push(x(e,{id:`${r}-round-${t}`,operation:i,variant:`pointer-jump`,bindings:[{name:`parentsIn`,view:c.parents,type:`u32`,access:`read`},{name:`valuesIn`,view:c.values,type:`i32`,access:`read`},{name:`parentsOut`,view:l.parents,type:`u32`,access:`read_write`},{name:`valuesOut`,view:l.values,type:`i32`,access:`read_write`}],invocationCount:o,declarations:`const COMPONENT_COUNT: u32 = ${a}u;
const NO_GROUP: u32 = 0xffffffffu;`,body:`let parent = parentsIn[parentsInOffset + index];
  var grandparent = NO_GROUP;
  if (parent != NO_GROUP) { grandparent = parentsIn[parentsInOffset + parent]; }
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    var value = valuesIn[valuesInOffset + index * COMPONENT_COUNT + component];
    if (parent != NO_GROUP) {
      value = value + valuesIn[valuesInOffset + parent * COMPONENT_COUNT + component];
    }
    valuesOut[valuesOutOffset + index * COMPONENT_COUNT + component] = value;
  }
  parentsOut[parentsOutOffset + index] = grandparent;`})),[c,l]=[l,c];return{nodes:u,values:c.values}}function I(e){return Math.ceil(Math.log2(Math.max(e,2)))+1}var L=`GPUPolygonOverlay`,R=2**-126,z=2**127,B=23,V=`
fn readLattice(row: u32) -> vec4f {
  let base = sortedLatticeOffset + row * 4u;
  return vec4f(sortedLattice[base], sortedLattice[base + 1u], sortedLattice[base + 2u], sortedLattice[base + 3u]);
}`,me=`let parent = parents[parentsOffset + index];
  for (var component = 0u; component < COMPONENTS; component++) {
    var value = 0u;
    if (parent != NO_GROUP) { value = delta[deltaOffset + parent * COMPONENTS + component]; }
    values[valuesOffset + index * COMPONENTS + component] = value;
  }`,H=class{id;props;spatialContext;fillRule;constructor(t){let i=n(t,[`id`,`spatialContext`,`rightSpatialContext`,`left`,`right`,`operation`,`fillRule`,`capacity`,`vertexTolerance`,`output`,`spatialSort`,`leafCapacity`]);this.id=i.id??`polygon-overlay`;let a=e=>n(e,[`kind`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`sourceIds`]),o=a(i.left),s=i.right&&a(i.right),l=n(i.output,[`geometry`,`boundary`,`status`,`featureSources`]),d=n(l.boundary,[`endpoints`,`operandIds`,`sourceFeatureIds`,`status`]),p={...l,boundary:d},m=k(this.id,p),h=Object.freeze({...i,left:o,right:s,output:Object.freeze({...p,status:m.status,boundary:Object.freeze({...d,status:m.boundaryStatus})})});if(this.spatialContext=_(this.id,h.spatialContext),h.rightSpatialContext!==void 0&&!h.right)throw Error(`${this.id} rightSpatialContext needs right`);v(this.id,`right`,h.rightSpatialContext,this.spatialContext),this.props=h,f(this.id,`vertexTolerance`,h.vertexTolerance,0,z),f(this.id,`vertexTolerance converted to float32`,Math.fround(h.vertexTolerance),R,z),this.fillRule=h.fillRule??`even-odd`;let{id:g}=this,{output:y}=h;if(O(g,h.operation,h.fillRule),E(g,`left`,h.left),h.operation===`dissolve`){if(h.right)throw Error(`${g} dissolve accepts only the left operand`)}else if(!h.right)throw Error(`${g} ${h.operation} requires the right operand`);if(h.right&&E(g,`right`,h.right),!(h.vertexTolerance>0)||!Number.isFinite(h.vertexTolerance))throw Error(`${g} vertexTolerance must be finite and positive`);for(let[e,t]of Object.entries(h.capacity))c(g,`capacity.${e}`,t);E(g,`output.geometry`,y.geometry),e(g,y.geometry.sourceIds===void 0,`output.geometry.sourceIds is not written: an overlay polygon has no single source row`);let te=y.geometry.ringOffsets.length-1;if(y.geometry.polygonOffsets.length!==te+1||y.geometry.featureOffsets.length!==te+1)throw Error(`${g} output polygon offsets must share one ring capacity`);P(g,y);let b=y.boundary;u(b.endpoints,[`float32x4`],`${g} output.boundary.endpoints`);for(let[e,t]of[[`operandIds`,b.operandIds],[`sourceFeatureIds`,b.sourceFeatureIds]])if(r(t,`${g} output.boundary.${e}`),t.length!==b.endpoints.length)throw Error(`${g} output.boundary.${e} length must equal endpoints length`);D(g,`output.status`,y.status),D(g,`output.boundary.status`,b.status),ee(g,M(y),[h.left.sourceIds,h.right?.sourceIds])}preflight(e){return oe(e,this.id,this.props)}getCommandNodes(e){let{id:n,props:r}=this,{left:i,right:a,output:o}=r;this.preflight(e);let s=a?.positions.length??0,c=i.ringOffsets.length-1,u=a?a.ringOffsets.length-1:0,d=i.positions.length+c,ee=d+s+u,f=c+u,p=t(e,`${n}-combined-positions`,`float32x2`,ee),m=t(e,`${n}-combined-offsets`,`uint32`,f+1),h=t(e,`${n}-combined-sources`,`uint32`,f),_=[],v=a?[{name:`rightPositions`,view:a.positions,type:`f32`,access:`read`}]:[],y=x(e,{id:`${n}-combine-positions`,operation:L,variant:`combine-positions`,bindings:[{name:`leftPositions`,view:i.positions,type:`f32`,access:`read`},...v,{name:`leftRingOffsets`,view:i.ringOffsets,type:`u32`,access:`read`},...a?[{name:`rightRingOffsets`,view:a.ringOffsets,type:`u32`,access:`read`}]:[],{name:`combinedOffsets`,view:m,type:`u32`,access:`read`},{name:`positions`,view:p,type:`f32`,access:`read_write`}],invocationCount:ee,declarations:`const LEFT_RING_COUNT: u32 = ${c}u;
const RIGHT_RING_COUNT: u32 = ${u}u;
const RING_COUNT: u32 = ${f}u;
fn getLeftVertex(row: u32) -> vec2f {
  return vec2f(leftPositions[leftPositionsOffset + row * 2u], leftPositions[leftPositionsOffset + row * 2u + 1u]);
}
${a?`fn getRightVertex(row: u32) -> vec2f {
  return vec2f(rightPositions[rightPositionsOffset + row * 2u], rightPositions[rightPositionsOffset + row * 2u + 1u]);
}`:``}
// The first stored vertex of the left operand, else of the right operand, else the origin (both
// operands are empty and the noder sees no segment).
fn getPaddingVertex() -> vec2f {
  let leftBegin = leftRingOffsets[leftRingOffsetsOffset];
  if (leftRingOffsets[leftRingOffsetsOffset + LEFT_RING_COUNT] > leftBegin) { return getLeftVertex(leftBegin); }
  ${a?`let rightBegin = rightRingOffsets[rightRingOffsetsOffset];
  if (rightRingOffsets[rightRingOffsetsOffset + RIGHT_RING_COUNT] > rightBegin) { return getRightVertex(rightBegin); }`:``}
  return vec2f(0.0);
}`,body:`var combinedRing = 0u;
  var high = RING_COUNT;
  while (combinedRing + 1u < high) {
    let middle = (combinedRing + high) / 2u;
    if (combinedOffsets[combinedOffsetsOffset + middle] <= index) { combinedRing = middle; } else { high = middle; }
  }
  let fromLeft = combinedRing < LEFT_RING_COUNT;
  let ring = select(combinedRing - LEFT_RING_COUNT, combinedRing, fromLeft);
  let local = index - combinedOffsets[combinedOffsetsOffset + combinedRing];
  var point = vec2f(0.0);
  var sourceBegin = 0u;
  var sourceEnd = 0u;
  if (fromLeft) {
    sourceBegin = leftRingOffsets[leftRingOffsetsOffset + ring];
    sourceEnd = leftRingOffsets[leftRingOffsetsOffset + ring + 1u];
  }${a?` else {
    sourceBegin = rightRingOffsets[rightRingOffsetsOffset + ring];
    sourceEnd = rightRingOffsets[rightRingOffsetsOffset + ring + 1u];
  }`:``}
  if (sourceEnd > sourceBegin) {
    // Ring vertices, then the ring's first vertex for the closing slot and any row after it.
    let sourceRow = select(sourceBegin + local, sourceBegin, local >= sourceEnd - sourceBegin);
    ${a?`if (fromLeft) { point = getLeftVertex(sourceRow); } else { point = getRightVertex(sourceRow); }`:`point = getLeftVertex(sourceRow);`}
  } else {
    point = getPaddingVertex();
  }
  positions[positionsOffset + index * 2u] = point.x;
  positions[positionsOffset + index * 2u + 1u] = point.y;`}),b=a?[{name:`rightFeatureOffsets`,view:a.featureOffsets,type:`u32`,access:`read`},{name:`rightPolygonOffsets`,view:a.polygonOffsets,type:`u32`,access:`read`},{name:`rightRingOffsets`,view:a.ringOffsets,type:`u32`,access:`read`}]:[];_.push(x(e,{id:`${n}-combine-topology`,operation:L,variant:`combine-topology`,bindings:[{name:`leftFeatureOffsets`,view:i.featureOffsets,type:`u32`,access:`read`},{name:`leftPolygonOffsets`,view:i.polygonOffsets,type:`u32`,access:`read`},{name:`leftRingOffsets`,view:i.ringOffsets,type:`u32`,access:`read`},...b,{name:`offsets`,view:m,type:`u32`,access:`read_write`},{name:`sources`,view:h,type:`u32`,access:`read_write`}],invocationCount:f+1,declarations:`const LEFT_RING_COUNT: u32 = ${c}u;
const LEFT_EXPANDED_VERTEX_COUNT: u32 = ${d}u;
const LEFT_POLYGON_COUNT: u32 = ${i.polygonOffsets.length-1}u;
const RIGHT_POLYGON_COUNT: u32 = ${a?a.polygonOffsets.length-1:0}u;`,body:`if (index <= LEFT_RING_COUNT) {
    offsets[offsetsOffset + index] = leftRingOffsets[leftRingOffsetsOffset + index] + index;
  }${a?` else {
    let rightRing = index - LEFT_RING_COUNT;
    offsets[offsetsOffset + index] = LEFT_EXPANDED_VERTEX_COUNT + rightRingOffsets[rightRingOffsetsOffset + rightRing] + rightRing;
  }`:``}
  if (index >= ${f}u) { return; }
  let fromLeft = index < LEFT_RING_COUNT;
  let ring = select(index - LEFT_RING_COUNT, index, fromLeft);
  var polygon = 0u;
  var high = select(RIGHT_POLYGON_COUNT, LEFT_POLYGON_COUNT, fromLeft);
  while (polygon + 1u < high) {
    let middle = (polygon + high) / 2u;
    var start = 0u;
    if (fromLeft) { start = leftPolygonOffsets[leftPolygonOffsetsOffset + middle]; }
    ${a?`else { start = rightPolygonOffsets[rightPolygonOffsetsOffset + middle]; }`:``}
    if (start <= ring) { polygon = middle; } else { high = middle; }
  }
  var feature = 0u;
  high = select(${a?`${a.featureOffsets.length-1}u`:`0u`}, ${i.featureOffsets.length-1}u, fromLeft);
  while (feature + 1u < high) {
    let middle = (feature + high) / 2u;
    var start = 0u;
    if (fromLeft) { start = leftFeatureOffsets[leftFeatureOffsetsOffset + middle]; }
    ${a?`else { start = rightFeatureOffsets[rightFeatureOffsetsOffset + middle]; }`:``}
    if (start <= polygon) { feature = middle; } else { high = middle; }
  }
  sources[sourcesOffset + index] = feature | select(0x80000000u, 0u, fromLeft);`})),_.push(y);let C=t(e,`${n}-ring-polygons`,`uint32`,f);_.push(x(e,{id:`${n}-ring-polygons`,operation:L,variant:`ring-polygons`,bindings:[{name:`leftPolygonOffsets`,view:i.polygonOffsets,type:`u32`,access:`read`},...a?[{name:`rightPolygonOffsets`,view:a.polygonOffsets,type:`u32`,access:`read`}]:[],{name:`ringPolygons`,view:C,type:`u32`,access:`read_write`}],invocationCount:f,declarations:`const LEFT_RING_COUNT: u32 = ${c}u;
const LEFT_POLYGON_COUNT: u32 = ${i.polygonOffsets.length-1}u;
const RIGHT_POLYGON_COUNT: u32 = ${a?a.polygonOffsets.length-1:0}u;`,body:`let fromLeft = index < LEFT_RING_COUNT;
  let ring = select(index - LEFT_RING_COUNT, index, fromLeft);
  var polygon = 0u;
  var high = select(RIGHT_POLYGON_COUNT, LEFT_POLYGON_COUNT, fromLeft);
  while (polygon + 1u < high) {
    let middle = (polygon + high) / 2u;
    var start = 0u;
    if (fromLeft) { start = leftPolygonOffsets[leftPolygonOffsetsOffset + middle]; }
    ${a?`else { start = rightPolygonOffsets[rightPolygonOffsetsOffset + middle]; }`:``}
    if (start <= ring) { polygon = middle; } else { high = middle; }
  }
  ringPolygons[ringPolygonsOffset + index] = polygon + select(LEFT_POLYGON_COUNT, 0u, fromLeft);`}));let w=this._createNodedPort(e);_.push(...new te({id:`${n}-noding`,spatialContext:this.spatialContext,lines:{kind:`lines`,positions:p,lineOffsets:m,sourceIds:h},intersectionCapacity:r.capacity.intersections,gridSize:r.vertexTolerance,output:{...w,status:{...w.status,uncertainCount:o.status.uncertainCount}},spatialSort:r.spatialSort,leafCapacity:r.leafCapacity}).getCommandNodes(e));let T=r.capacity.nodedSegments,E=(t,r,i)=>ne(e,`${n}-internal-${t}`,r,i,{recordedId:`${n}-${t}`}),D=(t,r,i,a,o)=>x(e,{id:`${n}-${t}`,operation:L,variant:t,bindings:r,invocationCount:i,declarations:o,body:a}),O=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),k=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),A=E(`piece-lattice`,`float32x4`,T),j=E(`piece-sigma`,`uint32`,T),M=E(`piece-identity`,`uint32`,T);_.push(D(`piece-canonical`,[O(`segmentCount`,w.status.count),O(`latticeEndpoints`,w.latticeEndpoints,`f32`),k(`pieceLattice`,A,`f32`),k(`pieceSigma`,j),k(`identity`,M)],T,`identity[identityOffset + index] = index;
  var lattice = vec4f(-1.0);
  var sigma = 0u;
  if (index < min(segmentCount[segmentCountOffset], CAPACITY)) {
    let base = latticeEndpointsOffset + index * 4u;
    let first = vec2f(latticeEndpoints[base], latticeEndpoints[base + 1u]);
    let second = vec2f(latticeEndpoints[base + 2u], latticeEndpoints[base + 3u]);
    // Lattice values are finite integers >= 0; non-finite or collapsed pieces carry no boundary.
    if (first.x >= 0.0 && first.y >= 0.0 && second.x >= 0.0 && second.y >= 0.0 && any(first != second)) {
      let firstIsLow = first.y < second.y || (first.y == second.y && first.x < second.x);
      lattice = select(vec4f(second, first), vec4f(first, second), firstIsLow);
      // +1 when the piece runs lo -> hi, -1 (as a wrapping u32) otherwise.
      sigma = select(0xffffffffu, 1u, firstIsLow);
    }
  }
  let output = pieceLatticeOffset + index * 4u;
  pieceLattice[output] = lattice.x;
  pieceLattice[output + 1u] = lattice.y;
  pieceLattice[output + 2u] = lattice.z;
  pieceLattice[output + 3u] = lattice.w;
  pieceSigma[pieceSigmaOffset + index] = sigma;`,`const CAPACITY: u32 = ${T}u;`));let oe=E(`key-low-y`,`uint32`,T),N=E(`key-low-x`,`uint32`,T),P=E(`key-high-y`,`uint32`,T),ue=E(`key-high-x`,`uint32`,T),F=E(`key-polygon`,`uint32`,T);_.push(D(`piece-keys`,[O(`pieceLattice`,A,`f32`),O(`sourceRingIds`,w.sourceRingIds),O(`ringPolygons`,C),k(`keyLowY`,oe),k(`keyLowX`,N),k(`keyHighY`,P),k(`keyHighX`,ue),k(`keyPolygon`,F)],T,`let base = pieceLatticeOffset + index * 4u;
  let lattice = vec4f(pieceLattice[base], pieceLattice[base + 1u], pieceLattice[base + 2u], pieceLattice[base + 3u]);
  var lowY = KEY_SENTINEL;
  var lowX = 0u;
  var highY = 0u;
  var highX = 0u;
  var polygon = 0u;
  if (lattice.x >= 0.0) {
    lowY = u32(lattice.y);
    lowX = u32(lattice.x);
    highY = u32(lattice.w);
    highX = u32(lattice.z);
    let ring = sourceRingIds[sourceRingIdsOffset + index];
    if (ring < RING_COUNT) { polygon = ringPolygons[ringPolygonsOffset + ring]; }
  }
  keyLowY[keyLowYOffset + index] = lowY;
  keyLowX[keyLowXOffset + index] = lowX;
  keyHighY[keyHighYOffset + index] = highY;
  keyHighX[keyHighXOffset + index] = highX;
  keyPolygon[keyPolygonOffset + index] = polygon;`,`const RING_COUNT: u32 = ${f}u;
// Above every lattice value (at most 2^22 + 1), within the 23 sorted bits.
const KEY_SENTINEL: u32 = 0x7fffffu;`));let de=i.polygonOffsets.length-1+(a?a.polygonOffsets.length-1:0),R=ie(e,{id:`${n}-piece-sort`,operation:L,indices:M,keys:[{view:oe,keyBits:B},{view:N,keyBits:B},{view:P,keyBits:B},{view:ue,keyBits:B},{view:F,keyBits:re(Math.ceil(Math.log2(de+1)),1,31)}]});_.push(...R.nodes);let z=E(`sorted-lattice`,`float32x4`,T),H=E(`sorted-sigma`,`uint32`,T),U=E(`sorted-polygon`,`uint32`,T);_.push(D(`sort-gather`,[O(`sortedIndices`,R.sortedIndices),O(`pieceLattice`,A,`f32`),O(`pieceSigma`,j),O(`keyPolygon`,F),k(`sortedLattice`,z,`f32`),k(`sortedSigma`,H),k(`sortedPolygon`,U)],T,`let piece = min(sortedIndices[sortedIndicesOffset + index], CAPACITY - 1u);
  for (var component = 0u; component < 4u; component++) {
    sortedLattice[sortedLatticeOffset + index * 4u + component] = pieceLattice[pieceLatticeOffset + piece * 4u + component];
  }
  sortedSigma[sortedSigmaOffset + index] = pieceSigma[pieceSigmaOffset + piece];
  sortedPolygon[sortedPolygonOffset + index] = keyPolygon[keyPolygonOffset + piece];`,`const CAPACITY: u32 = ${T}u;`));let W=E(`flags-one`,`uint32`,T),G=E(`flags-two`,`uint32`,T);_.push(D(`group-flags`,[O(`sortedLattice`,z,`f32`),O(`sortedPolygon`,U),k(`flagsOne`,W),k(`flagsTwo`,G)],T,`let current = readLattice(index);
  var one = 0u;
  var two = 0u;
  if (current.x >= 0.0) {
    if (index == 0u) {
      one = 1u;
      two = 1u;
    } else {
      let differs = any(readLattice(index - 1u) != current);
      two = select(0u, 1u, differs);
      one = select(0u, 1u, differs || sortedPolygon[sortedPolygonOffset + index - 1u] != sortedPolygon[sortedPolygonOffset + index]);
    }
  }
  flagsOne[flagsOneOffset + index] = one;
  flagsTwo[flagsTwoOffset + index] = two;`,V));let he=E(`ordinals-one`,`uint32`,T),ge=E(`ordinals-two`,`uint32`,T),_e=E(`sigma-prefix`,`uint32`,T);for(let[t,r,i]of[[`ordinals-one`,W,he],[`ordinals-two`,G,ge],[`sigma-prefix`,H,_e]])_.push(...new S({id:`${n}-${t}`,input:r,output:i,mode:`inclusive`}).getCommandNodes(e));let K=E(`group-counts`,`uint32`,2);_.push(D(`group-counts`,[O(`ordinalsOne`,he),O(`ordinalsTwo`,ge),k(`counts`,K)],1,`counts[countsOffset] = ordinalsOne[ordinalsOneOffset + ${T-1}u];
  counts[countsOffset + 1u] = ordinalsTwo[ordinalsTwoOffset + ${T-1}u];`));let ve=E(`heads-one`,`uint32`,T),q=E(`heads-two`,`uint32`,T),ye=E(`first-one`,`uint32`,T);_.push(D(`group-heads`,[O(`flagsOne`,W),O(`flagsTwo`,G),O(`ordinalsOne`,he),O(`ordinalsTwo`,ge),k(`headsOne`,ve),k(`headsTwo`,q),k(`firstOne`,ye)],T,`if (flagsOne[flagsOneOffset + index] != 0u) {
    headsOne[headsOneOffset + ordinalsOne[ordinalsOneOffset + index] - 1u] = index;
  }
  if (flagsTwo[flagsTwoOffset + index] != 0u) {
    let group = ordinalsTwo[ordinalsTwoOffset + index] - 1u;
    headsTwo[headsTwoOffset + group] = index;
    firstOne[firstOneOffset + group] = ordinalsOne[ordinalsOneOffset + index] - 1u;
  }`));let be=(t,r)=>{let i=E(`group-lattice-${t}`,`float32x4`,T),a=E(`group-minima-${t}`,`float32x2`,T),o=E(`group-maxima-${t}`,`float32x2`,T);_.push(D(`group-lattice-${t}`,[O(`counts`,K),O(`heads`,r),O(`sortedLattice`,z,`f32`),k(`groupLattice`,i,`f32`),k(`minima`,a,`f32`),k(`maxima`,o,`f32`)],T,`var edge = vec4f(0.0);
  var minimum = vec2f(FAR, FAR);
  var maximum = vec2f(-FAR, -FAR);
  if (index < counts[countsOffset + ${t-1}u]) {
    edge = readLattice(heads[headsOffset + index]);
    minimum = vec2f(min(edge.x, edge.z), edge.y);
    maximum = vec2f(max(edge.x, edge.z), edge.w);
  }
  for (var component = 0u; component < 4u; component++) {
    groupLattice[groupLatticeOffset + index * 4u + component] = edge[component];
  }
  minima[minimaOffset + index * 2u] = minimum.x;
  minima[minimaOffset + index * 2u + 1u] = minimum.y;
  maxima[maximaOffset + index * 2u] = maximum.x;
  maxima[maximaOffset + index * 2u + 1u] = maximum.y;`,`const FAR: f32 = 3.0e38;
${V}`));let{bvh:s,nodes:c}=ae(e,{id:`${n}-group-bvh-${t}`,operation:L,minima:a,maxima:o,leafCapacity:Math.max(2,l(T)),spatialSort:!1});return _.push(...c),{groupLattice:i,bvh:s}},xe=be(1,ve),Se=E(`group-polygons`,`uint32`,T),Ce=E(`group-delta`,`uint32`,T);_.push(D(`group-winding-steps`,[O(`counts`,K),O(`heads`,ve),O(`sigmaPrefix`,_e),O(`sortedPolygon`,U),k(`groupPolygons`,Se),k(`groupDelta`,Ce)],T,`var polygon = 0u;
  var delta = 0u;
  let groupCount = counts[countsOffset];
  if (index < groupCount) {
    let start = heads[headsOffset + index];
    var end = ${T}u;
    if (index + 1u < groupCount) { end = heads[headsOffset + index + 1u]; }
    // Sum of the direction signs over the run, from the prefix sums (wrapping, so exact as i32).
    var before = 0u;
    if (start > 0u) { before = sigmaPrefix[sigmaPrefixOffset + start - 1u]; }
    delta = sigmaPrefix[sigmaPrefixOffset + end - 1u] - before;
    polygon = sortedPolygon[sortedPolygonOffset + start];
  }
  groupPolygons[groupPolygonsOffset + index] = polygon;
  groupDelta[groupDeltaOffset + index] = delta;`));let we=E(`parents-one`,`uint32`,T),Te=E(`values-one`,`uint32`,T);_.push(this._createRayShootNode(e,1,xe,K,Se,we),D(`jump-init-1`,[O(`parents`,we),O(`delta`,Ce),k(`values`,Te)],T,me.replaceAll(`COMPONENTS`,`1u`),`const NO_GROUP: u32 = 0xffffffffu;`));let Ee=pe(e,{id:`${n}-jump-1`,operation:L,parents:we,values:Te,componentCount:1,rounds:I(T)});_.push(...Ee.nodes);let De=E(`coverage-a`,`uint32`,T),Oe=E(`coverage-b`,`uint32`,T),ke=i.polygonOffsets.length-1;_.push(D(`group-coverage`,[O(`counts`,K),O(`groupPolygons`,Se),O(`groupDelta`,Ce,`i32`),O(`windings`,Ee.values,`i32`),k(`coverageA`,De,`i32`),k(`coverageB`,Oe,`i32`)],T,`var changeA = 0;
  var changeB = 0;
  if (index < counts[countsOffset]) {
    let right = windings[windingsOffset + index];
    let left = right + groupDelta[groupDeltaOffset + index];
    let change = select(0, 1, insideWinding(left)) - select(0, 1, insideWinding(right));
    if (groupPolygons[groupPolygonsOffset + index] < LEFT_POLYGON_COUNT) { changeA = change; } else { changeB = change; }
  }
  coverageA[coverageAOffset + index] = changeA;
  coverageB[coverageBOffset + index] = changeB;`,`const LEFT_POLYGON_COUNT: u32 = ${ke}u;
${fe(this.fillRule)}`));let Ae=E(`coverage-prefix-a`,`uint32`,T),je=E(`coverage-prefix-b`,`uint32`,T);for(let[t,r,i]of[[`coverage-prefix-a`,De,Ae],[`coverage-prefix-b`,Oe,je]])_.push(...new S({id:`${n}-${t}`,input:r,output:i,mode:`inclusive`}).getCommandNodes(e));let Me=E(`group-coverage-delta`,`uint32`,2*T);_.push(D(`group-coverage-delta`,[O(`counts`,K),O(`firstOne`,ye),O(`prefixA`,Ae),O(`prefixB`,je),k(`coverageDelta`,Me)],T,`var deltaA = 0u;
  var deltaB = 0u;
  if (index < counts[countsOffset + 1u]) {
    let first = firstOne[firstOneOffset + index];
    var end = counts[countsOffset];
    if (index + 1u < counts[countsOffset + 1u]) { end = firstOne[firstOneOffset + index + 1u]; }
    var beforeA = 0u;
    var beforeB = 0u;
    if (first > 0u) {
      beforeA = prefixA[prefixAOffset + first - 1u];
      beforeB = prefixB[prefixBOffset + first - 1u];
    }
    deltaA = prefixA[prefixAOffset + end - 1u] - beforeA;
    deltaB = prefixB[prefixBOffset + end - 1u] - beforeB;
  }
  coverageDelta[coverageDeltaOffset + index * 2u] = deltaA;
  coverageDelta[coverageDeltaOffset + index * 2u + 1u] = deltaB;`));let Ne=be(2,q),Pe=E(`parents-two`,`uint32`,T),Fe=E(`values-two`,`uint32`,2*T);_.push(this._createRayShootNode(e,2,Ne,K,void 0,Pe),D(`jump-init-2`,[O(`parents`,Pe),O(`delta`,Me),k(`values`,Fe)],T,me.replaceAll(`COMPONENTS`,`2u`),`const NO_GROUP: u32 = 0xffffffffu;`));let Ie=pe(e,{id:`${n}-jump-2`,operation:L,parents:Pe,values:Fe,componentCount:2,rounds:I(T)});_.push(...Ie.nodes);let J=E(`selected`,`uint32`,T),Le=E(`orientations`,`uint32`,T),Y=E(`selection-scan`,`uint32`,T);_.push(D(`classify-boundary`,[O(`counts`,K),O(`rightCoverage`,Ie.values,`i32`),O(`coverageDelta`,Me,`i32`),k(`selected`,J),k(`orientations`,Le)],T,`var keep = false;
  var reverse = false;
  if (index < counts[countsOffset + 1u]) {
    let rightA = rightCoverage[rightCoverageOffset + index * 2u];
    let rightB = rightCoverage[rightCoverageOffset + index * 2u + 1u];
    let leftA = rightA + coverageDelta[coverageDeltaOffset + index * 2u];
    let leftB = rightB + coverageDelta[coverageDeltaOffset + index * 2u + 1u];
    let leftResult = ${this._getOperationExpression(`(leftA > 0)`,`(leftB > 0)`)};
    let rightResult = ${this._getOperationExpression(`(rightA > 0)`,`(rightB > 0)`)};
    keep = leftResult != rightResult;
    // The edge runs lo -> hi with its left side on the left: flip it when the result is on the right.
    reverse = keep && rightResult;
  }
  selected[selectedOffset + index] = select(0u, 1u, keep);
  orientations[orientationsOffset + index] = select(0u, 1u, reverse);`),...new S({id:`${n}-selection-scan`,input:J,output:Y,mode:`inclusive`}).getCommandNodes(e));let X=o.boundary,Re=E(`boundary-groups`,`uint32`,X.endpoints.length),ze=E(`lattice-boundary`,`float32x4`,X.endpoints.length);_.push(D(`emit-boundary`,[O(`selected`,J),O(`scan`,Y),O(`orientations`,Le),O(`heads`,q),O(`sortedLattice`,z,`f32`),O(`lattice`,w.lattice,`f32`),k(`endpoints`,X.endpoints,`f32`),k(`latticeEndpoints`,ze,`f32`)],T,`if (selected[selectedOffset + index] == 0u) { return; }
  let outputRow = scan[scanOffset + index] - 1u;
  if (outputRow >= BOUNDARY_CAPACITY) { return; }
  let edge = readLattice(heads[headsOffset + index]);
  let reverse = orientations[orientationsOffset + index] != 0u;
  let start = select(edge.xy, edge.zw, reverse);
  let end = select(edge.zw, edge.xy, reverse);
  let origin = vec2f(lattice[latticeOffset], lattice[latticeOffset + 1u]);
  let cell = lattice[latticeOffset + 2u];
  let outputBase = endpointsOffset + outputRow * 4u;
  let latticeBase = latticeEndpointsOffset + outputRow * 4u;
  latticeEndpoints[latticeBase] = start.x;
  latticeEndpoints[latticeBase + 1u] = start.y;
  latticeEndpoints[latticeBase + 2u] = end.x;
  latticeEndpoints[latticeBase + 3u] = end.y;
  // World position of a lattice point: origin + k * cell (cell is a power of two).
  endpoints[outputBase] = origin.x + start.x * cell;
  endpoints[outputBase + 1u] = origin.y + start.y * cell;
  endpoints[outputBase + 2u] = origin.x + end.x * cell;
  endpoints[outputBase + 3u] = origin.y + end.y * cell;`,`const BOUNDARY_CAPACITY: u32 = ${X.endpoints.length}u;
${V}`),D(`boundary-groups`,[k(`groups`,Re)],X.endpoints.length,`groups[groupsOffset + index] = 0u;`),D(`emit-boundary-provenance`,[O(`selected`,J),O(`scan`,Y),O(`heads`,q),O(`sortedIndices`,R.sortedIndices),O(`packedSources`,w.sourceFeatureIds),k(`operandIds`,X.operandIds),k(`sourceFeatureIds`,X.sourceFeatureIds)],T,`if (selected[selectedOffset + index] == 0u) { return; }
  let outputRow = scan[scanOffset + index] - 1u;
  if (outputRow >= BOUNDARY_CAPACITY) { return; }
  // The first piece of the group in sort order owns its provenance.
  let piece = sortedIndices[sortedIndicesOffset + heads[headsOffset + index]];
  let packed = packedSources[packedSourcesOffset + piece];
  operandIds[operandIdsOffset + outputRow] = packed >> 31u;
  sourceFeatureIds[sourceFeatureIdsOffset + outputRow] = packed & 0x7fffffffu;`,`const BOUNDARY_CAPACITY: u32 = ${X.endpoints.length}u;`),D(`boundary-status`,[O(`scan`,Y),O(`nodingOverflow`,w.status.overflow),O(`nodingCandidateOverflow`,w.status.candidateOverflow),k(`count`,X.status.count),k(`requiredCount`,X.status.requiredCount),k(`overflow`,X.status.overflow),k(`candidateOverflow`,X.status.candidateOverflow)],1,`let required = scan[scanOffset + NODED_CAPACITY - 1u];
  let candidateIncomplete = nodingCandidateOverflow[nodingCandidateOverflowOffset];
  requiredCount[requiredCountOffset] = required;
  count[countOffset] = min(required, BOUNDARY_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, required > BOUNDARY_CAPACITY || nodingOverflow[nodingOverflowOffset] != 0u);
  candidateOverflow[candidateOverflowOffset] = candidateIncomplete;`,`const BOUNDARY_CAPACITY: u32 = ${X.endpoints.length}u;
const NODED_CAPACITY: u32 = ${T}u;`));let Z=o.geometry.ringOffsets.length-1,Be=E(`ring-positions`,`float32x2`,o.geometry.positions.length),Ve=E(`ring-offsets`,`uint32`,Z+1),He=E(`ring-count`,`uint32`,1),Ue=E(`ring-required-count`,`uint32`,1),We=E(`ring-overflow`,`uint32`,1),Ge=E(`assembly-open-count`,`uint32`,1),Ke=E(`assembly-flags`,`uint32`,X.endpoints.length),Q=[[`ringCount`,`ringCountInput`,o.status.ringCount,He],[`requiredRingCount`,`ringRequiredCountInput`,o.status.requiredRingCount,Ue]],qe=Q.flatMap(([e,t,n,r])=>n?[O(t,r),k(e,n)]:[]),Je=Q.flatMap(([e,t,n])=>n?[`${e}[${e}Offset] = ${t}[${t}Offset];`]:[]).join(`
  `),Ye=Q.some(([,,e])=>e)?`-${Q.map(([,,e])=>+!!e).join(``)}`:``,$=o.featureSources?{segmentRings:E(`source-segment-rings`,`uint32`,o.boundary.endpoints.length),ringShells:E(`source-ring-shells`,`uint32`,Z),ringAreas:E(`source-ring-areas`,`float32`,Z)}:void 0;return _.push(...new g({id:`${n}-assemble`,spatialContext:this.spatialContext,endpoints:ze,count:X.status.count,groups:Re,vertexTolerance:.25,interiorSide:`left`,normalizeWinding:!0,cancelOpposingSegments:!1,splitTouchingRings:!0,output:{positions:Be,ringOffsets:Ve,segmentFlags:Ke,status:{count:He,requiredCount:Ue,overflow:We,openSegmentCount:Ge},polygons:o.geometry,...$}}).getCommandNodes(e)),o.featureSources&&$&&_.push(...ce(e,{id:n,...$,ringCount:He,boundaryCount:X.status.count,sourceRows:X.sourceFeatureIds,operandIds:X.operandIds,output:o.featureSources})),_.push(D(`lattice-to-world`,[O(`lattice`,w.lattice,`f32`),O(`ringOffsets`,o.geometry.ringOffsets),k(`positions`,o.geometry.positions,`f32`)],Math.max(1,o.geometry.positions.length),`if (index >= ringOffsets[ringOffsetsOffset + RING_CAPACITY]) { return; }
  let cell = lattice[latticeOffset + 2u];
  positions[positionsOffset + index * 2u] = lattice[latticeOffset] + positions[positionsOffset + index * 2u] * cell;
  positions[positionsOffset + index * 2u + 1u] = lattice[latticeOffset + 1u] + positions[positionsOffset + index * 2u + 1u] * cell;`,`const RING_CAPACITY: u32 = ${Z}u;`),D(`publish`,[O(`featureOffsets`,o.geometry.featureOffsets),O(`boundaryOverflow`,X.status.overflow),O(`candidateOverflowInput`,X.status.candidateOverflow),O(`ringOverflow`,We),k(`count`,o.status.count),k(`overflow`,o.status.overflow),k(`candidateOverflow`,o.status.candidateOverflow)],1,`let featureCount = featureOffsets[featureOffsetsOffset + RING_CAPACITY];
  let incomplete = boundaryOverflow[boundaryOverflowOffset] | ringOverflow[ringOverflowOffset];
  count[countOffset] = featureCount;
  overflow[overflowOffset] = incomplete;
  candidateOverflow[candidateOverflowOffset] = candidateOverflowInput[candidateOverflowInputOffset];`,`const RING_CAPACITY: u32 = ${Z}u;`)),_.push(se(e,{id:n,segmentFlags:Ke,segmentCount:X.status.count,openSegmentCount:Ge,candidateOverflow:o.status.candidateOverflow})),qe.length>0&&_.push(D(`ring-status${Ye}`,qe,1,Je)),_.push(...le(e,{id:n,operation:L,rows:X.sourceFeatureIds,operands:X.operandIds,count:X.status.count,leftIds:i.sourceIds,rightIds:a?.sourceIds})),_}_createRayShootNode(e,t,n,r,i,a){let{bvh:o}=n;return x(e,{id:`${this.id}-ray-shoot-${t}`,operation:L,variant:`ray-shoot-${t}`,bindings:[{name:`counts`,view:r,type:`u32`,access:`read`},{name:`groupLattice`,view:n.groupLattice,type:`f32`,access:`read`},...i?[{name:`groupPolygons`,view:i,type:`u32`,access:`read`}]:[],{name:`nodeMinima`,view:o.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:o.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:o.leafIds,type:`u32`,access:`read`},{name:`parents`,view:a,type:`u32`,access:`read_write`}],invocationCount:a.length,declarations:F({internalNodeCount:o.internalNodeCount,countRow:t-1,samePolygon:t===1}),body:de({samePolygon:t===1})})}_createNodedPort(e){let{id:n,props:r}=this,i=r.capacity.nodedSegments,a=r=>t(e,`${n}-${r}`,`uint32`,1);return{endpoints:t(e,`${n}-noded-endpoints`,`float32x4`,i),latticeEndpoints:t(e,`${n}-noded-lattice-endpoints`,`float32x4`,i),lattice:t(e,`${n}-lattice`,`float32`,4),sourceFeatureIds:t(e,`${n}-noded-features`,`uint32`,i),sourceRingIds:t(e,`${n}-noded-rings`,`uint32`,i),sourceEdgeIds:t(e,`${n}-noded-edges`,`uint32`,i),sourceStartParameters:t(e,`${n}-noded-start`,`float32`,i),sourceEndParameters:t(e,`${n}-noded-end`,`float32`,i),status:{count:a(`noded-count`),requiredCount:r.output.status.nodedSegmentRequiredCount??a(`noded-required-count`),overflow:a(`noded-overflow`),candidateOverflow:a(`noded-candidate-overflow`)}}}_getOperationExpression(e,t){switch(this.props.operation){case`intersection`:return`${e} && ${t}`;case`union`:return`${e} || ${t}`;case`difference`:return`${e} && !${t}`;case`symmetric-difference`:return`${e} != ${t}`;case`dissolve`:return e}}};export{N as a,A as c,P as i,E as l,I as n,M as o,le as r,k as s,H as t};