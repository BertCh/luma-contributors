import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{D as i,N as a,T as o,_ as s,j as c,v as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./raster-view-validation-CV1Y_wvR.js";import{n as d}from"./raster-binding-validation-DX5ukTOn.js";import{t as f}from"./gpu-bvh-Wy3tTKzy.js";import{t as p}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{s as m,t as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as g,t as _}from"./raster-kernel-utils-DFXVd3el.js";import{n as v,t as y}from"./exact-orientation-wgsl-Dp1z44NC.js";import{r as b}from"./wgsl-common-BKrfDSni.js";import{n as x}from"./define-run-CmSjKmXo.js";import{M as S,N as C,c as w}from"./pointer-overlay-BrluZLp7.js";import{au as T}from"./entry-preview-BpX85BBF.js";var E=2**20,D=2**20,O=4096,k=16,A=2**30,j=2**-126,M=2**22,N=Object.freeze({success:0,noValidOverlap:1,arithmeticOverflow:2,candidateOverflow:3,invalidGeometry:4});function P(t,n){e(t,Number.isFinite(n?.[0])&&n[0]>0&&Number.isFinite(n?.[1])&&n[1]>0,`destination.spacing must be positive and finite`);let r=Math.fround(n[0]*n[1]);return e(t,r>=j&&Number.isFinite(r),`destination.spacing product must be positive, normal and finite in float32`),r}function F(e){return Float32Array.of(P(`getGPURasterCurvilinearConservativeRemappingParameterValues`,e.spacing))}function I(e){let n=r(e,[`id`,`source`,`destination`,`spatialContext`,`parameters`,`values`,`mask`,`maximumCandidates`,`maximumNodeVisits`,`preparedWeights`,`weightMode`,`normalization`,`output`]),{source:i,destination:a,preparedWeights:o,output:s}=n,c=a&&typeof a==`object`?r(a,[`width`,`height`,`origin`,`spacing`]):void 0;return Object.freeze({...n,spatialContext:t(`${n.id??`raster-curvilinear-conservative-remapping`} spatialContext`,n.spatialContext,{coordinateSpaces:[`planar`],measure:`area`}),source:i&&typeof i==`object`?r(i,[`width`,`height`,`corners`]):i,destination:c?Object.freeze({width:c.width,height:c.height,origin:Object.freeze([c.origin?.[0],c.origin?.[1]]),spacing:Object.freeze([c.spacing?.[0],c.spacing?.[1]])}):a,preparedWeights:o&&typeof o==`object`?r(o,[`indices`,`areas`,`status`]):o,output:s&&typeof s==`object`?r(s,[`values`,`coveredArea`,`status`]):s})}function L(t,n){let{source:r,destination:i,preparedWeights:l,output:d}=n;e(t,r&&typeof r==`object`,`source must be a grid`),e(t,i&&typeof i==`object`,`destination must be a rectilinear grid`);let f=n.weightMode===`reuse`;e(t,n.weightMode===void 0||n.weightMode===`prepare`||f,`weightMode must be 'prepare' or 'reuse'`),e(t,l===void 0||typeof l==`object`&&!!l,`preparedWeights must be a port map with indices, areas and status`),e(t,!f||l!==void 0,`weightMode 'reuse' requires preparedWeights`),e(t,[`destination-area`,`covered-area`,`extensive`].includes(n.normalization),`normalization must be 'destination-area', 'covered-area' or 'extensive'`),s(t,`source.width`,r.width,1,E),s(t,`source.height`,r.height,1,E);let p=r.width*r.height;s(t,`source cell count`,p,1,E),s(t,`destination.width`,i.width,1,D),s(t,`destination.height`,i.height,1,D);let m=i.width*i.height;e(t,i.origin.every(Number.isFinite),`destination.origin must be finite`),P(t,i.spacing);let h=n.maximumCandidates===void 0?k:n.maximumCandidates,g=n.maximumNodeVisits===void 0?O:n.maximumNodeVisits;s(t,`maximumCandidates`,h,1,256),s(t,`maximumNodeVisits`,g,1,O);let _=m*h;s(t,`destination cell count times maximumCandidates`,_,1,A);let v=[[`source.corners`,f?void 0:r.corners,`float32x2`,!f,4*p],[`values`,n.values,`float32`,!0,p],[`mask`,n.mask,`uint32`,!1,p],[`parameters`,n.parameters,`float32`,!0,1],[`preparedWeights.indices`,l?.indices,`uint32`,!!l,_],[`preparedWeights.areas`,l?.areas,`float32x2`,!!l,_],[`preparedWeights.status`,l?.status,`uint32x2`,!!l,m],[`output.values`,d?.values,`float32`,!0,m],[`output.coveredArea`,d?.coveredArea,`float32`,!0,m],[`output.status`,d?.status,`uint32`,!0,m]];o(t,Object.fromEntries(v.map(([e,t])=>[e,t])),Object.fromEntries(v.map(([e,,t,n])=>[e,{viewType:`data`,formats:[t],required:n}])));for(let[n,r,i,,o]of v)r!==void 0&&(c(r,[i],`${t} ${n}`,t),n===`source.corners`||n===`parameters`||n.startsWith(`preparedWeights.`)?a(t,n,r,o):e(t,r.length>=o,`${n} must have at least ${o} rows`));let y=f?void 0:r.corners,b=[n.values,...n.mask?[n.mask]:[]],x=l?Object.values(l):[],S=Object.values(d),C=[...b,n.parameters,...y?[y]:[],...f?x:[]],w=[...S,...f?[]:x];u(t,C,w,[...!f&&l&&y?[{inputs:[y],outputs:x}]:[],{inputs:[...b,...x],outputs:S},{inputs:[n.parameters],outputs:S}]);let T=2**Math.ceil(Math.log2(p));return{corners:y,sourceCount:p,destinationCount:m,maximumCandidates:h,maximumNodeVisits:g,weightCount:_,leafCapacity:T,levelCount:Math.log2(T)+1,nodeCount:2*T-1,views:[...C,...w]}}var R=`${v}
fn readQuad(sourceRow: u32) -> array<vec2<f32>, 4> {
  let offset = cornersOffset + 8u * sourceRow;
  return array<vec2<f32>, 4>(
    vec2<f32>(corners[offset], corners[offset + 1u]),
    vec2<f32>(corners[offset + 2u], corners[offset + 3u]),
    vec2<f32>(corners[offset + 4u], corners[offset + 5u]),
    vec2<f32>(corners[offset + 6u], corners[offset + 7u]));
}

struct QuadSplit {
  rotation: u32,
  // -1 or 1 for a valid split, 0 for invalid geometry and 2 for an uncertified split.
  winding: i32,
}

// An interior diagonal divides a cyclic simple quad into two triangles with the same
// orientation. Trying both diagonals also accepts a concave quad, in either winding.
fn splitQuad(quad: array<vec2<f32>, 4>) -> QuadSplit {
  let first = orientSign(quad[0], quad[1], quad[2]);
  let second = orientSign(quad[0], quad[2], quad[3]);
  if (abs(first) == 1 && first == second) {
    return QuadSplit(0u, first);
  }
  let third = orientSign(quad[1], quad[2], quad[3]);
  let fourth = orientSign(quad[1], quad[3], quad[0]);
  if (abs(third) == 1 && third == fourth) {
    return QuadSplit(1u, third);
  }
  return QuadSplit(0u, select(0, 2, any(vec4i(first, second, third, fourth) == vec4i(2))));
}
`,z=`${b}
${y}
// For a triangle edge, test the rectangle corner that maximizes the signed inward distance.
// The corner selection only compares original edge coordinates, so there is no rounded
// subtraction or interpolation in this separating-axis test.
fn cellEdgeRelation(
  first: vec2f, second: vec2f, winding: i32, lower: vec2f, upper: vec2f
) -> i32 {
  // Keep the relational expressions out of the constructor's comma-separated arguments.
  // A less-than followed by a greater-than there can be parsed as a template list.
  let inwardPointsRight = second.y < first.y;
  let inwardPointsUp = second.x > first.x;
  let reverseWinding = winding < 0;
  let chooseUpper = vec2<bool>(inwardPointsRight != reverseWinding, inwardPointsUp != reverseWinding);
  let corner = select(lower, upper, chooseUpper);
  let side = orientSign(first, second, corner);
  if (side == 2) { return 2; }
  return select(0, 1, side == winding);
}

fn triangleCellRelation(
  first: vec2f, second: vec2f, third: vec2f, winding: i32, lower: vec2f, upper: vec2f
) -> i32 {
  if (any(max(first, max(second, third)) <= lower) ||
      any(min(first, min(second, third)) >= upper)) { return 0; }
  let sides = vec3i(
    cellEdgeRelation(first, second, winding, lower, upper),
    cellEdgeRelation(second, third, winding, lower, upper),
    cellEdgeRelation(third, first, winding, lower, upper));
  if (any(sides == vec3i(0))) { return 0; }
  return select(1, 2, any(sides == vec3i(2)));
}

// A half-plane adds at most one vertex to a convex polygon. Starting with a triangle and
// clipping against four sides needs at most seven vertices. On-boundary endpoints are kept
// by the ordinary vertex write, so the intersection write is for strict crossings only.
fn clipCellSide(
  vertices: ptr<function, array<vec2<f32>, 8>>,
  vertexCount: u32,
  axis: u32,
  boundary: f32,
  direction: f32
) -> u32 {
  if (vertexCount == 0u || vertexCount > 8u) { return vertexCount; }
  var clipped: array<vec2<f32>, 8>;
  var clippedCount = 0u;
  var previous = (*vertices)[vertexCount - 1u];
  var previousDistance = direction * (previous[axis] - boundary);
  for (var vertex = 0u; vertex < 8u; vertex++) {
    if (vertex >= vertexCount) { break; }
    let current = (*vertices)[vertex];
    let currentDistance = direction * (current[axis] - boundary);
    if ((previousDistance < 0.0 && currentDistance > 0.0) ||
        (previousDistance > 0.0 && currentDistance < 0.0)) {
      if (clippedCount == 8u) { return 9u; }
      // Interpolate from the endpoint nearer the line, then set the clipped axis exactly.
      let startAtPrevious = abs(previousDistance) <= abs(currentDistance);
      let start = select(current, previous, startAtPrevious);
      let end = select(previous, current, startAtPrevious);
      var crossing = start + (end - start) * ((boundary - start[axis]) / (end[axis] - start[axis]));
      crossing[axis] = boundary;
      clipped[clippedCount] = crossing;
      clippedCount++;
    }
    if (currentDistance >= 0.0) {
      if (clippedCount == 8u) { return 9u; }
      clipped[clippedCount] = current;
      clippedCount++;
    }
    previous = current;
    previousDistance = currentDistance;
  }
  *vertices = clipped;
  return clippedCount;
}

fn getTriangleCellOverlap(
  first: vec2f, second: vec2f, third: vec2f, winding: i32, lower: vec2f, upper: vec2f
) -> f32 {
  let relation = triangleCellRelation(first, second, third, winding, lower, upper);
  if (relation == 0) { return 0.0; }
  if (relation == 2) { return getNaN(); }
  var vertices: array<vec2<f32>, 8>;
  vertices[0] = first - lower;
  vertices[1] = second - lower;
  vertices[2] = third - lower;
  var vertexCount = clipCellSide(&vertices, 3u, 0u, 0.0, 1.0);
  vertexCount = clipCellSide(&vertices, vertexCount, 0u, 1.0, -1.0);
  vertexCount = clipCellSide(&vertices, vertexCount, 1u, 0.0, 1.0);
  vertexCount = clipCellSide(&vertices, vertexCount, 1u, 1.0, -1.0);
  if (vertexCount > 8u) { return getNaN(); }
  var twiceArea = 0.0;
  for (var vertex = 2u; vertex < 8u; vertex++) {
    if (vertex >= vertexCount) { break; }
    let determinant = orientExactDeterminant(vertices[0], vertices[vertex - 1u], vertices[vertex]);
    if (!isFiniteBits(determinant)) { return getNaN(); }
    twiceArea += determinant;
  }
  let area = abs(twiceArea) * 0.5;
  if (area < 1.1754943508222875e-38) { return getNaN(); }
  return area;
}

fn getQuadCellWeights(quad: array<vec2f, 4>, lower: vec2f, upper: vec2f) -> vec2f {
  let split = splitQuad(quad);
  if (abs(split.winding) != 1) { return vec2f(getNaN()); }
  let first = quad[split.rotation];
  let second = quad[split.rotation + 1u];
  let third = quad[split.rotation + 2u];
  let fourth = quad[(split.rotation + 3u) % 4u];
  let quadLower = min(min(first, second), min(third, fourth));
  let quadUpper = max(max(first, second), max(third, fourth));
  let contained = all(quadLower >= lower) && all(quadUpper <= upper);
  var clippedArea = 0.0;
  if (!contained) {
    let firstOverlap = getTriangleCellOverlap(first, second, third, split.winding, lower, upper);
    let secondOverlap = getTriangleCellOverlap(first, third, fourth, split.winding, lower, upper);
    if (!isFiniteBits(firstOverlap) || !isFiniteBits(secondOverlap)) { return vec2f(getNaN()); }
    clippedArea = firstOverlap + secondOverlap;
    if (clippedArea == 0.0) { return vec2f(0.0); }
  }

  let firstArea = orientExactDeterminant(first, second, third);
  let secondArea = orientExactDeterminant(first, third, fourth);
  if (!isFiniteBits(firstArea) || !isFiniteBits(secondArea)) { return vec2f(getNaN()); }
  let sourceArea = (abs(firstArea) + abs(secondArea)) * 0.5;
  if (sourceArea < 1.1754943508222875e-38) { return vec2f(getNaN()); }
  if (contained) {
    return vec2f(min(1.0, sourceArea), 1.0);
  }
  let overlap = min(clippedArea, min(1.0, sourceArea));
  return vec2f(overlap, min(1.0, overlap / sourceArea));
}
`,B=`
const MAXIMUM_REMAP_FLOAT: f32 = 3.402823466e38;

fn additionIsSafe(first: f32, second: f32) -> bool {
  let signsDiffer = ((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) != 0u;
  if (signsDiffer) { return true; }
  let larger = max(abs(first), abs(second));
  let smaller = min(abs(first), abs(second));
  // Above half of MAXIMUM_REMAP_FLOAT the subtraction is exact by Sterbenz's lemma.
  return larger <= MAXIMUM_REMAP_FLOAT * 0.5 || smaller <= MAXIMUM_REMAP_FLOAT - larger;
}

// Reject potentially subnormal products before multiplication. If neither magnitude
// is at most one, a pair of powers with sum of unbiased exponents <= 126 also ensures
// the product stays finite. This envelope deliberately refuses some borderline products.
fn normalProductIsSafe(first: f32, second: f32) -> bool {
  let firstMagnitude = bitcast<u32>(first) & 0x7fffffffu;
  let secondMagnitude = bitcast<u32>(second) & 0x7fffffffu;
  if (firstMagnitude == 0u || secondMagnitude == 0u) { return true; }
  let firstExponent = firstMagnitude >> 23u;
  let secondExponent = secondMagnitude >> 23u;
  let exponentSum = firstExponent + secondExponent;
  return min(firstExponent, secondExponent) > 0u && exponentSum >= 128u &&
    (min(firstMagnitude, secondMagnitude) <= 0x3f800000u || exponentSum <= 380u);
}
`,V=`GPURasterCurvilinearConservativeRemapping`,H=N;function U(e,t,r,i,a,o){let s=n(e,`${t}-invalid-geometry`,`uint32`,1),c=new f({id:`${t}-bvh`,minima:n(e,`${t}-source-minima`,`float32x2`,i.sourceCount),maxima:n(e,`${t}-source-maxima`,`float32x2`,i.sourceCount),leafCapacity:i.leafCapacity,nodeMinima:n(e,`${t}-node-minima`,`float32x2`,i.nodeCount),nodeMaxima:n(e,`${t}-node-maxima`,`float32x2`,i.nodeCount),nodeChildren:n(e,`${t}-node-children`,`uint32x2`,i.nodeCount),leafIds:n(e,`${t}-leaf-ids`,`uint32`,i.leafCapacity),count:n(e,`${t}-tree-count`,`uint32`,1),overflow:n(e,`${t}-tree-overflow`,`uint32`,1)});return[h(e,{id:`${t}-clear-geometry-status`,operation:V,view:s,type:`u32`,value:`0u`}),m(e,{id:`${t}-bounds`,operation:V,invocationCount:i.sourceCount,bindings:[g(`corners`,a),g(`sourceMinima`,c.minima,!0),g(`sourceMaxima`,c.maxima,!0),{name:`invalidGeometry`,view:s,type:`atomic<u32>`,access:`read_write`}],declarations:R,body:`let quad = readQuad(index);
var lower = vec2<f32>(0.0);
var upper = vec2<f32>(0.0);
var cornersValid = true;
for (var corner = 0u; corner < 4u; corner++) {
  let point = quad[corner];
  cornersValid = cornersValid && isFiniteBits(point.x) && isFiniteBits(point.y) &&
    all(abs(point) <= vec2<f32>(${M}.0));
}
// Keep finite bounds for an uncertified split. Only its candidate destinations
// receive an arithmetic failure when preparation attempts to use it.
if (cornersValid && splitQuad(quad).winding != 0) {
  lower = min(min(quad[0], quad[1]), min(quad[2], quad[3]));
  upper = max(max(quad[0], quad[1]), max(quad[2], quad[3]));
} else {
  atomicStore(&invalidGeometry[invalidGeometryOffset], 1u);
}
// Publish finite bounds even on failure. The query checks the geometry flag before traversal.
sourceMinima[sourceMinimaOffset + 2u * index] = lower.x;
sourceMinima[sourceMinimaOffset + 2u * index + 1u] = lower.y;
sourceMaxima[sourceMaximaOffset + 2u * index] = upper.x;
sourceMaxima[sourceMaximaOffset + 2u * index + 1u] = upper.y;`}),...c.getCommandNodes(e),m(e,{id:`${t}-prepare`,operation:V,invocationCount:i.destinationCount,bindings:[g(`corners`,a),g(`nodeMinima`,c.nodeMinima),g(`nodeMaxima`,c.nodeMaxima),g(`invalidGeometry`,s),g(`indices`,o.indices,!0),g(`areas`,o.areas,!0),g(`geometryStatus`,o.status,!0)],declarations:`${R}
${z}`,body:`let statusWord = geometryStatusOffset + 2u * index;
geometryStatus[statusWord] = 0u;
if (invalidGeometry[invalidGeometryOffset] != 0u) {
  geometryStatus[statusWord + 1u] = ${H.invalidGeometry}u;
  return;
}
let lower = vec2<f32>(f32(index % ${r}u), f32(index / ${r}u));
let upper = lower + vec2<f32>(1.0);
var stack: array<u32, ${i.levelCount}>;
stack[0] = 0u;
var stackSize = 1u;
var overlapCount = 0u;
for (var visit = 0u; visit < ${i.maximumNodeVisits}u; visit++) {
  if (stackSize == 0u) { break; }
  stackSize--;
  let node = stack[stackSize];
  let minimumWord = nodeMinimaOffset + 2u * node;
  let maximumWord = nodeMaximaOffset + 2u * node;
  let nodeLower = vec2<f32>(nodeMinima[minimumWord], nodeMinima[minimumWord + 1u]);
  let nodeUpper = vec2<f32>(nodeMaxima[maximumWord], nodeMaxima[maximumWord + 1u]);
  if (any(nodeUpper <= lower) || any(nodeLower >= upper)) { continue; }
  // GPUBVH in identity-ID mode is a complete binary heap. Push right before left
  // to visit source rows in ascending order, independent of thread scheduling.
  if (node < ${i.leafCapacity-1}u) {
    stack[stackSize] = 2u * node + 2u;
    stack[stackSize + 1u] = 2u * node + 1u;
    stackSize += 2u;
    continue;
  }
  let sourceRow = node - ${i.leafCapacity-1}u;
  if (sourceRow >= ${i.sourceCount}u) { continue; }
  let quad = readQuad(sourceRow);
  let areaPair = getQuadCellWeights(quad, lower, upper);
  if (!isFiniteBits(areaPair.x) || !isFiniteBits(areaPair.y)) {
    geometryStatus[statusWord + 1u] = ${H.arithmeticOverflow}u;
    return;
  }
  if (areaPair.x <= 0.0) { continue; }
  if (overlapCount == ${i.maximumCandidates}u) {
    geometryStatus[statusWord + 1u] = ${H.candidateOverflow}u;
    return;
  }
  let slot = index * ${i.maximumCandidates}u + overlapCount;
  indices[indicesOffset + slot] = sourceRow;
  areas[areasOffset + 2u * slot] = areaPair.x;
  areas[areasOffset + 2u * slot + 1u] = areaPair.y;
  overlapCount++;
}
if (stackSize != 0u) {
  geometryStatus[statusWord + 1u] = ${H.candidateOverflow}u;
  return;
}
geometryStatus[statusWord] = overlapCount;
geometryStatus[statusWord + 1u] = ${H.success}u;`})]}function W(e,t,n,r,i){let{mask:a,normalization:o,output:s,values:c}=n;return m(e,{id:`${t}-apply`,operation:V,invocationCount:r.destinationCount,bindings:[g(`values`,c),...a?[g(`mask`,a)]:[],g(`indices`,i.indices),g(`areas`,i.areas),g(`geometryStatus`,i.status),g(`result`,s.values,!0),g(`coveredArea`,s.coveredArea,!0),g(`status`,s.status,!0)],declarations:`${_}
${p}
${B}`,body:`let statusWord = geometryStatusOffset + 2u * index;
let overlapCount = geometryStatus[statusWord];
var code = geometryStatus[statusWord + 1u];
var value = missing();
var area = missing();
if (code == ${H.success}u) {
  var numerator = 0.0;
  var correction = 0.0;
  var support = 0.0;
  var arithmeticIssue = false;
  if (overlapCount > ${r.maximumCandidates}u) { code = ${H.candidateOverflow}u; }
  for (var candidate = 0u; candidate < ${r.maximumCandidates}u; candidate++) {
    if (candidate >= overlapCount || code != ${H.success}u) { break; }
    let slot = index * ${r.maximumCandidates}u + candidate;
    let sourceRow = indices[indicesOffset + slot];
    if (sourceRow >= ${r.sourceCount}u) {
      code = ${H.invalidGeometry}u;
      break;
    }
    let observation = values[valuesOffset + sourceRow];
    if (!finite(observation)${a?` || mask[maskOffset + sourceRow] == 0u`:``}) { continue; }
    let areaWord = areasOffset + 2u * slot;
    let overlap = areas[areaWord];
    support += overlap;
    if (arithmeticIssue) { continue; }
    let weight = ${o===`extensive`?`areas[areaWord + 1u]`:`overlap`};
    if ((weight <= 0.0 && observation != 0.0) || !normalProductIsSafe(observation, weight)) {
      arithmeticIssue = true;
      continue;
    }
    let contribution = observation * weight;
    if (!additionIsSafe(numerator, contribution)) {
      arithmeticIssue = true;
      continue;
    }
    let next = numerator + contribution;
    let roundingError = getAdditionRoundingError(numerator, contribution, next);
    if (!additionIsSafe(correction, roundingError)) {
      arithmeticIssue = true;
      continue;
    }
    correction += roundingError;
    numerator = next;
  }
  if (code == ${H.success}u) {
    area = support;
    if (support == 0.0) {
      code = ${H.noValidOverlap}u;
    } else if (arithmeticIssue || !additionIsSafe(numerator, correction)) {
      code = ${H.arithmeticOverflow}u;
    } else {
      let total = numerator + correction;
      ${o===`covered-area`?`
      // Allow slack for rounding in the scale and the shader division near overflow.
      if (support < 1.0 && abs(total) >= support * 3.402822e38) {
        code = ${H.arithmeticOverflow}u;
      } else {
        value = total / support;
      }`:`value = total;`}
      if (code == ${H.success}u && !finite(value)) {
        code = ${H.arithmeticOverflow}u;
        value = missing();
      }
    }
  }
}
result[resultOffset + index] = value;
coveredArea[coveredAreaOffset + index] = area;
status[statusOffset + index] = code;`})}function G(e,t,n,r){let{output:i,parameters:a}=n;return m(e,{id:`${t}-scale-area`,operation:V,invocationCount:r,bindings:[g(`parameters`,a),g(`result`,i.values,!0),g(`coveredArea`,i.coveredArea,!0),g(`status`,i.status,!0)],declarations:`${_}
${B}`,body:`let support = coveredArea[coveredAreaOffset + index];
if (!finite(support) || support == 0.0) { return; }
let areaScale = parameters[parametersOffset];
if (!finite(areaScale) || areaScale < 1.1754943508222875e-38 ||
    !normalProductIsSafe(support, areaScale)) {
  coveredArea[coveredAreaOffset + index] = missing();
  result[resultOffset + index] = missing();
  status[statusOffset + index] = ${H.arithmeticOverflow}u;
  return;
}
coveredArea[coveredAreaOffset + index] = support * areaScale;`})}var K=class{id;props;maximumCandidates;estimatedCommandNodeCount;plan;constructor(e){this.props=I(e),this.id=this.props.id??`raster-curvilinear-conservative-remapping`,this.plan=L(this.id,this.props),this.maximumCandidates=this.plan.maximumCandidates,this.estimatedCommandNodeCount=this.plan.corners?this.plan.levelCount+5:2,l(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:r,plan:a}=this;i(t,e,a.views),d(e,t,a.views,{...!r.preparedWeights&&{"weight index scratch":a.weightCount*4,"weight area scratch":a.weightCount*8,"weight status scratch":a.destinationCount*8},...a.corners&&{"source minima and maxima (each)":a.sourceCount*8,"BVH node minima, maxima and children (each)":a.nodeCount*8,"BVH leaf IDs":a.leafCapacity*4}});let o=r.preparedWeights??{indices:n(e,`${t}-indices`,`uint32`,a.weightCount),areas:n(e,`${t}-areas`,`float32x2`,a.weightCount),status:n(e,`${t}-geometry-status`,`uint32x2`,a.destinationCount)};return[...a.corners?U(e,t,r.destination.width,a,a.corners,o):[],W(e,t,r,a,o),G(e,t,r,a.destinationCount)]}},q={width:2,height:2,origin:[0,0],spacing:[2,3]},J=q.width*q.height,Y=F(q),X=[`destination-area`,`covered-area`],Z=[`Destination area`,`Covered area`],Q=x({parameters:T,caption:`Synthetic slanted source cells. Compare full-cell and valid-area normalization.`,createInputs({world:e}){let t=Math.min(e.width*.21,e.height*.32);return{cellSize:t,bottom:.5-t,lefts:[.28,.72].map(n=>n*e.width-t),centers:C([.5,.5,1.5,.5,.5,1.5,1.5,1.5]),probeCell:-1}},build(e,t){let{cellSize:n,bottom:r,lefts:i}=t,a=e.allocate(`source-corners`,`float32x2`,12),o=e.allocate(`mask`,`uint32`,3),s=e.upload(`source-values`,`float32`,Float32Array.of(4,12,20)),c=e.upload(`cell-area`,`float32`,Y),l=e.upload(`triangles`,`uint32`,Uint32Array.of(0,1,4,0,4,3,1,2,5,1,5,4,3,4,7,3,7,6,4,5,8,4,8,7)),u=e.upload(`owners`,`uint32`,Uint32Array.of(0,0,1,1,2,2,3,3)),d=X.map((t,l)=>{let u=i[l],d=u+2*n,f=r+2*n,p=[],m=[];for(let e=0;e<=2;e++){let t=r+e*n,i=u+e*n;m.push(u,t,d,t,i,r,i,f);for(let e=0;e<=2;e++)p.push(u+e*n,t)}let h=e.allocate(`${t}-values`,`float32`,J),g=e.allocate(`${t}-covered-area`,`float32`,J),_=e.allocate(`${t}-status`,`uint32`,J);return e.graph.add(new K({id:t,source:{width:3,height:1,corners:a.view},destination:q,parameters:c.view,values:s.view,mask:o.view,normalization:t,maximumCandidates:2,output:{values:h.view,coveredArea:g.view,status:_.view}})),{result:h,coveredArea:g,vertices:e.upload(`${t}-vertices`,`float32x2`,Float32Array.from(p)),grid:e.upload(`${t}-grid`,`float32x4`,Float32Array.from(m)),boundary:e.allocate(`${t}-shared-edge`,`float32x4`,1)}});return{outputs:{panels:d,indices:l,owners:u},update(e){let t=1-e.slant,s=1+e.slant;a.write(Float32Array.of(0,0,t,0,s,1,0,1,t,0,s,1,2,1,2,0,1,1,2,1,2,2,1,2)),o.write(Uint32Array.of(1,e.mask,1)),d.forEach(({boundary:e},a)=>{let o=i[a];e.write(Float32Array.of(o+t*n,r,o+s*n,r+n))})}}},interaction:{kind:`probe`,hint:`compare a destination cell`,rest:[.25,.64],resolve(e,{inputs:t,outputs:{panels:n},world:r,peek:i}){let{cellSize:a,bottom:o,lefts:s,centers:c}=t,l=s[e.x<r.width*.5?0:1],u=S(c,(e.x-l)/a,(e.y-o)/a,t.probeCell);t.probeCell=u;let d=u%q.width,f=Math.floor(u/q.width),[p,m]=n.map(({result:e})=>i(e)?.[u]),h=i(n[1].coveredArea)?.[u],g=h===void 0?`…`:`${Math.round(100*h/Y[0])}%`,_=e=>e===void 0?`…`:Number.isNaN(e)?`—`:w(e),v=o+f*a;return{glyphs:s.map(e=>({shape:`box`,minimum:[e+d*a,v],maximum:[e+(d+1)*a,v+a]})),readout:`${_(p)} / ${_(m)} · ${g} covered`}}},draw:({inputs:{cellSize:e,bottom:t,lefts:n},outputs:{panels:r,indices:i,owners:a},theme:o})=>[...r.flatMap(({vertices:e,result:t,grid:n,boundary:r})=>[{layer:`polygons`,positions:e,indices:i,owners:a,values:t,triangleCount:J*2,range:[0,20]},{layer:`lines`,context:!0,segments:n,color:[...o.ink,.42]},{layer:`lines`,context:!0,segments:r,color:[...o.ink,.9]}]),{layer:`text`,labels:Z.map((r,i)=>({text:r,at:[n[i]+e,t+2*e+.05],anchor:`center`,role:`title`}))}]});export{Q as default};