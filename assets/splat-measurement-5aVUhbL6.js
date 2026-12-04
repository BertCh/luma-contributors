import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./fixed-point-accumulator-UHrsJ1AF.js";import{C as n,D as r,N as i,O as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as d,r as f}from"./wgsl-common-BKrfDSni.js";import{d as p,s as m,t as h,u as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as _}from"./splat-voxel-grid-BAR_1WPC.js";import{b as v}from"./spatial-context-DmS4L1rK.js";import{c as ee,d as y,n as b}from"./construction-snapshot-DoJVhTks.js";import{a as te,i as x,s as ne}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as S,t as re}from"./gpu-splat-to-voxel-grid-gt94Yvb8.js";import{i as C,n as w,o as T,r as ie,t as E}from"./splat-scene-BBLMb_cA.js";import{t as D}from"./gpu-bvh-Wy3tTKzy.js";import{t as O}from"./gpu-reduction-3lRYdrui.js";import{t as k}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as A}from"./gpu-splat-to-mesh-Cu43qE0g.js";import{t as ae}from"./gpu-mask-j-OdEJM7.js";import{r as j}from"./graph-chunk-groups-Dy8Uitqd.js";import{n as oe}from"./define-run-CmSjKmXo.js";import{n as se,o as M,t as ce}from"./display-DupAEhRQ.js";import{r as le}from"./graph-k_NDdRny.js";import{Gn as ue}from"./entry-preview-BpX85BBF.js";var N=`
struct MeasurementTriangle {
  first: vec3f,
  second: vec3f,
  third: vec3f,
}

fn measurementMaxComponent(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn measurementLength(value: vec3f) -> f32 {
  let magnitude = measurementMaxComponent(value);
  if (magnitude == 0.0) { return 0.0; }
  return magnitude * length(value / magnitude);
}

fn measurementUnit(value: vec3f) -> vec3f {
  let magnitude = measurementMaxComponent(value);
  if (magnitude == 0.0) { return vec3f(0.0); }
  let exponent = frexp(magnitude).exp;
  let scaled = ldexp(value, vec3i(-exponent));
  return scaled / length(scaled);
}
`,de=`
// Distances are nonnegative. A negative candidate denotes insufficient geometric precision.
const MEASUREMENT_AMBIGUOUS_DISTANCE: f32 = -1.0;
// Reject segment arithmetic when endpoint rounding can erase a material part of an altitude.
const MEASUREMENT_SEGMENT_RELATIVE_RESOLUTION: f32 = 0x1p-17f;

fn measurementTriangleNormal(triangle: MeasurementTriangle) -> vec3f {
  return measurementUnit(cross(
    measurementUnit(triangle.second - triangle.first),
    measurementUnit(triangle.third - triangle.first)
  ));
}

// Translate to the triangle's first vertex. Projecting onto the plane does not change the
// three inward half-space tests because each side plane contains the triangle normal.
fn measurementInsideFace(point: vec3f, second: vec3f, third: vec3f, normal: vec3f) -> bool {
  return dot(cross(second, point), normal) >= 0.0 &&
    dot(cross(third - second, point - second), normal) >= 0.0 &&
    dot(cross(-third, point - third), normal) >= 0.0;
}

fn measurementPointSegment(point: vec3f, start: vec3f, end: vec3f) -> f32 {
  let edge = end - start;
  let direction = measurementUnit(edge);
  let offset = point - start;
  let along = clamp(dot(offset, direction), 0.0, measurementLength(edge));
  return measurementLength(offset - along * direction);
}

fn measurementPointTriangle(point: vec3f, triangle: MeasurementTriangle) -> f32 {
  let normal = measurementTriangleNormal(triangle);
  let offset = point - triangle.first;
  if (any(normal != vec3f(0.0)) &&
      measurementInsideFace(offset, triangle.second - triangle.first, triangle.third - triangle.first, normal)) {
    return abs(dot(offset, normal));
  }
  return min(
    measurementPointSegment(point, triangle.first, triangle.second),
    min(measurementPointSegment(point, triangle.second, triangle.third),
        measurementPointSegment(point, triangle.third, triangle.first))
  );
}

fn measurementSegmentSegment(firstStart: vec3f, firstEnd: vec3f, secondStart: vec3f, secondEnd: vec3f) -> f32 {
  // A closest endpoint covers all constrained optima and the parallel or collapsed cases.
  var best = min(
    min(measurementPointSegment(firstStart, secondStart, secondEnd),
        measurementPointSegment(firstEnd, secondStart, secondEnd)),
    min(measurementPointSegment(secondStart, firstStart, firstEnd),
        measurementPointSegment(secondEnd, firstStart, firstEnd))
  );
  let firstEdge = firstEnd - firstStart;
  let secondEdge = secondEnd - secondStart;
  let firstDirection = measurementUnit(firstEdge);
  let secondDirection = measurementUnit(secondEdge);
  let crossDirection = cross(firstDirection, secondDirection);
  let crossLength = measurementLength(crossDirection);
  if (crossLength > 0.0) {
    // Project the line-line equations onto the unit cross direction. Use the cross
    // length directly instead of subtracting the square of a near-unit dot product.
    let perpendicular = crossDirection / crossLength;
    let offset = secondStart - firstStart;
    let firstAlong = dot(cross(offset, secondDirection), perpendicular);
    let secondAlong = dot(cross(offset, firstDirection), perpendicular);
    if (firstAlong >= 0.0 && firstAlong <= measurementLength(firstEdge) * crossLength &&
        secondAlong >= 0.0 && secondAlong <= measurementLength(secondEdge) * crossLength) {
      let delta = (firstAlong / crossLength) * firstDirection - offset -
        (secondAlong / crossLength) * secondDirection;
      best = min(best, measurementLength(delta));
    }
  }
  return best;
}

fn measurementSegmentTriangle(start: vec3f, end: vec3f, triangle: MeasurementTriangle) -> f32 {
  if (all(start == end)) { return measurementPointTriangle(start, triangle); }
  if (all(start == triangle.first) || all(start == triangle.second) || all(start == triangle.third) ||
      all(end == triangle.first) || all(end == triangle.second) || all(end == triangle.third)) {
    return 0.0;
  }
  let normal = measurementTriangleNormal(triangle);
  let startOffset = start - triangle.first;
  let endOffset = end - triangle.first;
  let second = triangle.second - triangle.first;
  let third = triangle.third - triangle.first;
  let longestEdge = max(measurementLength(second),
    max(measurementLength(third), measurementLength(third - second)));
  let twiceArea = measurementLength(cross(second, third));
  let altitude = select(longestEdge, twiceArea / max(longestEdge, 0x1p-126f), twiceArea > 0.0);
  let offsetScale = max(measurementMaxComponent(startOffset), measurementMaxComponent(endOffset));
  if (longestEdge == 0.0) {
    let distance = measurementPointSegment(triangle.first, start, end);
    return select(distance, MEASUREMENT_AMBIGUOUS_DISTANCE,
      distance <= offsetScale * MEASUREMENT_SEGMENT_RELATIVE_RESOLUTION);
  }
  if (altitude > 0.0 && offsetScale * MEASUREMENT_SEGMENT_RELATIVE_RESOLUTION >= altitude) {
    return MEASUREMENT_AMBIGUOUS_DISTANCE;
  }
  let startSide = dot(startOffset, normal);
  let endSide = dot(endOffset, normal);
  if ((startSide < 0.0 && endSide > 0.0) || (startSide > 0.0 && endSide < 0.0)) {
    // A piercing segment can have both endpoints and all edge-edge distances positive.
    let fraction = startSide / (startSide - endSide);
    let crossing = mix(startOffset, endOffset, fraction);
    if (measurementInsideFace(crossing, second, third, normal)) {
      return 0.0;
    }
  }
  let endpoints = min(measurementPointTriangle(start, triangle), measurementPointTriangle(end, triangle));
  return min(endpoints, min(
    measurementSegmentSegment(start, end, triangle.first, triangle.second),
    min(measurementSegmentSegment(start, end, triangle.second, triangle.third),
        measurementSegmentSegment(start, end, triangle.third, triangle.first))
  ));
}

fn measurementMergeDistances(first: f32, second: f32) -> f32 {
  // An intersection is conclusive even when another primitive is unresolved.
  return select(min(first, second), 0.0, first == 0.0 || second == 0.0);
}

fn measurementTriangleTriangle(first: MeasurementTriangle, second: MeasurementTriangle) -> f32 {
  let firstMinimum = measurementMergeDistances(
    measurementSegmentTriangle(first.first, first.second, second),
    measurementMergeDistances(measurementSegmentTriangle(first.second, first.third, second),
        measurementSegmentTriangle(first.third, first.first, second))
  );
  if (firstMinimum == 0.0) { return 0.0; }
  return measurementMergeDistances(firstMinimum, measurementMergeDistances(
    measurementSegmentTriangle(second.first, second.second, first),
    measurementMergeDistances(measurementSegmentTriangle(second.second, second.third, first),
        measurementSegmentTriangle(second.third, second.first, first))
  ));
}
`,fe=`
${T}

fn measurementNonzeroProductExponent(term: FrameDyadic) -> i32 {
  return select(2048, term.exponent, term.words.x != 0u);
}

fn measurementPlaneVertexSide(
  point: vec3f, origin: vec3f, normal: vec3f,
  normalExponent: i32, scaledNormalLength: f32
) -> vec3f {
  // Preserve the small residual when a remote plane origin cancels in its signed projection.
  // Each dyadic product is exact for the original float32 coordinates and normal.
  let pointHorizontal = getFrameProduct(point.x, normal.x);
  let pointVertical = getFrameProduct(point.y, normal.y);
  let pointDepth = getFrameProduct(point.z, normal.z);
  let originHorizontal = getFrameProduct(-origin.x, normal.x);
  let originVertical = getFrameProduct(-origin.y, normal.y);
  let originDepth = getFrameProduct(-origin.z, normal.z);
  let zero = FRAME_DYADIC_ZERO;
  let pointProjection = sumFrameTerms(pointHorizontal, pointVertical, pointDepth, zero, zero);
  let originProjection = sumFrameTerms(originHorizontal, originVertical, originDepth, zero, zero);
  let projection = sumFrameTerms(pointProjection, originProjection, zero, zero, zero);
  var distance = 0.0;
  if (projection.words.x != 0u) {
    distance = ldexp(getFrameDyadicFraction(projection), projection.exponent + 121 - normalExponent)
      / scaledNormalLength;
  }

  let largestExponent = max(
    max(pointHorizontal.exponent, max(pointVertical.exponent, pointDepth.exponent)),
    max(originHorizontal.exponent, max(originVertical.exponent, originDepth.exponent))
  );
  let smallestExponent = min(
    min(measurementNonzeroProductExponent(pointHorizontal),
      min(measurementNonzeroProductExponent(pointVertical), measurementNonzeroProductExponent(pointDepth))),
    min(measurementNonzeroProductExponent(originHorizontal),
      min(measurementNonzeroProductExponent(originVertical), measurementNonzeroProductExponent(originDepth)))
  );
  // Six 48-bit products fit exactly if their leading exponents span at most 64 bits.
  // Beyond that span, bound discarded bits at both alignment stages before certifying a zero.
  let magnitude = max(measurementMaxComponent(point), measurementMaxComponent(origin));
  let uncertain = largestExponent - smallestExponent > 64 ||
    (projection.words.x != 0u && abs(distance) < 0x1p-126f);
  let allowance = select(0.0, max(0x1p-126f, magnitude * 0x1p-113f), uncertain);
  return vec3f(distance, distance - allowance, distance + allowance);
}

fn measurementPlaneTriangle(origin: vec3f, normal: vec3f, triangle: MeasurementTriangle) -> f32 {
  let exponent = frexp(measurementMaxComponent(normal)).exp;
  let scaledLength = length(ldexp(normal, vec3i(-exponent)));
  let first = measurementPlaneVertexSide(triangle.first, origin, normal, exponent, scaledLength);
  let second = measurementPlaneVertexSide(triangle.second, origin, normal, exponent, scaledLength);
  let third = measurementPlaneVertexSide(triangle.third, origin, normal, exponent, scaledLength);
  let lower = min(first, min(second, third));
  let upper = max(first, max(second, third));
  if (lower.y > 0.0) { return lower.x; }
  if (upper.z < 0.0) { return -upper.x; }
  if (lower.z <= 0.0 && upper.y >= 0.0) { return 0.0; }
  return MEASUREMENT_AMBIGUOUS_DISTANCE;
}
`,P=`
const MEASUREMENT_NO_SURFACE: u32 = 0x7f800000u;
const MEASUREMENT_INVALID_QUERY: u32 = 0x7fc00001u;
const MEASUREMENT_UNRESOLVED: u32 = 0x7fc00002u;
const MEASUREMENT_MISSING: u32 = 0x7fc00000u;
`,F=`
fn measurementReadTriangle(row: u32) -> MeasurementTriangle {
  let base = positionsOffset + row * 9u;
  return MeasurementTriangle(
    vec3f(positions[base], positions[base + 1u], positions[base + 2u]),
    vec3f(positions[base + 3u], positions[base + 4u], positions[base + 5u]),
    vec3f(positions[base + 6u], positions[base + 7u], positions[base + 8u])
  );
}
`;function pe(e,t,n){let r={point:`measurementPointTriangle(query.first, triangle)`,segment:`measurementSegmentTriangle(query.first, query.second, triangle)`,plane:`measurementPlaneTriangle(query.first, query.second, triangle)`,triangle:`measurementTriangleTriangle(query, triangle)`}[n],i=n===`plane`?`
  let normal = measurementUnit(query.second);
  let firstDelta = select(upper, lower, normal >= vec3f(0.0)) - query.first;
  let lastDelta = select(lower, upper, normal >= vec3f(0.0)) - query.first;
  let planeLower = dot(firstDelta, normal);
  let planeUpper = dot(lastDelta, normal);
  // Conservatively widen the interval to allow dot-product rounding near the plane.
  let magnitude = max(measurementMaxComponent(firstDelta), measurementMaxComponent(lastDelta));
  return max(0.0, max(planeLower, -planeUpper) - magnitude * 0.000001);
`:`
  let queryLower = min(query.first, min(query.second, query.third));
  let queryUpper = max(query.first, max(query.second, query.third));
  let gap = max(vec3f(0.0), max(lower - queryUpper, queryLower - upper));
  return measurementLength(gap) * 0.999999;
`;return`
${P}
${de}
${n===`plane`?fe:``}
${F}
const MEASUREMENT_INTERNAL_COUNT: u32 = ${e-1}u;
const MEASUREMENT_VISIT_LIMIT: u32 = ${t}u;
const MEASUREMENT_STACK_LENGTH: u32 = ${Math.log2(e)+1}u;
const MEASUREMENT_EMPTY_BOUND: f32 = 1.0e30;

struct MeasurementVisit {
  node: u32,
  lowerBound: f32,
}

fn measurementLowerBound(query: MeasurementTriangle, node: u32) -> f32 {
  let minimumBase = nodeMinimaOffset + node * 3u;
  let maximumBase = nodeMaximaOffset + node * 3u;
  let lower = vec3f(nodeMinima[minimumBase], nodeMinima[minimumBase + 1u], nodeMinima[minimumBase + 2u]);
  let upper = vec3f(nodeMaxima[maximumBase], nodeMaxima[maximumBase + 1u], nodeMaxima[maximumBase + 2u]);
  if (any(lower > upper)) { return MEASUREMENT_EMPTY_BOUND; }
  ${i}
}

fn measureNearestTriangle(query: MeasurementTriangle) -> u32 {
  var stack: array<MeasurementVisit, MEASUREMENT_STACK_LENGTH>;
  var pending = 1u;
  var best = MEASUREMENT_EMPTY_BOUND;
  var ambiguousBound = MEASUREMENT_EMPTY_BOUND;
  stack[0u] = MeasurementVisit(0u, measurementLowerBound(query, 0u));
  // A depth-first walk keeps at most one postponed sibling per depth. Push far first so the
  // smaller lower bound is popped next. Empty nodes have reversed bounds and are never expanded.
  // contract-allow: single-invocation Bounded complete-binary BVH walk. Construction caps
  // maximumVisitedNodes and publication counts queries left unresolved by the visit budget.
  for (var visited = 0u; visited < MEASUREMENT_VISIT_LIMIT && pending > 0u; visited++) {
    pending--;
    let next = stack[pending];
    if (next.lowerBound > best || next.lowerBound == MEASUREMENT_EMPTY_BOUND) { continue; }
    if (next.node < MEASUREMENT_INTERNAL_COUNT) {
      let childBase = nodeChildrenOffset + 2u * next.node;
      let left = nodeChildren[childBase];
      let right = nodeChildren[childBase + 1u];
      let leftBound = measurementLowerBound(query, left);
      let rightBound = measurementLowerBound(query, right);
      let leftNearer = leftBound <= rightBound;
      let farther = MeasurementVisit(select(left, right, leftNearer), max(leftBound, rightBound));
      let nearer = MeasurementVisit(select(right, left, leftNearer), min(leftBound, rightBound));
      if (farther.lowerBound <= best && farther.lowerBound < MEASUREMENT_EMPTY_BOUND) {
        stack[pending] = farther;
        pending++;
      }
      if (nearer.lowerBound <= best && nearer.lowerBound < MEASUREMENT_EMPTY_BOUND) {
        stack[pending] = nearer;
        pending++;
      }
    } else {
      let sourceRow = leafIds[leafIdsOffset + next.node - MEASUREMENT_INTERNAL_COUNT];
      let triangle = measurementReadTriangle(sourceRow);
      let candidateDistance = ${r};
      if (candidateDistance < 0.0) {
        ambiguousBound = min(ambiguousBound, next.lowerBound);
        continue;
      }
      best = min(best, candidateDistance);
      if (best == 0.0) { return 0u; }
    }
  }
  if (pending > 0u || (ambiguousBound < MEASUREMENT_EMPTY_BOUND && ambiguousBound <= best)) {
    return MEASUREMENT_UNRESOLVED;
  }
  if (best == MEASUREMENT_EMPTY_BOUND) { return MEASUREMENT_NO_SURFACE; }
  return bitcast<u32>(best);
}
`}var I=`gpu-splat-measurement`,L=`GPUSplatMeasurement`,me=262144,R=262144,z=65536,B=2*z-1,he=2048,V=2**20,H=2**-24,ge=2**-22,_e=2**-126;function ve(e){let n=Math.max(1,e);return n*2**t(1,n)}function ye(e,t){return be(I,t),xe(I,e,t)}function be(t,n){let r=_(t,n);return a(t,`grid cell count`,r,me),e(t,n.dimensions.every(e=>e>=2),`grid.dimensions must have at least 2 samples on each axis`),r}function xe(t,{supportSigma:n=3,isovalue:r=.5},i,a=ve(1)){u(t,`grid.cellSize`,i.cellSize,H),u(t,`supportSigma`,n,0);let o=Math.fround(n),s=Math.fround(o*o);e(t,o>0&&s>=_e&&Number.isFinite(s),`supportSigma must be positive with a finite normal float32 square`),u(t,`isovalue`,r,a);let c=new Float32Array([...i.origin,i.cellSize,o,r]);for(let[n,r]of i.dimensions.entries()){let i=c[n],a=c[3],o=Math.fround(i+Math.fround(r*a)),s=Math.max(Math.abs(i),Math.abs(o));e(t,s<=V&&a>=s*ge,`grid.origin[${n}] and grid.cellSize must bound grid corners to ±${V} and keep cells distinguishable in float32`)}return c}var Se=`
${d}
const MEASUREMENT_COORDINATE_LIMIT: f32 = ${g(V)};

fn isMeasurementPosition(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z) &&
    all(abs(value) <= vec3f(MEASUREMENT_COORDINATE_LIMIT));
}
`;function Ce(e,t){return`
${Se}
const MINIMUM_CELL_SIZE: f32 = ${g(H)};
const MINIMUM_RELATIVE_CELL_SIZE: f32 = ${g(ge)};
const MINIMUM_NORMAL_FLOAT32: f32 = ${g(_e)};
const MINIMUM_ISOVALUE: f32 = ${g(t)};

fn validMeasurementParameters(origin: vec3f, cellSize: f32, sigma: f32, isovalue: f32) -> bool {
  let farCorner = origin + cellSize * vec3f(${e.map(e=>`${e}.0`).join(`, `)});
  let magnitude = max(abs(origin), abs(farCorner));
  let supportSquared = sigma * sigma;
  return isMeasurementPosition(origin) && isMeasurementPosition(farCorner) &&
    isFiniteValue(cellSize) && cellSize >= MINIMUM_CELL_SIZE &&
    all(vec3f(cellSize) >= magnitude * MINIMUM_RELATIVE_CELL_SIZE) &&
    isFiniteValue(supportSquared) && sigma > 0.0 && supportSquared >= MINIMUM_NORMAL_FLOAT32 &&
    isFiniteValue(isovalue) && isovalue >= MINIMUM_ISOVALUE;
}
`}function U(e,t,n,r,i,a,o){let s=y(e,`${n}-outcomes`,`uint32`,o.length),c=y(e,`${n}-unresolved-flags`,`uint32`,o.length),l=y(e,`${n}-unresolved-count`,`uint32`,1),u=o.kind===`geometry`?y(e,`${n}-invalid-flags`,`uint32`,o.length):void 0,d=u?y(e,`${n}-invalid-count`,`uint32`,1):void 0,f=we(o);t.push(m(e,{id:`${n}-nearest`,operation:L,invocationCount:o.length,bindings:[p(`positions`,r.positions),p(`nodeMinima`,r.nodeMinima),p(`nodeMaxima`,r.nodeMaxima),p(`nodeChildren`,r.nodeChildren),p(`leafIds`,r.leafIds),...f.bindings,p(`outcomes`,s,`read_write`)],declarations:N+Se+pe(r.leafCapacity,i,f.kind),body:f.body+`
      outcomes[outcomesOffset + index] = measureNearestTriangle(primitive);
    `}));let h=o.kind===`comparison`,{distance:g,validity:_}=o.output;t.push(m(e,{id:`${n}-outcome-flags`,operation:L,invocationCount:o.length,bindings:[p(`outcomes`,s),p(`unresolved`,c,`read_write`),...u?[p(`invalid`,u,`read_write`)]:[],...h?[]:[p(`distanceOut`,g,`read_write`),p(`validityOut`,_,`read_write`)],...o.kind===`field`?[p(`density`,o.density),p(`parameters`,o.parameters)]:[]],declarations:P,body:`
        let outcome = outcomes[outcomesOffset + index];
        unresolved[unresolvedOffset + index] = select(0u, 1u, outcome == MEASUREMENT_UNRESOLVED);
        ${u?`invalid[invalidOffset + index] = select(0u, 1u, outcome == MEASUREMENT_INVALID_QUERY);`:``}
        ${h?``:`
          let valid = outcome < MEASUREMENT_NO_SURFACE;
          ${o.kind===`field`?`
            let inside = density[densityOffset + index] >= parameters[parametersOffset + 4u];
            let distance = outcome | select(0u, 0x80000000u, inside && outcome != 0u);
          `:`let distance = outcome;`}
          distanceOut[distanceOutOffset + index] = bitcast<f32>(select(MEASUREMENT_MISSING, distance, valid));
          validityOut[validityOutOffset + index] = select(0u, 1u, valid);
        `}
      `}),...new O({id:`${n}-sum-unresolved`,input:c,output:l,operation:`sum`}).getCommandNodes(e)),u&&d&&t.push(...new O({id:`${n}-sum-invalid`,input:u,output:d,operation:`sum`}).getCommandNodes(e));let v=h?y(e,`${n}-minimum`,`uint32`,1):void 0;v&&t.push(...new O({id:`${n}-minimum-distance`,input:s,output:v,operation:`min`}).getCommandNodes(e)),t.push(m(e,{id:`${n}-publish`,operation:L,invocationCount:1,bindings:[p(`diagnostics`,a,`read_write`),p(`unresolvedCount`,l),...d?[p(`invalidCount`,d)]:[],...v?[p(`minimum`,v),p(`distanceOut`,g,`read_write`),p(`validityOut`,_,`read_write`)]:[]],declarations:P,body:`
      let unresolved = unresolvedCount[unresolvedCountOffset];
      diagnostics[diagnosticsOffset + 2u] += unresolved;
      ${d?`diagnostics[diagnosticsOffset + 0u] += invalidCount[invalidCountOffset];`:``}
      ${v?`
        let best = minimum[minimumOffset];
        let valid = best == 0u || (unresolved == 0u && best < MEASUREMENT_NO_SURFACE);
        distanceOut[distanceOutOffset] = bitcast<f32>(select(MEASUREMENT_MISSING, best, valid));
        validityOut[validityOutOffset] = select(0u, 1u, valid);
      `:``}
    `}))}function we(e){if(e.kind===`comparison`)return{kind:`triangle`,bindings:[p(`primaryPositions`,e.mesh.positions),p(`primaryCount`,e.mesh.count)],body:`
        if (index >= primaryCount[primaryCountOffset]) {
          outcomes[outcomesOffset + index] = MEASUREMENT_NO_SURFACE;
          return;
        }
        let base = primaryPositionsOffset + 9u * index;
        let primitive = MeasurementTriangle(
          vec3f(primaryPositions[base], primaryPositions[base + 1u], primaryPositions[base + 2u]),
          vec3f(primaryPositions[base + 3u], primaryPositions[base + 4u], primaryPositions[base + 5u]),
          vec3f(primaryPositions[base + 6u], primaryPositions[base + 7u], primaryPositions[base + 8u])
        );
      `};if(e.kind===`field`){let[t,n]=e.dimensions;return{kind:`point`,bindings:[p(`parameters`,e.parameters)],body:`
        let column = index % ${t}u;
        let row = (index / ${t}u) % ${n}u;
        let layer = index / ${t*n}u;
        let origin = vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
          parameters[parametersOffset + 2u]);
        let cellSize = parameters[parametersOffset + 3u];
        let position = fma(vec3f(vec3u(column, row, layer)) + vec3f(0.5), vec3f(cellSize), origin);
        let primitive = MeasurementTriangle(position, position, position);
      `}}let{queries:t}=e,n=t.kind===`point`?t.positions:t.kind===`segment`?t.starts:t.origins,r=t.kind===`segment`?t.ends:t.kind===`plane`?t.normals:void 0,i=t.kind===`plane`?`!isFiniteValue(second.x) || !isFiniteValue(second.y) || !isFiniteValue(second.z) ||
        measurementMaxComponent(second) < 0x1p-126f`:`!isMeasurementPosition(second)`;return{kind:t.kind,bindings:[p(`queryFirst`,n),...r?[p(`querySecond`,r)]:[]],body:`
      let firstBase = queryFirstOffset + 3u * index;
      let first = vec3f(queryFirst[firstBase], queryFirst[firstBase + 1u], queryFirst[firstBase + 2u]);
      if (!isMeasurementPosition(first)) {
        outcomes[outcomesOffset + index] = MEASUREMENT_INVALID_QUERY;
        return;
      }
      ${r?`
        let secondBase = querySecondOffset + 3u * index;
        let second = vec3f(querySecond[secondBase], querySecond[secondBase + 1u], querySecond[secondBase + 2u]);
        if (${i}) {
          outcomes[outcomesOffset + index] = MEASUREMENT_INVALID_QUERY;
          return;
        }
        let primitive = MeasurementTriangle(first, second, first);
      `:`let primitive = MeasurementTriangle(first, first, first);`}
    `}}function Te(t,n,r){if(e(t,typeof r==`object`&&!!r,`${n} must be given`),`positions`in r||!(`pages`in r)){let e=E(r),i=w(n===`scene`?t:`${t} comparisonScene`,e);return a(t,`${n} row count`,i,S),{kind:`packed`,scene:e,rowCount:i,stagingCommandNodeCount:0}}let{pages:c}=b(r,[`pages`]);e(t,Array.isArray(c),`${n}.pages must be an array`);let l=c.length;o(t,`${n}.pages count`,l,1,256);let u=Array.from({length:l},(e,t)=>c[t]),d=0,f=u.map((r,a)=>{let o=`${n}.pages[${a}]`;e(t,typeof r==`object`&&!!r,`${o} must be a page`);let{scene:c,ownershipMask:l}=b(r,[`scene`,`ownershipMask`]);e(t,typeof c==`object`&&!!c,`${o}.scene must be given as an object`);let u=E(c),f=w(`${t} ${o}`,u);return e(t,l!=null,`${o}.ownershipMask must be given`),s(l,[`uint32`],{id:t,contributor:L},`${o}.ownershipMask`),i(t,`${o}.ownershipMask`,l,f),d+=f,{scene:u,ownershipMask:l}});a(t,`${n}.pages total row count`,d,S);let p=f.filter(({scene:e})=>e.positions.length>0);return{kind:`paged`,pages:f,rowCount:d,populatedPages:p,stagingCommandNodeCount:p.length>1?2*p.length:Number(p[0]?.scene.mask!==void 0)}}function Ee(e){return e.rowCount*(e.populatedPages.length>1?16:4*e.stagingCommandNodeCount)}function De(e,t,n,r){if(r.kind===`packed`)return r.scene;let[i]=r.populatedPages;if(!i)return r.pages[0].scene;if(r.populatedPages.length===1){let{scene:a,ownershipMask:o}=i;if(!a.mask)return{...a,mask:o};let s=y(e,`${n}-mask`,`uint32`,r.rowCount);return t.push(...new ae({id:`${n}-intersect`,inputs:[o,a.mask],output:s,operation:`and`}).getCommandNodes(e)),{...a,mask:s}}let a={positions:y(e,`${n}-positions`,`float32x3`,r.rowCount),scales:y(e,`${n}-scales`,`float32x3`,r.rowCount),rotations:y(e,`${n}-rotations`,`float32x4`,r.rowCount),opacities:y(e,`${n}-opacities`,`float32`,r.rowCount),mask:y(e,`${n}-mask`,`uint32`,r.rowCount)},o=0;for(let[i,{scene:s,ownershipMask:c}]of r.pages.entries()){let r=s.positions.length;if(r===0)continue;let l=j(e,a.positions,o,r),u=j(e,a.scales,o,r),d=j(e,a.rotations,o,r),f=j(e,a.mask,o,r),h=j(e,a.opacities,o,r);t.push(m(e,{id:`${n}-${i}-geometry`,operation:L,invocationCount:r,bindings:[W(`sourcePositions`,s.positions),W(`sourceScales`,s.scales),W(`sourceRotations`,s.rotations),W(`packedPositions`,l,`read_write`),W(`packedScales`,u,`read_write`),W(`packedRotations`,d,`read_write`)],body:`
          let triple = 3u * index;
          let quaternion = 4u * index;
          packedPositions[packedPositionsOffset + triple] = sourcePositions[sourcePositionsOffset + triple];
          packedPositions[packedPositionsOffset + triple + 1u] = sourcePositions[sourcePositionsOffset + triple + 1u];
          packedPositions[packedPositionsOffset + triple + 2u] = sourcePositions[sourcePositionsOffset + triple + 2u];
          packedScales[packedScalesOffset + triple] = sourceScales[sourceScalesOffset + triple];
          packedScales[packedScalesOffset + triple + 1u] = sourceScales[sourceScalesOffset + triple + 1u];
          packedScales[packedScalesOffset + triple + 2u] = sourceScales[sourceScalesOffset + triple + 2u];
          packedRotations[packedRotationsOffset + quaternion] = sourceRotations[sourceRotationsOffset + quaternion];
          packedRotations[packedRotationsOffset + quaternion + 1u] = sourceRotations[sourceRotationsOffset + quaternion + 1u];
          packedRotations[packedRotationsOffset + quaternion + 2u] = sourceRotations[sourceRotationsOffset + quaternion + 2u];
          packedRotations[packedRotationsOffset + quaternion + 3u] = sourceRotations[sourceRotationsOffset + quaternion + 3u];`}),m(e,{id:`${n}-${i}-eligibility`,operation:L,invocationCount:r,bindings:[p(`ownershipMask`,c),...s.mask?[p(`sceneMask`,s.mask)]:[],p(`packedMask`,f,`read_write`),W(`sourceOpacities`,s.opacities),W(`packedOpacities`,h,`read_write`)],body:`
          let owned = ownershipMask[ownershipMaskOffset + index] != 0u;
          let included = ${s.mask?`sceneMask[sceneMaskOffset + index] != 0u`:`true`};
          packedMask[packedMaskOffset + index] = select(0u, 1u, owned && included);
          packedOpacities[packedOpacitiesOffset + index] = sourceOpacities[sourceOpacitiesOffset + index];`})),o+=r}return a}function W(e,t,n=`read`){return{...p(e,t,n),type:`u32`}}var Oe=1,ke=3,Ae=4;function je(e,t){let{id:n,grid:r,scene:i,comparisonScene:a,queries:o,queryCount:s,output:c}=t,{parameters:l,nodes:u}=ne(e,`${n}-parameters`,t.parameterValues),d=y(e,`${n}-diagnostics`,`uint32`,Ae);u.push(h(e,{id:`${n}-clear-diagnostics`,operation:L,view:d,type:`u32`,value:`0u`}));let f=Me(e,u,n,r.dimensions,l,t.minimumIsovalue),p=Ne(e,u,`${n}-primary`,i,t,f,d);c.surfaceArea&&Fe(e,u,n,p,c.surfaceArea);let m=t.maximumVisitedNodes;if(o&&c.queries&&s>0||c.signedDistanceField){let i=Ie(e,u,`${n}-primary`,p,t.leafCapacity);o&&c.queries&&s>0&&U(e,u,`${n}-geometry`,i,m,d,{kind:`geometry`,queries:o,length:s,output:c.queries}),c.signedDistanceField&&U(e,u,`${n}-field`,i,m,d,{kind:`field`,length:t.cellCount,dimensions:r.dimensions,density:p.density,parameters:f.mesh,output:c.signedDistanceField})}if(a&&c.comparison){let r=Ne(e,u,`${n}-secondary`,a,t,f,d),i=Ie(e,u,`${n}-secondary`,r,t.leafCapacity);U(e,u,`${n}-comparison`,i,m,d,{kind:`comparison`,length:t.triangleCapacity,mesh:p,output:c.comparison})}return u.push(Le(e,n,d,f.valid,c.status)),u}function Me(e,t,n,r,i,a){let o=y(e,`${n}-voxel-parameters`,`float32`,6),s=y(e,`${n}-mesh-parameters`,`float32`,6),c=y(e,`${n}-parameter-validity`,`uint32`,1);return t.push(m(e,{id:`${n}-pack-stages`,operation:L,invocationCount:1,bindings:[p(`parameters`,i),p(`voxelParameters`,o,`read_write`),p(`meshParameters`,s,`read_write`),p(`frameValidity`,c,`read_write`)],declarations:f+Ce(r,a),body:`
      let origin = vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
        parameters[parametersOffset + 2u]);
      let cellSize = parameters[parametersOffset + 3u];
      let sigma = parameters[parametersOffset + 4u];
      let isovalue = parameters[parametersOffset + 5u];
      let valid = validMeasurementParameters(origin, cellSize, sigma, isovalue);
      frameValidity[frameValidityOffset] = select(0u, 1u, valid);
      let safeOrigin = select(vec3f(0.0), origin, valid);
      let safeCellSize = select(1.0, cellSize, valid);

      voxelParameters[voxelParametersOffset] = safeOrigin.x;
      voxelParameters[voxelParametersOffset + 1u] = safeOrigin.y;
      voxelParameters[voxelParametersOffset + 2u] = safeOrigin.z;
      voxelParameters[voxelParametersOffset + 3u] = safeCellSize;
      voxelParameters[voxelParametersOffset + 4u] = select(0.0, sigma, valid);
      voxelParameters[voxelParametersOffset + 5u] = 0.0;

      meshParameters[meshParametersOffset] = safeOrigin.x;
      meshParameters[meshParametersOffset + 1u] = safeOrigin.y;
      meshParameters[meshParametersOffset + 2u] = safeOrigin.z;
      meshParameters[meshParametersOffset + 3u] = safeCellSize;
      meshParameters[meshParametersOffset + 4u] = select(getNaN(), isovalue, valid);
      meshParameters[meshParametersOffset + 5u] = 0.0;
    `})),{voxel:o,mesh:s,valid:c}}function Ne(e,t,n,r,{grid:i,cellCount:a,triangleCapacity:o,maximumReachCells:s},c,l){let u=De(e,t,`${n}-pages`,r),d=Pe(e,t,n,u,c.voxel),f=y(e,`${n}-density`,`float32`,a),h={invalidCount:y(e,`${n}-voxel-invalid`,`uint32`,1),candidateOverflow:y(e,`${n}-voxel-overflow`,`uint32`,1),unresolvedCount:y(e,`${n}-voxel-unresolved`,`uint32`,1),approximation:y(e,`${n}-voxel-approximation`,`uint32`,1)},g=y(e,`${n}-triangles`,`float32x3`,3*o),_={count:y(e,`${n}-mesh-count`,`uint32`,1),requiredCount:y(e,`${n}-mesh-required`,`uint32`,1),overflow:y(e,`${n}-mesh-overflow`,`uint32`,1),complete:y(e,`${n}-mesh-complete`,`uint32`,1)};return t.push(...new re({id:`${n}-voxel`,scene:d?{...u,mask:d.mask}:u,grid:i,parameters:c.voxel,maximumReachCells:s,output:{density:f,status:h}}).getCommandNodes(e),...new A({id:`${n}-mesh`,field:f,grid:i,parameters:c.mesh,output:{positions:g,status:_}}).getCommandNodes(e),m(e,{id:`${n}-surface-diagnostics`,operation:L,invocationCount:1,bindings:[p(`diagnostics`,l,`read_write`),p(`invalidCount`,h.invalidCount),p(`voxelOverflow`,h.candidateOverflow),p(`unresolvedCount`,h.unresolvedCount),p(`meshOverflow`,_.overflow),p(`meshComplete`,_.complete),p(`frameValidity`,c.valid),...d?[p(`localizationLoss`,d.count)]:[]],body:`
        diagnostics[diagnosticsOffset + 0u] += invalidCount[invalidCountOffset];
        let reachOverflow = voxelOverflow[voxelOverflowOffset] & frameValidity[frameValidityOffset];
        diagnostics[diagnosticsOffset + ${Oe}u] |=
          reachOverflow | meshOverflow[meshOverflowOffset];
        diagnostics[diagnosticsOffset + 2u] += unresolvedCount[unresolvedCountOffset];
        ${d?`diagnostics[diagnosticsOffset + 2u] += localizationLoss[localizationLossOffset];`:``}
        diagnostics[diagnosticsOffset + ${ke}u] |=
          select(1u, 0u, meshComplete[meshCompleteOffset] == 1u);
      `})),{density:f,positions:g,count:_.count}}function Pe(e,t,n,r,i){let a=r.positions.length;if(a===0)return;let o=y(e,`${n}-localization-mask`,`uint32`,a),s=y(e,`${n}-localization-losses`,`uint32`,a),c=y(e,`${n}-localization-count`,`uint32`,1);return t.push(m(e,{id:`${n}-localize`,operation:L,invocationCount:a,bindings:[p(`positions`,r.positions),p(`scales`,r.scales),p(`rotations`,r.rotations),p(`opacities`,r.opacities),...r.mask?[p(`inputMask`,r.mask)]:[],p(`parameters`,i),p(`outputMask`,o,`read_write`),p(`losses`,s,`read_write`)],declarations:C+k+`
        fn measurementCanLocalize(displacement: f32, cellSize: f32) -> bool {
          if (displacement == 0.0) { return true; }
          if (frexp(displacement).exp - frexp(cellSize).exp > 128) { return false; }
          return isSplatFinite(getScaledQuotient(displacement, cellSize, 1.0, 0));
        }
      `,body:`
        let keep = ${r.mask?`inputMask[inputMaskOffset + index]`:`1u`};
        outputMask[outputMaskOffset + index] = keep;
        losses[lossesOffset + index] = 0u;
        if (keep == 0u || parameters[parametersOffset + 4u] == 0.0) { return; }

        let positionBase = positionsOffset + 3u * index;
        let position = vec3f(positions[positionBase], positions[positionBase + 1u],
          positions[positionBase + 2u]);
        // With cellSize >= 2^-24 and |origin| <= 2^20, this interior quotient cannot overflow.
        if (all(abs(position) <= vec3f(0x1p100f))) { return; }
        let scaleBase = scalesOffset + 3u * index;
        let scale = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
        let rotationBase = rotationsOffset + 4u * index;
        let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
          rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
        if (!isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index])) { return; }

        let origin = vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
          parameters[parametersOffset + 2u]);
        let displacement = position - origin;
        let cellSize = parameters[parametersOffset + 3u];
        // Match the voxelizer's scaled quotient. A bounded origin keeps the subtraction finite.
        if (!measurementCanLocalize(displacement.x, cellSize) ||
            !measurementCanLocalize(displacement.y, cellSize) ||
            !measurementCanLocalize(displacement.z, cellSize)) {
          outputMask[outputMaskOffset + index] = 0u;
          losses[lossesOffset + index] = 1u;
        }
      `}),...new O({id:`${n}-sum-localization-losses`,input:s,output:c,operation:`sum`}).getCommandNodes(e)),{mask:o,count:c}}function Fe(e,t,n,r,i){let a=y(e,`${n}-triangle-area`,`float32`,r.positions.length/3);t.push(m(e,{id:`${n}-face-area`,operation:L,invocationCount:a.length,bindings:[p(`positions`,r.positions),p(`count`,r.count),p(`area`,a,`read_write`)],declarations:N+F,body:`
        area[areaOffset + index] = 0.0;
        if (index >= count[countOffset]) { return; }
        let triangle = measurementReadTriangle(index);
        let firstEdge = triangle.second - triangle.first;
        let secondEdge = triangle.third - triangle.first;
        area[areaOffset + index] = 0.5 * measurementLength(cross(firstEdge, secondEdge));
      `}),...new O({id:`${n}-surface-area`,input:a,output:i,operation:`sum`}).getCommandNodes(e))}function Ie(e,t,n,r,i){let a=r.positions.length/3,o=2*i-1,s=y(e,`${n}-triangle-minima`,`float32x3`,a),c=y(e,`${n}-triangle-maxima`,`float32x3`,a),l=y(e,`${n}-node-minima`,`float32x3`,o),u=y(e,`${n}-node-maxima`,`float32x3`,o),d=y(e,`${n}-node-children`,`uint32x2`,o),f=y(e,`${n}-leaf-ids`,`uint32`,i);return t.push(m(e,{id:`${n}-bounds`,operation:L,invocationCount:a,bindings:[p(`positions`,r.positions),p(`count`,r.count),p(`minima`,s,`read_write`),p(`maxima`,c,`read_write`)],declarations:N+F,body:`
      let lowerBase = minimaOffset + 3u * index;
      let upperBase = maximaOffset + 3u * index;
      // Empty source rows use a reversed bound. Their triangle tail is never read.
      var lower = vec3f(1.0);
      var upper = vec3f(0.0);
      if (index < count[countOffset]) {
        let triangle = measurementReadTriangle(index);
        lower = min(triangle.first, min(triangle.second, triangle.third));
        upper = max(triangle.first, max(triangle.second, triangle.third));
      }
      minima[lowerBase] = lower.x;
      minima[lowerBase + 1u] = lower.y;
      minima[lowerBase + 2u] = lower.z;
      maxima[upperBase] = upper.x;
      maxima[upperBase + 1u] = upper.y;
      maxima[upperBase + 2u] = upper.z;
    `})),t.push(...new D({id:`${n}-bvh`,minima:s,maxima:c,leafCapacity:i,nodeMinima:l,nodeMaxima:u,nodeChildren:d,leafIds:f,count:y(e,`${n}-bvh-count`,`uint32`,1),overflow:y(e,`${n}-bvh-overflow`,`uint32`,1)}).getCommandNodes(e)),{positions:r.positions,leafCapacity:i,nodeMinima:l,nodeMaxima:u,nodeChildren:d,leafIds:f}}function Le(e,t,n,r,i){return m(e,{id:`${t}-publish-status`,operation:L,invocationCount:1,bindings:[p(`diagnostics`,n),p(`frameValidity`,r),p(`invalidOut`,i.invalidCount,`read_write`),p(`overflowOut`,i.candidateOverflow,`read_write`),p(`unresolvedOut`,i.unresolvedCount,`read_write`),p(`approximationOut`,i.approximation,`read_write`),p(`completeOut`,i.complete,`read_write`),...i.invalidParameters?[p(`invalidParametersOut`,i.invalidParameters,`read_write`)]:[]],body:`
      let candidateOverflow = diagnostics[diagnosticsOffset + ${Oe}u];
      let unresolved = diagnostics[diagnosticsOffset + 2u];
      let incomplete = diagnostics[diagnosticsOffset + ${ke}u];
      let invalidParameters = 1u - frameValidity[frameValidityOffset];
      invalidOut[invalidOutOffset] = diagnostics[diagnosticsOffset + 0u];
      overflowOut[overflowOutOffset] = candidateOverflow;
      unresolvedOut[unresolvedOutOffset] = unresolved;
      approximationOut[approximationOutOffset] = 1u;
      ${i.invalidParameters?`invalidParametersOut[invalidParametersOutOffset] = invalidParameters;`:``}
      completeOut[completeOutOffset] = select(0u, 1u,
        (candidateOverflow | unresolved | incomplete | invalidParameters) == 0u);
    `})}var G=[`invalidCount`,`candidateOverflow`,`unresolvedCount`,`approximation`,`complete`,`invalidParameters`],Re=[`positions`,`scales`,`rotations`,`opacities`,`mask`],ze=class{static limits={maximumCells:me,maximumQueries:R,maximumTriangles:z,maximumVisitedNodes:B,maximumReachCells:8,maximumSceneRows:S,maximumPages:256,localCoordinateLimit:V,minimumCellSize:H};id;spatialContext;estimatedCommandNodeCount;minimumIsovalue;grid;cellCount;scene;comparisonScene;queries;queryCount;output;triangleCapacity;leafCapacity;maximumReachCells;maximumVisitedNodes;parameterValues;bindings;ownershipViews;constructor(t){let{id:n=I,scene:r,comparisonScene:i,queries:a,grid:s,spatialContext:u,parameters:d,supportSigma:f,isovalue:p,maximumTriangles:m=z,maximumVisitedNodes:h=he,maximumReachCells:g=8,output:_}=b(t,[`id`,`scene`,`comparisonScene`,`queries`,`grid`,`spatialContext`,`parameters`,`supportSigma`,`isovalue`,`maximumTriangles`,`maximumVisitedNodes`,`maximumReachCells`,`output`]);this.id=n,this.spatialContext=ee(v(n,u,{coordinateSpaces:[`planar`],metrics:[`native`]})),e(n,s!=null,`grid must be given`);let y=b(s,[`origin`,`cellSize`,`dimensions`]);this.grid={...y,origin:y.origin&&[...y.origin],dimensions:y.dimensions&&[...y.dimensions]},this.cellCount=be(n,this.grid),this.scene=Te(n,`scene`,r),i!==void 0&&(this.comparisonScene=Te(n,`comparisonScene`,i)),this.minimumIsovalue=ve(Math.max(this.scene.rowCount,this.comparisonScene?.rowCount??0));let te=xe(n,{supportSigma:f,isovalue:p},this.grid,this.minimumIsovalue);d!==void 0&&K(n,`parameters`,d,`float32`,6),this.parameterValues=d??te,o(n,`maximumTriangles`,m,1,z),o(n,`maximumVisitedNodes`,h,1,B),o(n,`maximumReachCells`,g,1,8);let[ne,S,re]=this.grid.dimensions;this.triangleCapacity=Math.min(m,5*(ne-1)*(S-1)*(re-1)),this.leafCapacity=2**Math.ceil(Math.log2(this.triangleCapacity)),this.maximumVisitedNodes=Math.min(h,2*this.leafCapacity-1),this.maximumReachCells=g,this.queries=Ve(n,a),this.queryCount=He(this.queries),e(n,_!=null,`output must be given`);let C=b(_,[`surfaceArea`,`queries`,`comparison`,`signedDistanceField`,`status`]);e(n,this.queries!==void 0==(C.queries!==void 0),`queries and output.queries must be supplied together`),e(n,this.comparisonScene!==void 0==(C.comparison!==void 0),`comparisonScene and output.comparison must be supplied together`),e(n,C.surfaceArea!==void 0||C.queries!==void 0||C.comparison!==void 0||C.signedDistanceField!==void 0,`output must give at least one of surfaceArea, queries, comparison or signedDistanceField`);let w={},{surfaceArea:T}=C;T!==void 0&&(K(n,`output.surfaceArea`,T,`float32`,1),w[`output.surfaceArea`]=T),ie(n,C.status,G);let E=b(C.status,G),D={};for(let t of G){let r=E[t];(t!==`invalidParameters`||r!==void 0)&&(e(n,r!=null,`output.status.${t} must be given`),K(n,`output.status.${t}`,r,`uint32`,1),D[`output.status.${t}`]=r)}Object.assign(w,D),this.output={surfaceArea:T,queries:q(n,`output.queries`,C.queries,this.queryCount,w),comparison:q(n,`output.comparison`,C.comparison,1,w),signedDistanceField:q(n,`output.signedDistanceField`,C.signedDistanceField,this.cellCount,w),status:E};let O={parameters:d},k={};for(let[e,t]of[[`scene`,this.scene],[`comparisonScene`,this.comparisonScene]])if(t){if(t.kind===`packed`)Be(e,t.scene,k,O);else for(let[n,r]of t.pages.entries()){let t=`${e}.pages[${n}]`;Be(`${t}.scene`,r.scene,k,O),O[`${t}.ownershipMask`]=r.ownershipMask}}switch(this.queries?.kind){case`point`:O[`queries.positions`]=this.queries.positions;break;case`segment`:O[`queries.starts`]=this.queries.starts,O[`queries.ends`]=this.queries.ends;break;case`plane`:O[`queries.origins`]=this.queries.origins,O[`queries.normals`]=this.queries.normals}l(n,w,{...O,...k}),x(n,w,{separateDispatches:!0}),x(n,D);for(let e of[`queries`,`comparison`,`signedDistanceField`]){let t=this.output[e];t&&t.distance.length!==0&&x(n,{[`output.${e}.distance`]:t.distance,[`output.${e}.validity`]:t.validity})}this.ownershipViews=Object.values({...O,...k,...w}),this.bindings={...O,...w};let A=2+Math.log2(this.leafCapacity);this.estimatedCommandNodeCount=25+(this.output.surfaceArea?5:0)+(this.queryCount>0||this.output.signedDistanceField?A:0)+(this.queryCount>0?11:0)+(this.output.signedDistanceField?7:0)+(this.comparisonScene?21+A+4+8:0)+this.scene.stagingCommandNodeCount+(this.comparisonScene?.stagingCommandNodeCount??0),c(n,this.estimatedCommandNodeCount)}getCommandNodes(e){r(this.id,e,this.ownershipViews),te(e,this.id,Object.fromEntries(Object.entries(this.bindings).filter(([,e])=>e&&e.length>0)));for(let[t,r]of[[`scene`,this.scene],[`comparisonScene`,this.comparisonScene]]){if(r?.kind!==`paged`)continue;let i=Ee(r);o(this.id,`${t}.pages staging allocation byteLength`,i,0,e.device.limits.maxBufferSize,`device maxBufferSize`),n(e.device,this.id,`${t}.pages staging`,i,`reduce the total page row count`)}let t=Math.max(this.cellCount*12,this.triangleCapacity*36,(2*this.leafCapacity-1)*12,this.queryCount*4,this.scene.rowCount*4,(this.comparisonScene?.rowCount??0)*4);return o(this.id,`measurement scratch allocation byteLength`,t,0,e.device.limits.maxBufferSize,`device maxBufferSize`),n(e.device,this.id,`measurement scratch`,t,`reduce grid.dimensions, maximumTriangles, scene rows or query count`),je(e,{id:this.id,scene:this.scene,comparisonScene:this.comparisonScene,queries:this.queries,queryCount:this.queryCount,grid:this.grid,cellCount:this.cellCount,triangleCapacity:this.triangleCapacity,leafCapacity:this.leafCapacity,maximumReachCells:this.maximumReachCells,maximumVisitedNodes:this.maximumVisitedNodes,minimumIsovalue:this.minimumIsovalue,parameterValues:this.parameterValues,output:this.output})}};function K(t,n,r,a,o){e(t,r!=null,`${n} must be given`),s(r,[a],`${t} ${n}`),o!==void 0&&i(t,n,r,o)}function Be(e,t,n,r){for(let[r,i]of Object.entries(t))n[`${e}.${r}`]=i;for(let n of Re)r[`${e}.${n}`]=t[n]}function Ve(t,n){if(n===void 0)return;e(t,n!=null,`queries must specify point, segment or plane geometry`);let{kind:r}=b(n,[`kind`]);switch(r){case`point`:{let{positions:e}=b(n,[`positions`]);return K(t,`queries.positions`,e,`float32x3`),a(t,`queries row count`,e.length,R),{kind:r,positions:e}}case`segment`:{let{starts:e,ends:i}=b(n,[`starts`,`ends`]);return K(t,`queries.starts`,e,`float32x3`),K(t,`queries.ends`,i,`float32x3`,e.length),a(t,`queries row count`,e.length,R),{kind:r,starts:e,ends:i}}case`plane`:{let{origins:e,normals:i}=b(n,[`origins`,`normals`]);return K(t,`queries.origins`,e,`float32x3`),K(t,`queries.normals`,i,`float32x3`,e.length),a(t,`queries row count`,e.length,R),{kind:r,origins:e,normals:i}}default:e(t,!1,`queries.kind must be 'point', 'segment' or 'plane'`);return}}function He(e){switch(e?.kind){case`point`:return e.positions.length;case`segment`:return e.starts.length;case`plane`:return e.origins.length;default:return 0}}function q(t,n,r,i,a){if(r===void 0)return;e(t,r!=null,`${n} must give distance and validity`);let{distance:o,validity:s}=b(r,[`distance`,`validity`]);return K(t,`${n}.distance`,o,`float32`,i),K(t,`${n}.validity`,s,`uint32`,i),a[`${n}.distance`]=o,a[`${n}.validity`]=s,{distance:o,validity:s}}var J={origin:[-16,-10,-7.5],cellSize:1,dimensions:[32,20,15]},[Y,X,Ue]=J.dimensions,We=7,Ge=Y*X*Ue,Z=[-3,-.5,0,3,.5,0],Q=[.5,.5],$=64,Ke=oe({parameters:ue,caption:`Signed distance in metres on a synthetic z = 0 slice. Negative values are inside. The ring radius shows the probe’s 3D distance to the sampled surface.`,createInputs({world:e}){return{world:e,probe:[e.width*Q[0],e.height*(1-Q[1])]}},build(e,{world:t,probe:n}){let r=t.width/(Y*J.cellSize),i=t.height/(X*J.cellSize),a={positions:e.upload(`centres`,`float32x3`,Float32Array.from(Z)).view,scales:e.upload(`scales`,`float32x3`,Float32Array.of(3.2,2.3,1.7,2.8,2.5,2.1)).view,rotations:e.upload(`rotations`,`float32x4`,Float32Array.of(1,0,0,0,1,0,0,0)).view,opacities:e.upload(`opacities`,`float32`,Float32Array.of(.85,.78)).view},o=e.allocate(`settings`,`float32`,6),s=e.allocate(`query`,`float32x3`,1),c=e.allocate(`query-distance`,`float32`,1),l=e.allocate(`query-validity`,`uint32`,1),u=e.allocate(`surface-area`,`float32`,1),d=e.allocate(`signed-distance`,`float32`,Ge),f=e.allocate(`field-validity`,`uint32`,Ge),p=le(e,`measurement`,[`invalidCount`,`candidateOverflow`,`unresolvedCount`,`approximation`,`complete`]);e.graph.add(new ze({scene:a,grid:J,parameters:o.view,maximumTriangles:4096,queries:{kind:`point`,positions:s.view},output:{surfaceArea:u.view,queries:{distance:c.view,validity:l.view},signedDistanceField:{distance:d.view,validity:f.view},status:p.views}}));let m=e.allocate(`distance-slice`,`float32`,Y*X);se(e,{id:`measurement-slice`,count:m.length,bindings:{field:{buffer:d,type:`f32`,access:`read`},validity:{buffer:f,type:`u32`,access:`read`},display:{buffer:m,type:`f32`,access:`read_write`}},body:`let voxel = index % ${Y}u + ${Y}u * (${X-1+X*We}u - index / ${Y}u);
display[displayOffset + index] = select(${ce}, field[fieldOffset + voxel], validity[validityOffset + voxel] != 0u);`});let h=e.allocate(`distance-ring`,`float32x4`,$),g=e.allocate(`distance-ring-count`,`uint32`,1);return se(e,{id:`measurement-distance-ring`,count:h.length,bindings:{query:{buffer:s,type:`f32`,access:`read`},distance:{buffer:c,type:`f32`,access:`read`},validity:{buffer:l,type:`u32`,access:`read`},segments:{buffer:h,type:`f32`,access:`read_write`},segmentCount:{buffer:g,type:`u32`,access:`read_write`}},body:`let radius = distance[distanceOffset];
let hasRing = validity[validityOffset] != 0u && radius > 0.0;
if (index == 0u) {
  segmentCount[segmentCountOffset] = select(0u, ${$}u, hasRing);
}
if (!hasRing) { return; }
let origin = vec2f(${M(J.origin[0])}, ${M(J.origin[1])});
let scale = vec2f(${M(r)}, ${M(i)});
let center = (vec2f(query[queryOffset], query[queryOffset + 1u]) - origin) * scale;
let angleStep = ${M(2*Math.PI/$)};
let startAngle = f32(index) * angleStep;
let endAngle = f32((index + 1u) % ${$}u) * angleStep;
let start = center + radius * vec2f(cos(startAngle), sin(startAngle)) * scale;
let end = center + radius * vec2f(cos(endAngle), sin(endAngle)) * scale;
let segment = segmentsOffset + index * 4u;
segments[segment] = start.x;
segments[segment + 1u] = start.y;
segments[segment + 2u] = end.x;
segments[segment + 3u] = end.y;`}),{outputs:{slice:m,centres:e.upload(`splat-context`,`float32x2`,Float32Array.of((Z[0]-J.origin[0])*r,(Z[1]-J.origin[1])*i,(Z[3]-J.origin[0])*r,(Z[4]-J.origin[1])*i)),distanceRing:h,ringCount:g,queryDistance:c,queryValidity:l,surfaceArea:u,complete:p.buffers.complete},update(e){o.write(ye({isovalue:e.isovalue,supportSigma:e.supportSigma},J)),s.write(Float32Array.of(J.origin[0]+n[0]/r,J.origin[1]+n[1]/i,0))}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.centres,radius:2.5},{layer:`raster`,values:e.slice,columns:Y,rows:X,ramp:`diverging`,range:[-4,4],alpha:.88,smoothing:!0},{layer:`lines`,segments:e.distanceRing,count:e.ringCount,radius:2.5}],interaction:{kind:`place`,hint:`move the probe`,rest:Q,resolve(e,{inputs:t,outputs:n,peek:r}){let i=e.x!==t.probe[0]||e.y!==t.probe[1];t.probe[0]=e.x,t.probe[1]=e.y;let a=r(n.queryDistance)?.[0],o=r(n.queryValidity)?.[0],s=r(n.surfaceArea)?.[0],c=r(n.complete)?.[0],l=i||a===void 0||o===void 0?`Measuring distance…`:o&&Number.isFinite(a)?`Distance ${a.toFixed(2)} m`:`Distance unavailable`,u=s===void 0||c===void 0?``:` · ${c?`Area`:`Partial area`} ${s.toFixed(1)} m²`;return{rerun:i,glyphs:[{shape:`crosshair`,at:t.probe}],readout:l+u}}}});export{Ke as default};