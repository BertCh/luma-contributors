import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./raster-grid-004g_EJ0.js";import{b as n,s as r}from"./spatial-context-DmS4L1rK.js";import{C as i,D as a,M as o,N as s,O as c,_ as l,j as u,v as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as p,g as m,n as h}from"./construction-snapshot-DoJVhTks.js";import{n as g}from"./raster-grid-metadata-DO6MhI3g.js";import{t as _}from"./raster-view-validation-CV1Y_wvR.js";import{t as v}from"./gpu-sort-DJW-ayr2.js";import{s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as x}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{t as w}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{t as T}from"./gpu-reduction-3lRYdrui.js";import{t as E}from"./gpu-scan-DYqXBYCv.js";import{n as D}from"./define-run-CmSjKmXo.js";import{a as O}from"./pointer-overlay-BrluZLp7.js";import{n as k,t as A}from"./readback-cfnHpL6G.js";import{wo as j}from"./entry-preview-BpX85BBF.js";var M=`variational-hyperbolic-lcs`,N=65535,ee=4194304,te=1048576,ne=16777216,re=2**-21;function ie(e,t){return n(`${e} spatialContext`,t,{...r,measure:`distance`})}function ae(n,r,i,a){e(n,i===void 0||i===`uniform`,`cellSizeMode must be uniform for a planar Euclidean deformation tensor`);let o=t(n,{grid:r,cellSizeMode:i,localOrigin:a}).parameterValues,[,,s,c,l,u,d]=o,f=Math.fround(s*u),p=Math.fround(c*l),m=Math.fround(f-p),h=Math.fround(Math.max(Math.abs(f),Math.abs(p))*re);return e(n,Number.isFinite(m)&&Math.abs(d)>h&&Math.abs(Math.fround(d-m))<=h,`grid.affine determinant must agree with its float32 axes within the product rounding bound and exceed that bound in magnitude`),o}function oe(e,t,n,r){l(e,`grid.width`,t.width,5,N),l(e,`grid.height`,t.height,5,N);let i=t.width*t.height;return c(e,`grid cell count`,i,ee),ae(e,t,n,[t.affine[2],t.affine[5]]),l(e,`maximumIterations`,r,0,256),i}function se(t,n,r=new Float32Array(12)){let i=M;e(i,r.length>=12,`destination must hold at least 12 float32 words`);let a=ae(i,n,`uniform`,t.localOrigin),[,,o,s,c,l,u]=a,d=n.pixelInterpretation===`area`?.5:0,[p,m]=t.localOrigin??[0,0],h=n.affine[2]-p+d*(o+s),g=n.affine[5]-m+d*(c+l);f(i,`grid.affine center x relative to localOrigin`,h),f(i,`grid.affine center y relative to localOrigin`,g),f(i,`grid.affine inverse column x`,l/u),f(i,`grid.affine inverse column y`,-c/u),f(i,`grid.affine inverse row x`,-s/u),f(i,`grid.affine inverse row y`,o/u);let _=Math.max(Math.hypot(l/u,s/u),Math.hypot(c/u,o/u)),v=Math.fround(t.stepLength),y=t.relativeEigenvalueGap??1e-5,b=t.normalGradientTolerance??1e-4,x=t.minimumNormalCurvature??0;return e(i,Number.isFinite(v)&&v>0&&v*_<=.5,`stepLength must be positive in float32 and at most 0.5 / maximum inverse-affine row norm`),f(i,`relativeEigenvalueGap`,y,0,1),f(i,`normalGradientTolerance`,b,0),f(i,`minimumNormalCurvature`,x,0),r.set(a),r[0]=h,r[1]=g,r.set([v,y,b,x],8),r}var P=`
${S}
struct LCSFrame {
  origin: vec2f,
  inverse: mat2x2f,
  stepLength: f32,
  eigenvalueGap: f32,
  gradientTolerance: f32,
  minimumCurvature: f32,
  valid: bool,
}

fn finitePair(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}

fn getLCSFrame() -> LCSFrame {
  var frame: LCSFrame;
  let columnAxis = vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 4u]);
  let rowAxis = vec2f(parameters[parametersOffset + 3u], parameters[parametersOffset + 5u]);
  let determinant = parameters[parametersOffset + 6u];
  frame.origin = vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  frame.stepLength = parameters[parametersOffset + 8u];
  frame.eigenvalueGap = parameters[parametersOffset + 9u];
  frame.gradientTolerance = parameters[parametersOffset + 10u];
  frame.minimumCurvature = parameters[parametersOffset + 11u];
  if (!finitePair(frame.origin) || !finitePair(columnAxis) || !finitePair(rowAxis) ||
      !isFiniteValue(determinant) || determinant == 0.0 ||
      !isFiniteValue(frame.stepLength) || !(frame.stepLength > 0.0) ||
      !isFiniteValue(frame.eigenvalueGap) || frame.eigenvalueGap < 0.0 || frame.eigenvalueGap > 1.0 ||
      !isFiniteValue(frame.gradientTolerance) || frame.gradientTolerance < 0.0 ||
      !isFiniteValue(frame.minimumCurvature) || frame.minimumCurvature < 0.0) {
    return frame;
  }
  // CPU packing rounds the difference of the binary64 products once. Allow the GPU's float32
  // product and subtraction rounding, but require a determinant larger than that error bound.
  let diagonalProduct = columnAxis.x * rowAxis.y;
  let crossProduct = rowAxis.x * columnAxis.y;
  let reconstructed = diagonalProduct - crossProduct;
  let determinantError = max(abs(diagonalProduct), abs(crossProduct)) * ${re};
  if (!isFiniteValue(reconstructed) || !(abs(determinant) > determinantError) ||
      !(abs(determinant - reconstructed) <= determinantError)) { return frame; }
  let inverseColumn = vec2f(rowAxis.y, -columnAxis.y) / determinant;
  let inverseRow = vec2f(-rowAxis.x, columnAxis.x) / determinant;
  let columnStep = frame.stepLength * vec2f(inverseColumn.x, inverseRow.x);
  let rowStep = frame.stepLength * vec2f(inverseColumn.y, inverseRow.y);
  frame.inverse = mat2x2f(inverseColumn, inverseRow);
  // Allow two float32 ulps for the GPU calculation of a packed half-cell step.
  frame.valid = finitePair(inverseColumn) && finitePair(inverseRow) &&
    length(columnStep) <= 0.50000012 && length(rowStep) <= 0.50000012;
  return frame;
}

fn hasDistinctAxes(values: vec2f, frame: LCSFrame) -> bool {
  return values.y - values.x > frame.eigenvalueGap * values.y;
}`;function ce(e){return`
${P}
${C}
${w}

struct LCSEigensystem {
  values: vec2f,
  directions: vec4f,
}

fn getEndpoint(cell: u32) -> vec2f {
  ${e?`if (inputValidity[inputValidityOffset + cell] == 0u) { return vec2f(getNaN()); }`:``}
  let offset = flowPositionsOffset + 2u * cell;
  return vec2f(flowPositions[offset], flowPositions[offset + 1u]);
}

fn getLCSEigensystem(cell: u32, frame: LCSFrame) -> LCSEigensystem {
  let missing = LCSEigensystem(vec2f(getNaN()), vec4f(getNaN()));
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  if (!frame.valid || column == 0u || column + 1u == WIDTH || row == 0u || row + 1u == HEIGHT) {
    return missing;
  }
  let left = getEndpoint(cell - 1u);
  let right = getEndpoint(cell + 1u);
  let rowMinus = getEndpoint(cell - WIDTH);
  let rowPlus = getEndpoint(cell + WIDTH);
  if (!finitePair(getEndpoint(cell)) || !finitePair(left) || !finitePair(right) ||
      !finitePair(rowMinus) || !finitePair(rowPlus)) {
    return missing;
  }

  // D with respect to world coordinates is D with respect to pixels times the inverse affine.
  let pixelGradient = mat2x2f(0.5 * right - 0.5 * left, 0.5 * rowPlus - 0.5 * rowMinus);
  let gradient = pixelGradient * frame.inverse;
  if (!finitePair(gradient[0]) || !finitePair(gradient[1])) { return missing; }
  let componentMaximum = max(abs(gradient[0]), abs(gradient[1]));
  let scale = max(max(componentMaximum.x, componentMaximum.y), 1.17549435e-38);
  let columnGradient = gradient[0] / scale;
  let rowGradient = gradient[1] / scale;
  let first = dot(columnGradient, columnGradient);
  let crossTerm = dot(columnGradient, rowGradient);
  let second = dot(rowGradient, rowGradient);
  let smallest = getSmallestSymmetricEigen2(first, crossTerm, second);
  let tangent = smallest.vector;
  let normal = vec2f(-tangent.y, tangent.x);
  let normalizedMaximum = length(normal.x * columnGradient + normal.y * rowGradient);
  if (!(normalizedMaximum > 0.0)) {
    return LCSEigensystem(vec2f(0.0), vec4f(getNaN()));
  }
  let maximumStretch = normalizedMaximum * scale;
  // The product of the two singular values is abs(det J). This avoids cancellation in
  // lambda1 when the small singular value is orders of magnitude below the large one.
  let absoluteArea = abs(determinant(mat2x2f(columnGradient, rowGradient)));
  let minimumStretch = (absoluteArea / normalizedMaximum) * scale;
  let maximum = maximumStretch * maximumStretch;
  let minimum = min(maximum, minimumStretch * minimumStretch);
  let values = vec2f(minimum, maximum);
  if (!finitePair(values)) { return missing; }
  var directions = vec4f(getNaN());
  if (hasDistinctAxes(values, frame)) { directions = vec4f(tangent, normal); }
  return LCSEigensystem(values, directions);
}`}var le=`
  let eigensystem = getLCSEigensystem(index, getLCSFrame());
  let valueOffset = eigenvaluesOffset + 2u * index;
  eigenvalues[valueOffset] = eigensystem.values.x;
  eigenvalues[valueOffset + 1u] = eigensystem.values.y;
  let directionOffset = eigenvectorsOffset + 4u * index;
  eigenvectors[directionOffset] = eigensystem.directions.x;
  eigenvectors[directionOffset + 1u] = eigensystem.directions.y;
  eigenvectors[directionOffset + 2u] = eigensystem.directions.z;
  eigenvectors[directionOffset + 3u] = eigensystem.directions.w;`,F=`
struct LCSDerivatives {
  gradient: vec2f,
  hessian: vec3f,
}

fn getEigenvalues(cell: u32) -> vec2f {
  let offset = eigenvaluesOffset + 2u * cell;
  return vec2f(eigenvalues[offset], eigenvalues[offset + 1u]);
}

fn getTangent(cell: u32) -> vec2f {
  let offset = eigenvectorsOffset + 4u * cell;
  return vec2f(eigenvectors[offset], eigenvectors[offset + 1u]);
}

// 0: rejected, 1: passes, 2: derivatives unavailable in this precision.
fn classifyLCS(values: vec2f, tangent: vec2f, differential: LCSDerivatives, frame: LCSFrame) -> u32 {
  if (!(values.x > 0.0) || !(values.y > 1.0) || !hasDistinctAxes(values, frame)) { return 0u; }
  if (!finitePair(tangent)) { return 2u; }
  // Contract the pixel-space derivatives along the physical normal transformed by A^-1.
  // Equivalently, grad_world = A^-T grad_pixel and H_world = A^-T H_pixel A^-1.
  let normal = frame.inverse * vec2f(-tangent.y, tangent.x);
  let normalGradient = dot(differential.gradient, normal);
  let projectedHessian = vec2f(
    dot(differential.hessian.xy, normal),
    dot(differential.hessian.yz, normal)
  );
  let curvature = dot(normal, projectedHessian);
  if (!isFiniteValue(normalGradient) || !isFiniteValue(curvature)) { return 2u; }
  return u32(abs(normalGradient) <= frame.gradientTolerance && curvature < -frame.minimumCurvature);
}`,ue=`
${P}
${F}
${C}

fn getMaximumEigenvalue(cell: u32) -> f32 {
  return eigenvalues[eigenvaluesOffset + 2u * cell + 1u];
}

fn getDerivatives(cell: u32) -> LCSDerivatives {
  let center = getMaximumEigenvalue(cell);
  let left = getMaximumEigenvalue(cell - 1u);
  let right = getMaximumEigenvalue(cell + 1u);
  let rowMinus = getMaximumEigenvalue(cell - WIDTH);
  let rowPlus = getMaximumEigenvalue(cell + WIDTH);
  let upperLeft = getMaximumEigenvalue(cell - WIDTH - 1u);
  let upperRight = getMaximumEigenvalue(cell - WIDTH + 1u);
  let lowerLeft = getMaximumEigenvalue(cell + WIDTH - 1u);
  let lowerRight = getMaximumEigenvalue(cell + WIDTH + 1u);
  if (!isFiniteValue(center) || !isFiniteValue(left) || !isFiniteValue(right) ||
      !isFiniteValue(rowMinus) || !isFiniteValue(rowPlus) ||
      !isFiniteValue(upperLeft) || !isFiniteValue(upperRight) ||
      !isFiniteValue(lowerLeft) || !isFiniteValue(lowerRight)) {
    return LCSDerivatives(vec2f(getNaN()), vec3f(getNaN()));
  }
  let gradient = vec2f(0.5 * (right - left), 0.5 * (rowPlus - rowMinus));
  let mixed = 0.25 * (lowerRight - lowerLeft) - 0.25 * (upperRight - upperLeft);
  return LCSDerivatives(gradient, vec3f((right - center) + (left - center),
    mixed, (rowPlus - center) + (rowMinus - center)));
}`,de=`
  let offset = derivativesOffset + 5u * index;
  conditionMask[conditionMaskOffset + index] = 0u;
  conditionValidity[conditionValidityOffset + index] = 0u;
  derivatives[offset] = getNaN();
  let column = index % WIDTH;
  let row = index / WIDTH;
  if (column < 2u || column + 2u >= WIDTH || row < 2u || row + 2u >= HEIGHT) { return; }
  let frame = getLCSFrame();
  if (!frame.valid) { return; }
  let differential = getDerivatives(index);
  if (!finitePair(differential.gradient) || !finitePair(differential.hessian.xy) ||
      !isFiniteValue(differential.hessian.z)) { return; }
  derivatives[offset] = differential.gradient.x;
  derivatives[offset + 1u] = differential.gradient.y;
  derivatives[offset + 2u] = differential.hessian.x;
  derivatives[offset + 3u] = differential.hessian.y;
  derivatives[offset + 4u] = differential.hessian.z;
  let classification = classifyLCS(getEigenvalues(index), getTangent(index), differential, frame);
  conditionMask[conditionMaskOffset + index] = u32(classification == 1u);
  conditionValidity[conditionValidityOffset + index] = u32(classification != 2u);`,fe=`
${P}
${F}

fn alignLCS(direction: vec2f, heading: vec2f) -> vec2f {
  return select(direction, -direction, dot(direction, heading) < 0.0);
}

fn getTraceDirection(rawPixel: vec2f, heading: vec2f, frame: LCSFrame) -> vec2f {
  let minimum = vec2f(2.0);
  let maximum = vec2f(f32(WIDTH - 3u), f32(HEIGHT - 3u));
  // The inverse affine can round an exact boundary center a few ulps outside the grid.
  let boundaryRoundoff = 4.76837158203125e-7;
  if (!finitePair(rawPixel) || any(rawPixel < minimum - boundaryRoundoff * minimum) ||
      any(rawPixel > maximum + boundaryRoundoff * maximum)) { return vec2f(0.0); }
  let pixel = clamp(rawPixel, minimum, maximum);
  let lower = vec2u(floor(pixel));
  let fraction = pixel - vec2f(lower);
  var tangent = vec2f(0.0);
  var firstTangent = vec2f(0.0);
  var values = vec2f(0.0);
  var differential: LCSDerivatives;
  for (var corner = 0u; corner < 4u; corner++) {
    let delta = vec2u(corner % 2u, corner / 2u);
    let weights = select(vec2f(1.0) - fraction, fraction, delta != vec2u(0u));
    let weight = weights.x * weights.y;
    if (weight == 0.0) { continue; }
    let cell = (lower.y + delta.y) * WIDTH + lower.x + delta.x;
    let cellTangent = getTangent(cell);
    let cellValues = getEigenvalues(cell);
    let offset = derivativesOffset + 5u * cell;
    let firstDerivative = derivatives[offset];
    if (!finitePair(cellTangent) || !(cellValues.x > 0.0) || !isFiniteValue(firstDerivative)) {
      return vec2f(0.0);
    }
    if (all(firstTangent == vec2f(0.0))) { firstTangent = cellTangent; }
    // A common open 45-degree cone, modulo sign, rules out perpendicular contributors and
    // prevents averaging sorted eigenpairs across an unresolved exchange of axes.
    if (!(abs(dot(cellTangent, firstTangent)) > 0.7071068)) { return vec2f(0.0); }
    tangent += weight * alignLCS(cellTangent, firstTangent);
    values += weight * cellValues;
    differential.gradient += weight * vec2f(firstDerivative, derivatives[offset + 1u]);
    differential.hessian += weight * vec3f(derivatives[offset + 2u],
      derivatives[offset + 3u], derivatives[offset + 4u]);
  }
  let magnitude = length(tangent);
  if (!(magnitude > 1e-6) || !finitePair(values)) { return vec2f(0.0); }
  let direction = alignLCS(tangent / magnitude, heading);
  if (classifyLCS(values, direction, differential, frame) != 1u) { return vec2f(0.0); }
  return direction;
}

fn storeTracePoint(base: u32, slot: u32, position: vec2f) {
  let offset = base + 2u + 2u * slot;
  traceRows[offset] = position.x;
  traceRows[offset + 1u] = position.y;
}

// Returns accepted steps and two stopping flags: budget exhausted (bit 0), numerical stall (bit 1).
fn traceLCSBranch(
  base: u32, seed: vec2f, startPixel: vec2f, initialDirection: vec2f, forward: bool, frame: LCSFrame
) -> vec2u {
  var displacement = vec2f(0.0);
  var position = seed;
  var direction = initialDirection;
  var accepted = 0u;
  // One lookahead distinguishes an exhausted budget from a natural stop on the final step.
  for (var iteration = 0u; iteration <= MAXIMUM_ITERATIONS; iteration++) {
    let midpoint = startPixel + frame.inverse * (displacement + 0.5 * frame.stepLength * direction);
    if (!finitePair(midpoint)) { return vec2u(accepted, 2u); }
    let midpointDirection = getTraceDirection(midpoint, direction, frame);
    if (all(midpointDirection == vec2f(0.0))) { break; }
    let nextDisplacement = displacement + frame.stepLength * midpointDirection;
    let nextPixel = startPixel + frame.inverse * nextDisplacement;
    if (!finitePair(nextPixel)) { return vec2u(accepted, 2u); }
    let nextDirection = getTraceDirection(nextPixel, midpointDirection, frame);
    if (all(nextDirection == vec2f(0.0))) { break; }
    let nextPosition = seed + nextDisplacement;
    if (!finitePair(nextPosition) || all(displacement == nextDisplacement) ||
        all(position == nextPosition)) { return vec2u(accepted, 2u); }
    if (iteration == MAXIMUM_ITERATIONS) { return vec2u(accepted, 1u); }
    accepted++;
    let slot = select(MAXIMUM_ITERATIONS - accepted, MAXIMUM_ITERATIONS + accepted, forward);
    storeTracePoint(base, slot, nextPosition);
    displacement = nextDisplacement;
    position = nextPosition;
    direction = nextDirection;
  }
  return vec2u(accepted, 0u);
}`,pe=`
  pointCounts[pointCountsOffset + index] = 0u;
  iterationCodes[iterationCodesOffset + index] = 0u;
  let base = traceRowsOffset + TRACE_WORD_STRIDE * index;
  traceRows[base + 1u] = 0.0;
  let frame = getLCSFrame();
  if (!frame.valid) { return; }
  let seedOffset = seedsOffset + 2u * index;
  let seed = vec2f(seeds[seedOffset], seeds[seedOffset + 1u]);
  let pixel = frame.inverse * (seed - frame.origin);
  let direction = getTraceDirection(pixel, vec2f(0.0), frame);
  if (all(direction == vec2f(0.0))) { return; }
  storeTracePoint(base, MAXIMUM_ITERATIONS, seed);
  let backward = traceLCSBranch(base, seed, pixel, -direction, false, frame);
  let forward = traceLCSBranch(base, seed, pixel, direction, true, frame);
  traceRows[base] = f32(backward.x);
  let outcomes = forward.y | backward.y;
  traceRows[base + 1u] = f32(u32((outcomes & 2u) != 0u));
  let acceptedStepCount = backward.x + forward.x;
  pointCounts[pointCountsOffset + index] = select(0u, acceptedStepCount + 1u, acceptedStepCount != 0u);
  // If either branch has a limit flag it also has the maximum possible iteration count.
  iterationCodes[iterationCodesOffset + index] = 2u * max(forward.x, backward.x) + (outcomes & 1u);`,me=`
fn getPreviousPointEnd(seed: u32) -> u32 {
  if (seed == 0u) { return 0u; }
  return pointEnds[pointEndsOffset + seed - 1u];
}

fn getPreviousRank(seed: u32) -> u32 {
  if (seed == 0u) { return 0u; }
  return lineRanks[lineRanksOffset + seed - 1u];
}

fn fitsResult(rank: u32, pointEnd: u32) -> bool {
  return rank <= LINE_CAPACITY && pointEnd <= VERTEX_CAPACITY;
}`,he=65664,I=[`count`,`requiredCount`,`vertexCount`,`requiredVertexCount`,`overflow`,`complete`],L=[`validity`,`approximation`,`iterationLimitReached`,`unresolvedCount`],R=[...I,...L];function ge(t,n){let r=h(n,[`parameters`,`output`]);e(t,r.output!=null,`ranking.output must supply positions, offsets, sourceFeatureRows, scores and status`);let i=h(r.output,[`positions`,`offsets`,`sourceFeatureRows`,`scores`,`status`]);return e(t,i.status!=null,`ranking.output.status must supply the ranked cardinality and diagnostic scalars`),o(t,i.status,R,e=>`ranking.output.status.${String(e)} is unsupported; accepted fields are ${R.join(`, `)}`),Object.freeze({parameters:r.parameters,output:Object.freeze({...i,status:h(i.status,R)})})}function _e(e,t,n){l(e,`seeds length with ranking`,n,0,128);let{output:r}=t,i=[[`ranking.parameters`,t.parameters,`float32`,1]],a=[[`ranking.output.positions`,r.positions,`float32x2`,void 0],[`ranking.output.offsets`,r.offsets,`uint32`,void 0],[`ranking.output.sourceFeatureRows`,r.sourceFeatureRows,`uint32`,void 0],[`ranking.output.scores`,r.scores,`float32`,void 0],...R.map(e=>[`ranking.output.status.${e}`,r.status[e],`uint32`,1])];for(let[t,n,r,o]of[...i,...a])u(n,[r],`${e} ${t}`,e),o!==void 0&&s(e,t,n,o);return ve(e,r.sourceFeatureRows.length,r.positions.length,[`ranking.output.sourceFeatureRows length`,`ranking.output.positions length`]),s(e,`ranking.output.offsets`,r.offsets,r.sourceFeatureRows.length+1),s(e,`ranking.output.scores`,r.scores,r.sourceFeatureRows.length),{inputs:i,outputs:a}}function ve(e,t,n,[r,i]=[`ranking.lineCapacity`,`ranking.vertexCapacity`]){l(e,r,t,0,128),l(e,i,n,0,he)}var z=R.length,B=`
const PLAN_HEADER_WORDS = ${z}u;
const PLAN_CURVE_WORDS = 3u;
${R.map((e,t)=>`const plan_${e} = ${t}u;`).join(`
`)}
// Each ranked curve record stores the source seed, inclusive vertex prefix and float32 score bits.
fn getCurveRecord(rank: u32) -> u32 {
  return planOffset + PLAN_HEADER_WORDS + PLAN_CURVE_WORDS * rank;
}`,V=`
fn getRankingTraceBase(seed: u32) -> u32 {
  return traceRowsOffset + TRACE_WORD_STRIDE * seed;
}

fn getRankingTracePoint(seed: u32, vertex: u32) -> vec2f {
  let base = getRankingTraceBase(seed);
  let firstSlot = MAXIMUM_ITERATIONS - u32(traceRows[base]);
  let offset = base + 2u + 2u * (firstSlot + vertex);
  return vec2f(traceRows[offset], traceRows[offset + 1u]);
}`,H=`
${S}
fn rankingToleranceIsValid(tolerance: f32) -> bool {
  return isFiniteValue(tolerance) && tolerance >= 0.0;
}`,ye=`
${P}
${V}

fn getRankingStretch(position: vec2f, frame: LCSFrame) -> f32 {
  let pixel = frame.inverse * (position - frame.origin);
  let minimum = vec2f(2.0);
  let maximum = vec2f(f32(WIDTH - 3u), f32(HEIGHT - 3u));
  // Match the trace stencil's two-cell domain and boundary allowance.
  let boundaryRoundoff = 4.76837158203125e-7;
  if (!finitePair(pixel) || any(pixel < minimum - boundaryRoundoff * minimum) ||
      any(pixel > maximum + boundaryRoundoff * maximum)) { return 0.0; }
  let clamped = clamp(pixel, minimum, maximum);
  let lower = vec2u(floor(clamped));
  let fraction = clamped - vec2f(lower);
  var stretch = 0.0;
  for (var corner = 0u; corner < 4u; corner++) {
    let delta = vec2u(corner % 2u, corner / 2u);
    let weights = select(vec2f(1.0) - fraction, fraction, delta != vec2u(0u));
    let weight = weights.x * weights.y;
    if (weight == 0.0) { continue; }
    let cell = (lower.y + delta.y) * WIDTH + lower.x + delta.x;
    let stretchSquared = eigenvalues[eigenvaluesOffset + 2u * cell + 1u];
    if (!isFiniteValue(stretchSquared)) { return 0.0; }
    stretch += weight * stretchSquared;
  }
  return stretch;
}`,be=`
  scoreKeys[scoreKeysOffset + index] = 0u;
  seedRows[seedRowsOffset + index] = index;
  // Bit 0 is an RK2 budget stop, bit 1 is a numerical stop or unavailable score.
  let traceIssues = (iterationCodes[iterationCodesOffset + index] & 1u) |
    (2u * u32(traceRows[getRankingTraceBase(index) + 1u]));
  issueFlags[issueFlagsOffset + index] = traceIssues;
  let vertexCount = pointCounts[pointCountsOffset + index];
  if (traceIssues != 0u || vertexCount < 2u) { return; }
  let frame = getLCSFrame();
  var weakest = bitcast<f32>(0x7f7fffffu);
  for (var vertex = 0u; vertex < TRACE_POINT_STRIDE && vertex < vertexCount; vertex++) {
    let stretch = getRankingStretch(getRankingTracePoint(index, vertex), frame);
    if (!isFiniteValue(stretch) || !(stretch > 1.0)) {
      issueFlags[issueFlagsOffset + index] = 2u;
      return;
    }
    weakest = min(weakest, stretch);
  }
  // Positive finite float32 words have the same order as their unsigned bits. Zero is ineligible.
  scoreKeys[scoreKeysOffset + index] = bitcast<u32>(weakest);`,xe=`
${H}
${V}
${x}
${b}

struct RankingCurve {
  seed: u32,
  segments: u32,
  reversed: bool,
}

fn getOrientedRankingPoint(curve: RankingCurve, vertex: u32) -> vec2f {
  return getRankingTracePoint(curve.seed, select(vertex, curve.segments - vertex, curve.reversed));
}

fn rankingCoordinatesEqual(first: vec2f, second: vec2f) -> bool {
  let firstBits = bitcast<vec2u>(first);
  let secondBits = bitcast<vec2u>(second);
  return all((firstBits == secondBits) | (((firstBits | secondBits) & vec2u(0x7fffffffu)) == vec2u(0u)));
}

fn hasSubnormalRankingCoordinate(point: vec2f) -> bool {
  let magnitude = bitcast<vec2u>(point) & vec2u(0x7fffffffu);
  return any((magnitude > vec2u(0u)) & (magnitude < vec2u(0x00800000u)));
}

fn getNextRankingCorner(curve: RankingCurve, startVertex: u32) -> u32 {
  let start = getOrientedRankingPoint(curve, startVertex);
  var vertex = startVertex + 1u;
  for (; vertex < curve.segments; vertex++) {
    let middle = getOrientedRankingPoint(curve, vertex);
    let end = getOrientedRankingPoint(curve, vertex + 1u);
    if (any(middle < min(start, end)) || any(middle > max(start, end))) { break; }
    // Only erase an in-order, exactly collinear vertex. The shared predicate returns a distinct
    // undecided code for extreme exponent spans. Keep such vertices, and keep subnormal ones.
    if (hasSubnormalRankingCoordinate(start) || hasSubnormalRankingCoordinate(middle) ||
        hasSubnormalRankingCoordinate(end)) { break; }
    let axisAligned = any((start == middle) & (middle == end));
    if (!axisAligned && orientExact(start, middle, end) != 0) { break; }
  }
  return vertex;
}

fn rankingCornersMatch(first: RankingCurve, second: RankingCurve) -> bool {
  var firstVertex = 0u;
  var secondVertex = 0u;
  for (var corner = 0u; corner < TRACE_POINT_STRIDE; corner++) {
    firstVertex = getNextRankingCorner(first, firstVertex);
    secondVertex = getNextRankingCorner(second, secondVertex);
    if (!rankingCoordinatesEqual(getOrientedRankingPoint(first, firstVertex),
        getOrientedRankingPoint(second, secondVertex))) { return false; }
    if (firstVertex == first.segments || secondVertex == second.segments) {
      return firstVertex == first.segments && secondVertex == second.segments;
    }
  }
  return false;
}

// Compare nonnegative scaled lengths without a reciprocal or conversion to unscaled f32.
fn compareRankingLengths(first: PlanarDistanceValue, second: PlanarDistanceValue) -> i32 {
  if (first.significand == 0.0 || second.significand == 0.0) {
    return i32(first.significand > 0.0) - i32(second.significand > 0.0);
  }
  if (first.exponent != second.exponent) { return select(-1, 1, first.exponent > second.exponent); }
  return i32(first.significand > second.significand) - i32(first.significand < second.significand);
}

fn isWithinRankingDistance(delta: PlanarDistanceVector, tolerance: PlanarDistanceValue) -> bool {
  return compareRankingLengths(dotPlanarDistanceVectors(delta, delta),
    multiplyPlanarDistanceValues(tolerance, tolerance)) <= 0;
}

fn getRankingEdgeLength(first: vec2f, second: vec2f) -> PlanarDistanceValue {
  return getPlanarDistanceVectorLength(getPlanarDistanceVector(first, second));
}

fn getRankingArcLength(curve: RankingCurve) -> PlanarDistanceValue {
  var total = PlanarDistanceValue(0.0, 0);
  var previous = getOrientedRankingPoint(curve, 0u);
  for (var vertex = 1u; vertex <= curve.segments; vertex++) {
    let point = getOrientedRankingPoint(curve, vertex);
    let next = addPlanarDistanceValues(total, getRankingEdgeLength(previous, point));
    // If rounding erases any edge, its normalized interval cannot be used to certify a match.
    if (compareRankingLengths(next, total) <= 0) { return PlanarDistanceValue(0.0, 0); }
    total = next;
    previous = point;
  }
  return total;
}

struct RankingArcSegment {
  vertex: u32,
  start: vec2f,
  end: vec2f,
  startLength: PlanarDistanceValue,
  endLength: PlanarDistanceValue,
}

fn advanceRankingSegment(curve: RankingCurve, segment: RankingArcSegment) -> RankingArcSegment {
  let vertex = segment.vertex + 1u;
  let point = getOrientedRankingPoint(curve, vertex);
  return RankingArcSegment(vertex, segment.end, point, segment.endLength,
    addPlanarDistanceValues(segment.endLength, getRankingEdgeLength(segment.end, point)));
}

fn getRankingDisplacementNumerator(
  start: PlanarDistanceValue, end: PlanarDistanceValue, startWeight: PlanarDistanceValue,
  endWeight: PlanarDistanceValue, interval: PlanarDistanceValue
) -> PlanarDistanceValue {
  if (start.significand == end.significand && start.exponent == end.exponent) {
    return multiplyPlanarDistanceValues(start, interval);
  }
  return addPlanarDistanceValues(multiplyPlanarDistanceValues(start, startWeight),
    multiplyPlanarDistanceValues(end, endWeight));
}

fn rankingBreakpointIsClose(
  point: vec2f, pointTime: PlanarDistanceValue, segment: RankingArcSegment,
  otherTotal: PlanarDistanceValue, endTime: PlanarDistanceValue, tolerance: PlanarDistanceValue
) -> bool {
  let startTime = multiplyPlanarDistanceValues(segment.startLength, otherTotal);
  let endWeight = addPlanarDistanceValues(pointTime, negatePlanarDistanceValue(startTime));
  let startWeight = addPlanarDistanceValues(endTime, negatePlanarDistanceValue(pointTime));
  let interval = addPlanarDistanceValues(endTime, negatePlanarDistanceValue(startTime));
  if (endWeight.significand < 0.0 || startWeight.significand <= 0.0 || interval.significand <= 0.0) {
    return false;
  }
  let startDelta = getPlanarDistanceVector(segment.start, point);
  let endDelta = getPlanarDistanceVector(segment.end, point);
  let numerator = PlanarDistanceVector(
    getRankingDisplacementNumerator(startDelta.x, endDelta.x, startWeight, endWeight, interval),
    getRankingDisplacementNumerator(startDelta.y, endDelta.y, startWeight, endWeight, interval));
  // Compare |w0*(start-point) + w1*(end-point)| <= interval*tolerance. Taking no
  // reciprocal both avoids a rounding step at the inclusive boundary and keeps units aligned.
  return isWithinRankingDistance(numerator, multiplyPlanarDistanceValues(tolerance, interval));
}

fn rankingArclengthsMatch(first: RankingCurve, second: RankingCurve, tolerance: PlanarDistanceValue) -> bool {
  let firstTotal = getRankingArcLength(first);
  let secondTotal = getRankingArcLength(second);
  if (firstTotal.significand == 0.0 || secondTotal.significand == 0.0) { return false; }
  let zero = PlanarDistanceValue(0.0, 0);
  let firstStart = getOrientedRankingPoint(first, 0u);
  let secondStart = getOrientedRankingPoint(second, 0u);
  var firstSegment = advanceRankingSegment(first, RankingArcSegment(0u, firstStart, firstStart, zero, zero));
  var secondSegment = advanceRankingSegment(second, RankingArcSegment(0u, secondStart, secondStart, zero, zero));
  // On the common arclength scale p/firstTotal == q/secondTotal iff
  // p*secondTotal == q*firstTotal. Visit every interior breakpoint of either curve.
  for (var breakpoint = 0u; breakpoint < 2u * TRACE_POINT_STRIDE; breakpoint++) {
    let firstFinished = firstSegment.vertex == first.segments;
    let secondFinished = secondSegment.vertex == second.segments;
    if (firstFinished && secondFinished) { return true; }
    let firstTime = multiplyPlanarDistanceValues(firstSegment.endLength, secondTotal);
    let secondTime = multiplyPlanarDistanceValues(secondSegment.endLength, firstTotal);
    let order = compareRankingLengths(firstTime, secondTime);
    if (order == 0) {
      if (firstFinished || secondFinished || !isWithinRankingDistance(
          getPlanarDistanceVector(firstSegment.end, secondSegment.end), tolerance)) { return false; }
    } else if (order < 0) {
      if (firstFinished || !rankingBreakpointIsClose(firstSegment.end, firstTime, secondSegment,
          firstTotal, secondTime, tolerance)) { return false; }
    } else {
      if (secondFinished || !rankingBreakpointIsClose(secondSegment.end, secondTime, firstSegment,
          secondTotal, firstTime, tolerance)) { return false; }
    }
    if (order <= 0) { firstSegment = advanceRankingSegment(first, firstSegment); }
    if (order >= 0) { secondSegment = advanceRankingSegment(second, secondSegment); }
  }
  return false;
}

fn rankingCurvesMatch(
  first: RankingCurve, second: RankingCurve, tolerance: PlanarDistanceValue
) -> bool {
  let firstStart = getOrientedRankingPoint(first, 0u);
  let firstEnd = getOrientedRankingPoint(first, first.segments);
  let secondStart = getOrientedRankingPoint(second, 0u);
  let secondEnd = getOrientedRankingPoint(second, second.segments);
  if (rankingCoordinatesEqual(firstStart, secondStart) && rankingCoordinatesEqual(firstEnd, secondEnd) &&
      rankingCornersMatch(first, second)) { return true; }
  // Never infer exact geometric equality from rounded displacements.
  if (tolerance.significand == 0.0) { return false; }
  if (!isWithinRankingDistance(getPlanarDistanceVector(firstStart, secondStart), tolerance) ||
      !isWithinRankingDistance(getPlanarDistanceVector(firstEnd, secondEnd), tolerance)) {
    return false;
  }
  // Between successive vertices of either curve the difference is affine. The Euclidean
  // norm is convex, so the maximum is attained at one of these breakpoints.
  return rankingArclengthsMatch(first, second, tolerance);
}`,Se=`
  let first = index / SEED_COUNT;
  let second = index % SEED_COUNT;
  if (second >= first) { return; }
  equivalents[equivalentsOffset + index] = 0u;
  let tolerance = rankingParameters[rankingParametersOffset];
  if (!rankingToleranceIsValid(tolerance) || scoreKeys[scoreKeysOffset + first] == 0u ||
      scoreKeys[scoreKeysOffset + second] == 0u) { return; }
  let firstSegments = pointCounts[pointCountsOffset + first] - 1u;
  let secondSegments = pointCounts[pointCountsOffset + second] - 1u;
  let limit = getPlanarDistanceValue(tolerance, 0);
  for (var orientation = 0u; orientation < 2u; orientation++) {
    if (rankingCurvesMatch(RankingCurve(first, firstSegments, false),
        RankingCurve(second, secondSegments, orientation != 0u), limit)) {
      equivalents[equivalentsOffset + index] = 1u;
      return;
    }
  }`,Ce=`
  ${R.map(e=>`plan[planOffset + plan_${e}] = 0u;`).join(`
  `)}
  let usable = traceValidity[traceValidityOffset] != 0u &&
    rankingToleranceIsValid(rankingParameters[rankingParametersOffset]);
  plan[planOffset + plan_validity] = u32(usable);
  plan[planOffset + plan_approximation] = u32(usable);`,we=`
  ${Ce}
  plan[planOffset + plan_complete] = u32(usable);`,Te=`
  ${Ce}
  if (!usable) { return; }
  var unresolved = 0u;
  var budgetStop = 0u;
  var retainedCount = 0u;
  var retainedVertices = 0u;
  var requiredCount = 0u;
  var requiredVertices = 0u;
  for (var rank = 0u; rank < SEED_COUNT; rank++) {
    let seed = sortedSeeds[sortedSeedsOffset + rank];
    let issues = issueFlags[issueFlagsOffset + seed];
    budgetStop |= issues & 1u;
    unresolved += (issues >> 1u) & 1u;
    let key = sortedKeys[sortedKeysOffset + rank];
    if (key == 0u) { continue; }
    var suppress = false;
    for (var retained = 0u; retained < requiredCount; retained++) {
      let representative = plan[getCurveRecord(retained)];
      let pairIndex = max(seed, representative) * SEED_COUNT + min(seed, representative);
      if (equivalents[equivalentsOffset + pairIndex] != 0u) { suppress = true; break; }
    }
    if (suppress) { continue; }
    requiredVertices += pointCounts[pointCountsOffset + seed];
    let record = getCurveRecord(requiredCount);
    plan[record] = seed;
    plan[record + 1u] = requiredVertices;
    plan[record + 2u] = key;
    requiredCount++;
    // Prefixes only increase. Keep a whole-curve ranked prefix, while continuing to compute
    // required counts against all representatives, including those beyond output capacity.
    if (requiredCount <= LINE_CAPACITY && requiredVertices <= VERTEX_CAPACITY) {
      retainedCount = requiredCount;
      retainedVertices = requiredVertices;
    }
  }
  plan[planOffset + plan_count] = retainedCount;
  plan[planOffset + plan_requiredCount] = requiredCount;
  plan[planOffset + plan_vertexCount] = retainedVertices;
  plan[planOffset + plan_requiredVertexCount] = requiredVertices;
  plan[planOffset + plan_overflow] = u32(retainedCount < requiredCount);
  plan[planOffset + plan_iterationLimitReached] = budgetStop;
  plan[planOffset + plan_unresolvedCount] = unresolved;
  plan[planOffset + plan_complete] = u32(retainedCount == requiredCount && budgetStop == 0u && unresolved == 0u);`,Ee=`
  if (index == 0u) { offsets[offsetsOffset] = 0u; }
  if (index >= plan[planOffset + plan_count]) { return; }
  let record = getCurveRecord(index);
  sourceFeatureRows[sourceFeatureRowsOffset + index] = plan[record];
  offsets[offsetsOffset + index + 1u] = plan[record + 1u];
  scores[scoresOffset + index] = bitcast<f32>(plan[record + 2u]);`,De=`
  let rank = index / TRACE_POINT_STRIDE;
  let vertex = index % TRACE_POINT_STRIDE;
  if (rank >= plan[planOffset + plan_count]) { return; }
  let record = getCurveRecord(rank);
  var first = 0u;
  if (rank > 0u) { first = plan[getCurveRecord(rank - 1u) + 1u]; }
  if (vertex >= plan[record + 1u] - first) { return; }
  let point = getRankingTracePoint(plan[record], vertex);
  let destination = 2u * (first + vertex) + rankedPositionsOffset;
  rankedPositions[destination] = point.x;
  rankedPositions[destination + 1u] = point.y;`,U=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),W=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`});function Oe(e,t){let{output:n}=t,r=U(`rankingParameters`,t.parameters,`f32`),i=e.seeds.length>0,a=i&&n.sourceFeatureRows.length>0&&n.positions.length>=2;return{score:i?[U(`parameters`,e.parameters,`f32`),U(`eigenvalues`,e.output.eigenvalues,`f32`)]:[],pairs:i?[r]:[],plan:[r,U(`traceValidity`,e.output.status.validity,`u32`)],lines:[W(`offsets`,n.offsets,`u32`),...a?[W(`sourceFeatureRows`,n.sourceFeatureRows,`u32`),W(`scores`,n.scores,`f32`)]:[]],vertices:a?[W(`rankedPositions`,n.positions,`f32`)]:[],cardinality:I.map(e=>W(e,n.status[e],`u32`)),diagnostics:L.map(e=>W(e,n.status[e],`u32`))}}function ke(e){return z+3*e}function Ae(e,t,n){i(e.device,t,`ranking pair scratch`,4*n**2,`use fewer seeds`),i(e.device,t,`ranking plan scratch`,4*ke(n),`use fewer seeds`)}function je(e,t,n,r,i,a,o,s){let{output:c}=r,l=n.seeds.length,u=c.sourceFeatureRows.length,d=c.positions.length,f=M,m=Oe(n,r),h=`const SEED_COUNT: u32 = ${l}u;`,g=`
const LINE_CAPACITY: u32 = ${u}u;
const VERTEX_CAPACITY: u32 = ${d}u;`,_=p(e,`${t}-ranking-plan`,`uint32`,ke(l)),b=U(`plan`,_,`u32`),x=W(`plan`,_,`u32`),S=[];if(i){let n=p(e,`${t}-ranking-keys`,`uint32`,l),r=p(e,`${t}-ranking-seeds`,`uint32`,l),c=p(e,`${t}-ranking-issues`,`uint32`,l),d=p(e,`${t}-ranking-sorted-keys`,`uint32`,l),_=p(e,`${t}-ranking-sorted-seeds`,`uint32`,l),C=p(e,`${t}-ranking-pairs`,`uint32`,l*l),w=U(`traceRows`,i.traceRows,`f32`),T=U(`pointCounts`,i.pointCounts,`u32`);S.push(y(e,{id:`${t}-score-curves`,operation:f,invocationCount:l,bindings:[...m.score,w,T,U(`iterationCodes`,i.iterationCodes,`u32`),W(`scoreKeys`,n,`u32`),W(`seedRows`,r,`u32`),W(`issueFlags`,c,`u32`)],declarations:a+o+ye,body:be}),y(e,{id:`${t}-compare-curves`,operation:f,invocationCount:l*l,bindings:[...m.pairs,w,T,U(`scoreKeys`,n,`u32`),W(`equivalents`,C,`u32`)],declarations:h+o+xe,body:Se}),...new v({id:`${t}-sort-curves`,algorithm:`bitonic`,direction:`descending`,keys:n,values:r,outputKeys:d,outputValues:_}).getCommandNodes(e),y(e,{id:`${t}-select-curves`,operation:f,invocationCount:1,bindings:[...m.plan,x,T,U(`sortedKeys`,d,`u32`),U(`sortedSeeds`,_,`u32`),U(`equivalents`,C,`u32`),U(`issueFlags`,c,`u32`)],declarations:h+g+H+B,body:Te})),m.vertices.length>0&&S.push(y(e,{id:`${t}-publish-ranked-vertices`,operation:f,invocationCount:Math.min(l,u)*s,bindings:[b,w,...m.vertices],declarations:o+B+V,body:De}))}else S.push(y(e,{id:`${t}-select-empty-curves`,operation:f,invocationCount:1,bindings:[...m.plan,x],declarations:H+B,body:we}));return S.push(y(e,{id:`${t}-publish-ranked-lines`,operation:f,invocationCount:m.vertices.length>0?Math.min(l,u):1,bindings:[b,...m.lines],declarations:B,body:m.vertices.length>0?Ee:`offsets[offsetsOffset] = 0u;`}),y(e,{id:`${t}-publish-ranked-cardinality`,operation:f,invocationCount:1,bindings:[b,...m.cardinality],declarations:B,body:Me(I)}),y(e,{id:`${t}-publish-ranked-diagnostics`,operation:f,invocationCount:1,bindings:[b,...m.diagnostics],declarations:B,body:Me(L)})),S}function Me(e){return e.map(e=>`${e}[${e}Offset] = plan[planOffset + plan_${e}];`).join(`
`)}var G=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),K=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`});function Ne(e){let{output:t,validity:n,parameters:r,positions:i,seeds:a}=e,{eigenvalues:o,eigenvectors:s,conditionMask:c,lines:l,status:u}=t,d=G(`parameters`,r,`f32`),f=[G(`eigenvalues`,o,`f32`),G(`eigenvectors`,s,`f32`)],p=a.length>0&&l.sourceFeatureRows.length>0&&l.positions.length>=2;return{eigen:[d,G(`flowPositions`,i,`f32`),...n?[G(`inputValidity`,n,`u32`)]:[],K(`eigenvalues`,o,`f32`),K(`eigenvectors`,s,`f32`)],ridge:[d,...f,K(`conditionMask`,c,`u32`),K(`conditionValidity`,t.validity,`u32`)],offsets:[K(`offsets`,l.offsets,`u32`)],trace:a.length>0?[d,...f,G(`seeds`,a,`f32`)]:[],lines:p?[K(`offsets`,l.offsets,`u32`),K(`sourceFeatureRows`,l.sourceFeatureRows,`u32`)]:[],vertices:p?[K(`linePositions`,l.positions,`f32`)]:[],counts:[K(`countOut`,u.count,`u32`),K(`requiredCountOut`,u.requiredCount,`u32`),K(`overflowOut`,u.overflow,`u32`),K(`vertexCountOut`,u.vertexCount,`u32`),K(`requiredVertexCountOut`,u.requiredVertexCount,`u32`)],iterationStatus:[d,K(`settingsValidityOut`,u.validity,`u32`),K(`approximationOut`,u.approximation,`u32`),K(`iterationCountOut`,u.iterationCount,`u32`),K(`limitOut`,u.iterationLimitReached,`u32`),K(`convergedOut`,u.converged,`u32`)],resolutionStatus:[...u.complete?[G(`convergedIn`,u.converged,`u32`),G(`overflowIn`,u.overflow,`u32`),K(`completeOut`,u.complete,`u32`)]:[],...u.unresolvedCount?[K(`unresolvedCountOut`,u.unresolvedCount,`u32`)]:[]]}}function Pe(e,t,n){let{grid:r,validity:i,output:a,seeds:o,maximumIterations:s}=n,{lines:c,status:l}=a,u=Ne(n),d=r.width*r.height,f=o.length,m=2*s+1,h=2+2*m,g=`
const WIDTH: u32 = ${r.width}u;
const HEIGHT: u32 = ${r.height}u;`,_=`
const MAXIMUM_ITERATIONS: u32 = ${s}u;
const TRACE_POINT_STRIDE: u32 = ${m}u;
const TRACE_WORD_STRIDE: u32 = ${h}u;`,v=`
const SEED_COUNT: u32 = ${f}u;
const LINE_CAPACITY: u32 = ${c.sourceFeatureRows.length}u;
const VERTEX_CAPACITY: u32 = ${c.positions.length}u;`,b=p(e,`${t}-derivatives`,`float32`,5*d),x=M,S=[y(e,{id:`${t}-eigensystem`,operation:x,invocationCount:d,bindings:u.eigen,declarations:g+ce(!!i),body:le}),y(e,{id:`${t}-condition-mask`,operation:x,invocationCount:d,bindings:[...u.ridge,K(`derivatives`,b,`f32`)],declarations:g+ue,body:de}),y(e,{id:`${t}-initialize-offsets`,operation:x,invocationCount:1,bindings:u.offsets,body:`offsets[offsetsOffset] = 0u;`})],C,w,D;if(f>0){let r=p(e,`${t}-trace-rows`,`float32`,f*h),i=p(e,`${t}-point-counts`,`uint32`,f),a=p(e,`${t}-line-flags`,`uint32`,f),o=p(e,`${t}-point-ends`,`uint32`,f),s=p(e,`${t}-line-ranks`,`uint32`,f),c=p(e,`${t}-iteration-codes`,`uint32`,f);n.ranking&&(D={traceRows:r,pointCounts:i,iterationCodes:c});let l=p(e,`${t}-unresolved-flags`,`uint32`,f);C=p(e,`${t}-iteration-summary`,`uint32`,1),w=p(e,`${t}-unresolved-summary`,`uint32`,1),S.push(y(e,{id:`${t}-trace`,operation:x,invocationCount:f,bindings:[...u.trace,G(`derivatives`,b,`f32`),K(`traceRows`,r,`f32`),K(`pointCounts`,i,`u32`),K(`iterationCodes`,c,`u32`)],declarations:g+_+fe,body:pe}),y(e,{id:`${t}-line-flags`,operation:x,invocationCount:f,bindings:[G(`pointCounts`,i,`u32`),G(`traceRows`,r,`f32`),K(`lineFlags`,a,`u32`),K(`unresolvedFlags`,l,`u32`)],declarations:_,body:`
  lineFlags[lineFlagsOffset + index] = u32(pointCounts[pointCountsOffset + index] >= 2u);
  unresolvedFlags[unresolvedFlagsOffset + index] = u32(traceRows[traceRowsOffset + TRACE_WORD_STRIDE * index + 1u]);`}),...new E({id:`${t}-point-scan`,input:i,output:o,mode:`inclusive`}).getCommandNodes(e),...new E({id:`${t}-line-scan`,input:a,output:s,mode:`inclusive`}).getCommandNodes(e),...new T({id:`${t}-iteration-maximum`,input:c,output:C,operation:`max`}).getCommandNodes(e),...new T({id:`${t}-unresolved-total`,input:l,output:w,operation:`sum`}).getCommandNodes(e));let d=[G(`pointEnds`,o,`u32`),G(`lineRanks`,s,`u32`)],O=v+me;u.lines.length>0&&S.push(y(e,{id:`${t}-publish-lines`,operation:x,invocationCount:f,bindings:[...d,...u.lines],declarations:O,body:`
  let rank = lineRanks[lineRanksOffset + index];
  let pointEnd = pointEnds[pointEndsOffset + index];
  if (rank == getPreviousRank(index) || !fitsResult(rank, pointEnd)) { return; }
  offsets[offsetsOffset + rank] = pointEnd;
  sourceFeatureRows[sourceFeatureRowsOffset + rank - 1u] = index;`}),y(e,{id:`${t}-publish-vertices`,operation:x,invocationCount:f*m,bindings:[...d,G(`traceRows`,r,`f32`),...u.vertices],declarations:_+O,body:`
  let seed = index / TRACE_POINT_STRIDE;
  let vertex = index % TRACE_POINT_STRIDE;
  let pointEnd = pointEnds[pointEndsOffset + seed];
  let pointStart = getPreviousPointEnd(seed);
  let rank = lineRanks[lineRanksOffset + seed];
  if (vertex >= pointEnd - pointStart || !fitsResult(rank, pointEnd)) { return; }
  let base = traceRowsOffset + TRACE_WORD_STRIDE * seed;
  let firstSlot = MAXIMUM_ITERATIONS - u32(traceRows[base]);
  let sourceOffset = base + 2u + 2u * (firstSlot + vertex);
  let destinationOffset = linePositionsOffset + 2u * (pointStart + vertex);
  linePositions[destinationOffset] = traceRows[sourceOffset];
  linePositions[destinationOffset + 1u] = traceRows[sourceOffset + 1u];`})),S.push(y(e,{id:`${t}-publish-counts`,operation:x,invocationCount:f,bindings:[...d,...u.counts],declarations:O,body:`
  let rank = lineRanks[lineRanksOffset + index];
  let pointEnd = pointEnds[pointEndsOffset + index];
  let last = index + 1u == SEED_COUNT;
  let fits = fitsResult(rank, pointEnd);
  if (last) {
    requiredCountOut[requiredCountOutOffset] = rank;
    requiredVertexCountOut[requiredVertexCountOutOffset] = pointEnd;
    overflowOut[overflowOutOffset] = u32(!fits);
  }
  // The inclusive prefixes are monotone. Only the first loss, or the final fitting row,
  // may write the retained sizes; skipped seeds leave both prefixes unchanged.
  if (last && fits) {
    countOut[countOutOffset] = rank;
    vertexCountOut[vertexCountOutOffset] = pointEnd;
  } else if (!fits) {
    let previousRank = getPreviousRank(index);
    let previousPointEnd = getPreviousPointEnd(index);
    if (fitsResult(previousRank, previousPointEnd)) {
      countOut[countOutOffset] = previousRank;
      vertexCountOut[vertexCountOutOffset] = previousPointEnd;
    }
  }`}))}else S.push(y(e,{id:`${t}-publish-empty-counts`,operation:x,invocationCount:1,bindings:u.counts,body:`
  countOut[countOutOffset] = 0u;
  requiredCountOut[requiredCountOutOffset] = 0u;
  overflowOut[overflowOutOffset] = 0u;
  vertexCountOut[vertexCountOutOffset] = 0u;
  requiredVertexCountOut[requiredVertexCountOutOffset] = 0u;`}));return S.push(y(e,{id:`${t}-publish-iteration-status`,operation:x,invocationCount:1,bindings:[...u.iterationStatus,...C?[G(`iterationSummary`,C,`u32`)]:[],...w?[G(`unresolvedSummary`,w,`u32`)]:[]],declarations:P,body:`
  let usable = getLCSFrame().valid;
  let code = ${C?`iterationSummary[iterationSummaryOffset]`:`0u`};
  let unresolved = ${w?`unresolvedSummary[unresolvedSummaryOffset]`:`0u`};
  settingsValidityOut[settingsValidityOutOffset] = u32(usable);
  approximationOut[approximationOutOffset] = u32(usable);
  iterationCountOut[iterationCountOutOffset] = code / 2u;
  limitOut[limitOutOffset] = code % 2u;
  convergedOut[convergedOutOffset] = u32(usable && code % 2u == 0u && unresolved == 0u);`})),u.resolutionStatus.length>0&&S.push(y(e,{id:`${t}-publish-resolution-status`,operation:x,invocationCount:1,bindings:[...u.resolutionStatus,...l.unresolvedCount&&w?[G(`unresolvedSummary`,w,`u32`)]:[]],body:`
  ${l.complete?`completeOut[completeOutOffset] = u32(convergedIn[convergedInOffset] != 0u && overflowIn[overflowInOffset] == 0u);`:``}
  ${l.unresolvedCount?`unresolvedCountOut[unresolvedCountOutOffset] = ${w?`unresolvedSummary[unresolvedSummaryOffset]`:`0u`};`:``}`})),n.ranking&&S.push(...je(e,t,n,n.ranking,D,g,_,m)),S}var Fe=[`count`,`requiredCount`,`overflow`,`vertexCount`,`requiredVertexCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`validity`],Ie=[`complete`,`unresolvedCount`],q=[...Fe,...Ie],Le=10,Re=256,ze=2,Be=1,Ve=class{id;props;estimatedCommandNodeCount;views;constructor(t){let n=h(t,[`id`,`spatialContext`,`grid`,`cellSizeMode`,`positions`,`validity`,`seeds`,`maximumIterations`,`parameters`,`output`,`ranking`]),r=n.id??`variational-hyperbolic-lcs`,i=ie(r,n.spatialContext);e(r,n.grid!=null,`grid must supply dimensions and an affine`);let a=g(n.grid),f=n.maximumIterations??64,p=oe(r,a,n.cellSizeMode,f);e(r,n.output!=null,`output must supply raster diagnostics, lines and status`);let m=h(n.output,[`eigenvalues`,`eigenvectors`,`conditionMask`,`validity`,`lines`,`status`]);e(r,m.lines!=null,`output.lines must supply positions, offsets and sourceFeatureRows`);let v=h(m.lines,[`positions`,`offsets`,`sourceFeatureRows`]);e(r,m.status!=null,`output.status must supply the ten scalar views`),o(r,m.status,q,e=>`output.status.${String(e)} is unsupported; accepted fields are ${q.join(`, `)}`);let y=h(m.status,q),b=Object.freeze({...m,lines:v,status:y}),x=n.ranking&&ge(r,n.ranking),S=Object.freeze({...n,spatialContext:i,grid:a,maximumIterations:f,output:b,...x?{ranking:x}:{}});u(S.seeds,[`float32x2`],`${r} seeds`);let C=S.seeds.length;l(r,`seeds length`,C,0,te),c(r,`seeds length * (4 * maximumIterations + 4) trace words`,C*(4*f+4),ne);let w=C>0?Math.max(1,Math.ceil(Math.log(C)/Math.log(Re))):0,T=C>0?2*w*ze+2*(w+Be):0;this.estimatedCommandNodeCount=Le+T+(x?37:0),d(r,this.estimatedCommandNodeCount);let E=[[`positions`,S.positions,`float32x2`,p],[`parameters`,S.parameters,`float32`,12],...S.validity?[[`validity`,S.validity,`uint32`,p]]:[]],D=[[`output.eigenvalues`,b.eigenvalues,`float32x2`,p],[`output.eigenvectors`,b.eigenvectors,`float32x4`,p],[`output.conditionMask`,b.conditionMask,`uint32`,p],[`output.validity`,b.validity,`uint32`,p],[`output.lines.positions`,v.positions,`float32x2`,void 0],[`output.lines.sourceFeatureRows`,v.sourceFeatureRows,`uint32`,void 0],[`output.lines.offsets`,v.offsets,`uint32`,void 0],...Fe.map(e=>[`output.status.${e}`,y[e],`uint32`,1]),...Ie.flatMap(e=>{let t=y[e];return t===void 0?[]:[[`output.status.${e}`,t,`uint32`,1]]})];for(let[e,t,n,i]of[...E,...D])u(t,[n],`${r} ${e}`),i!==void 0&&s(r,e,t,i);l(r,`output.lines.sourceFeatureRows length`,v.sourceFeatureRows.length,0,te),l(r,`output.lines.positions length`,v.positions.length,0,ne/2),s(r,`output.lines.offsets`,v.offsets,v.sourceFeatureRows.length+1);let O=x&&_e(r,x,C),k=[...E,...O?O.inputs:[]],A=[...D,...O?O.outputs:[]],j=x?Object.values(Oe(S,x)):[],M=[...Object.values(Ne(S)),...j].map(e=>({inputs:e.filter(e=>e.access===`read`).map(e=>e.view),outputs:e.filter(e=>e.access===`read_write`).map(e=>e.view)}));_(r,[S.seeds,...k.map(([,e])=>e)],A.map(([,e])=>e),M),this.views=[[`seeds`,S.seeds],...[...k,...A].map(([e,t])=>[e,t])],this.id=r,this.props=S}getCommandNodes(e){let{id:t,props:n}=this;a(t,e,this.views.map(([,e])=>e));for(let[n,r]of this.views)r.length>0&&i(e.device,t,n,4*m(r)+r.length*r.rowByteLength,`use a smaller packed view`);return i(e.device,t,`grid cell count (derivative scratch)`,n.grid.width*n.grid.height*20,`use a smaller grid`),i(e.device,t,`seeds and maximumIterations (trace scratch)`,n.seeds.length*(4*n.maximumIterations+4)*4,`use fewer seeds or a smaller maximumIterations`),n.ranking&&Ae(e,t,n.seeds.length),Pe(e,t,n)}},J=45,Y=37,X=1665,Z=.2,He=Z*J/2,Ue=Z*Y/2,Q={width:J,height:Y,affine:[Z,0,-4.5,0,-.2,Ue],pixelInterpretation:`area`},$=3.2,We=18,Ge=D({parameters:j,caption:`Synthetic flow map. Teal marks eligible cells and lines show traced candidates.`,createInputs({world:e}){let t=new Float32Array(2*X),n=new Float32Array(X),r=2*Math.PI/$;for(let e=0;e<X;e++){let i=Q.affine[2]+(.5+e%J)*Q.affine[0],a=Q.affine[5]+(.5+Math.floor(e/J))*Q.affine[4],o=(2.1+.12*a)*i+.65/r*Math.sin(r*i)+.045*a**2,s=.55*a;t.set([o,s],2*e),n[e]=Math.hypot(o-i,s-a)}return{endpoints:t,displacement:n,seeds:Float32Array.of(-3.2,0,0,0,$,0),world:e}},build(e,{endpoints:t,displacement:n,seeds:r}){let i=e.upload(`flow-endpoints`,`float32x2`,t),a=e.upload(`displacement`,`float32`,n),o=e.upload(`seeds`,`float32x2`,r),s=o.length,c=s*37,l=e.allocate(`parameters`,`float32`,12),u=e.allocate(`condition-mask`,`uint32`,X),d=e.allocate(`vertices`,`float32x2`,c),f=e.allocate(`line-offsets`,`uint32`,s+1),p=e.allocate(`count`,`uint32`,1),m=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new Ve({grid:Q,maximumIterations:We,positions:i.view,seeds:o.view,parameters:l.view,output:{eigenvalues:e.allocate(`eigenvalues`,`float32x2`,X).view,eigenvectors:e.allocate(`eigenvectors`,`float32x4`,X).view,conditionMask:u.view,validity:e.allocate(`condition-validity`,`uint32`,X).view,lines:{positions:d.view,offsets:f.view,sourceFeatureRows:e.allocate(`source-feature-rows`,`uint32`,s).view},status:{count:p.view,requiredCount:m(`required-count`),overflow:m(`overflow`),vertexCount:m(`vertex-count`),requiredVertexCount:m(`required-vertex-count`),iterationCount:m(`iteration-count`),converged:m(`converged`),iterationLimitReached:m(`iteration-limit-reached`),approximation:m(`approximation`),validity:m(`settings-validity`)}}})),{outputs:{motion:a,conditionMask:u,vertices:d,offsets:f,count:p},update:({normalGradientTolerance:e,stepLength:t})=>l.write(se({normalGradientTolerance:e,stepLength:t},Q))}},async afterRun({inputs:{world:e},outputs:t,upload:n}){let[[r],i,a]=await Promise.all([k(t.count),k(t.offsets),A(t.vertices)]);if(r===0)return null;let o=new Float32Array(4*(i[r]-r)),s=0;for(let t=0;t<r;t++)for(let n=i[t];n+1<i[t+1];n++)for(let t=0;t<2;t++){let r=2*(n+t);o[s++]=(.5+a[r]/(2*He))*e.width,o[s++]=(.5+a[r+1]/(2*Ue))*e.height}return n(`candidate-segments`,`float32x4`,o)},interaction:O(j,{kind:`pad`,hint:`adjust ridge tracing`,x:`normalGradientTolerance`,y:`stepLength`,decorate:({normalGradientTolerance:e,stepLength:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`stepLength ${t.toFixed(3)} · normalGradientTolerance ${e.toFixed(2)}`})}),draw:({outputs:e,extra:t,theme:n})=>[{layer:`raster`,context:!0,values:e.motion,columns:J,rows:Y,range:[0,8],smoothing:!0},{layer:`raster`,values:e.conditionMask,columns:J,rows:Y,range:[0,1],categories:[[0,0,0,0],[.02,.57,.51,.8]]},...t?[{layer:`lines`,segments:t,color:[...n.ink,1],radius:1.5}]:[]]});export{Ge as default};