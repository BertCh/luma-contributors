import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./raster-grid-004g_EJ0.js";import{N as n,_ as r,d as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as l,t as u}from"./segment-bvh-DZr3zTR3.js";import{n as d,t as f}from"./exact-orientation-wgsl-Dp1z44NC.js";import{p}from"./wgsl-common-BKrfDSni.js";import{t as m}from"./raster-fractional-inverse-wgsl-Dj03ZwD8.js";import{t as h}from"./pointcloud-norm-comparison-wgsl-DglO8EwC.js";import{t as g}from"./crs-identifier-Dtoa_xyB.js";import{t as _}from"./wkt-crs-BF9NujhX.js";import{b as v}from"./spatial-context-DmS4L1rK.js";import{d as y,n as b}from"./construction-snapshot-DoJVhTks.js";import{a as x,i as S}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as C,c as w,n as T,o as E,r as D}from"./gpu-delaunay-tessellation-J8bZnw0d.js";import{t as O}from"./segment-storage-validation--BHhSzUa.js";import{a as k}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{s as A}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as j}from"./define-run-CmSjKmXo.js";import{B as M,V as N}from"./pointer-overlay-BrluZLp7.js";import{n as ee}from"./pointcloud-display-run-DDueSZqC.js";import{yh as te}from"./entry-preview-BpX85BBF.js";var P={valid:0,invalidPoint:1,unsupportedTerrain:2,nonfinite:3,unsupportedGeoid:4,inputIncomplete:5,searchLimitReached:6,arithmeticLimitReached:7},F=`
${p}
fn finitePoint(position: vec3f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(position.z);
}`,I=`
fn canAddGroundHeights(first: f32, second: f32) -> bool {
  if (((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) != 0u) {
    return true;
  }
  let larger = max(abs(first), abs(second));
  let smaller = min(abs(first), abs(second));
  // If overflow is possible, larger is at least half the limit, so this subtraction is exact.
  return smaller <= bitcast<f32>(0x7f7fffffu) - larger;
}
`,L=`
fn readPosition(row: u32) -> vec3f {
  let word = positionsOffset + 3u * row;
  return vec3f(positions[word], positions[word + 1u], positions[word + 2u]);
}`,R=`
fn readGround(row: u32) -> vec3f {
  let word = groundPositionsOffset + 3u * row;
  return vec3f(groundPositions[word], groundPositions[word + 1u], groundPositions[word + 2u]);
}`,z=`
fn readTriangle(row: u32) -> vec3u {
  let word = trianglesOffset + 3u * row;
  return vec3u(triangles[word], triangles[word + 1u], triangles[word + 2u]);
}`,B=`
fn writeBounds(row: u32, minimum: vec2f, maximum: vec2f) {
  let word = 2u * row;
  minima[minimaOffset + word] = minimum.x;
  minima[minimaOffset + word + 1u] = minimum.y;
  maxima[maximaOffset + word] = maximum.x;
  maxima[maximaOffset + word + 1u] = maximum.y;
}
fn skipBounds(row: u32) {
  let limit = bitcast<f32>(0x7f7fffffu);
  writeBounds(row, vec2f(limit), vec2f(-limit));
}`;function V(e,t,n){let r=P,i=e===`nearest`,a=i?`popGroundNode(&deferred, &deferredCount)`:`nextBVHSubtree(cursor)`;return`
${F}
${I}
${L}
${R}
${e===`nearest`?h:`
${z}
${d}
${f}
${u}
`}
const MISSING_ROW: u32 = 0xffffffffu;
const LEAF_CAPACITY: u32 = ${t}u;
const MAXIMUM_NODE_VISITS: u32 = ${n}u;

struct GroundSample { height: f32, code: u32 }

fn writeSample(row: u32, result: GroundSample) {
  let word = samplesOffset + 2u * row;
  samples[word] = bitcast<u32>(result.height);
  samples[word + 1u] = result.code;
}

fn subtractGroundElevation(queryElevation: f32, groundElevation: f32) -> GroundSample {
  if (!canAddGroundHeights(queryElevation, -groundElevation)) {
    return GroundSample(0.0, ${r.arithmeticLimitReached}u);
  }
  return GroundSample(queryElevation - groundElevation, ${r.valid}u);
}

${i?`
// A depth-first walk defers at most one sibling per level of the complete heap.
const STACK_DEPTH: u32 = ${Math.max(1,Math.log2(t))}u;

fn popGroundNode(
  deferred: ptr<function, array<u32, STACK_DEPTH>>, deferredCount: ptr<function, u32>
) -> u32 {
  if (*deferredCount == 0u) { return 0u; }
  (*deferredCount) -= 1u;
  return (*deferred)[(*deferredCount)];
}

fn compareGroundDistances(point: vec2f, first: vec2f, second: vec2f) -> i32 {
  // At most 2^61 per coordinate gives differences <= 2^62 and squared XY norms <= 2^125.
  // Decide from the inputs so the fast arithmetic cannot overflow before the exact fallback.
  let magnitudeLimit = vec2u(0x5e000000u);
  let magnitudeMask = vec2u(0x7fffffffu);
  let largest = max(bitcast<vec2u>(point) & magnitudeMask,
    max(bitcast<vec2u>(first) & magnitudeMask, bitcast<vec2u>(second) & magnitudeMask));
  if (all(largest <= magnitudeLimit)) {
    let firstDifference = first - point;
    let secondDifference = second - point;
    let firstSquared = dot(firstDifference, firstDifference);
    let secondSquared = dot(secondDifference, secondDifference);
    if (pointCloudNormKeysSeparated(firstSquared, secondSquared)) {
      return select(-1, 1, firstSquared > secondSquared);
    }
  }
  let query = vec3f(point, 0.0);
  return comparePointCloudNorms(vec3f(first, 0.0), query, vec3f(second, 0.0), query);
}`:`
fn interpolateGroundTriangle(
  query: vec3f, first: vec3f, second: vec3f, third: vec3f
) -> GroundSample {
  let point = query.xy;
  // The tessellator publishes CCW triangles. Each weight is proportional to
  // the oriented area formed by the opposite edge and the query.
  let signs = vec3i(
    orientSign(second.xy, third.xy, point),
    orientSign(third.xy, first.xy, point),
    orientSign(first.xy, second.xy, point)
  );
  if (any(signs < vec3i(0))) { return GroundSample(0.0, ${r.unsupportedTerrain}u); }
  if (any(signs > vec3i(1))) { return GroundSample(0.0, ${r.nonfinite}u); }
  // An exact vertex hit needs no area magnitude, even for a very small triangle.
  if (signs.y == 0 && signs.z == 0) { return subtractGroundElevation(query.z, first.z); }
  if (signs.z == 0 && signs.x == 0) { return subtractGroundElevation(query.z, second.z); }
  if (signs.x == 0 && signs.y == 0) { return subtractGroundElevation(query.z, third.z); }
  var areas = vec3f(0.0);
  if (signs.x > 0) { areas.x = orientExactDeterminant(second.xy, third.xy, point); }
  if (signs.y > 0) { areas.y = orientExactDeterminant(third.xy, first.xy, point); }
  if (signs.z > 0) { areas.z = orientExactDeterminant(first.xy, second.xy, point); }
  if (!finitePoint(areas)) { return GroundSample(0.0, ${r.nonfinite}u); }
  let largest = max(areas.x, max(areas.y, areas.z));
  if (!(largest > 0.0)) { return GroundSample(0.0, ${r.nonfinite}u); }
  let scaled = areas / largest;
  let weights = scaled / (scaled.x + scaled.y + scaled.z);
  // Form each query-relative height before weighting. The small difference may be representable
  // even when rounding an interpolated absolute elevation would erase it.
  let elevations = vec3f(first.z, second.z, third.z);
  var relativeHeights = vec3f(0.0);
  for (var vertex = 0u; vertex < 3u; vertex++) {
    if (signs[vertex] == 0) { continue; }
    let relative = subtractGroundElevation(query.z, elevations[vertex]);
    // Leave headroom for up to three weighted components even when weights round upwards.
    if (relative.code != ${r.valid}u || abs(relative.height) > bitcast<f32>(0x7e800000u)) {
      return GroundSample(0.0, ${r.arithmeticLimitReached}u);
    }
    relativeHeights[vertex] = relative.height;
  }
  let height = dot(weights, relativeHeights);
  if (!isFiniteValue(height)) { return GroundSample(0.0, ${r.nonfinite}u); }
  return GroundSample(height, ${r.valid}u);
}`}

struct GroundBounds { minimum: vec2f, maximum: vec2f, valid: bool }

fn readGroundBounds(cursor: u32) -> GroundBounds {
  let word = 2u * (cursor - 1u);
  let lower = vec2f(nodeMinima[nodeMinimaOffset + word], nodeMinima[nodeMinimaOffset + word + 1u]);
  let upper = vec2f(nodeMaxima[nodeMaximaOffset + word], nodeMaxima[nodeMaximaOffset + word + 1u]);
  // A native BVH min/max may collapse a subnormal edge to zero. Widen that
  // edge conservatively; leaf evaluation still uses the original coordinates.
  let normalBits = vec2u(0x00800000u);
  let magnitudeMask = vec2u(0x7fffffffu);
  let minimum = select(lower, vec2f(-bitcast<f32>(0x00800000u)),
    (bitcast<vec2u>(lower) & magnitudeMask) < normalBits);
  let maximum = select(upper, vec2f(bitcast<f32>(0x00800000u)),
    (bitcast<vec2u>(upper) & magnitudeMask) < normalBits);
  return GroundBounds(minimum, maximum, all(lower <= upper));
}

${i?`
fn closestGroundBoxPoint(point: vec2f, bounds: GroundBounds) -> vec2f {
  // Select the original point when inside the box, preserving its subnormal bits.
  return select(select(point, bounds.minimum, point < bounds.minimum),
    bounds.maximum, point > bounds.maximum);
}`:``}

fn searchGround(query: vec3f) -> GroundSample {
  let point = query.xy;
  var cursor = 1u;
  ${i?`
  var deferred: array<u32, STACK_DEPTH>;
  var deferredCount = 0u;
  var bestRow = MISSING_ROW;
  var bestPoint = vec3f(0.0);`:`var failureCode = ${r.unsupportedTerrain}u;`}
  for (var visit = 0u; visit < MAXIMUM_NODE_VISITS && cursor != 0u; visit++) {
    let bounds = readGroundBounds(cursor);
    if (!bounds.valid) {
      cursor = ${a};
      continue;
    }
    ${i?`
    // Keep boxes at equal distance so a smaller source row can still win the tie.
    let closest = closestGroundBoxPoint(point, bounds);
    if (bestRow != MISSING_ROW &&
        compareGroundDistances(point, closest, bestPoint.xy) > 0) {
      cursor = ${a};
      continue;
    }`:`
    if (any(point < bounds.minimum) || any(point > bounds.maximum)) {
      cursor = ${a};
      continue;
    }`}
    if (cursor < LEAF_CAPACITY) {
      ${i?`
      let left = cursor * 2u;
      let right = left + 1u;
      let leftBounds = readGroundBounds(left);
      let rightBounds = readGroundBounds(right);
      if (!leftBounds.valid) { cursor = right; continue; }
      if (!rightBounds.valid) { cursor = left; continue; }
      let leftFirst = compareGroundDistances(
        point, closestGroundBoxPoint(point, leftBounds), closestGroundBoxPoint(point, rightBounds)
      ) <= 0;
      deferred[deferredCount] = select(left, right, leftFirst);
      deferredCount++;
      cursor = select(right, left, leftFirst);`:`cursor *= 2u;`}
      continue;
    }
    let row = leafIds[leafIdsOffset + cursor - LEAF_CAPACITY];
    cursor = ${a};
    if (row == MISSING_ROW) { continue; }
    ${e===`nearest`?`
    let candidate = readGround(row);
    var comparison = -1;
    if (bestRow != MISSING_ROW) {
      comparison = compareGroundDistances(point, candidate.xy, bestPoint.xy);
    }
    if (comparison < 0 || (comparison == 0 && row < bestRow)) {
      bestRow = row;
      bestPoint = candidate;
    }`:`
    let triangle = readTriangle(row);
    let result = interpolateGroundTriangle(
      query, readGround(triangle.x), readGround(triangle.y), readGround(triangle.z)
    );
    if (result.code == ${r.valid}u) { return result; }
    failureCode = max(failureCode, result.code);`}
  }
  if (cursor != 0u) { return GroundSample(0.0, ${r.searchLimitReached}u); }
  ${i?`if (bestRow != MISSING_ROW) { return subtractGroundElevation(query.z, bestPoint.z); }
  return GroundSample(0.0, ${r.unsupportedTerrain}u);`:`return GroundSample(0.0, failureCode);`}
}`}function H(e,t,n,r){let i=P;return`
${p}
${I}
${m}

struct GeoidSample { undulation: f32, code: u32 }

fn readGeoidParameter(word: u32) -> f32 {
  return params[paramsOffset + word];
}

fn isFiniteGeoidPoint(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y);
}

fn sampleGeoid(point: vec2f) -> GeoidSample {
  let missing = GeoidSample(0.0, ${i.unsupportedGeoid}u);
  let rangeLimit = GeoidSample(0.0, ${i.arithmeticLimitReached}u);
  if (!isFiniteGeoidPoint(point)) { return missing; }
  let origin = vec2f(readGeoidParameter(0u), readGeoidParameter(1u));
  let delta = point - origin;
  let inverseColumn = vec2f(readGeoidParameter(6u), readGeoidParameter(7u));
  let inverseRow = vec2f(readGeoidParameter(8u), readGeoidParameter(9u));
  let center = vec2f(${n.toFixed(1)});
  let approximate = vec2f(dot(delta, inverseColumn), dot(delta, inverseRow)) - center;
  if (!isFiniteGeoidPoint(approximate)) { return missing; }
  let last = vec2f(${e-1}.0, ${t-1}.0);
  let anchor = clamp(round(approximate), vec2f(0.0), last);
  let anchorCenter = anchor + center;
  let columnAxis = vec2f(readGeoidParameter(2u), readGeoidParameter(4u));
  let rowAxis = vec2f(readGeoidParameter(3u), readGeoidParameter(5u));

  // The rounded inverse only selects an anchor. Recalculate the displacement from its
  // forward-affine location, then solve it with the packed forward axes. Keep the displacement
  // separate from the integer anchor so a tiny offset at the outer sample cannot round away.
  let residual = fma(vec2f(-anchorCenter.x), columnAxis,
    fma(vec2f(-anchorCenter.y), rowAxis, delta));
  let determinant = fractionalProductDifference(columnAxis.x, rowAxis.y, columnAxis.y, rowAxis.x);
  let displacement = vec2f(
    fractionalDivide(
      fractionalProductDifference(residual.x, rowAxis.y, residual.y, rowAxis.x), determinant),
    fractionalDivide(
      fractionalProductDifference(columnAxis.x, residual.y, columnAxis.y, residual.x), determinant)
  );
  if (!isFiniteGeoidPoint(displacement) ||
      any(displacement < -anchor) || any(displacement > last - anchor)) { return missing; }

  let integral = floor(displacement);
  let lower = vec2i(anchor) + vec2i(integral);
  let upperWeight = displacement - integral;
  let lowerWeight = (integral + vec2f(1.0)) - displacement;
  let noData = readGeoidParameter(12u);
  var undulation = 0.0;
  for (var vertical = 0; vertical < 2; vertical++) {
    let rowWeight = select(lowerWeight.y, upperWeight.y, vertical != 0);
    if (!(rowWeight > 0.0)) { continue; }
    for (var horizontal = 0; horizontal < 2; horizontal++) {
      let columnWeight = select(lowerWeight.x, upperWeight.x, horizontal != 0);
      if (!(columnWeight > 0.0)) { continue; }
      let cell = lower + vec2i(horizontal, vertical);
      if (any(cell < vec2i(0)) || any(cell > vec2i(last))) { return missing; }
      let cellIndex = u32(cell.y * ${e} + cell.x);
      let sampleValue = raster[rasterOffset + cellIndex];
      if (!isFiniteValue(sampleValue) || (isFiniteValue(noData) && sampleValue == noData)
          ${r?`|| validity[validityOffset + cellIndex] == 0u`:``}) { return missing; }
      let weighted = (rowWeight * columnWeight) * sampleValue;
      if (!canAddGroundHeights(undulation, weighted)) { return rangeLimit; }
      undulation += weighted;
    }
  }

  let scale = readGeoidParameter(10u);
  let offset = readGeoidParameter(11u);
  if (!isFiniteValue(scale) || !isFiniteValue(offset)) { return rangeLimit; }
  if (abs(scale) > 1.0 && abs(undulation) > bitcast<f32>(0x7f000000u) / abs(scale)) {
    return rangeLimit;
  }
  let scaled = undulation * scale;
  if (!canAddGroundHeights(scaled, offset)) { return rangeLimit; }
  return GeoidSample(scaled + offset, ${i.valid}u);
}
`}var U=`GPUPointCloudGroundHeight`,W=P;function G(e,t,n,r,i){let a=[],{positions:o,groundPositions:s,mask:c,geoid:u}=n,{length:d,leafCapacity:f,maximumNodeVisits:p}=i,m=n.method===`delaunay`,h=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read`}),g=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read_write`}),_,v;if(d>0){let i=c?[h(`groundMask`,c,`u32`)]:[],u=`!finitePoint(ground)${c?` || groundMask[groundMaskOffset + index] == 0u`:``}`;if(m){let n=y(e,`${t}-sites`,`float32x2`,s.length),o=y(e,`${t}-site-groups`,`uint32`,s.length);a.push(A(e,{id:`${t}-sites`,operation:U,variant:`delaunay-sites`,bindings:[h(`groundPositions`,s),...i,g(`sites`,n),g(`siteGroups`,o,`u32`)],invocationCount:s.length,declarations:F+R,body:`let ground = readGround(index);
  let eligible = !(${u});
  let location = select(vec2f(0.0), ground.xy, eligible);
  sites[sitesOffset + 2u * index] = location.x;
  sites[sitesOffset + 2u * index + 1u] = location.y;
  siteGroups[siteGroupsOffset + index] = select(0xffffffffu, 0u, eligible);`}));let c=n=>y(e,`${t}-${n}`,`uint32`,1);_={triangles:y(e,`${t}-triangles`,`uint32x3`,d),count:c(`triangle-count`),overflow:c(`triangle-overflow`),groupConverged:c(`triangle-group-converged`)},a.push(...new T({id:`${t}-delaunay`,spatialContext:r,positions:n,groups:{ids:o,count:1},output:{triangles:_.triangles,status:{count:_.count,requiredCount:c(`required-triangle-count`),overflow:_.overflow},groups:{triangleCounts:c(`group-triangle-count`),status:{converged:_.groupConverged}}}}).getCommandNodes(e))}let b=y(e,`${t}-bounds-minima`,`float32x2`,d),x=y(e,`${t}-bounds-maxima`,`float32x2`,d);a.push(A(e,{id:`${t}-bounds`,operation:U,variant:_?`triangle-bounds`:`point-bounds`,bindings:[h(`groundPositions`,s),..._?[h(`triangles`,_.triangles,`u32`),h(`triangleCount`,_.count,`u32`),h(`triangleOverflow`,_.overflow,`u32`),h(`groupConverged`,_.groupConverged,`u32`)]:i,g(`minima`,b),g(`maxima`,x)],invocationCount:d,declarations:F+R+B+(_?z:``),body:_?`if (index >= triangleCount[triangleCountOffset] ||
      triangleOverflow[triangleOverflowOffset] != 0u ||
      groupConverged[groupConvergedOffset] != 1u) {
    skipBounds(index);
    return;
  }
  let triangle = readTriangle(index);
  let first = readGround(triangle.x).xy;
  let second = readGround(triangle.y).xy;
  let third = readGround(triangle.z).xy;
  writeBounds(index, min(first, min(second, third)), max(first, max(second, third)));`:`let ground = readGround(index);
  if (${u}) { skipBounds(index); return; }
  writeBounds(index, ground.xy, ground.xy);`}));let S=l(e,{id:t,operation:U,minima:b,maxima:x,leafCapacity:f,spatialSort:!0}),{bvh:C}=S;a.push(...S.nodes),v=y(e,`${t}-ground-samples`,`uint32x2`,o.length),a.push(A(e,{id:`${t}-search`,operation:U,variant:n.method,bindings:[h(`positions`,o),h(`groundPositions`,s),h(`nodeMinima`,C.nodeMinima),h(`nodeMaxima`,C.nodeMaxima),h(`leafIds`,C.leafIds,`u32`),..._?[h(`triangles`,_.triangles,`u32`)]:[],g(`samples`,v,`u32`)],invocationCount:o.length,declarations:V(n.method,f,p),body:`let point = readPosition(index);
  if (!finitePoint(point)) {
    writeSample(index, GroundSample(0.0, ${W.invalidPoint}u));
    return;
  }
  writeSample(index, searchGround(point));`}))}let b=u&&v?K(e,t,o,u):void 0;return b&&a.push(b.node),a.push(A(e,{id:`${t}-publish`,operation:U,variant:`publish`,bindings:[h(`positions`,o),...v?[h(`samples`,v,`u32`)]:[],...b?[h(`shifts`,b.values,`u32`)]:[],..._?[h(`triangleOverflow`,_.overflow,`u32`),h(`groupConverged`,_.groupConverged,`u32`)]:[],g(`heights`,n.output.heights),g(`validity`,n.output.validity,`u32`),g(`pointStatus`,n.output.pointStatus,`u32`)],invocationCount:o.length,declarations:`${F}
${L}
${b?I:``}
fn publish(row: u32, height: f32, code: u32) {
  heights[heightsOffset + row] = height;
  validity[validityOffset + row] = u32(code == ${W.valid}u);
  pointStatus[pointStatusOffset + row] = code;
}`,body:`let position = readPosition(index);
  if (!finitePoint(position)) { publish(index, 0.0, ${W.invalidPoint}u); return; }
  ${_?`if (triangleOverflow[triangleOverflowOffset] != 0u ||
      groupConverged[groupConvergedOffset] != 1u) {
    publish(index, 0.0, ${W.inputIncomplete}u); return;
  }`:``}
  ${v?`let word = samplesOffset + 2u * index;
  let code = samples[word + 1u];
  if (code != ${W.valid}u) { publish(index, 0.0, code); return; }
  var height = bitcast<f32>(samples[word]);
  ${b?`let shiftWord = shiftsOffset + 2u * index;
  let shiftCode = shifts[shiftWord + 1u];
  if (shiftCode != ${W.valid}u) { publish(index, 0.0, shiftCode); return; }
  let signedCorrection = ${u?.direction===`ellipsoidal-to-orthometric`?`-`:``}bitcast<f32>(shifts[shiftWord]);
  if (!canAddGroundHeights(height, signedCorrection)) {
    publish(index, 0.0, ${W.arithmeticLimitReached}u); return;
  }
  height += signedCorrection;`:``}
  if (!isFiniteValue(height)) { publish(index, 0.0, ${W.nonfinite}u); return; }
  publish(index, height, ${W.valid}u);`:`publish(index, 0.0, ${W.unsupportedTerrain}u);`}`})),a}function K(e,t,n,r){let{band:i,grid:a,parameters:o}=r,s=y(e,`${t}-geoid-undulations`,`uint32x2`,n.length),c=[{name:`positions`,view:r.positions??n,type:`f32`,access:`read`},{name:`raster`,view:i.storage.values,type:`f32`,access:`read`},{name:`params`,view:o,type:`f32`,access:`read`},{name:`shifts`,view:s,type:`u32`,access:`read_write`}];i.validity&&c.push({name:`validity`,view:i.validity,type:`u32`,access:`read`});let l=a.pixelInterpretation===`area`?.5:0,u=r.positions?2:3;return{values:s,node:A(e,{id:`${t}-geoid`,operation:U,variant:`geoid-bilinear`,bindings:c,invocationCount:n.length,declarations:H(a.width,a.height,l,!!i.validity),body:`let word = positionsOffset + ${u}u * index;
  let point = vec2f(positions[word], positions[word + 1u]);
  let result = sampleGeoid(point);
  let shiftWord = shiftsOffset + 2u * index;
  shifts[shiftWord] = bitcast<u32>(result.undulation);
  shifts[shiftWord + 1u] = result.code;`})}}var ne=`gpu-pointcloud-ground-height`,q=1<<23;function J(e,t){return r(e,`geoid.grid.width`,t.width,1,q),r(e,`geoid.grid.height`,t.height,1,q),r(e,`geoid.grid cell count`,t.width*t.height,1,2147483647),t.width*t.height}function re(e,t,n){let r=ne;return J(r,e),Y(r,e,t,n)}function Y(n,r,i,a={}){let{scale:o=1,offset:s=0,noDataValue:l}=a;c(n,`geoid.band.scale`,o),c(n,`geoid.band.offset`,s),l!==void 0&&c(n,`geoid.band.noDataValue`,l);let{parameterValues:u}=t(`${n} geoid`,{grid:r,localOrigin:i}),[d,f,p,m,h,g]=u,_=p*g-m*h,v=Float32Array.of(d,f,p,m,h,g,g/_,-m/_,-h/_,p/_,o,s,l??NaN),y=v[6]*v[9]-v[7]*v[8];return e(n,v.subarray(6,10).every(Number.isFinite)&&y!==0,`geoid.grid.affine must have a finite invertible float32 inverse`),v}var ie=1<<20,ae=C,oe=1431655743,se=256,ce=9,le=class{id;spatialContext;estimatedCommandNodeCount;props;indexPlan;constructor(t){let c=b(t,[`id`,`spatialContext`,`positions`,`groundPositions`,`mask`,`method`,`maximumNodeVisits`,`geoid`,`output`]);this.id=c.id??`gpu-pointcloud-ground-height`;let{id:l}=this;e(l,!!c.output,`output must provide three packed views`);let u=b(c.output,[`heights`,`validity`,`pointStatus`]),d=c.geoid?ue(l,c.geoid):void 0,f=Object.freeze({...c,output:u,geoid:d});this.props=f,this.spatialContext=v(l,f.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(l,f.method===`nearest`||f.method===`delaunay`,`method must be nearest or delaunay`),a(f.positions,[`float32x3`],`${l} positions`),a(f.groundPositions,[`float32x3`],`${l} groundPositions`),r(l,`positions row count`,f.positions.length,0,oe);let p=f.method===`nearest`?ie:ae,m=f.groundPositions.length;r(l,`groundPositions row count`,m,0,p),f.mask&&(a(f.mask,[`uint32`],`${l} mask`),n(l,`mask`,f.mask,m)),d?.positions?(a(d.positions,[`float32x2`],`${l} geoid.positions`),n(l,`geoid.positions`,d.positions,f.positions.length)):d&&de(l,this.spatialContext.frame?.crs,d.grid.coordinateReferenceSystem);for(let[e,t,r]of[[`output.heights`,u.heights,`float32`],[`output.validity`,u.validity,`uint32`],[`output.pointStatus`,u.pointStatus,`uint32`]])n(l,e,t,f.positions.length),a(t,[r],`${l} ${e}`);let h=this.getOutputViews();S(l,h),s(l,h,this.getInputViews());let g=f.method===`delaunay`,_=g?D(m):m,y=i(Math.max(1,_)),x=Math.log2(y),C=2*y-1,w=f.maximumNodeVisits??Math.min(C,4096);r(l,`maximumNodeVisits`,w,1,C),this.indexPlan=Object.freeze({length:_,leafCapacity:y,maximumNodeVisits:w}),this.estimatedCommandNodeCount=f.positions.length===0?0:1,f.positions.length>0&&_>0&&(this.estimatedCommandNodeCount+=se+x+2+Number(!!d),g&&(this.estimatedCommandNodeCount+=513+ce*E(m,1))),o(l,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,indexPlan:r}=this;if(x(e,t,{...this.getInputViews(),...this.getOutputViews()}),!n.positions.length)return[];if(r.length>0){let i=n.method===`delaunay`;k(e,t,{"ground bounds":r.length*8,"ground samples":n.positions.length*8,...n.geoid?{"geoid undulations and codes":n.positions.length*8}:{},...i?{"Delaunay sites":n.groundPositions.length*8,"Delaunay triangles":r.length*12}:{}}),O(e,t,r.length,r.leafCapacity),i&&w(e.device,t,n.groundPositions.length,1)}return G(e,t,n,this.spatialContext,r)}getInputViews(){let{positions:e,groundPositions:t,mask:n,geoid:r}=this.props;return{positions:e,groundPositions:t,mask:n,"geoid.band.storage.values":r?.band.storage.values,"geoid.band.validity":r?.band.validity,"geoid.positions":r?.positions,"geoid.parameters":r?.parameters}}getOutputViews(){let{heights:e,validity:t,pointStatus:n}=this.props.output;return{"output.heights":e,"output.validity":t,"output.pointStatus":n}}};function ue(t,r){let i=b(r,[`grid`,`band`,`parameters`,`positions`,`direction`]);e(t,i.direction===`ellipsoidal-to-orthometric`||i.direction===`orthometric-to-ellipsoidal`,`geoid.direction must be ellipsoidal-to-orthometric or orthometric-to-ellipsoidal`),e(t,!!i.grid,`geoid.grid must be a raster grid`);let o=b(i.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`]);e(t,Array.isArray(o.affine)&&o.affine.length===6,`geoid.grid.affine must contain six finite values`);let[s,c,l,u,d,f]=o.affine,p=Object.freeze({...o,affine:Object.freeze([s,c,l,u,d,f]),coordinateReferenceSystem:o.coordinateReferenceSystem&&b(o.coordinateReferenceSystem,[`authority`,`wellKnownText`,`projectionJson`])}),m=J(t,p);e(t,!!i.band,`geoid.band must be a float32 buffer raster band`);let h=b(i.band,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(t,!!h.storage,`geoid.band must be a float32 buffer raster band`);let g=b(h.storage,[`kind`,`values`]);e(t,h.format===`float32`&&g.kind===`buffer`,`geoid.band must be a float32 buffer raster band`);let _=Object.freeze({...h,storage:g});return a(_.storage.values,[`float32`],`${t} geoid.band.storage.values`),n(t,`geoid.band.storage.values`,_.storage.values,m),_.validity&&(a(_.validity,[`uint32`],`${t} geoid.band.validity`),n(t,`geoid.band.validity`,_.validity,m)),Y(t,p,[l,f],_),a(i.parameters,[`float32`],`${t} geoid.parameters`),n(t,`geoid.parameters`,i.parameters,13),Object.freeze({...i,band:_,grid:p})}function de(t,n,r){if(n===void 0||r===void 0)return;let i=g(n),{authority:a,wellKnownText:o,projectionJson:s}=r,c=s?.id,l;if(o!==void 0)try{l=_(o).root.values.find(e=>e.type===`node`&&(e.keyword===`ID`||e.keyword===`AUTHORITY`))}catch{e(t,!1,`geoid.grid.coordinateReferenceSystem.wellKnownText must be valid WKT when geoid.positions is omitted`)}let[u,d]=l?.type===`node`?l.values:[],f=[a,c&&typeof c==`object`&&`authority`in c&&`code`in c?X(c.authority,c.code):void 0,X(u?.type===`string`?u.value:void 0,d?.type===`string`||d?.type===`number`?d.value:void 0)];for(let r of f)e(t,r===void 0||g(r)===i,`geoid.grid.coordinateReferenceSystem (${r}) must match spatialContext.frame.crs (${n}) when geoid.positions is omitted`)}function X(e,t){return typeof e==`string`&&(typeof t==`string`||typeof t==`number`)?`${e}:${t}`:void 0}var Z=64,Q=48,$=3072,fe=j({parameters:te,caption:`Height in metres over scattered ground sites, with an illustrative geoid grid.`,createInputs:({world:e,random:t})=>{let n=[0,0,e.width,e.height],r=new Float32Array($*3);for(let e=0;e<$;e++){let[t,i]=N(Z,Q,n,e%Z,Math.floor(e/Z));r.set([t,i,30],e*3)}let i=[[.06,.08],[.94,.08],[.94,.92],[.06,.92]];for(let e=0;e<18;e++)i.push([.1+.8*t(),.12+.76*t()]);let a=Float32Array.from(i.flatMap(([t,n])=>[t*e.width,n*e.height]));return{bounds:n,positions:r,groundXY:a,groundXYZ:Float32Array.from(i.flatMap(([e,t],n)=>[a[n*2],a[n*2+1],19+19*Math.exp(-18*((e-.64)**2+(t-.58)**2))+5*e-5*t])),geoidGrid:{width:2,height:2,affine:[e.width,0,0,0,-e.height,e.height],pixelInterpretation:`point`}}},build(e,t,n){let r=e.upload(`ground-sites`,`float32x2`,t.groundXY),i=e.allocate(`heights`,`float32`,$),a=e.allocate(`point-status`,`uint32`,$),o=n[`geoid.direction`];return e.graph.add(new le({positions:e.upload(`query-positions`,`float32x3`,t.positions).view,groundPositions:e.upload(`ground-positions`,`float32x3`,t.groundXYZ).view,method:n.method===0?`nearest`:`delaunay`,geoid:o===0?void 0:{direction:o===1?`ellipsoidal-to-orthometric`:`orthometric-to-ellipsoidal`,grid:t.geoidGrid,parameters:e.upload(`geoid-parameters`,`float32`,re(t.geoidGrid)).view,band:{id:`undulation`,format:`float32`,storage:{kind:`buffer`,values:e.upload(`undulation`,`float32`,Float32Array.of(2,7,4,5)).view}}},output:{heights:i.view,validity:e.allocate(`validity`,`uint32`,$).view,pointStatus:a.view}})),{outputs:{sites:r,heights:i,pointStatus:a,display:ee(e,`supported-heights`,i,a,$)}}},rebuildOn:[`method`,`geoid.direction`],interaction:{kind:`probe`,hint:`probe signed height`,rest:[.52,.45],resolve(e,{inputs:t,outputs:n,peek:r}){let i=M(Z,Q,t.bounds,e.x,e.y),a=r(n.heights)?.[i.index],o=r(n.pointStatus)?.[i.index],s=`Height pending`;return o===P.valid&&a!==void 0?s=`Height ${a.toFixed(2)} m`:o===P.unsupportedTerrain?s=`Outside the ground hull`:o!==void 0&&(s=`Height unavailable · status ${o}`),{glyphs:[{shape:`crosshair`,at:N(Z,Q,t.bounds,i.column,i.row)}],readout:s}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.sites,radius:2.8},{layer:`raster`,values:e.display,columns:Z,rows:Q,ramp:`diverging`,range:[-16,16],alpha:.83}]});export{fe as default};