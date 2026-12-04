import{i as e,n as t,r as n,t as r}from"./depth-camera-limits-kf2_IxWm.js";import{r as i}from"./analysis-validation-error-CvcPbFHS.js";import{l as a}from"./raster-grid-004g_EJ0.js";import{M as o,N as s,O as c,_ as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{R as m}from"./dist-DkmyNt-b.js";import{d as h,n as g}from"./construction-snapshot-DoJVhTks.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{t as v}from"./gpu-raster-DyQ7IG51.js";import{b as y}from"./spatial-context-DmS4L1rK.js";import{i as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as C,i as w}from"./raster-band-utils-CSuUYOxG.js";import{r as T}from"./terrain-binding-preflight-BtK0W7sy.js";import{n as E,t as D}from"./philox-random-CF1QEW4n.js";import{l as O,p as k,r as A}from"./wgsl-common-BKrfDSni.js";import{t as j}from"./raster-band-CkYV6eRc.js";import{t as M}from"./gpu-raster-grid-Czdi1kaA.js";import{n as N}from"./define-run-CmSjKmXo.js";import{B as ee,V as P}from"./pointer-overlay-BrluZLp7.js";import{v as F}from"./entry-preview-BpX85BBF.js";var I=`virtual-depth-camera`,L=32768,te=2**24,R=8192,z=2**22,B=4096,V=2**20,H=1e6,U=8*2**-23,W=2**-126,G=.125,K=32768,q=1e-4,J={seed:0,focalLength:1,principalPoint:3,gridPosition:5,forward:8,right:11,inverseColumn:14,inverseRow:16,minimumDepth:18,maximumDepth:19,depthSigmaIntercept:20,depthSigmaSlope:21,depthResolution:22,incidenceDropout:23};function Y(e,t){i(e,typeof t==`object`&&!!t,`grid must specify raster dimensions and affine`),l(e,`grid.width`,t.width,2,L),l(e,`grid.height`,t.height,2,L),c(e,`grid.width * grid.height`,t.width*t.height,te),i(e,t.affine?.length===6,`grid.affine must contain six finite values`);let{parameterValues:n}=a(e,{grid:t,localOrigin:[t.affine[2],t.affine[5]]}),r=n[2],o=n[3],s=n[4],u=n[5],d=r*u-o*s,f=[u/d,-o/d],m=[-s/d,r/d];for(let t of[...f,...m])p(e,`grid.affine inverse coefficient`,t,-1e6,H);let h=Math.fround(Math.fround(f[0])*Math.fround(m[1])),g=Math.fround(Math.fround(f[1])*Math.fround(m[0])),_=Math.abs(h)+Math.abs(g),v=Math.fround(h-g);return i(e,Math.abs(v)>_*U&&Math.abs(v)>=W,`grid.affine inverse must have a normal float32 determinant greater than eight float32 epsilons times the sum of the product magnitudes`),{inverseColumn:f,inverseRow:m}}function X(e,t){i(I,t?.length===3&&t.every(Number.isFinite),`${e} must contain three finite coordinates`);let n=Math.max(...t.map(Math.abs));i(I,n>0,`${e} must have nonzero length`);let[r,a,o]=t,s=Math.hypot(r/n,a/n,o/n);return[r/n/s,a/n/s,o/n/s]}function ne(e){let{grid:a,focalLength:o,principalPoint:s,cameraPosition:c,cameraForward:u,cameraUp:d,minimumDepth:f=t,maximumDepth:m,depthSigmaIntercept:h=0,depthSigmaSlope:g=0,depthResolution:_=0,incidenceDropout:v=0,seed:y=0}=e,b=I,{inverseColumn:x,inverseRow:S}=Y(b,a);i(b,o?.length===2,`focalLength must contain two pixel values`),i(b,s?.length===2,`principalPoint must contain two pixel values`);for(let e of[0,1])p(b,`focalLength[${e}]`,o[e],G,K),p(b,`principalPoint[${e}]`,s[e],-32768,K);i(b,c?.length===3&&c.every(Number.isFinite),`cameraPosition must contain three finite coordinates`);let C=a.pixelInterpretation===`area`?.5:0,w=c[0]-a.affine[2],T=c[1]-a.affine[5],E=[x[0]*w+x[1]*T-C,S[0]*w+S[1]*T-C,c[2]];p(b,`cameraPosition column`,E[0],-V,V),p(b,`cameraPosition row`,E[1],-V,V),p(b,`cameraPosition height`,E[2],-r,r);let D=X(`cameraForward`,u),O=X(`cameraUp`,d),k=[D[1]*O[2]-D[2]*O[1],D[2]*O[0]-D[0]*O[2],D[0]*O[1]-D[1]*O[0]],A=Math.hypot(...k);i(b,A>=q,`cameraUp must form a sine of at least ${q} with cameraForward`),p(b,`minimumDepth`,f,t,r),p(b,`maximumDepth`,m,t,r),i(b,Math.fround(m)>Math.fround(f),`maximumDepth must exceed minimumDepth in float32`),p(b,`depthSigmaIntercept`,h,0,r),p(b,`depthSigmaSlope`,g,0,1),p(b,`depthResolution`,_,0,r),i(b,_===0||Math.fround(_)>=n,`depthResolution must be zero or at least ${n}`),p(b,`incidenceDropout`,v,0,1),l(b,`seed`,y,0);let j=J,M=new Float32Array(24);M.set(o,j.focalLength),M.set(s,j.principalPoint),M.set(E,j.gridPosition),M.set(D,j.forward),M.set(k.map(e=>e/A),j.right),M.set(x,j.inverseColumn),M.set(S,j.inverseRow),M[j.minimumDepth]=f,M[j.maximumDepth]=m,M[j.depthSigmaIntercept]=h,M[j.depthSigmaSlope]=g,M[j.depthResolution]=_,M[j.incidenceDropout]=v;let N=new Uint32Array(M.buffer);return N[j.seed]=y,N}var re=D.splatSimulateLiDAR.id,ie=`
${A}
${k}
const MAXIMUM_HEIGHT: f32 = ${S(r)};
`;function ae(e){return`
  let elevation = elevationValues[elevationValuesOffset + index];
  var height = elevation;
  var usable = elevationValidity[elevationValidityOffset + index] != 0u &&
    isFiniteValue(elevation) && abs(elevation) <= MAXIMUM_HEIGHT;
  ${e?`
    let building = buildingValues[buildingValuesOffset + index];
    usable = usable && buildingValidity[buildingValidityOffset + index] != 0u &&
      isFiniteValue(building) && building >= 0.0 && building <= MAXIMUM_HEIGHT;
    if (usable) { height += building; }
  `:``}
  surfaceHeights[surfaceHeightsOffset + index] =
    select(getNaN(), height, usable && abs(height) <= MAXIMUM_HEIGHT);
`}function oe(i,a,o,s){let c=J;return`
${A}
${k}
${O}
${E}
const GRID_WIDTH: u32 = ${i}u;
const GRID_HEIGHT: u32 = ${a}u;
const IMAGE_WIDTH: u32 = ${o}u;
const MAXIMUM_ITERATIONS: u32 = ${s}u;
const MINIMUM_DEPTH: f32 = ${S(t)};
const MAXIMUM_DEPTH: f32 = ${S(r)};
const OUTSIDE_DEPTH: f32 = 2.0 * MAXIMUM_DEPTH;
const MAXIMUM_GRID_ORIGIN: f32 = ${S(V)};
const MAXIMUM_INVERSE_AXIS: f32 = ${S(H)};
const MAXIMUM_INTRINSIC: f32 = ${S(K)};
const MINIMUM_FOCAL_LENGTH: f32 = ${S(G)};
const MINIMUM_DEPTH_RESOLUTION: f32 = ${S(n)};
const INVERSE_DETERMINANT_RELATIVE_FLOOR: f32 = ${S(U)};
const MINIMUM_NORMAL_FLOAT32: f32 = ${S(W)};
const INVALID_PARAMETERS: u32 = 0x80000000u;
const ITERATION_LIMIT_REACHED: u32 = 0x40000000u;

struct Camera {
  focalLength: vec2f,
  principalPoint: vec2f,
  origin: vec3f,
  forward: vec3f,
  right: vec3f,
  inverseColumn: vec2f,
  inverseRow: vec2f,
  minimumDepth: f32,
  maximumDepth: f32,
  depthSigmaIntercept: f32,
  depthSigmaSlope: f32,
  depthResolution: f32,
  incidenceDropout: f32,
}

struct SurfaceHit {
  depth: f32,
  gradient: vec2f,
}

struct CellFacets {
  anchorHeight: f32,
  columnFacetGradient: vec2f,
  rowFacetGradient: vec2f,
  validity: u32,
}

struct RayTrace {
  hit: SurfaceHit,
  evidence: u32,
}

fn readParameter(wordIndex: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + wordIndex]);
}

fn readPair(wordIndex: u32) -> vec2f {
  return vec2f(readParameter(wordIndex), readParameter(wordIndex + 1u));
}

fn readTriple(wordIndex: u32) -> vec3f {
  return vec3f(readPair(wordIndex), readParameter(wordIndex + 2u));
}

fn readCamera() -> Camera {
  return Camera(
    readPair(${c.focalLength}u), readPair(${c.principalPoint}u), readTriple(${c.gridPosition}u),
    readTriple(${c.forward}u), readTriple(${c.right}u),
    readPair(${c.inverseColumn}u), readPair(${c.inverseRow}u),
    readParameter(${c.minimumDepth}u), readParameter(${c.maximumDepth}u),
    readParameter(${c.depthSigmaIntercept}u), readParameter(${c.depthSigmaSlope}u),
    readParameter(${c.depthResolution}u), readParameter(${c.incidenceDropout}u)
  );
}

fn isCameraUsable(camera: Camera) -> bool {
  // The constructor checks the view's shape. Its bytes may be rewritten before every submission.
  for (var wordIndex = 1u; wordIndex <= ${c.incidenceDropout}u; wordIndex++) {
    if (!isFiniteValue(readParameter(wordIndex))) { return false; }
  }
  if (any(abs(camera.inverseColumn) > vec2f(MAXIMUM_INVERSE_AXIS)) ||
      any(abs(camera.inverseRow) > vec2f(MAXIMUM_INVERSE_AXIS)) ||
      any(abs(camera.forward) > vec3f(1.001)) || any(abs(camera.right) > vec3f(1.001))) {
    return false;
  }
  let mainProduct = camera.inverseColumn.x * camera.inverseRow.y;
  let crossProduct = camera.inverseColumn.y * camera.inverseRow.x;
  let inverseDeterminant = abs(mainProduct - crossProduct);
  let productMagnitude = abs(mainProduct) + abs(crossProduct);
  // Only zero encodings disable quantisation, including on devices that flush subnormals.
  let resolutionMagnitude = parameters[parametersOffset + ${c.depthResolution}u] & 0x7fffffffu;
  return all(camera.focalLength >= vec2f(MINIMUM_FOCAL_LENGTH)) &&
    all(camera.focalLength <= vec2f(MAXIMUM_INTRINSIC)) &&
    all(abs(camera.principalPoint) <= vec2f(MAXIMUM_INTRINSIC)) &&
    all(abs(camera.origin.xy) <= vec2f(MAXIMUM_GRID_ORIGIN)) &&
    abs(camera.origin.z) <= MAXIMUM_DEPTH &&
    abs(dot(camera.forward, camera.forward) - 1.0) <= 0.001 &&
    abs(dot(camera.right, camera.right) - 1.0) <= 0.001 &&
    abs(dot(camera.forward, camera.right)) <= 0.001 &&
    inverseDeterminant >= MINIMUM_NORMAL_FLOAT32 &&
    inverseDeterminant > productMagnitude * INVERSE_DETERMINANT_RELATIVE_FLOOR &&
    camera.minimumDepth >= MINIMUM_DEPTH && camera.maximumDepth <= MAXIMUM_DEPTH &&
    camera.maximumDepth > camera.minimumDepth &&
    camera.depthSigmaIntercept >= 0.0 && camera.depthSigmaIntercept <= MAXIMUM_DEPTH &&
    camera.depthSigmaSlope >= 0.0 && camera.depthSigmaSlope <= 1.0 &&
    (resolutionMagnitude == 0u || camera.depthResolution >= MINIMUM_DEPTH_RESOLUTION) &&
    camera.depthResolution <= MAXIMUM_DEPTH &&
    camera.incidenceDropout >= 0.0 && camera.incidenceDropout <= 1.0;
}

// Saturating a crossing outside the legal interval avoids overflowing when the velocity is tiny.
// All callers have already checked that the velocity is nonzero.
fn crossingDepth(delta: f32, velocity: f32) -> f32 {
  if (abs(delta) > OUTSIDE_DEPTH * abs(velocity)) {
    return select(-OUTSIDE_DEPTH, OUTSIDE_DEPTH, (delta > 0.0) == (velocity > 0.0));
  }
  return delta / velocity;
}

fn clipAxis(interval: vec2f, origin: f32, velocity: f32, upper: f32) -> vec2f {
  if (velocity == 0.0) {
    if (origin < 0.0 || origin > upper) { return vec2f(OUTSIDE_DEPTH, -OUTSIDE_DEPTH); }
    return interval;
  }
  let first = crossingDepth(-origin, velocity);
  let second = crossingDepth(upper - origin, velocity);
  return vec2f(max(interval.x, min(first, second)), min(interval.y, max(first, second)));
}

fn firstCell(coordinate: f32, velocity: f32, upper: i32) -> i32 {
  let lower = floor(coordinate);
  // On a boundary, start on the side into which the ray advances.
  let adjustment = select(0i, 1i, velocity < 0.0 && coordinate == lower);
  return clamp(i32(lower) - adjustment, 0i, upper);
}

fn nextCrossing(cell: i32, origin: f32, velocity: f32) -> f32 {
  if (velocity == 0.0) { return OUTSIDE_DEPTH; }
  let boundary = cell + select(0i, 1i, velocity > 0.0);
  return crossingDepth(f32(boundary) - origin, velocity);
}

fn intersectFacet(
  anchorRelativeHeight: f32, gradient: vec2f, firstFacet: bool, localPosition: vec2f,
  direction: vec3f, interval: vec2f
) -> SurfaceHit {
  let separationRate = direction.z - dot(gradient, direction.xy);
  // Parallel and coplanar rays supply no unique crossing of this facet.
  if (separationRate == 0.0) { return SurfaceHit(); }
  let separation = fma(-direction.z, interval.x, anchorRelativeHeight) +
    dot(gradient, localPosition);
  let delta = separation / separationRate;
  if (!isFiniteValue(delta) || delta < 0.0 || delta > interval.y - interval.x) {
    return SurfaceHit();
  }
  let hitPosition = fma(direction.xy, vec2f(delta), localPosition);
  // The square's clipping interval already limits both pixel coordinates. The only
  // remaining barycentric constraint separates its two triangles along (0,0) to (1,1).
  let outsideRowFacet = hitPosition.y < hitPosition.x;
  let outsideColumnFacet = hitPosition.y > hitPosition.x;
  if (select(outsideRowFacet, outsideColumnFacet, firstFacet)) {
    return SurfaceHit();
  }
  return SurfaceHit(min(interval.x + delta, interval.y), gradient);
}

fn readCellFacets(cell: vec2i) -> CellFacets {
  let corner = surfaceHeightsOffset + u32(cell.y) * GRID_WIDTH + u32(cell.x);
  let startHeight = surfaceHeights[corner];
  let columnHeight = surfaceHeights[corner + 1u];
  let rowHeight = surfaceHeights[corner + GRID_WIDTH];
  let diagonalHeight = surfaceHeights[corner + GRID_WIDTH + 1u];
  if (!isFiniteValue(startHeight) || !isFiniteValue(diagonalHeight)) { return CellFacets(); }
  var facets = CellFacets();
  facets.anchorHeight = startHeight;
  if (isFiniteValue(columnHeight)) {
    facets.columnFacetGradient = vec2f(columnHeight - startHeight, diagonalHeight - columnHeight);
    facets.validity |= 1u;
  }
  if (isFiniteValue(rowHeight)) {
    facets.rowFacetGradient = vec2f(diagonalHeight - rowHeight, rowHeight - startHeight);
    facets.validity |= 2u;
  }
  return facets;
}

fn intersectCell(cell: vec2i, origin: vec3f, direction: vec3f, interval: vec2f) -> SurfaceHit {
  let facets = readCellFacets(cell);
  let localPosition = fma(direction.xy, vec2f(interval.x), origin.xy - vec2f(cell));
  // Subtract the camera height before advancing to the entry plane. At a large datum
  // offset, advancing an absolute height can round away the full near-plane displacement.
  let anchorRelativeHeight = facets.anchorHeight - origin.z;
  var nearest = SurfaceHit();
  if ((facets.validity & 1u) != 0u) {
    nearest = intersectFacet(anchorRelativeHeight, facets.columnFacetGradient, true,
      localPosition, direction, interval);
  }
  if ((facets.validity & 2u) != 0u) {
    let second = intersectFacet(anchorRelativeHeight, facets.rowFacetGradient, false,
      localPosition, direction, interval);
    if (second.depth > 0.0 && (nearest.depth == 0.0 || second.depth < nearest.depth)) {
      nearest = second;
    }
  }
  return nearest;
}

fn intersectCornerCell(
  cell: vec2i, vertex: vec2i, depth: f32, direction: vec3f, upper: vec2i
) -> SurfaceHit {
  if (any(cell < vec2i(0)) || any(cell > upper)) { return SurfaceHit(); }
  let facets = readCellFacets(cell);
  let localVertex = vertex - cell;
  if ((facets.validity & 1u) != 0u && localVertex.y <= localVertex.x &&
      direction.z != dot(facets.columnFacetGradient, direction.xy)) {
    return SurfaceHit(depth, facets.columnFacetGradient);
  }
  if ((facets.validity & 2u) != 0u && localVertex.y >= localVertex.x &&
      direction.z != dot(facets.rowFacetGradient, direction.xy)) {
    return SurfaceHit(depth, facets.rowFacetGradient);
  }
  return SurfaceHit();
}

fn intersectCorner(
  cell: vec2i, neighborStep: vec2i, vertex: vec2i, depth: f32,
  originHeight: f32, direction: vec3f, upper: vec2i
) -> SurfaceHit {
  if (any(vertex < vec2i(0)) || any(vertex > upper + vec2i(1))) { return SurfaceHit(); }
  let height = surfaceHeights[surfaceHeightsOffset + u32(vertex.y) * GRID_WIDTH + u32(vertex.x)];
  if (!isFiniteValue(height)) { return SurfaceHit(); }
  let relativeHeight = height - originHeight;
  if (direction.z == 0.0) {
    if (relativeHeight != 0.0) { return SurfaceHit(); }
  } else if (relativeHeight / direction.z != depth) {
    return SurfaceHit();
  }
  // Current cell, column neighbor, row neighbor, then diagonal neighbor. Each cell
  // prefers its column facet. Integer corner membership keeps zero-width visits exact.
  let current = intersectCornerCell(cell, vertex, depth, direction, upper);
  if (current.depth > 0.0) { return current; }
  let column = intersectCornerCell(cell + vec2i(neighborStep.x, 0), vertex, depth, direction, upper);
  if (column.depth > 0.0) { return column; }
  let row = intersectCornerCell(cell + vec2i(0, neighborStep.y), vertex, depth, direction, upper);
  if (row.depth > 0.0) { return row; }
  return intersectCornerCell(cell + neighborStep, vertex, depth, direction, upper);
}

fn traceRay(camera: Camera, direction: vec3f) -> RayTrace {
  let upper = vec2i(i32(GRID_WIDTH) - 2i, i32(GRID_HEIGHT) - 2i);
  let horizontalClip = clipAxis(vec2f(camera.minimumDepth, camera.maximumDepth),
    camera.origin.x, direction.x, f32(upper.x + 1i));
  let clipped = clipAxis(horizontalClip, camera.origin.y, direction.y, f32(upper.y + 1i));
  if (clipped.x > clipped.y) { return RayTrace(); }

  let entry = fma(direction.xy, vec2f(clipped.x), camera.origin.xy);
  var cell = vec2i(firstCell(entry.x, direction.x, upper.x), firstCell(entry.y, direction.y, upper.y));
  let cellStep = vec2i(sign(direction.xy));
  let movesAcrossBothAxes = all(cellStep != vec2i(0));
  // A clipped ray can start exactly on a corner. Those contacts belong to the
  // first iteration, so an empty budget must not return an entry-corner hit.
  if (MAXIMUM_ITERATIONS > 0u && movesAcrossBothAxes) {
    let vertex = vec2i(round(entry));
    if (crossingDepth(f32(vertex.x) - camera.origin.x, direction.x) == clipped.x &&
        crossingDepth(f32(vertex.y) - camera.origin.y, direction.y) == clipped.x) {
      // Derive the outgoing cell from the crossing itself. The entry FMA can round
      // slightly to either side of an exact float32 crossing.
      let outgoingCell = vertex - vec2i(select(0i, 1i, cellStep.x < 0i),
        select(0i, 1i, cellStep.y < 0i));
      let cornerHit = intersectCorner(outgoingCell, -cellStep, vertex, clipped.x,
        camera.origin.z, direction, upper);
      if (cornerHit.depth > 0.0) { return RayTrace(cornerHit, 1u); }
      cell = clamp(outgoingCell, vec2i(0), upper);
    }
  }
  var startDepth = clipped.x;
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    let columnCrossing = nextCrossing(cell.x, camera.origin.x, direction.x);
    let rowCrossing = nextCrossing(cell.y, camera.origin.y, direction.y);
    let boundary = min(columnCrossing, rowCrossing);
    let endDepth = max(startDepth, min(boundary, clipped.y));
    let hit = intersectCell(cell, camera.origin, direction, vec2f(startDepth, endDepth));
    if (hit.depth > 0.0) { return RayTrace(hit, iteration + 1u); }
    // All incident facets at a simultaneous crossing belong to this iteration.
    // This includes a corner on the inclusive far plane and the last budgeted step.
    if (movesAcrossBothAxes && columnCrossing == rowCrossing && boundary == endDepth) {
      let vertex = cell + vec2i(select(0i, 1i, cellStep.x > 0i),
        select(0i, 1i, cellStep.y > 0i));
      let cornerHit = intersectCorner(cell, cellStep, vertex, boundary, camera.origin.z, direction, upper);
      if (cornerHit.depth > 0.0) { return RayTrace(cornerHit, iteration + 1u); }
    }
    if (boundary >= clipped.y) { return RayTrace(SurfaceHit(), iteration + 1u); }
    cell += vec2i(select(0i, cellStep.x, columnCrossing <= rowCrossing),
      select(0i, cellStep.y, rowCrossing <= columnCrossing));
    if (any(cell < vec2i(0)) || any(cell > upper)) { return RayTrace(SurfaceHit(), iteration + 1u); }
    startDepth = endDepth;
  }
  return RayTrace(SurfaceHit(), MAXIMUM_ITERATIONS | ITERATION_LIMIT_REACHED);
}

${e}

fn sampleSensorDepth(pixel: u32, camera: Camera, cleanDepth: f32, incidenceCosine: f32) -> f32 {
  let sigma = camera.depthSigmaIntercept + camera.depthSigmaSlope * cleanDepth;
  var depth = cleanDepth;
  if (sigma > 0.0 || camera.incidenceDropout > 0.0) {
    let seed = parameters[parametersOffset + ${c.seed}u];
    let words = philox4x32(
      vec4u(pixel, 0u, 2u, 0u),
      vec2u(seed, ${re}u)
    );
    if (philoxUnitFloat(words.z) < camera.incidenceDropout * (1.0 - incidenceCosine)) {
      return getNaN();
    }
    if (sigma > 0.0) {
      let radius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.x)));
      let azimuth = 6.283185307179586 * philoxOpenUnitFloat(words.y);
      depth = fma(radius * cos(azimuth), sigma, depth);
    }
  }
  if (camera.depthResolution > 0.0 && isFiniteValue(depth)) {
    depth = quantiseSensorDepth(depth, camera.depthResolution);
  }
  return depth;
}
`}var se=`
  let camera = readCamera();
  var depth = getNaN();
  var angle = getNaN();
  var valid = false;
  var evidence = INVALID_PARAMETERS;
  if (isCameraUsable(camera)) {
    let pixelCenter = vec2f(f32(index % IMAGE_WIDTH), f32(index / IMAGE_WIDTH)) + vec2f(0.5);
    let slope = (pixelCenter - camera.principalPoint) / camera.focalLength;
    let forward = normalize(camera.forward);
    let down = normalize(cross(forward, camera.right));
    let right = normalize(cross(down, forward));
    // The coefficient along forward is one. The ray parameter is optical-axis depth.
    let worldDirection = forward + right * slope.x + down * slope.y;
    let direction = vec3f(dot(camera.inverseColumn, worldDirection.xy),
      dot(camera.inverseRow, worldDirection.xy), worldDirection.z);
    let traced = traceRay(camera, direction);
    evidence = traced.evidence;
    if (traced.hit.depth > 0.0) {
      let worldGradient = traced.hit.gradient.x * camera.inverseColumn +
        traced.hit.gradient.y * camera.inverseRow;
      let normal = normalize(vec3f(-worldGradient, 1.0));
      let unitRay = normalize(worldDirection);
      let incidenceCosine = clamp(abs(dot(normal, unitRay)), 0.0, 1.0);
      let measured = sampleSensorDepth(index, camera, traced.hit.depth, incidenceCosine);
      valid = isFiniteValue(measured) && measured >= camera.minimumDepth && measured <= camera.maximumDepth;
      if (valid) {
        depth = measured;
        angle = guardedAtan2(length(cross(normal, unitRay)), incidenceCosine);
      }
    }
  }
  depthOutput[depthOutputOffset + index] = depth;
  angleOutput[angleOutputOffset + index] = angle;
  validityOutput[validityOutputOffset + index] = u32(valid);
  rayEvidence[rayEvidenceOffset + index] = evidence;
`,ce=`
  let evidence = maximumEvidence[maximumEvidenceOffset];
  let finished = (evidence & 0xc0000000u) == 0u;
  complete[completeOffset] = u32(finished);
  converged[convergedOffset] = u32(finished);
  iterationCount[iterationCountOffset] = evidence & 0x3fffffffu;
  iterationLimitReached[iterationLimitReachedOffset] = u32((evidence & 0x40000000u) != 0u);
`,Z=`GPUVirtualDepthCamera`,Q=[`complete`,`iterationCount`,`converged`,`iterationLimitReached`],le=1;function $(e,t,n,r){i(e,typeof n==`object`&&!!n,`${t} must be a raster band`);let{storage:a,...o}=g(n,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`,`verticalDatum`]);i(e,a!=null,`${t}.storage must be a buffer or texture`);let c=a.kind;i(e,c===`buffer`||c===`texture`,`${t}.storage must be a buffer or texture`);let l=c===`buffer`?{kind:c,...g(a,[`values`])}:{kind:c,...g(a,[`view`,`channel`])},d={...o,storage:l};if(i(e,d.id?.length>0,`${t}.id must be nonempty`),d.scale!==void 0&&p(e,`${t}.scale`,d.scale),d.offset!==void 0&&p(e,`${t}.offset`,d.offset),d.storage.kind===`texture`){let n=d.storage.view?.texture;i(e,n!==void 0&&(n.usage&m.SAMPLE)!==0,`${t}.storage.view.texture.usage must include Texture.SAMPLE`)}else u(d.storage.values,[d.format],`${e} ${t}.storage.values`,e),s(e,`${t}.storage.values`,d.storage.values,r.width*r.height);return d.validity!==void 0&&(u(d.validity,[`uint32`],`${e} ${t}.validity`,e),s(e,`${t}.validity`,d.validity,r.width*r.height)),new v({id:e,metadata:r,bands:[{...d,id:t}]}),d}var ue=class{id;spatialContext;estimatedCommandNodeCount;grid;elevation;buildingHeights;parameters;output;imageWidth;imagePixelCount;maximumIterations;constructor(e){let t=g(e,[`id`,`spatialContext`,`grid`,`cellSizeMode`,`elevation`,`buildingHeights`,`imageWidth`,`imageHeight`,`maximumIterations`,`parameters`,`output`]),n=t.id??`virtual-depth-camera`;this.id=n,this.spatialContext=y(`${n} spatialContext`,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),i(n,t.cellSizeMode===void 0||t.cellSizeMode===`uniform`,`cellSizeMode must be uniform`),i(n,!!t.grid,`grid must specify raster dimensions and affine`);let r=g(t.grid,[`width`,`height`,`affine`,`pixelInterpretation`]),{affine:a}=r;i(n,a?.length===6,`grid.affine must contain six finite values`);let p={...r,affine:Object.freeze([...a])};Y(n,p),this.grid=p,this.elevation=$(n,`elevation`,t.elevation,p),this.buildingHeights=t.buildingHeights===void 0?void 0:$(n,`buildingHeights`,t.buildingHeights,p),l(n,`imageWidth`,t.imageWidth,1,R),l(n,`imageHeight`,t.imageHeight,1,R);let m=t.imageWidth*t.imageHeight;c(n,`imageWidth * imageHeight`,m,z),this.imageWidth=t.imageWidth,this.imagePixelCount=m,this.maximumIterations=t.maximumIterations??1024,l(n,`maximumIterations`,this.maximumIterations,0,B),u(t.parameters,[`uint32`],`${n} parameters`,n),s(n,`parameters`,t.parameters,24),this.parameters=t.parameters,i(n,!!t.output,`output must contain packed image and status views`);let h=g(t.output,[`depth`,`incidenceAngle`,`validity`,`status`]);i(n,h.status!==null&&typeof h.status==`object`,`output.status must contain four named one-row uint32 views`),o(n,h.status,Q,e=>`output.status.${String(e)} must be one of ${Q.join(`, `)}`);let _=g(h.status,Q),v={"output.depth":h.depth,"output.incidenceAngle":h.incidenceAngle,"output.validity":h.validity};for(let[e,t]of Object.entries(v))u(t,[e===`output.validity`?`uint32`:`float32`],`${n} ${e}`,n),s(n,e,t,m);let x={"output.status.complete":_.complete,"output.status.converged":_.converged,"output.status.iterationCount":_.iterationCount,"output.status.iterationLimitReached":_.iterationLimitReached};for(let[e,t]of Object.entries(x))u(t,[`uint32`],`${n} ${e}`,n),s(n,e,t,1);let S={"elevation.storage.values":this.elevation.storage.kind===`buffer`?this.elevation.storage.values:void 0,"elevation.validity":this.elevation.validity,"buildingHeights.storage.values":this.buildingHeights?.storage.kind===`buffer`?this.buildingHeights.storage.values:void 0,"buildingHeights.validity":this.buildingHeights?.validity};f(n,{...v,...x},{parameters:t.parameters,...S}),b(n,{...v,...x},{separateDispatches:!0}),b(n,v,{strictAlignedBindings:!0}),b(n,x,{strictAlignedBindings:!0}),this.output={...h,status:_},this.estimatedCommandNodeCount=7+le*(this.buildingHeights?2:1),d(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,grid:n,elevation:r,buildingHeights:i,imagePixelCount:a,output:o,parameters:s}=this,c=n.width*n.height;T(e,t,{elevation:r,buildingHeights:i,parameters:s,output:o},{"canonical raster plane":c*Float32Array.BYTES_PER_ELEMENT,"ray evidence":a*Uint32Array.BYTES_PER_ELEMENT}),C(t,e,r,[]),i&&C(t,e,i,[]);let l=w(e,`${t}-terrain`,r,n,`reuse-canonical`),u=i?w(e,`${t}-buildings`,i,n,`reuse-canonical`):void 0,d=h(e,`${t}-surface-heights`,`float32`,c),f=h(e,`${t}-ray-evidence`,`uint32`,a),p=h(e,`${t}-maximum-evidence`,`uint32`,1),m=x(e,{id:`${t}-assemble-surface`,operation:Z,variant:u?`terrain-and-buildings`:`terrain`,invocationCount:c,bindings:[{name:`elevationValues`,view:l.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:l.band.validity,type:`u32`,access:`read`},...u?[{name:`buildingValues`,view:u.band.storage.values,type:`f32`,access:`read`},{name:`buildingValidity`,view:u.band.validity,type:`u32`,access:`read`}]:[],{name:`surfaceHeights`,view:d,type:`f32`,access:`read_write`}],declarations:ie,body:ae(!!u)}),g=x(e,{id:`${t}-trace`,operation:Z,variant:`trace`,invocationCount:a,workgroupSize:64,bindings:[{name:`surfaceHeights`,view:d,type:`f32`,access:`read`},{name:`parameters`,view:s,type:`u32`,access:`read`},{name:`depthOutput`,view:o.depth,type:`f32`,access:`read_write`},{name:`angleOutput`,view:o.incidenceAngle,type:`f32`,access:`read_write`},{name:`validityOutput`,view:o.validity,type:`u32`,access:`read_write`},{name:`rayEvidence`,view:f,type:`u32`,access:`read_write`}],declarations:oe(n.width,n.height,this.imageWidth,this.maximumIterations),body:se}),v=new _({id:`${t}-reduce-evidence`,input:f,output:p,operation:`max`}),y=x(e,{id:`${t}-publish-status`,operation:Z,variant:`publish-status`,invocationCount:1,bindings:[{name:`maximumEvidence`,view:p,type:`u32`,access:`read`},{name:`complete`,view:o.status.complete,type:`u32`,access:`read_write`},{name:`converged`,view:o.status.converged,type:`u32`,access:`read_write`},{name:`iterationCount`,view:o.status.iterationCount,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:o.status.iterationLimitReached,type:`u32`,access:`read_write`}],body:ce});return[...l.nodes,...u?.nodes??[],m,g,...v.getCommandNodes(e),y]}},de=N({parameters:F,caption:`Optical-axis depth over synthetic terrain and buildings. Probe a pixel for incidence.`,createInputs({aspect:e,seed:t}){let n=M({width:72,height:72,cellSize:2,origin:[0,144]}),r=new Float32Array(5184),i=new Float32Array(r.length);for(let e=0;e<r.length;e++){let t=e%72/72,n=Math.floor(e/72)/72,a=(t-.7+.13*Math.sin(n*5))/.17;r[e]=7+28*Math.exp(-(a**2))+5*Math.sin(n*8+t*4),t>.31&&t<.43&&n>.41&&n<.54?i[e]=22:t>.47&&t<.58&&n>.57&&n<.69&&(i[e]=16)}return{grid:n,elevation:r,buildingHeights:i,imageWidth:Math.max(16,Math.min(144,Math.round(48*e))),imageHeight:48,seed:t}},build(e,{grid:t,elevation:n,buildingHeights:r,imageWidth:i,imageHeight:a,seed:o}){let s=e.allocate(`camera`,`uint32`,24),c=i*a,l=e.allocate(`depth`,`float32`,c),u=e.allocate(`incidence-angle`,`float32`,c),d=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new ue({grid:t,imageWidth:i,imageHeight:a,elevation:j(e.upload(`elevation`,`float32`,n).view,t),buildingHeights:j(e.upload(`building-heights`,`float32`,r).view,t),parameters:s.view,output:{depth:l.view,incidenceAngle:u.view,validity:e.allocate(`validity`,`uint32`,c).view,status:{complete:d(`complete`),converged:d(`converged`),iterationCount:d(`iteration-count`),iterationLimitReached:d(`iteration-limit-reached`)}}}));let f=Math.max(i,a)*.95;return{outputs:{depth:l,incidenceAngle:u},update:({depthSigmaSlope:e,depthResolution:n})=>s.write(ne({grid:t,focalLength:[f,f],principalPoint:[i/2,a/2],cameraPosition:[70,63,92],cameraForward:[0,.19,-1],cameraUp:[0,1,0],maximumDepth:140,depthSigmaSlope:e,depthResolution:n,seed:o}))}},interaction:{kind:`probe`,hint:`probe a pixel`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r,world:i}){let{imageWidth:a,imageHeight:o}=t,s=[0,0,i.width,i.height],{index:c,column:l,row:u}=ee(a,o,s,e.x,e.y),d=P(a,o,s,l,u),f=r(n.depth)?.[c],p=r(n.incidenceAngle)?.[c];return{glyphs:[{shape:`crosshair`,at:d}],readout:f===void 0||p===void 0?`Reading pixel…`:Number.isFinite(f)?`Depth ${f.toFixed(1)} m · incidence ${(p*180/Math.PI).toFixed(0)}°`:`No return`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.depth,columns:e.imageWidth,rows:e.imageHeight,range:[40,104]}]});export{de as default};