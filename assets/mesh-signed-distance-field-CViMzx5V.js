import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{D as n,F as r,M as i,N as a,_ as o,j as s,v as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,i as u,n as d,r as f,s as p,t as m}from"./gpu-winding-number-Dj0p4J6s.js";import{l as h}from"./raster-band-utils-CSuUYOxG.js";import{b as g}from"./spatial-context-DmS4L1rK.js";import{t as _}from"./spatial-frame-crs-B4qvVcj_.js";import{r as v}from"./raster-storage-preflight-7PdhsIKy.js";import{t as y}from"./gpu-bvh-Wy3tTKzy.js";import{t as b}from"./gpu-reduction-3lRYdrui.js";import{n as x}from"./exact-orientation-wgsl-Dp1z44NC.js";import{n as S,r as C}from"./analysis-validation-error-CvcPbFHS.js";import{d as w,m as T,s as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as D,r as O}from"./wgsl-common-BKrfDSni.js";import{t as ee}from"./signed-distance-field-affine-wgsl-BYCbfdYG.js";import{n as k}from"./define-run-CmSjKmXo.js";import{B as A,V as j}from"./pointer-overlay-BrluZLp7.js";import{Ll as M}from"./entry-preview-BpX85BBF.js";var N=.125,P=8192,F=l,I=2**24,L=2**40,R=2**-126,z=2*u-1;function te(e,n){if(n===void 0)return;C(e,typeof n==`object`&&!!n&&!Array.isArray(n),`distanceSearch must be an options object with optional maximumIterations`);let{maximumIterations:r}=t(n,[`maximumIterations`]),i=r===void 0?z:r;return o(e,`distanceSearch.maximumIterations`,i,0,z),i}var ne=[`lattice-point`,`cell-center`];function re(e,t=new Float32Array(7)){let n=`mesh-signed-distance-field`;h(n,t,7),C(n,e!=null,`settings must supply origin and spacing`);let{origin:r,spacing:i,windingTolerance:a=N}=e;C(n,r?.length===3,`origin must have exactly 3 coordinates`),C(n,i?.length===3,`spacing must have exactly 3 axes`);let o=L,s=Array.from(r,B),c=Array.from(i,B),l=B(a);return C(n,s.every(e=>Math.abs(e)<=o&&(e===0||Math.abs(e)>=R)),`origin must pack to zero or normal float32 coordinates within ±${o}`),C(n,c.every(e=>e>=R&&e<=o),`spacing must pack to positive normal float32 values at most ${o}`),C(n,a===0||l>=R&&l<.5,`windingTolerance must be zero or pack to a positive normal float32 below 0.5`),t.set([...s,...c,l]),t}function B(e){return typeof e==`number`?Math.fround(e):NaN}function ie(e,n){C(e,n!=null,`grid must supply dimensions and sampleLocation`);let{dimensions:r,sampleLocation:i}=t(n,[`dimensions`,`sampleLocation`]);C(e,r?.length===3,`grid.dimensions must have exactly 3 axes`);let a=Object.freeze([r[0],r[1],r[2]]);for(let[t,n]of a.entries())o(e,`grid.dimensions[${t}]`,n,1,P);let s=a[0]*a[1]*a[2];return o(e,`grid cellCount`,s,1,F),S(e,`grid.sampleLocation`,i,ne),{dimensions:a,sampleLocation:i,cellCount:s}}var V=`GPUMeshSignedDistanceField`,H=8,U=256,W=U*3*Uint32Array.BYTES_PER_ELEMENT,G=`
const MAXIMUM_COORDINATE: f32 = ${L}.0;
// Coordinate differences are at most 2^41 per axis, so this exceeds every legitimate distance.
const NO_DISTANCE: f32 = 8796093022208.0; // 2^43
const INVALID_DISTANCE: f32 = -1.0;
// Reserve numeric zero for an uncertified result, such as distance underflow.
const SURFACE_DISTANCE: f32 = -2.0;
`,K=`
${D}

fn meshCoordinateIsValid(point: vec3f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z) &&
    all(abs(point) <= vec3f(MAXIMUM_COORDINATE));
}
`,q=`
fn meshFieldPosition(row: u32) -> vec3f {
  let address = positionsOffset + 3u * row;
  return vec3f(positions[address], positions[address + 1u], positions[address + 2u]);
}
`,ae=`
const MINIMUM_NORMAL: f32 = ${R};
const MESH_PLANE_CANCELLATION_FILTER: f32 = 1.0e-5;

fn metricScale(value: vec3f) -> f32 {
  return max(abs(value.x), max(abs(value.y), abs(value.z)));
}

fn metricLength(value: vec3f) -> f32 {
  // Squaring metric values directly can underflow even for normal coordinate differences.
  let scale = max(metricScale(value), MINIMUM_NORMAL);
  return length(value / scale) * scale;
}

fn meshProject(point: vec3f, axis: u32) -> vec2f {
  if (axis == 0u) { return point.yz; }
  if (axis == 1u) { return point.zx; }
  return point.xy;
}

fn meshOrderedWord(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits >> 31u) != 0u);
}

fn meshOrderedPoint(value: vec3f) -> vec3u {
  return vec3u(meshOrderedWord(value.x), meshOrderedWord(value.y), meshOrderedWord(value.z));
}

fn meshPointOnClosedSegment(point: vec3f, first: vec3f, second: vec3f) -> bool {
  let query = meshOrderedPoint(point);
  let start = meshOrderedPoint(first);
  let end = meshOrderedPoint(second);
  if (any(query < min(start, end)) || any(query > max(start, end))) { return false; }
  return windingOrientation2D(first.xy, second.xy, point.xy) == 0 &&
    windingOrientation2D(first.yz, second.yz, point.yz) == 0 &&
    windingOrientation2D(first.zx, second.zx, point.zx) == 0;
}

fn meshPointOnTriangleEdges(point: vec3f, first: vec3f, second: vec3f, third: vec3f) -> bool {
  return meshPointOnClosedSegment(point, first, second) ||
    meshPointOnClosedSegment(point, second, third) || meshPointOnClosedSegment(point, third, first);
}

fn meshContainsCoplanarPoint(point: vec3f, first: vec3f, second: vec3f, third: vec3f) -> bool {
  // The determinant proved coplanarity on the original coordinates. Any nondegenerate
  // coordinate projection preserves closed-triangle membership.
  for (var axis = 0u; axis < 3u; axis++) {
    let projectedFirst = meshProject(first, axis);
    let projectedSecond = meshProject(second, axis);
    let projectedThird = meshProject(third, axis);
    let orientation = windingOrientation2D(projectedFirst, projectedSecond, projectedThird);
    if (orientation == 0) { continue; }
    let query = meshProject(point, axis);
    return windingOrientation2D(projectedFirst, projectedSecond, query) * orientation >= 0 &&
      windingOrientation2D(projectedSecond, projectedThird, query) * orientation >= 0 &&
      windingOrientation2D(projectedThird, projectedFirst, query) * orientation >= 0;
  }
  return meshPointOnTriangleEdges(point, first, second, third);
}

fn meshExactProjectedArea(first: vec2f, second: vec2f, third: vec2f) -> vec2u {
  return windingExactDeterminant(vec3f(first, 1.0), vec3f(second, 1.0), vec3f(third, 1.0), vec3f(0.0));
}

fn meshAreaAtExponent(component: vec2u, exponent: i32) -> f32 {
  if (component.x == 0u || i32(component.y) - exponent < -126) { return 0.0; }
  return ldexp(bitcast<f32>(component.x), i32(component.y) - exponent);
}
`,oe=`
fn metricSegmentDistance(
  fromFirst: vec3f, fromSecond: vec3f, direction: vec3f, scale: f32
) -> f32 {
  if (scale < MINIMUM_NORMAL) { return metricLength(fromFirst); }
  let projection = dot(fromFirst, direction);
  let directionSquared = dot(direction, direction);
  if (projection <= 0.0) { return metricLength(fromFirst); }
  if (projection >= scale * directionSquared) { return metricLength(fromSecond); }
  // Interior of the segment: area of the parallelogram divided by the base length.
  return metricLength(cross(fromFirst, direction)) / sqrt(directionSquared);
}
`,se=`
// The smallest nonzero bit of a packed float32 coordinate is 2^-149.
const MESH_COORDINATE_BASE_EXPONENT: i32 = -149;

fn meshExactAreaVector(first: vec3f, second: vec3f, third: vec3f) -> array<vec2u, 3> {
  var areas: array<vec2u, 3>;
  for (var axis = 0u; axis < 3u; axis++) {
    areas[axis] = meshExactProjectedArea(meshProject(first, axis), meshProject(second, axis),
      meshProject(third, axis));
  }
  return areas;
}

fn meshCompareProductSums(
  positive: ptr<function, array<u32, 27>>, negative: ptr<function, array<u32, 27>>
) -> i32 {
  for (var slot = 27u; slot > 0u; slot--) {
    let plus = (*positive)[slot - 1u];
    let minus = (*negative)[slot - 1u];
    if (plus != minus) { return select(-1i, 1i, plus > minus); }
  }
  return 0i;
}

fn meshSegmentProjectionIsPositive(point: vec3f, start: vec3f, end: vec3f) -> bool {
  let pointBits = bitcast<vec3u>(point);
  let startBits = bitcast<vec3u>(start);
  let endBits = bitcast<vec3u>(end);
  var positive: array<u32, 27>;
  var negative: array<u32, 27>;
  for (var axis = 0u; axis < 3u; axis++) {
    // Expand (end-start)·(point-start) before rounding differences.
    var terms = array<vec2u, 4>(vec2u(endBits[axis], pointBits[axis]),
      vec2u(endBits[axis] ^ 0x80000000u, startBits[axis]),
      vec2u(startBits[axis] ^ 0x80000000u, pointBits[axis]), vec2u(startBits[axis], startBits[axis]));
    for (var term = 0u; term < 4u; term++) {
      let pair = terms[term];
      let firstFactor = windingSignificand(pair.x);
      let secondFactor = windingSignificand(pair.y);
      if (firstFactor == 0u || secondFactor == 0u) { continue; }
      let shift = u32(windingCoordinateExponent(pair.x) + windingCoordinateExponent(pair.y) -
        2 * MESH_COORDINATE_BASE_EXPONENT);
      let product = vec3u(multiply24(firstFactor, secondFactor), 0u);
      if (((pair.x ^ pair.y) >> 31u) == 0u) {
        windingAddProduct(&positive, product, shift);
      } else {
        windingAddProduct(&negative, product, shift);
      }
    }
  }
  return meshCompareProductSums(&positive, &negative) > 0i;
}

fn meshMetricSegmentDistance(
  point: vec3f, first: vec3f, second: vec3f, direction: vec3f, scale: f32
) -> f32 {
  let fromFirst = point - first;
  if (scale < MINIMUM_NORMAL) { return metricLength(fromFirst); }
  let projection = dot(fromFirst, direction);
  let directionSquared = dot(direction, direction);
  if (projection <= 0.0) { return metricLength(fromFirst); }
  let projectionLimit = scale * directionSquared;
  if (projection >= projectionLimit) { return metricLength(point - second); }
  let directionLength = sqrt(directionSquared);
  // Interior of the segment: area of the parallelogram divided by the base length.
  let residual = metricLength(cross(fromFirst, direction));
  let coordinateScale = max(metricScale(point), max(metricScale(first), metricScale(second)));
  let cancellationMargin = MESH_PLANE_CANCELLATION_FILTER * coordinateScale;
  if (residual > cancellationMargin) { return residual / directionLength; }

  let endpoints = array<vec3f, 2>(first, second);
  let endpointProjections = vec2f(projection, projectionLimit - projection);
  for (var endpoint = 0u; endpoint < 2u; endpoint++) {
    if (endpointProjections[endpoint] <= cancellationMargin &&
        !meshSegmentProjectionIsPositive(point, endpoints[endpoint], endpoints[1u - endpoint])) {
      return metricLength(point - endpoints[endpoint]);
    }
  }

  // Rounded offsets or the scaled direction can erase a positive residual. Recover the
  // cross product from the original coordinates and scale before forming its norm.
  let areas = meshExactAreaVector(first, second, point);
  let areaX = areas[0];
  let areaY = areas[1];
  let areaZ = areas[2];
  if ((areaX.x | areaY.x | areaZ.x) == 0u) {
    // Exact collinearity: the closed-segment test distinguishes a hit from an endpoint.
    if (meshPointOnClosedSegment(point, first, second)) { return SURFACE_DISTANCE; }
    return min(metricLength(fromFirst), metricLength(point - second));
  }
  let areaExponent = i32(max(areaX.y, max(areaY.y, areaZ.y)));
  let area = length(vec3f(meshAreaAtExponent(areaX, areaExponent),
    meshAreaAtExponent(areaY, areaExponent), meshAreaAtExponent(areaZ, areaExponent)));
  let scaleBits = bitcast<u32>(scale);
  let scaleSignificand = bitcast<f32>((scaleBits & 0x007fffffu) | 0x3f800000u);
  let exponent = WINDING_DETERMINANT_BASE_EXPONENT + areaExponent - windingUnbiasedExponent(scaleBits);
  if (exponent < -127) { return 0.0; }
  return ldexp(area / (scaleSignificand * directionLength), exponent);
}

fn meshAreaProducts(first: vec2f, second: vec2f, third: vec2f) -> array<vec2u, 6> {
  let start = bitcast<vec2u>(first);
  let next = bitcast<vec2u>(second);
  let last = bitcast<vec2u>(third);
  return array<vec2u, 6>(
    vec2u(start.x, next.y), vec2u(start.y ^ 0x80000000u, next.x),
    vec2u(next.x, last.y), vec2u(next.y ^ 0x80000000u, last.x),
    vec2u(last.x, start.y), vec2u(last.y ^ 0x80000000u, start.x));
}

// Four coordinate factors have a smallest possible bit of 2^-596. The sum of at most
// 108 products of coordinates within ±2^40 lies below 2^167 in either accumulator.
// Reuse winding's 27-word accumulator and its exact three-factor significand product.
fn meshProjectionProduct(factors: vec4u) -> vec3u {
  let product = windingTripleProduct(factors.x, factors.y, factors.z);
  // Multiply the three base-2^24 digits and combine carries before shifting the
  // 96-bit product into the accumulator. This needs only one accumulator walk.
  let low = multiply24(product.x & 0xffffffu, factors.w);
  let middle = multiply24((product.x >> 24u) | ((product.y & 0xffffu) << 8u), factors.w);
  let high = multiply24((product.y >> 16u) | (product.z << 16u), factors.w);
  let secondDigit = (middle.x & 0xffffffu) + ((low.x >> 24u) | (low.y << 8u));
  let thirdDigit = (high.x & 0xffffffu) + ((middle.x >> 24u) | (middle.y << 8u)) +
    (secondDigit >> 24u);
  let fourthDigit = ((high.x >> 24u) | (high.y << 8u)) + (thirdDigit >> 24u);
  return vec3u((low.x & 0xffffffu) | (secondDigit << 24u),
    ((secondDigit & 0xffffffu) >> 8u) | (thirdDigit << 16u),
    ((thirdDigit & 0xffffffu) >> 16u) | (fourthDigit << 8u));
}

fn meshProjectedSideIsInside(start: vec3f, end: vec3f, opposite: vec3f, point: vec3f) -> bool {
  // dot(cross(end-start, point-start), cross(end-start, opposite-start)) is unchanged
  // by projecting point onto the triangle's plane. A nonnegative sign admits this edge.
  var positive: array<u32, 27>;
  var negative: array<u32, 27>;
  for (var axis = 0u; axis < 3u; axis++) {
    let startPair = meshProject(start, axis);
    let endPair = meshProject(end, axis);
    var normalTerms = meshAreaProducts(startPair, endPair, meshProject(opposite, axis));
    var queryTerms = meshAreaProducts(startPair, endPair, meshProject(point, axis));
    for (var normalTerm = 0u; normalTerm < 6u; normalTerm++) {
      let normalPair = normalTerms[normalTerm];
      let normalFactors = vec2u(windingSignificand(normalPair.x), windingSignificand(normalPair.y));
      if (any(normalFactors == vec2u(0u))) { continue; }
      let normalExponent = windingCoordinateExponent(normalPair.x) + windingCoordinateExponent(normalPair.y);
      for (var queryTerm = 0u; queryTerm < 6u; queryTerm++) {
        let queryPair = queryTerms[queryTerm];
        let queryFactors = vec2u(windingSignificand(queryPair.x), windingSignificand(queryPair.y));
        if (any(queryFactors == vec2u(0u))) { continue; }
        let shift = u32(normalExponent + windingCoordinateExponent(queryPair.x) +
          windingCoordinateExponent(queryPair.y) - 4 * MESH_COORDINATE_BASE_EXPONENT);
        let signWord = normalPair.x ^ normalPair.y ^ queryPair.x ^ queryPair.y;
        let product = meshProjectionProduct(vec4u(normalFactors, queryFactors));
        if ((signWord >> 31u) == 0u) {
          windingAddProduct(&positive, product, shift);
        } else {
          windingAddProduct(&negative, product, shift);
        }
      }
    }
  }
  return meshCompareProductSums(&positive, &negative) >= 0i;
}
`,ce=`
    let side = min(dot(fromFirst, cross(normal, firstDirection)),
      min(dot(fromSecond, cross(normal, secondDirection)),
        dot(fromThird, cross(normal, thirdDirection))));
    let coordinateScale = max(max(metricScale(first), metricScale(second)),
      max(metricScale(third), metricScale(point)));
    let cancellationMargin = MESH_PLANE_CANCELLATION_FILTER * coordinateScale;
    let planeDistance = abs(dot(fromFirst, normal));
    if (side * normalScale >= -cancellationMargin) {
      if (planeDistance * normalScale <= cancellationMargin) {
        let determinant = windingExactDeterminant(first, second, third, point);
        if (determinant.x == 0u) {
          if (meshContainsCoplanarPoint(point, first, second, third)) { return SURFACE_DISTANCE; }
        } else if (side >= 0.0) {
          return meshExactPlaneDistance(determinant, first, second, third);
        }
      } else if (side >= 0.0) {
        return planeDistance;
      }
    }`,le=`
    let sides = vec3f(dot(fromFirst, cross(normal, firstDirection)),
      dot(fromSecond, cross(normal, secondDirection)),
      dot(fromThird, cross(normal, thirdDirection))) * normalScale;
    let coordinateScale = max(max(metricScale(first), metricScale(second)),
      max(metricScale(third), metricScale(point)));
    // The normal factor widens the filter when the scaled cross product is poorly conditioned.
    let cancellationMargin = MESH_PLANE_CANCELLATION_FILTER * coordinateScale;
    let planeDistance = abs(dot(fromFirst, normal));
    if (all(sides >= vec3f(-cancellationMargin))) {
      let exactPlane = planeDistance * normalScale <= cancellationMargin;
      var determinant = vec2u(0u);
      if (exactPlane) {
        determinant = windingExactDeterminant(first, second, third, point);
        if (determinant.x == 0u) {
          if (meshContainsCoplanarPoint(point, first, second, third)) { return SURFACE_DISTANCE; }
        }
      }
      if (!exactPlane || determinant.x != 0u) {
        let vertices = array<vec3f, 3>(first, second, third);
        var inside = true;
        // Share the exact predicate across all edges to limit shader compiler inlining.
        for (var edge = 0u; edge < 3u; edge++) {
          if (sides[edge] > cancellationMargin) { continue; }
          if (!meshProjectedSideIsInside(vertices[edge], vertices[(edge + 1u) % 3u],
              vertices[(edge + 2u) % 3u], point)) {
            inside = false;
            break;
          }
        }
        if (inside) {
          if (exactPlane) { return meshExactPlaneDistance(determinant, first, second, third); }
          return planeDistance;
        }
      }
    }`;function ue(e){return`
${ae}
${e?se:oe}

fn meshExactPlaneDistance(determinant: vec2u, first: vec3f, second: vec3f, third: vec3f) -> f32 {
  // Both the volume determinant and twice projected area use the same base exponent.
  // Scale the exact area components to their largest binade before taking the norm.
${e?`  let areas = meshExactAreaVector(first, second, third);
  let areaX = areas[0];
  let areaY = areas[1];
  let areaZ = areas[2];`:`  let areaX = meshExactProjectedArea(first.yz, second.yz, third.yz);
  let areaY = meshExactProjectedArea(first.zx, second.zx, third.zx);
  let areaZ = meshExactProjectedArea(first.xy, second.xy, third.xy);`}
  let areaExponent = i32(max(areaX.y, max(areaY.y, areaZ.y)));
  let scaledArea = length(vec3f(meshAreaAtExponent(areaX, areaExponent),
    meshAreaAtExponent(areaY, areaExponent), meshAreaAtExponent(areaZ, areaExponent)));
  let distanceExponent = i32(determinant.y) - areaExponent;
  if (distanceExponent < -127) { return 0.0; }
  return ldexp(abs(bitcast<f32>(determinant.x)) / scaledArea, distanceExponent);
}

fn metricTriangleDistance(point: vec3f, first: vec3f, second: vec3f, third: vec3f) -> f32 {
  let firstEdge = second - first;
  let secondEdge = third - second;
  let thirdEdge = first - third;
  let firstScale = metricScale(firstEdge);
  let secondScale = metricScale(secondEdge);
  let thirdScale = metricScale(thirdEdge);
  let firstDirection = firstEdge / max(firstScale, MINIMUM_NORMAL);
  let secondDirection = secondEdge / max(secondScale, MINIMUM_NORMAL);
  let thirdDirection = thirdEdge / max(thirdScale, MINIMUM_NORMAL);

  // Use the two shorter edges. In a thin triangle the longest pair can be nearly parallel,
  // even when the short edge provides a well-conditioned normal. All cyclic products agree
  // in orientation, since the three directed edges sum to zero.
  var normal = cross(firstDirection, secondDirection);
  if (firstScale >= max(secondScale, thirdScale)) {
    normal = cross(secondDirection, thirdDirection);
  } else if (secondScale >= thirdScale) {
    normal = cross(thirdDirection, firstDirection);
  }
  let normalScale = metricScale(normal);
  // Dividing a segment by its largest component can round its direction and give an
  // exact segment hit a positive residual. Check original coordinates before using that
  // distance, including when collinear directions leave a small rounded cross product.
  if (normalScale <= MESH_PLANE_CANCELLATION_FILTER &&
      meshPointOnTriangleEdges(point, first, second, third)) { return SURFACE_DISTANCE; }
  let fromFirst = point - first;
  let fromSecond = point - second;
  let fromThird = point - third;
  if (normalScale >= MINIMUM_NORMAL) {
    normal = normalize(normal / normalScale);
    // The three inward vectors lie in the triangle plane, so testing the query against
    // them is equivalent to testing its orthogonal projection. A foot in the face
    // achieves the plane distance, otherwise a closest point lies on a closed edge.${e?le:ce}
  }
${e?`  let vertices = array<vec3f, 3>(first, second, third);
  let directions = array<vec3f, 3>(firstDirection, secondDirection, thirdDirection);
  let scales = vec3f(firstScale, secondScale, thirdScale);
  var distances: vec3f;
  for (var edge = 0u; edge < 3u; edge++) {
    distances[edge] = meshMetricSegmentDistance(point, vertices[edge], vertices[(edge + 1u) % 3u],
      directions[edge], scales[edge]);
  }
  let edgeDistance = min(distances.x, min(distances.y, distances.z));`:`  let edgeDistance = min(
    metricSegmentDistance(fromFirst, fromSecond, firstDirection, firstScale),
    min(metricSegmentDistance(fromSecond, fromThird, secondDirection, secondScale),
      metricSegmentDistance(fromThird, fromFirst, thirdDirection, thirdScale))
  );`}
  if (edgeDistance == 0.0 && windingExactDeterminant(first, second, third, point).x == 0u &&
      meshContainsCoplanarPoint(point, first, second, third)) { return SURFACE_DISTANCE; }
  return edgeDistance;
}

${q}
`}var J=`
const INVALID_MESH: u32 = 0u;
const DISTANCE_LIMIT_REACHED: u32 = 1u;
`,Y=`
fn meshCanBoundPosition(point: vec3f) -> bool {
  let magnitude = bitcast<vec3u>(point) & vec3u(0x7fffffffu);
  let minimumNormal = vec3u(0x00800000u);
  return all(select(magnitude, minimumNormal, magnitude == vec3u(0u)) >= minimumNormal);
}
`,de=`
override INTERNAL_NODE_COUNT: u32;
override MAXIMUM_ITERATIONS: u32;
override CELL_COUNT: u32;

struct MeshDistanceNode {
  row: u32,
  lowerBound: f32,
}

fn meshDistanceNode(row: u32, point: vec3f) -> MeshDistanceNode {
  let minimumAddress = nodeMinimaOffset + 3u * row;
  let maximumAddress = nodeMaximaOffset + 3u * row;
  let minimum = vec3f(nodeMinima[minimumAddress], nodeMinima[minimumAddress + 1u],
    nodeMinima[minimumAddress + 2u]);
  let maximum = vec3f(nodeMaxima[maximumAddress], nodeMaxima[maximumAddress + 1u],
    nodeMaxima[maximumAddress + 2u]);
  if (any(minimum > maximum)) { return MeshDistanceNode(row, NO_DISTANCE); }
  if (!meshCanBoundPosition(point)) { return MeshDistanceNode(row, 0.0); }
  // The largest nonnegative axis gap is at most the Euclidean distance to the box.
  // Round each possible positive result down by one float32 word, and discard subnormals.
  let gaps = max(vec3f(0.0), max(minimum - point, point - maximum));
  let word = bitcast<u32>(max(gaps.x, max(gaps.y, gaps.z)));
  if (word <= 0x00800000u) { return MeshDistanceNode(row, 0.0); }
  return MeshDistanceNode(row, bitcast<f32>(word - 1u));
}

fn meshRoundDistanceUp(value: f32) -> f32 {
  // A result flushed to zero is still bounded by the smallest normal float32.
  return bitcast<f32>(max(0x00800000u, bitcast<u32>(abs(value)) + 1u));
}

fn meshVertexUpperBound(point: vec3f, vertex: vec3f) -> f32 {
  if (!meshCanBoundPosition(point) || !meshCanBoundPosition(vertex)) { return NO_DISTANCE; }
  // Any vertex is on the triangle. Bound its L1 distance, rounding each gap and sum up.
  let difference = point - vertex;
  let firstPair = meshRoundDistanceUp(meshRoundDistanceUp(difference.x) +
    meshRoundDistanceUp(difference.y));
  return meshRoundDistanceUp(firstPair + meshRoundDistanceUp(difference.z));
}
`;function fe(t,n){let{id:r,cellCount:i,distanceSearch:a,positions:o,triangles:s,queries:c,minimum:l,traversalState:u,triangleDistanceSource:d}=n,{triangleCount:f,leafCapacity:m,maximumIterations:h}=a,g=2*m-1,_=e(t,`${r}-internal-triangle-minima`,`float32x3`,f),v=e(t,`${r}-internal-triangle-maxima`,`float32x3`,f),b=new y({id:`${r}-internal-distance-bvh`,strategy:`level`,minima:_,maxima:v,leafCapacity:m,nodeMinima:e(t,`${r}-internal-node-minima`,`float32x3`,g),nodeMaxima:e(t,`${r}-internal-node-maxima`,`float32x3`,g),nodeChildren:e(t,`${r}-internal-node-children`,`uint32x2`,g),leafIds:e(t,`${r}-internal-leaf-ids`,`uint32`,m),count:e(t,`${r}-internal-bvh-count`,`uint32`,1),overflow:e(t,`${r}-internal-bvh-overflow`,`uint32`,1)}),x=w(`traversalState`,u,`atomic`),S=[w(`positions`,o),w(`triangles`,s)];return[E(t,{id:`${r}-distance-bounds`,operation:V,variant:`distance-bounds`,invocationCount:f,bindings:[...S,x,w(`minima`,_,`read_write`),w(`maxima`,v,`read_write`)],constants:{POSITION_COUNT:o.length},declarations:`
${G}
${J}
${K}
${Y}
${q}
override POSITION_COUNT: u32;
`,body:`
let address = trianglesOffset + 3u * index;
let rows = vec3u(triangles[address], triangles[address + 1u], triangles[address + 2u]);
var valid = false;
// A triangle with subnormal words is still evaluated by the existing predicates. Use the full
// coordinate domain for its bounds to avoid relying on subnormal behavior in the BVH refit.
var minimum = vec3f(-MAXIMUM_COORDINATE);
var maximum = vec3f(MAXIMUM_COORDINATE);
if (all(rows < vec3u(POSITION_COUNT))) {
  let first = meshFieldPosition(rows.x);
  let second = meshFieldPosition(rows.y);
  let third = meshFieldPosition(rows.z);
  valid = meshCoordinateIsValid(first) && meshCoordinateIsValid(second) && meshCoordinateIsValid(third);
  if (valid && meshCanBoundPosition(first) && meshCanBoundPosition(second) && meshCanBoundPosition(third)) {
    minimum = min(first, min(second, third));
    maximum = max(first, max(second, third));
  }
}
if (!valid) { atomicOr(&traversalState[traversalStateOffset + INVALID_MESH], 1u); }
let minimumAddress = minimaOffset + 3u * index;
let maximumAddress = maximaOffset + 3u * index;
minima[minimumAddress] = minimum.x;
minima[minimumAddress + 1u] = minimum.y;
minima[minimumAddress + 2u] = minimum.z;
maxima[maximumAddress] = maximum.x;
maxima[maximumAddress + 1u] = maximum.y;
maxima[maximumAddress + 2u] = maximum.z;
`}),...b.getCommandNodes(t),E(t,{id:`${r}-distance-query`,operation:V,variant:`distance-query`,invocationCount:i,bindings:[...S,x,w(`queries`,c),w(`minimumDistance`,l,`read_write`),w(`nodeMinima`,b.nodeMinima),w(`nodeMaxima`,b.nodeMaxima),w(`leafIds`,b.leafIds)],constants:{INTERNAL_NODE_COUNT:b.internalNodeCount,MAXIMUM_ITERATIONS:h,CELL_COUNT:i},declarations:`
${G}
${J}
${K}
${p}
${d}
${Y}
${de}
`,body:`
let distanceAddress = minimumDistanceOffset + index;
let limitAddress = distanceAddress + CELL_COUNT;
minimumDistance[limitAddress] = 0.0;
if (minimumDistance[distanceAddress] == INVALID_DISTANCE) { return; }
if (atomicLoad(&traversalState[traversalStateOffset + INVALID_MESH]) != 0u) {
  minimumDistance[distanceAddress] = INVALID_DISTANCE;
  return;
}
let queryAddress = queriesOffset + 3u * index;
let point = vec3f(queries[queryAddress], queries[queryAddress + 1u], queries[queryAddress + 2u]);
var best = NO_DISTANCE;
var upperBound = NO_DISTANCE;
// Near-first DFS. At most one suspended sibling per depth plus the next node can be pending.
var stack: array<MeshDistanceNode, ${b.levelCount}>;
stack[0] = meshDistanceNode(0u, point);
var pending = 1u;
for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS && pending > 0u; iteration++) {
  pending -= 1u;
  let node = stack[pending];
  if (node.lowerBound == NO_DISTANCE || node.lowerBound > upperBound) { continue; }
  if (node.row < INTERNAL_NODE_COUNT) {
    let left = meshDistanceNode(2u * node.row + 1u, point);
    let right = meshDistanceNode(2u * node.row + 2u, point);
    if (left.lowerBound <= right.lowerBound) {
      stack[pending] = right;
      stack[pending + 1u] = left;
    } else {
      stack[pending] = left;
      stack[pending + 1u] = right;
    }
    pending += 2u;
    continue;
  }
  let triangle = leafIds[leafIdsOffset + node.row - INTERNAL_NODE_COUNT];
  if (triangle == 0xffffffffu) { continue; }
  let address = trianglesOffset + 3u * triangle;
  let first = meshFieldPosition(triangles[address]);
  let second = meshFieldPosition(triangles[address + 1u]);
  let third = meshFieldPosition(triangles[address + 2u]);
  let distanceValue = metricTriangleDistance(point, first, second, third);
  if (distanceValue != SURFACE_DISTANCE &&
      (!isFiniteValue(distanceValue) || distanceValue < 0.0 || distanceValue >= NO_DISTANCE)) {
    best = INVALID_DISTANCE;
    break;
  }
  best = min(best, distanceValue);
  if (best == SURFACE_DISTANCE) {
    upperBound = 0.0;
  } else {
    upperBound = min(upperBound, min(meshVertexUpperBound(point, first),
      min(meshVertexUpperBound(point, second), meshVertexUpperBound(point, third))));
  }
}
minimumDistance[distanceAddress] = best;
if (pending > 0u && best != INVALID_DISTANCE) {
  minimumDistance[limitAddress] = 1.0;
  atomicOr(&traversalState[traversalStateOffset + DISTANCE_LIMIT_REACHED], 1u);
}
`})]}function pe(t,n){let{id:r,grid:i,positions:a,triangles:o,output:s,spatialContext:c,cellCount:l,tileCount:u,distanceSearch:f,robustNumerics:h}=n,{status:g}=s,_=t.device.limits;if(C(r,_.maxStorageBuffersPerShaderStage>=H,`field publication requires ${H} storage bindings, device maxStorageBuffersPerShaderStage is ${_.maxStorageBuffersPerShaderStage}`),C(r,_.maxComputeWorkgroupSizeX>=U&&_.maxComputeInvocationsPerWorkgroup>=U,`unresolved count requires maxComputeWorkgroupSizeX and maxComputeInvocationsPerWorkgroup of at least ${U}`),C(r,_.maxComputeWorkgroupStorageSize>=W,`unresolved count requires maxComputeWorkgroupStorageSize of at least ${W} bytes`),T(t,{id:r,operation:r,bindings:[],invocationCount:l}),f){let e=Math.ceil(f.leafCapacity/2/U);C(r,e<=_.maxComputeWorkgroupsPerDimension,`distanceSearch BVH refit requires maxComputeWorkgroupsPerDimension of at least ${e}`),T(t,{id:`${r}-internal-distance-bvh`,operation:V,bindings:[],workgroupSize:U,invocationCount:2*f.leafCapacity-1})}let v=e(t,`${r}-queries`,`float32x3`,l),y=e(t,`${r}-minimum`,`float32`,l*(f?2:1)),S=f?e(t,`${r}-internal-distance-traversal`,`uint32`,2):void 0,k=f?e(t,`${r}-internal-winding-converged`,`uint32`,1):g.converged,A=e(t,`${r}-winding-inside`,`uint32`,l),j=e(t,`${r}-winding-validity`,`uint32`,l),M=e(t,`${r}-unresolved`,`uint32`,l),N=new m({id:`${r}-winding`,kind:`triangle-mesh`,spatialContext:c,positions:a,triangles:o,queries:v,maximumIterations:u,output:{windingNumber:s.windingNumber,inside:A,validity:j,status:{iterationCount:g.iterationCount,converged:k,iterationLimitReached:g.iterationLimitReached}}}),P={...w(`parameters`,i.parameters),type:`u32`},F=[E(t,{id:`${r}-grid-queries`,operation:V,variant:`grid-queries`,invocationCount:l,bindings:[P,w(`queries`,v,`read_write`),w(`minimumDistance`,y,`read_write`),...S?[w(`traversalState`,S,`read_write`)]:[]],declarations:`
${G}
${K}
${O}
${x}
${ee}
${S?J:``}
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;

fn meshGridAxisBits(axis: u32, sampleIndex: f32) -> u32 {
  let originWord = parameters[parametersOffset + axis];
  let spacingWord = parameters[parametersOffset + 3u + axis];
  if (!isNormalOrZero(originWord) || (originWord & 0x7fffffffu) > bitcast<u32>(MAXIMUM_COORDINATE) ||
      spacingWord < 0x00800000u || spacingWord > bitcast<u32>(MAXIMUM_COORDINATE)) { return 0x7fc00000u; }
  if (sampleIndex == 0.0) { return originWord; }
  // The nonzero index is in [0.5, 8191.5]. With normal inputs up to 2^40 the two
  // product exponents differ by at most 179, within the affine accumulator's span of 200.
  return getExactAffineAxis(array<AffineProduct, 3>(
    makeAffineProduct(originWord, 0x3f800000u),
    makeAffineProduct(spacingWord, bitcast<u32>(sampleIndex)),
    AffineProduct(vec2u(0u), 0, false)
  ));
}
`,constants:{GRID_WIDTH:i.dimensions[0],GRID_HEIGHT:i.dimensions[1],PIXEL_SHIFT:i.sampleLocation===`cell-center`?.5:0},body:`
let toleranceWord = parameters[parametersOffset + 6u];
let cell = vec3u(index % GRID_WIDTH, (index / GRID_WIDTH) % GRID_HEIGHT,
  index / (GRID_WIDTH * GRID_HEIGHT));
var point = vec3f(getNaN());
var distanceState = INVALID_DISTANCE;
if ((toleranceWord & 0x7fffffffu) == 0u ||
    (toleranceWord >= 0x00800000u && toleranceWord < 0x3f000000u)) {
  let sampleIndex = vec3f(cell) + vec3f(PIXEL_SHIFT);
  let samplePoint = bitcast<vec3f>(vec3u(meshGridAxisBits(0u, sampleIndex.x),
    meshGridAxisBits(1u, sampleIndex.y), meshGridAxisBits(2u, sampleIndex.z)));
  if (meshCoordinateIsValid(samplePoint)) {
    point = samplePoint;
    distanceState = NO_DISTANCE;
  }
}
let address = queriesOffset + 3u * index;
queries[address] = point.x;
queries[address + 1u] = point.y;
queries[address + 2u] = point.z;
minimumDistance[minimumDistanceOffset + index] = distanceState;
${S?`
if (index == 0u) {
  traversalState[traversalStateOffset + INVALID_MESH] = 0u;
  traversalState[traversalStateOffset + DISTANCE_LIMIT_REACHED] = 0u;
}`:``}
`})],I=ue(h);f&&S&&F.push(...fe(t,{id:r,cellCount:l,positions:a,triangles:o,queries:v,minimum:y,distanceSearch:f,traversalState:S,triangleDistanceSource:I}));for(let e=0;!f&&e<u;e++){let n=e*64;F.push(E(t,{id:`${r}-distance-tile-${e}`,operation:V,variant:`distance-tile`,invocationCount:l,bindings:[w(`queries`,v),w(`positions`,a),w(`triangles`,o),w(`minimumDistance`,y,`read_write`)],declarations:`
${G}
${K}
${p}
${I}
override POSITION_COUNT: u32;
override FIRST_TRIANGLE: u32;
override TILE_TRIANGLE_COUNT: u32;
`,constants:{POSITION_COUNT:a.length,FIRST_TRIANGLE:n,TILE_TRIANGLE_COUNT:Math.min(64,o.length-n)},body:`
let distanceAddress = minimumDistanceOffset + index;
var best = minimumDistance[distanceAddress];
if (best == INVALID_DISTANCE) { return; }
let queryAddress = queriesOffset + 3u * index;
let point = vec3f(queries[queryAddress], queries[queryAddress + 1u], queries[queryAddress + 2u]);
for (var triangle = 0u; triangle < 64u; triangle++) {
  if (triangle >= TILE_TRIANGLE_COUNT) { break; }
  let address = trianglesOffset + 3u * (FIRST_TRIANGLE + triangle);
  let rows = vec3u(triangles[address], triangles[address + 1u], triangles[address + 2u]);
  if (any(rows >= vec3u(POSITION_COUNT))) {
    best = INVALID_DISTANCE;
    break;
  }
  let first = meshFieldPosition(rows.x);
  let second = meshFieldPosition(rows.y);
  let third = meshFieldPosition(rows.z);
  if (!meshCoordinateIsValid(first) || !meshCoordinateIsValid(second) || !meshCoordinateIsValid(third)) {
    best = INVALID_DISTANCE;
    break;
  }
  let distanceValue = metricTriangleDistance(point, first, second, third);
  if (distanceValue != SURFACE_DISTANCE &&
      (!isFiniteValue(distanceValue) || distanceValue < 0.0 || distanceValue >= NO_DISTANCE)) {
    best = INVALID_DISTANCE;
    break;
  }
  best = min(best, distanceValue);
}
minimumDistance[distanceAddress] = best;
`}))}return F.push(...N.getCommandNodes(t)),F.push(E(t,{id:`${r}-publish-field`,operation:V,variant:`publish-field`,invocationCount:l,bindings:[P,w(`minimumDistance`,y),w(`winding`,s.windingNumber),w(`converged`,k),w(`distances`,s.distances,`read_write`),w(`unsignedDistances`,s.unsignedDistances,`read_write`),w(`validity`,s.validity,`read_write`),w(`unresolved`,M,`read_write`)],declarations:`
${G}
${O}
${D}
override TRIANGLE_COUNT: u32;
const WINDING_THRESHOLD: f32 = ${d};
`,constants:{TRIANGLE_COUNT:o.length},body:`
let minimum = minimumDistance[minimumDistanceOffset + index];
let onSurface = minimum == SURFACE_DISTANCE;
let magnitude = select(minimum, 0.0, onSurface);
let hasDistance = onSurface || (minimum >= ${R} && minimum < NO_DISTANCE);
let empty = TRIANGLE_COUNT == 0u && minimum == NO_DISTANCE;
var signedDistance = getNaN();
var valid = false;
if (hasDistance && converged[convergedOffset] == 1u${f?` && minimumDistance[minimumDistanceOffset + index + ${l}u] == 0.0`:``}) {
  let windingValue = winding[windingOffset + index];
  let tolerance = bitcast<f32>(parameters[parametersOffset + 6u]);
  // The winding producer publishes NaN whenever its per-query validity is zero.
  if (onSurface) {
    signedDistance = 0.0;
    valid = true;
  } else if (isFiniteValue(windingValue)) {
    let difference = windingValue - WINDING_THRESHOLD;${h?`
    var outsideBand = abs(difference) > tolerance;
    if (windingValue < WINDING_THRESHOLD && tolerance >= 0.25) {
      // These two operands are within a factor of two, so the lower endpoint is exact.
      outsideBand = windingValue < WINDING_THRESHOLD - tolerance;
    }`:``}
    if (${h?`outsideBand`:`abs(difference) > tolerance`}) {
      signedDistance = select(magnitude, -magnitude, difference > 0.0);
      valid = true;
    }
  }
}
distances[distancesOffset + index] = signedDistance;
unsignedDistances[unsignedDistancesOffset + index] = select(getNaN(), magnitude, hasDistance);
validity[validityOffset + index] = u32(valid);
unresolved[unresolvedOffset + index] = u32(!valid && !empty);
`}),...new b({id:`${r}-count-unresolved`,input:M,output:g.unresolvedCount,operation:`sum`}).getCommandNodes(t),E(t,{id:`${r}-publish-complete`,operation:V,variant:`publish-complete`,invocationCount:1,bindings:[w(`unresolvedCount`,g.unresolvedCount),w(`complete`,g.complete,`read_write`),...S?[w(`traversalState`,S),w(`windingConverged`,k),w(`converged`,g.converged,`read_write`),w(`iterationLimitReached`,g.iterationLimitReached,`read_write`)]:[]],declarations:S?J:void 0,body:`
complete[completeOffset] = u32(unresolvedCount[unresolvedCountOffset] == 0u);
${S?`
let distanceLimitReached = traversalState[traversalStateOffset + DISTANCE_LIMIT_REACHED] != 0u;
let convergedValue = windingConverged[windingConvergedOffset] == 1u && !distanceLimitReached;
converged[convergedOffset] = u32(convergedValue);
iterationLimitReached[iterationLimitReachedOffset] = u32(!convergedValue);`:``}
`})),F}var X=[`complete`,`unresolvedCount`,`iterationCount`,`converged`,`iterationLimitReached`],me=3,he=class{id;spatialContext;cellCount;estimatedCommandNodeCount;grid;inputs;output;tileCount;robustNumerics;distanceSearch;constructor(e){let n=t(e,[`id`,`spatialContext`,`grid`,`positions`,`triangles`,`maximumIterations`,`distanceSearch`,`robustNumerics`,`output`]),r=n.id??`mesh-signed-distance-field`;this.id=r,this.spatialContext=g(`${r} spatialContext`,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`,`meters`],measure:`distance`});let i=this.spatialContext.frame?.crs;if(i!==void 0){let e=_(i);C(r,e.unit?.degreesPerUnit===void 0&&![`EPSG:4258`,`EPSG:4267`,`EPSG:4269`,`EPSG:4979`].includes(e.id),`spatialContext.frame.crs must identify Cartesian coordinates`);let t=(e.unit??this.spatialContext.frame?.unit)?.metersPerUnit;C(r,t!==void 0&&Number.isFinite(t)&&t>0,`spatialContext.frame.crs must resolve to linear units or supply a positive finite frame.unit.metersPerUnit`)}let{dimensions:l,sampleLocation:d,cellCount:p}=ie(r,n.grid),{parameters:m}=t(n.grid,[`parameters`]);this.grid=Object.freeze({dimensions:l,sampleLocation:d,parameters:m}),this.cellCount=p;let{positions:h,triangles:v}=n;this.inputs=Object.freeze({positions:h,triangles:v}),s(m,[`float32`],`${r} grid.parameters`,r),a(r,`grid.parameters`,m,7),s(h,[`float32x3`],`${r} positions`,r),s(v,[`uint32x3`],`${r} triangles`,r),o(r,`triangles.length`,v.length,0,u),o(r,`positions.length`,h.length,+(v.length>0),f);let y=n.maximumIterations===void 0?256:n.maximumIterations;o(r,`maximumIterations`,y,0,256),this.tileCount=Math.min(y,Math.ceil(v.length/64));let b=Math.min(v.length,this.tileCount*64);o(r,`grid cellCount × processed triangles.length (set a lower maximumIterations or reduce inputs)`,p*b,0,I);let x=te(r,n.distanceSearch);if(this.robustNumerics=ge(r,n.robustNumerics),x!==void 0&&b>0){let e=2**Math.ceil(Math.log2(b));this.distanceSearch=Object.freeze({triangleCount:b,leafCapacity:e,maximumIterations:Math.min(x,2*e-1)})}C(r,n.output!=null,`output must supply caller-owned views`);let S=t(n.output,[`distances`,`unsignedDistances`,`windingNumber`,`validity`,`status`]),w=_e(r,S.status);this.output=Object.freeze({...S,status:w});let T=this.getOutputViews();for(let[e,t]of[[`output.distances`,S.distances],[`output.unsignedDistances`,S.unsignedDistances],[`output.windingNumber`,S.windingNumber]])s(t,[`float32`],`${r} ${e}`,r),a(r,e,t,p);s(S.validity,[`uint32`],`${r} output.validity`,r),a(r,`output.validity`,S.validity,p);for(let e of X)s(w[e],[`uint32`],`${r} output.status.${e}`,r),a(r,`output.status.${e}`,w[e],1);let E=new Map;for(let[e,t]of Object.entries(this.getInputViews()))E.set(Z(t),e);let D=new Map;for(let[e,t]of Object.entries(T)){let n=Z(t),i=E.get(n);C(r,i===void 0,`outputs must not share buffers with inputs: ${e} conflicts with ${i}`);let a=D.get(n);C(r,a===void 0,`${e} must use a buffer distinct from ${a}`),D.set(n,e)}let O=this.distanceSearch?3+Math.log2(this.distanceSearch.leafCapacity):this.tileCount;this.estimatedCommandNodeCount=this.tileCount+O+6+me,c(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,cellCount:r,grid:i,inputs:a,output:o,spatialContext:s,tileCount:c,distanceSearch:l,robustNumerics:u}=this,d=[...Object.values(this.getInputViews()),...Object.values(this.getOutputViews())];return n(t,e,d),v(e,t,c>0?d:[i.parameters,...Object.values(this.getOutputViews())],{"grid queries":r*12,"minimum distance":r*(l?8:4),"winding classification and accumulation (each)":r*4,"unresolved flags":r*4,...l&&{"triangle bounds (each)":l.triangleCount*12,"distance BVH node bounds (each)":(2*l.leafCapacity-1)*12,"distance BVH child pairs":(2*l.leafCapacity-1)*8,"distance BVH leaf IDs":l.leafCapacity*4,"distance traversal state":8}}),pe(e,{id:t,cellCount:r,grid:i,...a,output:o,spatialContext:s,tileCount:c,distanceSearch:l,robustNumerics:u})}getInputViews(){return{...this.inputs,"grid.parameters":this.grid.parameters}}getOutputViews(){let{distances:e,unsignedDistances:t,windingNumber:n,validity:r,status:i}=this.output;return{"output.distances":e,"output.unsignedDistances":t,"output.windingNumber":n,"output.validity":r,"output.status.complete":i.complete,"output.status.unresolvedCount":i.unresolvedCount,"output.status.iterationCount":i.iterationCount,"output.status.converged":i.converged,"output.status.iterationLimitReached":i.iterationLimitReached}}};function ge(e,t){return C(e,t===void 0||typeof t==`boolean`,`robustNumerics must be true or false`),t===!0}function Z(e){let t=e.buffer.defaultBuffer;if(!t)return e.buffer;let n=r(t),{handle:i}=n;return typeof i==`object`&&i||typeof i==`function`?i:n}function _e(e,n){return C(e,typeof n==`object`&&!!n,`output.status must supply scalar destinations`),i(e,n,X,e=>`output.status.${String(e)} is unsupported; use ${X.join(`, `)}`),t(n,X)}var Q=64,$=48,ve=k({parameters:M,caption:`An open box leaves some signed distances unresolved near its missing lid.`,createInputs({world:e}){let t=e.width/2,n=e.height/2,r=Math.min(e.width,e.height)*.28,i=t-r,a=t+r,o=n-r,s=n+r,c=-.25,l=.25,u=Float32Array.of(i,o,c,a,o,c,a,s,c,i,s,c,i,o,l,a,o,l,a,s,l,i,s,l),d=Uint32Array.of(0,2,1,0,3,2,0,1,5,0,5,4,1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7),f=e.height-o,p=e.height-s,m=Float32Array.of(i,f,a,f,a,f,a,p,a,p,i,p,i,p,i,f);return{world:e,bounds:[0,0,e.width,e.height],positions:u,triangles:d,outline:m}},build(e,t){let n=3072,r=e.allocate(`parameters`,`float32`,7),i=e.allocate(`distances`,`float32`,n),a=e.allocate(`unsigned-distances`,`float32`,n),o=e.upload(`outline`,`float32x4`,t.outline);e.graph.add(new he({grid:{dimensions:[Q,$,1],sampleLocation:`lattice-point`,parameters:r.view},positions:e.upload(`positions`,`float32x3`,t.positions).view,triangles:e.upload(`triangles`,`uint32x3`,t.triangles).view,output:{distances:i.view,unsignedDistances:a.view,windingNumber:e.allocate(`winding-number`,`float32`,n).view,validity:e.allocate(`validity`,`uint32`,n).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view}}}));let s=t.world.width/Q,c=t.world.height/$;return{outputs:{distances:i,unsignedDistances:a,outline:o},update:e=>r.write(re({origin:[s/2,c/2,e[`origin[2]`]],spacing:[s,c,1],windingTolerance:e.windingTolerance}))}},interaction:{kind:`probe`,hint:`probe mesh distance`,rest:[.58,.55],resolve(e,{inputs:t,outputs:n,peek:r}){let{column:i,row:a,index:o}=A(Q,$,t.bounds,e.x,e.y),s=j(Q,$,t.bounds,i,a),c=r(n.distances)?.[o],l=r(n.unsignedDistances)?.[o],u=`Sampling mesh distance`;return c!==void 0&&Number.isFinite(c)?u=`Signed ${c.toFixed(3)} m`:l!==void 0&&Number.isFinite(l)&&(u=`Unsigned ${l.toFixed(3)} m · sign withheld`),{glyphs:[{shape:`crosshair`,at:s}],readout:u}}},draw:({outputs:e,theme:t})=>[{layer:`lines`,context:!0,segments:e.outline,color:[...t.ink,.7]},{layer:`raster`,values:e.distances,columns:Q,rows:$,ramp:`diverging`,range:[-.3,.3],alpha:.86}]});export{ve as default};