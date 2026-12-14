// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {clamp} from '@math.gl/core/matrix';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {LON_LAT_RING_WGSL} from '../../analysis-core/kernels/lon-lat-ring-wgsl';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {POLYGON_SHELL_RING_WGSL} from '../../analysis-core/ring-assembly/polygon-ring-ranges-wgsl';
import {GEODESIC_WGSL} from './geodesic-wgsl';
import {
  GPU_WGS84_ELLIPSOID,
  type GPUSpatialEllipsoid
} from '../../analysis-core/contracts/spatial-context';
import {
  getVincentyWGSL,
  getSafeguardedVincentyWGSL,
  GPU_GEODESIC_DEFAULT_ITERATIONS
} from './geodesic-kernels';
import {
  COOPERATIVE_BODY_SOURCE,
  COOPERATIVE_LANES,
  getCooperativeSource,
  getRingHelpersSource
} from './feature-measures-cooperative';

/** Coordinate interpretation of `GPUGeometryMeasures`. */
export type GPUGeometryCoordinateSystem = 'planar' | 'spherical' | 'wgs84' | 'geodesic';

/**
 * Words per feature or group in the internal stats column:
 * `[length, signedArea, area, centroidX, centroidY, minX, minY, maxX, maxY, vertexCount, featureCount,
 * argMinX, argMinY, argMaxX, argMaxY, invalidRingCount]` (the extremes are vertex rows, `0xffffffff`
 * when empty; `invalidRingCount` counts geographic rings with ambiguous edges, width above 360
 * degrees or unprepared pole winding, per feature only) stored as u32 words (floats as their bit patterns), so the integer counts are never
 * reinterpreted as subnormal floats that a GPU may flush to zero.
 *
 * @internal
 */
export const GEOMETRY_STATS_STRIDE = 16;

/** Ellipsoid-derived authalic constants in f64; radius uses the semi-major axis unit. @internal */
export function getAuthalicConstants(ellipsoid: GPUSpatialEllipsoid = GPU_WGS84_ELLIPSOID): {
  eccentricitySquared: number;
  authalicRadius: number;
  /** `2 (1 - e^2) / q_p`, the scale from `∫ (1 - e^2 s^2)^-2 ds` to `sin(authalic latitude)`. */
  sinAuthalicScale: number;
  /** `q_p` itself. */
  polarQ: number;
} {
  const {flattening} = ellipsoid;
  const eccentricitySquared = flattening * (2 - flattening);
  const eccentricity = Math.sqrt(eccentricitySquared);
  const polarQ =
    eccentricity === 0
      ? 2
      : 1 +
        ((1 - eccentricitySquared) / (2 * eccentricity)) *
          Math.log((1 + eccentricity) / (1 - eccentricity));
  return {
    eccentricitySquared,
    authalicRadius: ellipsoid.semiMajorAxis * Math.sqrt(polarQ / 2),
    sinAuthalicScale: (2 * (1 - eccentricitySquared)) / polarQ,
    polarQ
  };
}

function getMeasureConstantsSource(
  coordinateSystem: GPUGeometryCoordinateSystem,
  radius: number,
  sphericalAreaRadius: number,
  ellipsoid: GPUSpatialEllipsoid,
  lengthScale: number
): string {
  const authalic = getAuthalicConstants(ellipsoid);
  const eccentricity = Math.sqrt(authalic.eccentricitySquared);
  const areaRadius =
    coordinateSystem === 'spherical' ? sphericalAreaRadius : authalic.authalicRadius;
  return /* wgsl */ `
const LENGTH_SCALE: f32 = ${getWGSLFloatLiteral(lengthScale)};
const RADIUS: f32 = ${getWGSLFloatLiteral(radius)};
const AREA_RADIUS: f32 = ${getWGSLFloatLiteral(areaRadius)};
const WGS84_A: f32 = ${getWGSLFloatLiteral(ellipsoid.semiMajorAxis)};
const WGS84_F: f32 = ${getWGSLFloatLiteral(ellipsoid.flattening)};
const WGS84_E2: f32 = ${getWGSLFloatLiteral(authalic.eccentricitySquared)};
const WGS84_E: f32 = ${getWGSLFloatLiteral(eccentricity)};
const SIN_AUTHALIC_SCALE: f32 = ${getWGSLFloatLiteral(authalic.sinAuthalicScale)};
const POLAR_Q: f32 = ${getWGSLFloatLiteral(authalic.polarQ)};
`;
}

/**
 * WGSL helpers of the WGS84 mode.
 *
 * - Edge lengths use the shared f32 Vincenty inverse (`getVincentyWGSL`); `getWgs84Length(a, b)`,
 *   a legacy helper retained for numerical comparisons, is Lambert's
 *   long-line formula on reduced latitudes β; `β2 - β1` comes
 *   from the midpoint derivative `dβ/dφ` for short spans and from `Δφ - (gap(φ2) - gap(φ1))` with
 *   the small closed-form gap `φ - β` otherwise, so no span subtracts two rounded β values.
 * - `getAuthalicSinDelta(sinOrigin, sinDelta)`: `sin ξ - sin ξ0` for authalic latitude ξ, as
 *   `SIN_AUTHALIC_SCALE * ∫ (1 - e² s²)^-2 ds` over `[s0, s0 + Δs]` by 8-interval composite Simpson
 *   (integrand is smooth; relative error below 1e-8 for any span), so small polygons never subtract
 *   two rounded authalic values.
 * - `getGeodeticFromAuthalic(xi)`: series inverse of the authalic latitude (Snyder 3-18 through
 *   `e^6`, within 2 mm of the exact inverse on WGS84).
 */
const WGS84_WGSL = /* wgsl */ `
fn getWgs84Length(a: vec2<f32>, b: vec2<f32>) -> f32 {
  let phi1 = a.y * GEODESIC_DEGREES_TO_RADIANS;
  let phi2 = b.y * GEODESIC_DEGREES_TO_RADIANS;
  let deltaPhi = (b.y - a.y) * GEODESIC_DEGREES_TO_RADIANS;
  let deltaLambda = geodesicWrapLongitudeDelta(b.x - a.x) * GEODESIC_DEGREES_TO_RADIANS;
  let beta1 = atan2((1.0 - WGS84_F) * sin(phi1), cos(phi1));
  let beta2 = atan2((1.0 - WGS84_F) * sin(phi2), cos(phi2));
  // beta2 - beta1 without subtracting two rounded reduced latitudes: the midpoint derivative
  // dβ/dφ for short spans (error below 1e-10 rad), else deltaPhi minus the difference of the small
  // closed-form gaps phi - beta.
  var halfDifference = 0.5 * (deltaPhi - (getReducedLatitudeGap(phi2) - getReducedLatitudeGap(phi1)));
  if (abs(deltaPhi) < 0.01) {
    let sinMid = sin(0.5 * (phi1 + phi2));
    let cosMid = cos(0.5 * (phi1 + phi2));
    halfDifference = 0.5 * deltaPhi * (1.0 - WGS84_F) /
      (cosMid * cosMid + (1.0 - WGS84_F) * (1.0 - WGS84_F) * sinMid * sinMid);
  }
  let halfSum = 0.5 * (beta1 + beta2);
  let sinHalfDifference = sin(halfDifference);
  let sinHalfLambda = sin(0.5 * deltaLambda);
  let haversine = clamp(
    sinHalfDifference * sinHalfDifference + cos(beta1) * cos(beta2) * sinHalfLambda * sinHalfLambda,
    0.0,
    1.0
  );
  if (haversine <= 0.0) {
    return 0.0;
  }
  let sigma = 2.0 * atan2(sqrt(haversine), sqrt(1.0 - haversine));
  let sinSigma = sin(sigma);
  let sinP = sin(halfSum);
  let cosP = cos(halfSum);
  let cosQ = cos(halfDifference);
  let x = (sigma - sinSigma) * sinP * sinP * cosQ * cosQ / max(1.0 - haversine, 1e-12);
  let y = (sigma + sinSigma) * cosP * cosP * sinHalfDifference * sinHalfDifference / haversine;
  return WGS84_A * (sigma - 0.5 * WGS84_F * (x + y));
}

fn getAuthalicIntegrand(s: f32) -> f32 {
  let denominator = 1.0 - WGS84_E2 * s * s;
  return 1.0 / (denominator * denominator);
}

fn getAuthalicSinDelta(sinOrigin: f32, sinDelta: f32) -> f32 {
  let step = sinDelta / 8.0;
  var sum = getAuthalicIntegrand(sinOrigin) + getAuthalicIntegrand(sinOrigin + sinDelta);
  for (var interval = 1u; interval < 8u; interval++) {
    let weight = select(2.0, 4.0, (interval & 1u) == 1u);
    sum = sum + weight * getAuthalicIntegrand(sinOrigin + f32(interval) * step);
  }
  return SIN_AUTHALIC_SCALE * sum * step / 3.0;
}

fn getSinAuthalic(s: f32) -> f32 {
  if (WGS84_E == 0.0) {
    return s;
  }
  let es = WGS84_E * s;
  let es2 = es * es;
  // atanh(es) / e. For a small eccentricity the f32 quotient (1 + es) / (1 - es) rounds next to 1
  // and its logarithm keeps six digits (1.6 m of latitude on WGS84); the series keeps them all.
  var inverseHyperbolic = log((1.0 + es) / (1.0 - es)) / (2.0 * WGS84_E);
  if (es2 < 0.01) {
    inverseHyperbolic = s * (1.0 + es2 * (1.0 / 3.0 + es2 * (0.2 + es2 * (1.0 / 7.0 + es2 / 9.0))));
  }
  let q = (1.0 - WGS84_E2) * (s / (1.0 - es2) + inverseHyperbolic);
  return q / POLAR_Q;
}

// Snyder (1987) equation 3-18, the inverse series. (17 e^4 / 360 belongs to the forward series
// 3-14; using it here misplaces the latitude by up to 4.8 m on WGS84.)
fn getGeodeticFromAuthalic(xi: f32) -> f32 {
  let e4 = WGS84_E2 * WGS84_E2;
  let e6 = e4 * WGS84_E2;
  return xi +
    (WGS84_E2 / 3.0 + 31.0 * e4 / 180.0 + 517.0 * e6 / 5040.0) * sin(2.0 * xi) +
    (23.0 * e4 / 360.0 + 251.0 * e6 / 3780.0) * sin(4.0 * xi) +
    (761.0 * e6 / 45360.0) * sin(6.0 * xi);
}
`;

/**
 * WGSL of the `'geodesic'` polygon area. Each edge of at least `GEODESIC_AREA_MIN_LENGTH` meters is
 * replaced by its geodesic: the geodesic is sampled with Vincenty's direct solution at the ends
 * and midpoint of every `GEODESIC_AREA_SEGMENT_LENGTH` meter span (at most
 * `GEODESIC_AREA_MAX_SEGMENTS` spans), in the Lambert equal-area coordinates of the area sum
 * (`x` = unwrapped longitude in radians, `y` = authalic sine of latitude relative to the origin).
 * A span contributes the cross product of its chord plus 4/3 of the cross product of its
 * midpoint offset (the exact area of a parabolic segment), so the bulge of the geodesic over the
 * Lambert-straight chord is summed from small local numbers and never from two large areas to the
 * equator. Shorter edges keep the straight chord; nonconverged edges produce NaN.
 */
const GEODESIC_AREA_WGSL = /* wgsl */ `
const GEODESIC_AREA_MIN_LENGTH: f32 = 20000.0;
const GEODESIC_AREA_SEGMENT_LENGTH: f32 = 250000.0;
const GEODESIC_AREA_MAX_SEGMENTS: f32 = 16.0;

fn getGeodesicAreaPoint(
  start: vec2<f32>,
  startX: f32,
  bearing: f32,
  distance: f32,
  origin: vec2<f32>
) -> vec2<f32> {
  let direct = vincentyDirect(start, bearing, distance);
  if (direct.hasLocalDelta) {
    // Keep the small displacement out of global f32 coordinates. Rounding a
    // 51-degree midpoint first quantizes its latitude by about 0.4 m, which
    // alone can exceed a city polygon's area tolerance. Add sine differences
    // rather than latitude differences, so fast math cannot reassociate this
    // into the same lossy global-coordinate subtraction.
    let sineChange = geodesicSinLatitudeDelta(start.y, origin.y) + direct.sinLatitudeDelta;
    return vec2<f32>(
      startX + direct.longitudeDelta * GEODESIC_DEGREES_TO_RADIANS,
      getAuthalicSinDelta(sin(origin.y * GEODESIC_DEGREES_TO_RADIANS), sineChange)
    );
  }
  let point = direct.destination;
  return vec2<f32>(
    startX + (point.x - start.x) * GEODESIC_DEGREES_TO_RADIANS,
    getAreaY(point, origin)
  );
}

fn getGeodesicEdgeCross(
  position: vec2<f32>,
  areaX: f32,
  areaY: f32,
  nextPosition: vec2<f32>,
  nextAreaX: f32,
  nextAreaY: f32,
  origin: vec2<f32>
) -> f32 {
  let inverse = vincentyInverse(position, nextPosition);
  if (!inverse.converged) { return bitcast<f32>(0x7fc00000u | (bitcast<u32>(position.x) & 0u)); }
  if (inverse.distance < GEODESIC_AREA_MIN_LENGTH) {
    return areaX * nextAreaY - nextAreaX * areaY;
  }
  let segments = clamp(ceil(inverse.distance / GEODESIC_AREA_SEGMENT_LENGTH), 1.0, GEODESIC_AREA_MAX_SEGMENTS);
  var total = 0.0;
  var startX = areaX;
  var startY = areaY;
  for (var segment = 0u; segment < u32(segments); segment++) {
    var endX = nextAreaX;
    var endY = nextAreaY;
    if (f32(segment + 1u) < segments) {
      let end = getGeodesicAreaPoint(
        position, areaX, inverse.initialBearing, inverse.distance * f32(segment + 1u) / segments, origin
      );
      endX = end.x;
      endY = end.y;
    }
    let middle = getGeodesicAreaPoint(
      position, areaX, inverse.initialBearing, inverse.distance * (f32(segment) + 0.5) / segments, origin
    );
    let bulge = (middle.x - startX) * (endY - startY) - (endX - startX) * (middle.y - startY);
    total += startX * endY - endX * startY + (4.0 / 3.0) * bulge;
    startX = endX;
    startY = endY;
  }
  return total;
}
`;

/**
 * WGSL of the great-circle polygon area (`edgeModel: 'great-circle'`). The area sum keeps the
 * Lambert chord cross product, which is formed from differences to the feature origin, and
 * subtracts twice `getGreatCircleEdgeBulge(a, b, stepDegrees)`: the signed area, in steradians,
 * between the great-circle arc `a -> b` and the chord that is straight in (longitude, sine of
 * latitude). With `k = sin(middle latitude) / cos(half latitude difference)` and `t = tan(half
 * longitude step)`, the area between the arc and the equator is `2 atan(k t)` and the chord's is
 * `k cos^2(half latitude difference)` times the step, so the bulge is
 * `(2 atan(k t) - k step) + k step sin^2(half latitude difference)`. The first bracket is third
 * order in the step: it is summed from its series `2 k (1 - k^2) sum((-1)^(n+1) (1 + k^2 + ... +
 * k^(2n-2)) t^(2n+1) / (2n+1))` below `t = 0.25` and from `(1 - k) step - 2 atan((1 - k) t / (1 +
 * k t^2))` above, with `1 - k` taken from the exact colatitude of the vertex nearer a pole. No
 * term subtracts two rounded areas, so a ring a few meters across keeps the f32 relative
 * precision of a continental one (5e-7 against binary64 from 10 m to 1000 km squares).
 *
 * A fan of spherical-excess triangles on f32 unit vectors, the earlier form, cancels in the
 * triangle determinant: it returned 60,920 m2 for a 10,008 m2 square.
 */
const GREAT_CIRCLE_AREA_WGSL = /* wgsl */ `
fn getGreatCircleEdgeBulge(a: vec2<f32>, b: vec2<f32>, stepDegrees: f32) -> f32 {
  let deltaLambda = stepDegrees * GEODESIC_DEGREES_TO_RADIANS;
  let halfDeltaPhiDegrees = 0.5 * (b.y - a.y);
  let middleDegrees = 0.5 * (a.y + b.y);
  let cosHalfDeltaPhi = max(cos(halfDeltaPhiDegrees * GEODESIC_DEGREES_TO_RADIANS), 1e-20);
  let sinHalfDeltaPhi = sin(halfDeltaPhiDegrees * GEODESIC_DEGREES_TO_RADIANS);
  let sinMiddle = sin(middleDegrees * GEODESIC_DEGREES_TO_RADIANS);
  // k is at most 1 in magnitude; the bulge is odd in k, so work with |k| and restore the sign.
  let ratio = abs(sinMiddle) / cosHalfDeltaPhi;
  // 1 - k = (sin(90 - |half difference|) - sin(|middle|)) / cos(half difference), as a product:
  // 90 - |half difference| - |middle| is the colatitude of the vertex nearer a pole, exact in f32.
  let colatitudeDegrees = 90.0 - max(abs(a.y), abs(b.y));
  let complement = 2.0 *
    cos(0.5 * (90.0 - abs(halfDeltaPhiDegrees) + abs(middleDegrees)) * GEODESIC_DEGREES_TO_RADIANS) *
    sin(0.5 * colatitudeDegrees * GEODESIC_DEGREES_TO_RADIANS) / cosHalfDeltaPhi;
  let sinHalfLambda = sin(0.5 * deltaLambda);
  let cosHalfLambda = abs(cos(0.5 * deltaLambda));
  var excess = 0.0;
  if (abs(sinHalfLambda) < 0.25 * cosHalfLambda) {
    let tangent = sinHalfLambda / cosHalfLambda;
    let tangentSquared = tangent * tangent;
    let ratioSquared = ratio * ratio;
    var partialSum = 0.0;
    var ratioPower = 1.0;
    var tangentPower = tangent;
    var termSign = 1.0;
    var series = 0.0;
    for (var order = 1u; order <= 6u; order++) {
      partialSum += ratioPower;
      ratioPower *= ratioSquared;
      tangentPower *= tangentSquared;
      series += termSign * partialSum * tangentPower / f32(2u * order + 1u);
      termSign = -termSign;
    }
    excess = 2.0 * ratio * complement * (1.0 + ratio) * series;
  } else {
    // The second argument is positive (a floor keeps atan2(0, 0) out of a 180 degree step,
    // which the ring check already reports as ambiguous).
    excess = complement * deltaLambda - 2.0 * atan2(
      complement * sinHalfLambda * cosHalfLambda,
      max(cosHalfLambda * cosHalfLambda + ratio * sinHalfLambda * sinHalfLambda, 1e-30)
    );
  }
  let bulge = excess + ratio * deltaLambda * sinHalfDeltaPhi * sinHalfDeltaPhi;
  return select(bulge, -bulge, sinMiddle < 0.0);
}
`;

/** Adaptive quadrature uses successive refinements as an error estimate, not a certified bound. */
function getAdaptiveGeodesicAreaWGSL(
  tolerance: number,
  maximumSegments: number,
  areaRadius: number
): string {
  const integration = GEODESIC_AREA_WGSL.replace(
    'fn getGeodesicEdgeCross(',
    'fn integrateGeodesicEdgeCross('
  )
    .replace('  origin: vec2<f32>\n) -> f32 {', '  origin: vec2<f32>,\n  segments: f32\n) -> f32 {')
    .replace(
      /  if \(inverse.distance < GEODESIC_AREA_MIN_LENGTH\) \{[\s\S]*?\n  let segments =[^;]+;/,
      ''
    );
  return (
    integration +
    `
fn getGeodesicEdgeCross(position: vec2f, areaX: f32, areaY: f32, nextPosition: vec2f, nextAreaX: f32, nextAreaY: f32, origin: vec2f) -> f32 {
  var segments = 1u;
  var previous = integrateGeodesicEdgeCross(position, areaX, areaY, nextPosition, nextAreaX, nextAreaY, origin, 1.0);
  for (var refinement = 0u; refinement < 8u; refinement++) {
    segments *= 2u;
    let current = integrateGeodesicEdgeCross(position, areaX, areaY, nextPosition, nextAreaX, nextAreaY, origin, f32(segments));
    if ((bitcast<u32>(current) & 0x7f800000u) == 0x7f800000u) { return current; }
    if (abs(current - previous) / 15.0 <= ${getWGSLFloatLiteral((2 * tolerance) / (areaRadius * areaRadius))}) { return current; }
    previous = current;
    if (segments >= ${maximumSegments}u) { break; }
  }
  return bitcast<f32>(0x7fc00000u | (bitcast<u32>(position.x) & 0u));
}
`
  );
}

/** Properties for {@link createFeatureMeasuresNode}. @internal */
export type FeatureMeasuresNodeProps = {
  id: string;
  operation: string;
  positions: GraphDataView<'float32x2'>;
  /** Vertex offsets per ring (or line, or multi-point). Absent: every ring is one vertex row. */
  ringOffsets?: GraphDataView<'uint32'>;
  /**
   * Feature-to-ring offsets (or, with `polygonOffsets`, feature-to-polygon offsets). Absent: every
   * ring is its own feature.
   */
  featureOffsets?: GraphDataView<'uint32'>;
  /**
   * Polygon-to-ring offsets. When present ring role is decided by position (a ring that starts a
   * polygon is a shell, every other ring a hole), as in GeoArrow.
   */
  polygonOffsets?: GraphDataView<'uint32'>;
  featureCount: number;
  isPolygon: boolean;
  /** Features are point sets: no edges, centroid is the vertex mean. */
  isPoint?: boolean;
  coordinateSystem: GPUGeometryCoordinateSystem;
  /** Use spherical excess for great-circle polygon edges. */
  greatCircleEdges?: boolean;
  radius: number;
  /** Spherical area radius in the context's length unit. */
  areaRadius: number;
  /** Ellipsoid with its semi-major axis in meters. */
  ellipsoid: GPUSpatialEllipsoid;
  ellipsoidalInverse?: 'vincenty' | 'safeguarded';
  geodesicAreaTolerance?: number;
  geodesicAreaMaximumSegments?: number;
  /** Converts ellipsoidal meter lengths to context units; squared for areas. */
  lengthScale: number;
  /** `featureCount * GEOMETRY_STATS_STRIDE` words. */
  featureStats: GraphDataView<'uint32'>;
  /**
   * Rings with more rows than this make a feature cooperative. With `cooperative` false the serial
   * kernel skips such features; with `cooperative` true the kernel measures only them, one 64-lane
   * workgroup per feature. 0 (default) disables the split.
   */
  cooperativeRingRows?: number;
  /** Build the cooperative workgroup-per-feature kernel instead of the serial one. */
  cooperative?: boolean;
};

/**
 * Builds the per-feature measurement kernel: one invocation per feature walks its rings in row
 * order with Neumaier-compensated sums in local coordinates (relative to the feature's first
 * vertex), so results are deterministic and keep f32 precision far from the origin.
 *
 * @internal
 */
export function createFeatureMeasuresNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: FeatureMeasuresNodeProps
): GPUCommandNode<Parameters> {
  const {coordinateSystem} = props;
  const isGeographic = coordinateSystem !== 'planar';
  const isEllipsoidal = coordinateSystem === 'wgs84' || coordinateSystem === 'geodesic';
  const isGeodesic = coordinateSystem === 'geodesic';
  const bindings: WGSLKernelBinding[] = props.positions.length
    ? [{name: 'positions', view: props.positions, type: 'f32', access: 'read'}]
    : [];
  if (props.ringOffsets) {
    bindings.push({name: 'ringOffsets', view: props.ringOffsets, type: 'u32', access: 'read'});
  }
  if (props.featureOffsets) {
    bindings.push({
      name: 'featureOffsets',
      view: props.featureOffsets,
      type: 'u32',
      access: 'read'
    });
  }
  if (props.polygonOffsets) {
    bindings.push({
      name: 'polygonOffsets',
      view: props.polygonOffsets,
      type: 'u32',
      access: 'read'
    });
  }
  bindings.push({
    name: 'featureStats',
    view: props.featureStats,
    type: 'u32',
    access: 'read_write'
  });
  const ringRange = `let ringRange = getFeatureRingRange(index);
  let ringBegin = ringRange.x;
  let ringEnd = ringRange.y;`;
  const lengthSource = {
    planar: 'return length(b - a);',
    spherical: 'return geodesicCentralAngle(a, b) * RADIUS;',
    geodesic: `let inverse = vincentyInverse(a, b);
  if (inverse.converged) {
    return inverse.distance;
  }
  return bitcast<f32>(0x7fc00000u | (bitcast<u32>(a.x) & 0u));`,
    wgs84: `let inverse = vincentyInverse(a, b);
  if (inverse.converged) {
    return inverse.distance;
  }
  return bitcast<f32>(0x7fc00000u | (bitcast<u32>(a.x) & 0u));`
  }[coordinateSystem];
  // Area coordinates: planar local x/y; geographic x = unwrapped longitude in radians,
  // y = sin(latitude) - sin(origin latitude) (authalic for WGS84). Shoelace in these coordinates
  // is the Lambert cylindrical equal-area area.
  const areaYSource = {
    planar: 'return position.y - origin.y;',
    spherical: 'return geodesicSinLatitudeDelta(position.y, origin.y);',
    wgs84:
      'return getAuthalicSinDelta(sin(origin.y * GEODESIC_DEGREES_TO_RADIANS), geodesicSinLatitudeDelta(position.y, origin.y));',
    geodesic:
      'return getAuthalicSinDelta(sin(origin.y * GEODESIC_DEGREES_TO_RADIANS), geodesicSinLatitudeDelta(position.y, origin.y));'
  }[coordinateSystem];
  const polygonCentroidY = {
    planar: 'origin.y + centroid.y',
    spherical:
      'asin(clamp(sin(origin.y * GEODESIC_DEGREES_TO_RADIANS) + centroid.y, -1.0, 1.0)) * GEODESIC_RADIANS_TO_DEGREES',
    wgs84:
      'getGeodeticFromAuthalic(asin(clamp(getSinAuthalic(sin(origin.y * GEODESIC_DEGREES_TO_RADIANS)) + centroid.y, -1.0, 1.0))) * GEODESIC_RADIANS_TO_DEGREES',
    geodesic:
      'getGeodeticFromAuthalic(asin(clamp(getSinAuthalic(sin(origin.y * GEODESIC_DEGREES_TO_RADIANS)) + centroid.y, -1.0, 1.0))) * GEODESIC_RADIANS_TO_DEGREES'
  }[coordinateSystem];
  const edgeCrossSource = props.greatCircleEdges
    ? `var edgeCross = cross;
      if (IS_POLYGON) {
        // Lambert chord from local differences, less twice the great-circle bulge over it.
        edgeCross = cross - 2.0 * getGreatCircleEdgeBulge(
          position, nextPosition, lonLatRingStep(position, nextPosition));
      }`
    : isGeodesic
      ? `var edgeCross = cross;
      if (IS_POLYGON) {
        edgeCross = getGeodesicEdgeCross(position, areaX, areaY, nextPosition, nextAreaX, nextAreaY, origin);
      }`
      : 'let edgeCross = cross;';
  const commonDeclarations = `
const ROW_COUNT: u32 = ${props.positions.length}u;
const RING_COUNT: u32 = ${props.ringOffsets ? props.ringOffsets.length - 1 : props.positions.length}u;
const IS_POLYGON: bool = ${props.isPolygon};
const IS_POINT: bool = ${props.isPoint ?? false};
const FIRST_RING_EXTERIOR: bool = ${Boolean(props.polygonOffsets)};
${
  props.polygonOffsets
    ? `const POLYGON_COUNT: u32 = ${props.polygonOffsets.length - 1}u;

${POLYGON_SHELL_RING_WGSL}`
    : `fn isShellRing(ring: u32, isFirstRing: bool) -> bool {
  return isFirstRing;
}`
}
const IS_GEOGRAPHIC: bool = ${isGeographic};
const STATS_STRIDE: u32 = ${GEOMETRY_STATS_STRIDE}u;
${GEODESIC_WGSL}
${getMeasureConstantsSource(coordinateSystem, props.radius, props.areaRadius, props.ellipsoid, props.lengthScale)}
${
  isEllipsoidal
    ? `${(props.ellipsoidalInverse === 'safeguarded' ? getSafeguardedVincentyWGSL : getVincentyWGSL)(GPU_GEODESIC_DEFAULT_ITERATIONS, props.ellipsoid)}
${WGS84_WGSL}`
    : ''
}

${LON_LAT_RING_WGSL}
${props.greatCircleEdges ? GREAT_CIRCLE_AREA_WGSL : ''}
fn isAmbiguousEdge(first: vec2<f32>, second: vec2<f32>) -> bool {
  if (!IS_POLYGON) { return ${isEllipsoidal ? '!vincentyInverse(first, second).converged' : 'false'}; }
  return ${isEllipsoidal ? '!vincentyInverse(first, second).converged || ' : ''}${props.greatCircleEdges ? 'lonLatIsAmbiguousGreatCircleEdge' : 'lonLatIsAmbiguousLinearEdge'}(first, second);
}

fn getPosition(row: u32) -> vec2<f32> {
  return ${props.positions.length ? 'vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u])' : 'vec2<f32>(0.0)'};
}

fn getEdgeLength(a: vec2<f32>, b: vec2<f32>) -> f32 {
  ${lengthSource}
}

fn getAreaY(position: vec2<f32>, origin: vec2<f32>) -> f32 {
  ${areaYSource}
}
${isGeodesic ? (props.geodesicAreaTolerance !== undefined ? getAdaptiveGeodesicAreaWGSL(props.geodesicAreaTolerance, props.geodesicAreaMaximumSegments ?? 256, props.areaRadius) : GEODESIC_AREA_WGSL) : ''}

${COMPENSATED_SUM_WGSL}

fn writeStat(feature: u32, slot: u32, value: f32) {
  featureStats[featureStatsOffset + feature * STATS_STRIDE + slot] = bitcast<u32>(value);
}
`;
  // Final per-feature statistics from the accumulators; `prefix` qualifies them (`acc.` in the cooperative kernel).
  const getTailSource = (prefix: string): string =>
    `  let crossSum = getCompensated(areaSum);
  let totalLength = getCompensated(lengthSum);
  let areaScale = select(1.0, AREA_RADIUS * AREA_RADIUS, IS_GEOGRAPHIC);
  let invalidNan = bitcast<f32>(0x7fc00000u | (index & 0u));
  let isInvalid = invalidRings > 0u;
  let signedArea = select(select(0.0, 0.5 * crossSum * areaScale, IS_POLYGON), invalidNan, isInvalid);
  var centroid = vertexSum / f32(vertexCount);
  if(!IS_POINT && !IS_POLYGON && totalLength==0.0 && fallbackCount>0u){centroid=fallbackSum/f32(fallbackCount);}
  var centroidX = origin.x + centroid.x;
  var centroidY = origin.y + centroid.y;
  // Centroids use the straight (Lambert) edges even when the area follows geodesics.
  let straightCrossSum = getCompensated(straightSum);
  if (IS_POLYGON && straightCrossSum != 0.0) {
    centroid = vec2<f32>(getCompensated(momentX), getCompensated(momentY)) / (3.0 * straightCrossSum);
    if (IS_GEOGRAPHIC) {
      centroidX = origin.x + centroid.x * GEODESIC_RADIANS_TO_DEGREES;
    } else {
      centroidX = origin.x + centroid.x;
    }
    centroidY = ${polygonCentroidY};
  } else if (!IS_POLYGON && totalLength > 0.0) {
    centroid = vec2<f32>(getCompensated(lineMomentX), getCompensated(lineMomentY)) / totalLength;
    centroidX = origin.x + centroid.x;
    centroidY = origin.y + centroid.y;
  }
  // Convert once before both feature output and group reduction, shared with the cooperative path.
  writeStat(index, 0u, totalLength * LENGTH_SCALE);
  writeStat(index, 1u, signedArea * LENGTH_SCALE * LENGTH_SCALE);
  writeStat(index, 2u, abs(signedArea) * LENGTH_SCALE * LENGTH_SCALE);
  writeStat(index, 3u, select(centroidX, invalidNan, isInvalid));
  writeStat(index, 4u, select(centroidY, invalidNan, isInvalid));
  let boundsOrigin=select(vec2<f32>(0.0),origin,IS_GEOGRAPHIC);
  writeStat(index, 5u, boundsOrigin.x + boundsMin.x);
  writeStat(index, 6u, boundsOrigin.y + boundsMin.y);
  writeStat(index, 7u, boundsOrigin.x + boundsMax.x);
  writeStat(index, 8u, boundsOrigin.y + boundsMax.y);
  featureStats[featureStatsOffset + index * STATS_STRIDE + 9u] = vertexCount;
  featureStats[featureStatsOffset + index * STATS_STRIDE + 10u] = 1u;
  for (var slot = 0u; slot < 4u; slot++) {
    featureStats[featureStatsOffset + index * STATS_STRIDE + 11u + slot] = extremeRows[slot];
  }
  featureStats[featureStatsOffset + index * STATS_STRIDE + 15u] = invalidRings;`.replace(
      /\b(invalidRings|areaSum|lengthSum|vertexSum|vertexCount|fallbackSum|fallbackCount|straightSum|momentX|momentY|lineMomentX|lineMomentY|boundsMin|boundsMax|extremeRows)\b/g,
      name => `${prefix}${name}`
    );

  const cooperativeRingRows = props.cooperativeRingRows ?? 0;
  const ringHelpers = getRingHelpersSource(
    {
      hasRingOffsets: Boolean(props.ringOffsets),
      hasFeatureOffsets: Boolean(props.featureOffsets),
      hasPolygonOffsets: Boolean(props.polygonOffsets)
    },
    cooperativeRingRows
  );
  if (props.cooperative) {
    // Every cooperative feature owns more than `cooperativeRingRows` rows, which bounds how many
    // there can be and so how many workgroups are worth launching; they stride over the features.
    const groupCount = clamp(
      Math.floor(props.positions.length / (cooperativeRingRows + 1)),
      1,
      props.featureCount
    );
    return createWGSLKernelNode<Parameters>(graph, {
      id: props.id,
      operation: props.operation,
      variant: 'feature-measures-cooperative',
      bindings,
      workgroupSize: COOPERATIVE_LANES,
      invocationCount: groupCount * COOPERATIVE_LANES,
      guardIndex: false,
      declarations: `${commonDeclarations}
${ringHelpers}
${getCooperativeSource({
  groupCount,
  featureCount: props.featureCount,
  edgeCrossSource,
  tail: getTailSource('acc.')
})}`,
      body: COOPERATIVE_BODY_SOURCE
    });
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'feature-measures',
    bindings,
    invocationCount: props.featureCount,
    declarations: `${commonDeclarations}\n${ringHelpers}`,
    body: /* wgsl */ `
  ${cooperativeRingRows > 0 ? 'if (isCooperativeFeature(index)) {\n    return;\n  }' : ''}
  ${ringRange}
  // Local origin: the first vertex of the first non-empty ring.
  var origin = vec2<f32>(0.0);
  var hasVertex = false;
  for (var ring = ringBegin; ring < ringEnd; ring++) {
    let ringRows = getRingRows(ring);
    let rowBegin = ringRows.x;
    let rowEnd = rowBegin + ringRows.y;
    if (rowEnd > rowBegin) {
      origin = getPosition(rowBegin);
      hasVertex = true;
      break;
    }
  }
  // A runtime operand keeps the NaN out of const-expression evaluation, where it is an error.
  let nan = bitcast<f32>(0x7fc00000u | (index & 0u));
  if (!hasVertex) {
    writeStat(index, 0u, 0.0);
    writeStat(index, 1u, 0.0);
    writeStat(index, 2u, 0.0);
    for (var slot = 3u; slot < 9u; slot++) {
      writeStat(index, slot, nan);
    }
    featureStats[featureStatsOffset + index * STATS_STRIDE + 9u] = 0u;
    featureStats[featureStatsOffset + index * STATS_STRIDE + 10u] = 1u;
    for (var slot = 11u; slot < 15u; slot++) {
      featureStats[featureStatsOffset + index * STATS_STRIDE + slot] = 0xffffffffu;
    }
    featureStats[featureStatsOffset + index * STATS_STRIDE + 15u] = 0u;
    return;
  }
  var lengthSum = vec2<f32>(0.0);
  var areaSum = vec2<f32>(0.0);
  var momentX = vec2<f32>(0.0);
  var momentY = vec2<f32>(0.0);
  var lineMomentX = vec2<f32>(0.0);
  var lineMomentY = vec2<f32>(0.0);
  var vertexSum = vec2<f32>(0.0);
  var fallbackSum=vec2<f32>(0.0);
  var fallbackCount=0u;
  // Finite sentinels are valid WGSL constant expressions. Row ties below also admit FLT_MAX.
  var boundsMin = vec2<f32>(bitcast<f32>(0x7f7fffffu));
  var boundsMax = vec2<f32>(bitcast<f32>(0xff7fffffu));
  var vertexCount = 0u;
  var extremeRows = vec4<u32>(0xffffffffu);
  var straightSum = vec2<f32>(0.0);
  var invalidRings = 0u;
  var isFirstRing = true;
  for (var ring = ringBegin; ring < ringEnd; ring++) {
    let ringRows = getRingRows(ring);
    let rowBegin = ringRows.x;
    let rowEnd = rowBegin + ringRows.y;
    let rowCount = rowEnd - rowBegin;
    if (rowCount == 0u) {
      continue;
    }
    vertexCount += rowCount;
    var ringArea = vec2<f32>(0.0);
    var ringStraightArea = vec2<f32>(0.0);
    var ringMomentX = vec2<f32>(0.0);
    var ringMomentY = vec2<f32>(0.0);
    var ringWinding = 0.0;
    var ringMinimumLongitude = 0.0;
    var ringMaximumLongitude = 0.0;
    var ringAmbiguousEdges = 0u;
    let firstPosition = getPosition(rowBegin);
    // Local display coordinates (degrees for geographic, longitudes unwrapped along the ring).
    var local = firstPosition - origin;
    if (IS_GEOGRAPHIC) {
      local.x = geodesicLongitudeDelta(origin.x, firstPosition.x);
    }
    let firstLocal = local;
    if(!IS_POINT && !IS_POLYGON){fallbackSum+=firstLocal;fallbackCount+=1u;}
    var areaX = local.x;
    if (IS_GEOGRAPHIC) {
      areaX = local.x * GEODESIC_DEGREES_TO_RADIANS;
    }
    var areaY = getAreaY(firstPosition, origin);
    var position = firstPosition;
    let edgeCount = select(rowCount - 1u, rowCount, IS_POLYGON);
    for (var vertex = 0u; vertex < rowCount; vertex++) {
      // Coordinate order, then row order: FLT_MAX can equal the finite sentinel.
      let boundsPosition=select(getPosition(rowBegin+vertex),local,IS_GEOGRAPHIC);
    if (boundsPosition.x < boundsMin.x || (boundsPosition.x == boundsMin.x && rowBegin + vertex < extremeRows.x)) {
        extremeRows.x = rowBegin + vertex;
      }
    if (boundsPosition.y < boundsMin.y || (boundsPosition.y == boundsMin.y && rowBegin + vertex < extremeRows.y)) {
        extremeRows.y = rowBegin + vertex;
      }
    if (boundsPosition.x > boundsMax.x || (boundsPosition.x == boundsMax.x && rowBegin + vertex < extremeRows.z)) {
        extremeRows.z = rowBegin + vertex;
      }
    if (boundsPosition.y > boundsMax.y || (boundsPosition.y == boundsMax.y && rowBegin + vertex < extremeRows.w)) {
        extremeRows.w = rowBegin + vertex;
      }
      boundsMin = min(boundsMin, boundsPosition);
      boundsMax = max(boundsMax, boundsPosition);
      vertexSum += local;
      if (IS_POINT) {
        // Point sets have no edges; longitudes unwrap against the shared origin.
        if (vertex + 1u < rowCount) {
          let nextPoint = getPosition(rowBegin + vertex + 1u);
          local = nextPoint - origin;
          if (IS_GEOGRAPHIC) {
            local.x = geodesicLongitudeDelta(origin.x, nextPoint.x);
          }
        }
        continue;
      }
      if (vertex >= edgeCount) {
        break;
      }
      let nextRow = select(rowBegin + vertex + 1u, rowBegin, vertex + 1u == rowCount);
      let nextPosition = getPosition(nextRow);
      var nextLocal = nextPosition - origin;
      if (IS_GEOGRAPHIC) {
        nextLocal = vec2<f32>(
          local.x + lonLatRingStep(position, nextPosition),
          nextPosition.y - origin.y
        );
      }
      if (vertex + 1u == rowCount) {
        // Closing edge: return to the ring's first local coordinates.
        nextLocal = firstLocal;
      }
      var nextAreaX = nextLocal.x;
      if (IS_GEOGRAPHIC) {
        nextAreaX = nextLocal.x * GEODESIC_DEGREES_TO_RADIANS;
      }
      let nextAreaY = getAreaY(nextPosition, origin);
      if (IS_POLYGON && IS_GEOGRAPHIC) {
        ringWinding += lonLatRingStep(position, nextPosition);
        ringMinimumLongitude = min(ringMinimumLongitude, ringWinding);
        ringMaximumLongitude = max(ringMaximumLongitude, ringWinding);
      }
      if (IS_GEOGRAPHIC) { ringAmbiguousEdges += select(0u, 1u, isAmbiguousEdge(position, nextPosition)); }
      let edgeLength = getEdgeLength(position, nextPosition);
      addCompensated(&lengthSum, edgeLength);
      addCompensated(&lineMomentX, edgeLength * 0.5 * (local.x + nextLocal.x));
      addCompensated(&lineMomentY, edgeLength * 0.5 * (local.y + nextLocal.y));
      let cross = areaX * nextAreaY - nextAreaX * areaY;
      ${edgeCrossSource}
      if (IS_GEOGRAPHIC && (bitcast<u32>(edgeCross) & 0x7f800000u) == 0x7f800000u) { ringAmbiguousEdges += 1u; }
      addCompensated(&ringArea, edgeCross);
      addCompensated(&ringStraightArea, cross);
      addCompensated(&ringMomentX, (areaX + nextAreaX) * cross);
      addCompensated(&ringMomentY, (areaY + nextAreaY) * cross);
      position = nextPosition;
      local = nextLocal;
      areaX = nextAreaX;
      areaY = nextAreaY;
    }
    if (IS_GEOGRAPHIC && (ringAmbiguousEdges > 0u || (IS_POLYGON && (lonLatIsPoleWinding(ringWinding) || ringMaximumLongitude - ringMinimumLongitude > 360.0)))) {
      invalidRings += 1u;
    }
    var ringFactor = 1.0;
    if (FIRST_RING_EXTERIOR) {
      let ringSign = select(-1.0, 1.0, getCompensated(ringArea) >= 0.0);
      ringFactor = select(-1.0, 1.0, isShellRing(ring, isFirstRing)) * ringSign;
    }
    addCompensated(&areaSum, ringFactor * getCompensated(ringArea));
    addCompensated(&straightSum, ringFactor * getCompensated(ringStraightArea));
    addCompensated(&momentX, ringFactor * getCompensated(ringMomentX));
    addCompensated(&momentY, ringFactor * getCompensated(ringMomentY));
    isFirstRing = false;
  }
${getTailSource('')}`
  });
}

/** Optional per-row outputs written by {@link createMeasuresScatterNode}. @internal */
export type GeometryMeasureColumns = {
  lengths?: GraphDataView<'float32'>;
  areas?: GraphDataView<'float32'>;
  centroids?: GraphDataView<'float32x2'>;
  bounds?: GraphDataView<'float32x4'>;
  vertexCounts?: GraphDataView<'uint32'>;
  extremeVertices?: GraphDataView<'uint32x4'>;
  featureCounts?: GraphDataView<'uint32'>;
};

/**
 * Copies a packed stats column into the requested output columns, one invocation per row.
 *
 * @internal
 */
export function createMeasuresScatterNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    rowCount: number;
    stats: GraphDataView<'uint32'>;
    columns: GeometryMeasureColumns;
  }
): GPUCommandNode<Parameters> {
  const {columns} = props;
  const bindings: WGSLKernelBinding[] = [
    {name: 'stats', view: props.stats, type: 'u32', access: 'read'}
  ];
  const statements: string[] = [];
  const addColumn = (
    name: keyof GeometryMeasureColumns,
    type: 'f32' | 'u32',
    statement: string
  ) => {
    const view = columns[name];
    if (view) {
      bindings.push({name, view, type, access: 'read_write'});
      statements.push(statement);
    }
  };
  addColumn('lengths', 'f32', 'lengths[lengthsOffset + index] = getStat(0u);');
  addColumn('areas', 'f32', 'areas[areasOffset + index] = getStat(2u);');
  addColumn(
    'centroids',
    'f32',
    `centroids[centroidsOffset + 2u * index] = getStat(3u);
  centroids[centroidsOffset + 2u * index + 1u] = getStat(4u);`
  );
  addColumn(
    'bounds',
    'f32',
    `for (var corner = 0u; corner < 4u; corner++) {
    bounds[boundsOffset + 4u * index + corner] = getStat(5u + corner);
  }`
  );
  addColumn('vertexCounts', 'u32', 'vertexCounts[vertexCountsOffset + index] = getStatBits(9u);');
  addColumn(
    'extremeVertices',
    'u32',
    `for (var corner = 0u; corner < 4u; corner++) {
    extremeVertices[extremeVerticesOffset + 4u * index + corner] = getStatBits(11u + corner);
  }`
  );
  addColumn(
    'featureCounts',
    'u32',
    'featureCounts[featureCountsOffset + index] = getStatBits(10u);'
  );
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'scatter',
    bindings,
    invocationCount: props.rowCount,
    declarations: `const STATS_STRIDE: u32 = ${GEOMETRY_STATS_STRIDE}u;
var<private> row: u32;

fn getStatBits(slot: u32) -> u32 {
  return stats[statsOffset + row * STATS_STRIDE + slot];
}

fn getStat(slot: u32) -> f32 {
  return bitcast<f32>(getStatBits(slot));
}`,
    body: `row = index;
  ${statements.join('\n  ')}`
  });
}

/**
 * Prepares group sort keys: `min(groupId, groupCount)` keys and feature-row values.
 *
 * @internal
 */
export function createGroupSortPrepareNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    groupIds: GraphDataView<'uint32'>;
    groupCount: number;
    sortKeys: GraphDataView<'uint32'>;
    sortValues: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'group-sort-prepare',
    bindings: [
      {name: 'groupIds', view: props.groupIds, type: 'u32', access: 'read'},
      {name: 'sortKeys', view: props.sortKeys, type: 'u32', access: 'read_write'},
      {name: 'sortValues', view: props.sortValues, type: 'u32', access: 'read_write'}
    ],
    invocationCount: props.groupIds.length,
    declarations: `const GROUP_COUNT: u32 = ${props.groupCount}u;`,
    body: `sortKeys[sortKeysOffset + index] = min(groupIds[groupIdsOffset + index], GROUP_COUNT);
  sortValues[sortValuesOffset + index] = index;`
  });
}

const GROUP_WORKGROUP_SIZE = 128;
const GROUP_SUM_SLOTS = 11;

/** Whole-turn alignment of a feature interval to the first group interval. @internal */
export const GEOMETRY_GROUP_INTERVAL_WGSL = /* wgsl */ `fn getGeometryGroupIntervalTurn(reference: vec2<f32>, feature: vec2<f32>) -> f32 {
  // Align centers, not minima: a contained endpoint of a wide interval must stay contained.
  let referenceCenter = 0.5 * reference.x + 0.5 * reference.y;
  let featureCenter = 0.5 * feature.x + 0.5 * feature.y;
  let turn = 360.0 * round((referenceCenter - featureCenter) / 360.0);
  return select(turn, 0.0, turn == 0.0);
}`;

/**
 * Reduces feature stats into group stats with one workgroup per group: strided per-thread partials
 * over the group's features in sorted (ascending feature row) order, then a fixed binary tree, so
 * results are bitwise reproducible. The group centroid is the weighted mean of feature centroids
 * (weights are areas for polygons, lengths for lines), falling back to the unweighted mean when
 * the total weight is zero.
 * @internal
 */
export function createGroupReduceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    isPolygon: boolean;
    isPoint?: boolean;
    /** Longitude/latitude centroids: group centroids are weighted 3D unit-vector means. */
    isGeographic?: boolean;
    groupCount: number;
    sortedIndices: GraphDataView<'uint32'>;
    groupOffsets: GraphDataView<'uint32'>;
    featureStats: GraphDataView<'uint32'>;
    groupStats: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'group-reduce',
    bindings: [
      {name: 'sortedIndices', view: props.sortedIndices, type: 'u32', access: 'read'},
      {name: 'groupOffsets', view: props.groupOffsets, type: 'u32', access: 'read'},
      {name: 'featureStats', view: props.featureStats, type: 'u32', access: 'read'},
      {name: 'groupStats', view: props.groupStats, type: 'u32', access: 'read_write'}
    ],
    workgroupSize: GROUP_WORKGROUP_SIZE,
    invocationCount: props.groupCount * GROUP_WORKGROUP_SIZE,
    guardIndex: false,
    declarations: `const STATS_STRIDE: u32 = ${GEOMETRY_STATS_STRIDE}u;
const SUM_SLOTS: u32 = ${GROUP_SUM_SLOTS}u;
const IS_POLYGON: bool = ${props.isPolygon};
const IS_POINT: bool = ${props.isPoint ?? false};
const IS_GEOGRAPHIC: bool = ${props.isGeographic ?? false};
const ROW_COUNT: u32 = ${props.sortedIndices.length}u;
const DEGREES_TO_RADIANS: f32 = 0.017453292519943295;
const RADIANS_TO_DEGREES: f32 = 57.2957795130823;
${GEOMETRY_GROUP_INTERVAL_WGSL}
// Slots: length, signedArea, area, weight, weightedX, weightedY, meanX, meanY, centroidCount,
// weightedZ, meanZ. Geographic groups sum unit vectors (x, y, z) in the X, Y, Z slots, so the
// centroid is the spherical mean and longitudes are never averaged naively across the antimeridian.
var<workgroup> partialSums: array<array<f32, ${GROUP_SUM_SLOTS}>, ${GROUP_WORKGROUP_SIZE}>;
var<workgroup> partialMinimum: array<vec2<f32>, ${GROUP_WORKGROUP_SIZE}>;
var<workgroup> partialMaximum: array<vec2<f32>, ${GROUP_WORKGROUP_SIZE}>;
var<workgroup> partialVertices: array<u32, ${GROUP_WORKGROUP_SIZE}>;
var<workgroup> firstBoundRow: atomic<u32>;

fn getFeatureStat(word: u32) -> f32 {
  return bitcast<f32>(featureStats[word]);
}`,
    // No early return: every invocation of a workgroup must reach the barriers.
    body: `let group = index / ${GROUP_WORKGROUP_SIZE}u;
  let isInRange = index < INVOCATION_COUNT;
  var sums: array<f32, ${GROUP_SUM_SLOTS}>;
  for (var slot = 0u; slot < SUM_SLOTS; slot++) {
    sums[slot] = 0.0;
  }
  // Every finite bound fits, including equality with these sentinels.
  var minimum = vec2<f32>(bitcast<f32>(0x7f7fffffu));
  var maximum = vec2<f32>(bitcast<f32>(0xff7fffffu));
  var vertices = 0u;
  var begin = 0u;
  var end = 0u;
  if (localInvocationIndex == 0u) { atomicStore(&firstBoundRow, ROW_COUNT); }
  workgroupBarrier();
  if (isInRange) {
    begin = groupOffsets[groupOffsetsOffset + group];
    end = min(groupOffsets[groupOffsetsOffset + group + 1u], ROW_COUNT);
    if (IS_GEOGRAPHIC) {
      for (var row = begin + localInvocationIndex; row < end; row += ${GROUP_WORKGROUP_SIZE}u) {
        let base = featureStatsOffset + sortedIndices[sortedIndicesOffset + row] * STATS_STRIDE;
        if (featureStats[base + 9u] > 0u) { atomicMin(&firstBoundRow, row); }
      }
    }
  }
  workgroupBarrier();
  var referenceInterval = vec2<f32>(0.0);
  let referenceRow = atomicLoad(&firstBoundRow);
  if (IS_GEOGRAPHIC && referenceRow < end) {
    let base = featureStatsOffset + sortedIndices[sortedIndicesOffset + referenceRow] * STATS_STRIDE;
    referenceInterval = vec2<f32>(getFeatureStat(base + 5u), getFeatureStat(base + 7u));
  }
  if (isInRange) {
    for (var row = begin + localInvocationIndex; row < end; row += ${GROUP_WORKGROUP_SIZE}u) {
      let base = featureStatsOffset + sortedIndices[sortedIndicesOffset + row] * STATS_STRIDE;
      let vertexCount = featureStats[base + 9u];
      let featureLength = getFeatureStat(base);
      let featureArea = getFeatureStat(base + 2u);
      sums[0] += featureLength;
      sums[1] += getFeatureStat(base + 1u);
      sums[2] += featureArea;
      if (vertexCount > 0u) {
        let centroid = vec2<f32>(getFeatureStat(base + 3u), getFeatureStat(base + 4u));
        var weight = select(featureLength, featureArea, IS_POLYGON);
        if (IS_POINT) {
          weight = f32(vertexCount);
        }
        var point = vec3<f32>(centroid.x, centroid.y, 0.0);
        if (IS_GEOGRAPHIC) {
          let longitude = centroid.x * DEGREES_TO_RADIANS;
          let latitude = centroid.y * DEGREES_TO_RADIANS;
          let cosLatitude = sin((90.0 - abs(centroid.y)) * DEGREES_TO_RADIANS);
          point = vec3<f32>(cosLatitude * cos(longitude), cosLatitude * sin(longitude), sin(latitude));
        }
        sums[3] += weight;
        sums[4] += weight * point.x;
        sums[5] += weight * point.y;
        sums[9] += weight * point.z;
        sums[6] += point.x;
        sums[7] += point.y;
        sums[10] += point.z;
        sums[8] += 1.0;
        var featureMinimum = vec2<f32>(getFeatureStat(base + 5u), getFeatureStat(base + 6u));
        var featureMaximum = vec2<f32>(getFeatureStat(base + 7u), getFeatureStat(base + 8u));
        if (IS_GEOGRAPHIC) {
          // Translate the complete interval by one whole turn, never wrap its two ends separately.
          let turn = getGeometryGroupIntervalTurn(referenceInterval, vec2<f32>(featureMinimum.x, featureMaximum.x));
          featureMinimum.x += turn;
          featureMaximum.x += turn;
        }
        minimum = min(minimum, featureMinimum);
        maximum = max(maximum, featureMaximum);
        vertices += vertexCount;
      }
    }
  }
  for (var slot = 0u; slot < SUM_SLOTS; slot++) {
    partialSums[localInvocationIndex][slot] = sums[slot];
  }
  partialMinimum[localInvocationIndex] = minimum;
  partialMaximum[localInvocationIndex] = maximum;
  partialVertices[localInvocationIndex] = vertices;
  workgroupBarrier();
  for (var stride = ${GROUP_WORKGROUP_SIZE / 2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      let other = localInvocationIndex + stride;
      for (var slot = 0u; slot < SUM_SLOTS; slot++) {
        partialSums[localInvocationIndex][slot] += partialSums[other][slot];
      }
      partialMinimum[localInvocationIndex] = min(partialMinimum[localInvocationIndex], partialMinimum[other]);
      partialMaximum[localInvocationIndex] = max(partialMaximum[localInvocationIndex], partialMaximum[other]);
      partialVertices[localInvocationIndex] += partialVertices[other];
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    let base = groupStatsOffset + group * STATS_STRIDE;
    let nan = bitcast<f32>(0x7fc00000u | (group & 0u));
    let weight = partialSums[0][3];
    let centroidCount = partialSums[0][8];
    var centroid = vec2<f32>(nan);
    var sumVector = vec3<f32>(nan);
    if (weight > 0.0) {
      sumVector = vec3<f32>(partialSums[0][4], partialSums[0][5], partialSums[0][9]) / weight;
    } else if (centroidCount > 0.0) {
      sumVector = vec3<f32>(partialSums[0][6], partialSums[0][7], partialSums[0][10]) / centroidCount;
    }
    if (IS_GEOGRAPHIC) {
      // Antipodal members cancel to a zero vector, which has no direction: NaN.
      let horizontal = length(sumVector.xy);
      if (horizontal + abs(sumVector.z) > 1e-6) {
        centroid = vec2<f32>(
          atan2(sumVector.y, sumVector.x) * RADIANS_TO_DEGREES,
          atan2(sumVector.z, horizontal) * RADIANS_TO_DEGREES
        );
      }
    } else {
      centroid = sumVector.xy;
    }
    groupStats[base] = bitcast<u32>(partialSums[0][0]);
    groupStats[base + 1u] = bitcast<u32>(partialSums[0][1]);
    groupStats[base + 2u] = bitcast<u32>(partialSums[0][2]);
    groupStats[base + 3u] = bitcast<u32>(centroid.x);
    groupStats[base + 4u] = bitcast<u32>(centroid.y);
    let hasBounds = centroidCount > 0.0;
    groupStats[base + 5u] = bitcast<u32>(select(nan, partialMinimum[0].x, hasBounds));
    groupStats[base + 6u] = bitcast<u32>(select(nan, partialMinimum[0].y, hasBounds));
    groupStats[base + 7u] = bitcast<u32>(select(nan, partialMaximum[0].x, hasBounds));
    groupStats[base + 8u] = bitcast<u32>(select(nan, partialMaximum[0].y, hasBounds));
    groupStats[base + 9u] = partialVertices[0];
    groupStats[base + 10u] = end - begin;
  }`
  });
}
