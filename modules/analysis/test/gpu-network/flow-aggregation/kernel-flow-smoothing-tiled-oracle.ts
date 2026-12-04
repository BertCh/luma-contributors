// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Flow = readonly [origin: number, destination: number, weight: number];

type FlowSmoothingScene = {
  positions: readonly number[];
  locationWeights: readonly number[];
  neighborhoodSize: number;
  bandwidthRatio: number;
  flows: readonly Flow[];
  /** Spherical fixtures lie on the equator and span less than 180 degrees. */
  sphereRadius?: number;
};

/** Interpret an encoded float32 as an integer multiple of the least positive subnormal. */
function getExactWeight(value: number): bigint | number {
  if (!Number.isFinite(value)) return value;
  const bits = new Uint32Array(Float32Array.of(value).buffer)[0];
  const exponent = (bits >>> 23) & 255;
  const fraction = bits & 0x7fffff;
  const magnitude =
    exponent === 0 ? BigInt(fraction) : BigInt(0x800000 + fraction) << BigInt(exponent - 1);
  return bits >>> 31 ? -magnitude : magnitude;
}

/**
 * Binary64 oracle for planar or equatorial inputs. It sorts each distance row, walks complete
 * equal-distance shells, and directly adds each present flow times both endpoint kernels.
 * Missing flows contribute zero to the numerator and still occupy positions in the denominator.
 */
export function computeFlowSmoothingOracle(scene: FlowSmoothingScene) {
  const positions = Float32Array.from(scene.positions);
  const locationWeights = scene.locationWeights.map(Math.fround);
  const bandwidthRatio = Math.fround(scene.bandwidthRatio);
  const sphereRadius =
    scene.sphereRadius === undefined ? undefined : Math.fround(scene.sphereRadius);
  const flows = scene.flows.map(
    ([origin, destination, weight]) => [origin, destination, Math.fround(weight)] as const
  );
  const zoneCount = locationWeights.length;
  const radii = new Float64Array(zoneCount);
  const kernel = new Float64Array(zoneCount ** 2);
  const totals = new Float64Array(zoneCount);
  const exactWeights = locationWeights.map(getExactWeight);
  const threshold = getExactWeight(Math.fround(scene.neighborhoodSize));
  for (let center = 0; center < zoneCount; center++) {
    const row = Array.from({length: zoneCount}, (_, zone) => {
      const horizontal = positions[2 * center] - positions[2 * zone];
      const vertical = positions[2 * center + 1] - positions[2 * zone + 1];
      const distance =
        sphereRadius === undefined
          ? Math.hypot(horizontal, vertical)
          : Math.abs(horizontal) * (Math.PI / 180) * sphereRadius;
      return {zone, distance};
    }).filter(({distance}) => !Number.isNaN(distance));
    row.sort((first, second) => first.distance - second.distance);
    let radius = row.at(-1)?.distance ?? 0;
    let accumulatedWeight = 0n;
    let nonfiniteWeight = 0;
    for (const [rank, {zone, distance}] of row.entries()) {
      const weight = exactWeights[zone];
      if (typeof weight === 'bigint') accumulatedWeight += weight;
      else nonfiniteWeight += weight;
      const shellWeight = nonfiniteWeight === 0 ? accumulatedWeight : nonfiniteWeight;
      if (row[rank + 1]?.distance !== distance && shellWeight >= threshold) {
        radius = distance;
        break;
      }
    }
    radii[center] = radius;
    for (const {zone, distance} of row) {
      if (distance > radius * 1.000001) continue;
      const weight =
        distance === 0 ? 1 : Math.exp(-0.5 * (distance / (radius * bandwidthRatio)) ** 2);
      kernel[center * zoneCount + zone] = weight;
      totals[center] += weight;
    }
  }

  const smoothed = new Float64Array(zoneCount ** 2);
  for (let origin = 0; origin < zoneCount; origin++) {
    for (let destination = 0; destination < zoneCount; destination++) {
      let numerator = 0;
      for (const [flowOrigin, flowDestination, flow] of flows) {
        const originWeight = kernel[origin * zoneCount + flowOrigin];
        const destinationWeight = kernel[destination * zoneCount + flowDestination];
        if (originWeight !== 0 && destinationWeight !== 0) {
          numerator += originWeight * destinationWeight * flow;
        }
      }
      smoothed[origin * zoneCount + destination] =
        numerator / (totals[origin] * totals[destination]);
    }
  }
  return {radii, smoothed};
}

/** Fixed just above the route switch, with an incomplete origin tile and neighbour block. */
export const TILED_FLOW_TEST_ZONE_COUNT = 1025;

export function makeSparseFlowSmoothingScene(): FlowSmoothingScene {
  const positions = Array.from({length: 2 * TILED_FLOW_TEST_ZONE_COUNT}, (_, word) =>
    word % 2 === 0 ? 100 + 5 * word : 0
  );
  for (const [zone, position] of [
    [0, 0],
    [63, 1],
    [64, -1],
    [254, -100],
    [256, -100],
    [1024, -100]
  ]) {
    positions[2 * zone] = position;
  }
  const locationWeights = Array<number>(TILED_FLOW_TEST_ZONE_COUNT).fill(2);
  for (const zone of [0, 63, 64]) locationWeights[zone] = 1;
  const largeFlow = 2 ** 127;
  return {
    positions: positions.map(position => position / 128),
    locationWeights,
    neighborhoodSize: 2,
    bandwidthRatio: 0.5,
    sphereRadius: 4096,
    flows: [
      [0, 64, 12],
      [64, 63, -3],
      [63, 1024, 4],
      [1024, 0, 9],
      [254, 10, largeFlow],
      [256, 10, largeFlow],
      [1024, 10, largeFlow]
    ]
  };
}

/** For origin 0, an incomplete tie would appear to reach the threshold one shell too soon. */
export function makeBoundaryShellFlowSmoothingScene(): FlowSmoothingScene {
  const positions = Array.from({length: 2 * TILED_FLOW_TEST_ZONE_COUNT}, (_, word) =>
    word % 2 === 0 ? 3000 + 5 * word : 0
  );
  for (let zone = 0; zone < 255; zone++) positions[2 * zone] = zone;
  positions[2 * 255] = 1024;
  positions[2 * 256] = -1024;
  positions[2 * 257] = 1030;
  const locationWeights = Array<number>(TILED_FLOW_TEST_ZONE_COUNT).fill(2);
  locationWeights[0] = -504;
  locationWeights[100] = -(2 ** 127);
  locationWeights[200] = 2 ** 127;
  locationWeights[256] = -2;
  // Every earlier prefix stays below 2; the first 255 ranks total -504 + 252*2 - 2^127 + 2^127 = 0.
  // The tied keys at ranks 255 and 256 add +2 and -2. Only the rank-257 shell reaches 2.
  return {
    positions,
    locationWeights,
    neighborhoodSize: 2,
    bandwidthRatio: 1e-6,
    flows: [
      [0, 256, 9],
      [64, 63, -5],
      [1024, 63, NaN]
    ]
  };
}
