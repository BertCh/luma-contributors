// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat
} from '../../../src/analysis-core/kernels/philox-random';
import {
  getGPULidarNoiseParameterValues,
  GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE,
  GPU_LIDAR_NOISE_MINIMUM_RANGE,
  LIDAR_NOISE_PARAMETER_WORD,
  type GPULidarNoiseSettings
} from '../../../src/pointcloud-analysis/lidar-noise/lidar-noise-parameters';
import {
  LIDAR_NOISE_RANDOM_PURPOSE,
  LIDAR_NOISE_RANDOM_STAGE
} from '../../../src/pointcloud-analysis/lidar-noise/lidar-noise-random';

export type CleanLidarFixture = {
  pulseIds: Uint32Array;
  directions: Float32Array;
  ranges: Float32Array;
  attributes: Float32Array;
  mask?: Uint32Array;
  subRayCount: number;
  maximumReturns: number;
};

type ReferenceHit = {range: number; incidence: number; reflectance: number};
export type ReferenceReturn = {
  id: number;
  sourcePulseRow: number;
  returnNumber: number;
  position: number[];
  range: number;
  noiseStandardDeviation: number;
  intensity: number;
};

/** CPU oracle using a stable library sort and float64 arithmetic after float32 parameter packing. */
export function computeLidarNoiseReference(
  input: CleanLidarFixture,
  settings: GPULidarNoiseSettings,
  capacity = Number.POSITIVE_INFINITY
): {returns: ReferenceReturn[]; requiredCount: number} {
  const words = getGPULidarNoiseParameterValues(settings);
  const calibration = new Float32Array(words.buffer);
  const field = LIDAR_NOISE_PARAMETER_WORD;
  const seed = words[field.seed];
  const returns: ReferenceReturn[] = [];
  let requiredCount = 0;
  if (calibration[field.intensityScale] <= 0) return {returns, requiredCount};
  for (const [sourcePulseRow, id] of input.pulseIds.entries()) {
    const direction = input.directions.subarray(3 * sourcePulseRow, 3 * sourcePulseRow + 3);
    const norm = Math.hypot(...direction);
    if (
      id === 0xffffffff ||
      !Number.isFinite(norm) ||
      Math.max(...direction.map(Math.abs)) < 2 ** -126
    ) {
      continue;
    }
    const hits: ReferenceHit[] = [];
    let apertureCount = 0;
    for (let sample = 0; sample < input.subRayCount; sample++) {
      const row = sourcePulseRow * input.subRayCount + sample;
      const [incidence, reflectance, angle] = input.attributes.subarray(3 * row, 3 * row + 3);
      if (!(angle >= 0 && angle <= calibration[field.beamHalfAngleRadians])) continue;
      apertureCount++;
      const range = input.ranges[row];
      if (
        input.mask?.[row] !== 0 &&
        range >= GPU_LIDAR_NOISE_MINIMUM_RANGE &&
        range <= GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE &&
        incidence >= 0 &&
        incidence <= 1 &&
        reflectance >= 0 &&
        reflectance <= 1
      ) {
        hits.push({range, incidence, reflectance});
      }
    }
    hits.sort((first, second) => first.range - second.range);
    const groups: ReferenceHit[][] = [];
    for (const hit of hits) {
      const group = groups.at(-1);
      if (group && hit.range <= group[0].range + calibration[field.rangeResolution]) {
        group.push(hit);
      } else {
        groups.push([hit]);
      }
    }

    let returnNumber = 0;
    for (const [groupIndex, group] of groups.entries()) {
      if (returnNumber === input.maximumReturns) break;
      const meanRange = mean(group.map(hit => hit.range));
      const retention = mean(
        group.map(({incidence, reflectance}) => {
          if (incidence === 0 || reflectance === 0) return 0;
          return (
            (1 - (1 - incidence) * calibration[field.incidenceDropout]) *
            (1 - (1 - reflectance) * calibration[field.reflectanceDropout])
          );
        })
      );
      const [dropoutWord, radiusWord, phaseWord] = getPhilox4x32(
        [id, groupIndex, LIDAR_NOISE_RANDOM_STAGE, 0],
        [seed, LIDAR_NOISE_RANDOM_PURPOSE]
      );
      if (dropoutWord / 2 ** 32 >= retention) continue;

      const sigma =
        calibration[field.rangeSigmaIntercept] + calibration[field.rangeSigmaSlope] * meanRange;
      const standardNormal =
        Math.sqrt(-2 * Math.log(getPhiloxOpenUnitFloat(radiusWord))) *
        Math.cos(2 * Math.PI * getPhiloxOpenUnitFloat(phaseWord));
      const range = Math.max(GPU_LIDAR_NOISE_MINIMUM_RANGE, meanRange + sigma * standardNormal);
      const geometricSignal = group.reduce(
        (signal, hit) => signal + (hit.incidence * hit.reflectance) / hit.range ** 2,
        0
      );
      returnNumber++;
      requiredCount++;
      if (returns.length < capacity) {
        const origin = calibration.subarray(field.originX, field.originZ + 1);
        returns.push({
          id,
          sourcePulseRow,
          returnNumber,
          position: Array.from(direction, (component, axis) =>
            Math.fround(origin[axis] + (component / norm) * range)
          ),
          range: Math.fround(range),
          noiseStandardDeviation: sigma,
          intensity: Math.fround(
            (calibration[field.intensityScale] * geometricSignal) / apertureCount
          )
        });
      }
    }
  }
  return {returns, requiredCount};
}

function mean(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function getResidualStatistics(residuals: readonly number[]) {
  const average = mean(residuals);
  const standardDeviation = Math.sqrt(mean(residuals.map(value => (value - average) ** 2)));
  return {average, standardDeviation};
}

export function makeLidarEdgeFixture(): CleanLidarFixture {
  return {
    pulseIds: Uint32Array.of(0xfffffffe, 17, 99),
    directions: Float32Array.of(2, 0, 0, 0, 3, 0, 0, 0, 0),
    ranges: Float32Array.of(
      20,
      10,
      10.25,
      NaN,
      3,
      10.5,
      40,
      20,
      NaN,
      30,
      NaN,
      50,
      1,
      2,
      3,
      4,
      5,
      6
    ),
    // The first pulse has two surfaces plus another resolved range group, a miss and a ray outside
    // the aperture. The second has a masked near hit and a hit with nonfinite reflectance.
    attributes: Float32Array.of(
      1,
      1,
      0.02,
      1,
      1,
      0.01,
      0.5,
      0.5,
      0.01,
      NaN,
      NaN,
      0.01,
      1,
      1,
      0.2,
      1,
      1,
      0.01,
      1,
      NaN,
      0.02,
      1,
      1,
      0.02,
      NaN,
      NaN,
      0.02,
      1,
      1,
      0.02,
      NaN,
      NaN,
      0.02,
      1,
      1,
      0.02,
      1,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      0,
      1,
      1,
      0
    ),
    mask: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0, 1, 7, 1, 1, 1, 1, 1, 1, 1, 1),
    subRayCount: 6,
    maximumReturns: 2
  };
}

export function makeLidarPlaneFixture(pulsesPerRange: number): CleanLidarFixture {
  const pulseCount = pulsesPerRange * 2;
  const pulseIds = Uint32Array.from({length: pulseCount}, (_, pulse) => 0x81230000 + pulse);
  const directions = new Float32Array(pulseCount * 3);
  const ranges = new Float32Array(pulseCount);
  const attributes = new Float32Array(pulseCount * 3);
  for (let pulse = 0; pulse < pulseCount; pulse++) {
    directions[pulse * 3] = 1;
    ranges[pulse] = pulse < pulsesPerRange ? 25 : 125;
    attributes[pulse * 3] = 1;
    attributes[pulse * 3 + 1] = 1;
  }
  return {pulseIds, directions, ranges, attributes, subRayCount: 1, maximumReturns: 1};
}

export function makeLidarDropoutFixture(pulsesPerGroup: number): CleanLidarFixture {
  const pulseCount = 4 * pulsesPerGroup;
  const pulseIds = Uint32Array.from({length: pulseCount}, (_, pulse) => 0xffff0000 + pulse);
  const directions = new Float32Array(pulseCount * 3);
  const ranges = new Float32Array(pulseCount).fill(40);
  const attributes = new Float32Array(pulseCount * 3);
  for (let pulse = 0; pulse < pulseCount; pulse++) {
    const group = Math.floor(pulse / pulsesPerGroup);
    directions[pulse * 3] = 1;
    attributes[pulse * 3] = group % 2 === 0 ? 1 : 0.25;
    attributes[pulse * 3 + 1] = group < 2 ? 1 : 0.25;
  }
  return {pulseIds, directions, ranges, attributes, subRayCount: 1, maximumReturns: 1};
}

/** Two analytic intersections on a sphere of radius 3 whose centre is 5 units along x. */
export function makeLidarSphereFixture(): CleanLidarFixture {
  // Central ray hits at 5 - 3 = 2. A (4/5, 3/5, 0) ray is tangent at range 4.
  return {
    pulseIds: Uint32Array.of(4, 6),
    directions: Float32Array.of(1, 0, 0, 4, 3, 0),
    ranges: Float32Array.of(2, 4),
    attributes: Float32Array.of(1, 1, 0, 0, 1, 0),
    subRayCount: 1,
    maximumReturns: 1
  };
}

export function makeLidarSinglePulse(ranges: readonly number[], pulseId = 0): CleanLidarFixture {
  return {
    pulseIds: Uint32Array.of(pulseId),
    directions: Float32Array.of(1, 0, 0),
    ranges: Float32Array.from(ranges),
    attributes: Float32Array.from(ranges.flatMap(() => [1, 1, 0])),
    subRayCount: ranges.length,
    maximumReturns: Math.min(2, ranges.length)
  };
}

export function makeLidarPairedDropoutFixture(): CleanLidarFixture {
  return {
    pulseIds: Uint32Array.of(4, 0),
    directions: Float32Array.of(1, 0, 0, 1, 0, 0),
    ranges: Float32Array.of(10, 10, 10, 10),
    attributes: Float32Array.of(1, 0, 0, 0, 1, 0, 1, 1, 0, 0.25, 0.25, 0),
    subRayCount: 2,
    maximumReturns: 1
  };
}

// Ouster OS1 Rev D, firmware 2.2.x, 10% Lambertian target in 1024 at 10 Hz mode.
// https://data.ouster.io/downloads/datasheets/datasheet-revd-v2p2-os1.pdf
export const OS1_SPHERE_CALIBRATION = {
  seed: 0x53281,
  // Half of the specified 0.18 degree FWHM, treated as a hard circular aperture.
  beamHalfAngleRadians: (0.09 * Math.PI) / 180,
  // Linear model through 0.01 m at 10 m and 0.02 m at 35 m, representative ranges
  // chosen within the two published precision bands.
  rangeSigmaIntercept: 0.006,
  rangeSigmaSlope: 0.0004,
  // Assumed coefficients for the synthetic dropout test, not measurements.
  incidenceDropout: 0.6,
  reflectanceDropout: 0.25
} satisfies GPULidarNoiseSettings;

export function makeLidarCalibratedSphereFixture(pulsesPerGroup: number) {
  // A 15 m radius sphere, centred at x = 25 m and x = 50 m for the two axial cohorts.
  // For the oblique cohort at x = 25 m, d.x = 0.84 gives a projected centre at 21 m.
  // The ray/sphere discriminant is 15² - (25² - 21²) = 41 m².
  const obliqueRange = 21 - Math.sqrt(41);
  const obliqueIncidence = Math.sqrt(41) / 15;
  const cohorts = [
    {range: 10, directionX: 1, incidence: 1, sigma: 0.01, survival: 0.775},
    {range: 35, directionX: 1, incidence: 1, sigma: 0.02, survival: 0.775},
    {
      range: obliqueRange,
      directionX: 0.84,
      incidence: obliqueIncidence,
      sigma: 0.006 + 0.0004 * obliqueRange,
      survival: 0.775 * (0.4 + 0.6 * obliqueIncidence)
    }
  ];
  const pulseCount = cohorts.length * pulsesPerGroup;
  const pulseIds = Uint32Array.from({length: pulseCount}, (_, pulse) => 0xabe00000 + pulse);
  const directions = new Float32Array(pulseCount * 3);
  const ranges = new Float32Array(pulseCount);
  const attributes = new Float32Array(pulseCount * 3);
  for (let pulse = 0; pulse < pulseCount; pulse++) {
    const {range, directionX, incidence} = cohorts[Math.floor(pulse / pulsesPerGroup)];
    directions[pulse * 3] = directionX;
    directions[pulse * 3 + 1] = Math.sqrt(1 - directionX ** 2);
    ranges[pulse] = range;
    attributes[pulse * 3] = incidence;
    attributes[pulse * 3 + 1] = 0.1;
  }
  const input: CleanLidarFixture = {
    pulseIds,
    directions,
    ranges,
    attributes,
    subRayCount: 1,
    maximumReturns: 1
  };
  return {input, cohorts};
}
