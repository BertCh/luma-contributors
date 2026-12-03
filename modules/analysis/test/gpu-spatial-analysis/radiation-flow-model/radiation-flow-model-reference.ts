// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type RadiationReferenceInputs = {
  positions: Float32Array;
  populations: Float32Array;
  outflows: Float32Array;
};

function greatCircleAngle(positions: Float32Array, origin: number, destination: number): number {
  const unitVector = (zone: number) => {
    const latitudeDegrees = positions[zone * 2 + 1];
    if (Math.abs(latitudeDegrees) === 90) return [0, 0, Math.sign(latitudeDegrees)];
    const wrappedLongitude = positions[zone * 2] % 360;
    const canonicalLongitude =
      wrappedLongitude >= 180
        ? wrappedLongitude - 360
        : wrappedLongitude < -180
          ? wrappedLongitude + 360
          : wrappedLongitude;
    const longitude = (canonicalLongitude * Math.PI) / 180;
    const latitude = (latitudeDegrees * Math.PI) / 180;
    return [
      Math.cos(latitude) * Math.cos(longitude),
      Math.cos(latitude) * Math.sin(longitude),
      Math.sin(latitude)
    ];
  };
  const [originEast, originNorth, originUp] = unitVector(origin);
  const [destinationEast, destinationNorth, destinationUp] = unitVector(destination);
  const crossMagnitude = Math.hypot(
    originNorth * destinationUp - originUp * destinationNorth,
    originUp * destinationEast - originEast * destinationUp,
    originEast * destinationNorth - originNorth * destinationEast
  );
  const dot =
    originEast * destinationEast + originNorth * destinationNorth + originUp * destinationUp;
  return Math.atan2(crossMagnitude, dot);
}

/** Binary64 oracle. Each destination counts strictly nearer opportunities by direct enumeration. */
export function computeRadiationRowReference(
  {positions, populations, outflows}: RadiationReferenceInputs,
  origin: number,
  normalization: 'none' | 'finite-size',
  metric: 'planar' | 'great-circle' = 'planar'
): number[] {
  const zoneCount = populations.length;
  const ownPopulation = populations[origin];
  const distances = Array.from({length: zoneCount}, (_, destination) =>
    metric === 'great-circle'
      ? greatCircleAngle(positions, origin, destination)
      : Math.hypot(
          positions[origin * 2] - positions[destination * 2],
          positions[origin * 2 + 1] - positions[destination * 2 + 1]
        )
  );
  const invalid =
    !positions.every(Number.isFinite) ||
    !populations.every(value => Number.isFinite(value) && value >= 0) ||
    !Number.isFinite(outflows[origin]) ||
    outflows[origin] < 0;
  const outside = populations.reduce(
    (total, value, zone) => (zone === origin ? total : total + value),
    0
  );
  return distances.map((distance, destination) => {
    if (origin === destination) return 0;
    if (invalid) return NaN;
    const destinationPopulation = populations[destination];
    if (ownPopulation === 0 || destinationPopulation === 0) return 0;
    let between = 0;
    for (let zone = 0; zone < zoneCount; zone++) {
      if (zone !== origin && distances[zone] < distance) between += populations[zone];
    }
    const expected =
      (outflows[origin] * ownPopulation * destinationPopulation) /
      ((ownPopulation + between) * (ownPopulation + destinationPopulation + between));
    return normalization === 'finite-size'
      ? expected * ((ownPopulation + outside) / outside)
      : expected;
  });
}

/** Direct product-kernel oracle for the existing flow-smoothing definition. */
export function computeProductKernelFlowMeanReference(
  coordinates: readonly number[],
  weights: readonly number[],
  flows: readonly number[],
  neighborhoodSize: number,
  bandwidthRatio: number
) {
  const distances = coordinates.map(center =>
    coordinates.map(neighbor => Math.abs(neighbor - center))
  );
  const radii = distances.map(row => {
    const orderedDistances = [...row].sort((first, second) => first - second);
    return (
      orderedDistances.find(
        radius =>
          weights.reduce((total, weight, zone) => total + (row[zone] <= radius ? weight : 0), 0) >=
          neighborhoodSize
      ) ?? orderedDistances[orderedDistances.length - 1]
    );
  });
  const kernels = distances.map((row, zone) =>
    row.map(distance =>
      distance > Math.fround(radii[zone] * Math.fround(1.000001))
        ? 0
        : distance === 0
          ? 1
          : Math.exp(-0.5 * (distance / (bandwidthRatio * radii[zone])) ** 2)
    )
  );
  const zoneCount = coordinates.length;
  const smoothed = kernels.flatMap(originKernel =>
    kernels.map(destinationKernel => {
      let numerator = 0;
      let denominator = 0;
      for (let origin = 0; origin < zoneCount; origin++) {
        for (let destination = 0; destination < zoneCount; destination++) {
          const weight = originKernel[origin] * destinationKernel[destination];
          if (weight !== 0) {
            numerator += weight * flows[origin * zoneCount + destination];
            denominator += weight;
          }
        }
      }
      return numerator / denominator;
    })
  );
  return {smoothed, radii};
}

export const RADIATION_TIED_ZONES: RadiationReferenceInputs = {
  positions: Float32Array.of(0, 0, -1, 0, 1, 0, 0, 0, 3, 0),
  populations: Float32Array.of(2, 3, 5, 7, 11),
  outflows: Float32Array.of(20, 9, 0, 5, 2)
};

export const RADIATION_GEOGRAPHIC_COINCIDENCE = [
  {name: 'longitude aliases', positions: Float32Array.of(180, 0, 180, 0, -180, 0)},
  {name: 'the north pole', positions: Float32Array.of(-40, 90, 80, 90, 140, 90)}
].map(fixture => ({
  ...fixture,
  populations: Float32Array.of(1, 1, 1),
  outflows: Float32Array.of(6, 6, 6)
}));

export const FLOW_MEAN_OVERSHOOT = {
  coordinates: [0, 1, 4],
  weights: [2, 8, 3],
  flows: [0, 0, 0, 10, 0, 0, 0, 0, 0],
  neighborhoodSize: 5,
  bandwidthRatio: 1
};

export const FLOW_MEAN_MEMBERSHIP_MARGIN = {
  coordinates: [0, 1, 1 + 2 ** -22],
  weights: [1, 1, 1],
  flows: [0, 0, 0, 0, 0, 0, 0, 0, 1],
  neighborhoodSize: 2,
  bandwidthRatio: 1
};
