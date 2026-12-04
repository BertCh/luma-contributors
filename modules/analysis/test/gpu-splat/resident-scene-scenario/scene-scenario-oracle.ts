// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Explicit north-up vertices. The synthetic roof leaves 1/4 transmittance for the ground sample.
export const GROUND_ELEVATIONS = [2, 2.5, 3, 2.25, 2.75, 3.25];
export const EXPOSED_ELEVATIONS = [2, 3.5, 3, 2.25, 2.75, 3.25];

export function computeSceneScenarioReference(rainfallRate: number) {
  // With still water 1/8 m deep, unit-width faces and a 1/8 s interval, the local-inertial
  // momentum equation gives -g*h*dt times the slope. Rain enters after this discharge estimate.
  const timeStep = 1 / 8;
  const initialDepth = 1 / 8;
  const eastward = -9.81 * initialDepth * timeStep * 0.5;
  const southward = -9.81 * initialDepth * timeStep * 0.25;
  const faceDischarge = [
    0,
    eastward,
    eastward,
    0,
    0,
    eastward,
    eastward,
    0,
    0,
    0,
    0,
    southward,
    southward,
    southward,
    0,
    0,
    0
  ];
  const wetDepth = initialDepth + rainfallRate * timeStep;
  // Net inflow (west minus east plus north minus south), with closed exterior faces.
  // The largest outgoing volume is below 0.015 m³, against at least 0.125 m³ available.
  const depth = [
    -eastward - southward,
    -southward,
    eastward - southward,
    southward - eastward,
    southward,
    eastward + southward
  ].map(inflow => wetDepth + timeStep * inflow);
  const speed = depth.map((value, index) => {
    const columnVelocity = (index % 3 === 1 ? eastward : eastward / 2) / value;
    return Math.hypot(columnVelocity, southward / 2 / value);
  });
  const surfaceHeightOffset = depth.map((value, index) => (index === 1 ? 1 : value));
  // The vertical one-pixel ray falls at (3/4, 1/4) in the west square, in the
  // triangle with NW, NE and SE vertices and barycentric weights (1/4, 1/2, 1/4).
  const northwest = 2 + depth[0];
  const northeast = 3.5;
  const southeast = 2.75 + depth[4];
  const cameraDepth = 8 - (northwest / 4 + northeast / 2 + southeast / 4);
  const incidenceAngle = Math.atan(Math.hypot(northeast - northwest, southeast - northeast));
  return {
    depth,
    faceDischarge,
    speed,
    surfaceHeightOffset,
    cameraDepth,
    incidenceAngle,
    maximumDepth: depth.map(value => Math.max(value, initialDepth)),
    initialStorage: 6 * initialDepth,
    rainIn: 6 * rainfallRate * timeStep,
    stored: 6 * wetDepth
  };
}

export function computeDepthComparison(firstDepth: number, secondDepth: number) {
  const unitsPerMetre = 4096;
  function quantize(depth: number): number {
    const scaled = Math.fround(depth) * unitsPerMetre;
    const lower = Math.floor(scaled);
    const fraction = scaled - lower;
    const roundsUp = fraction > 0.5 || (fraction === 0.5 && lower % 2 !== 0);
    return (lower + Number(roundsUp)) / unitsPerMetre;
  }
  const first = quantize(firstDepth);
  const second = quantize(secondDepth);
  const standardDeviation = Math.abs(first - second) / 2;
  return {
    minimum: Math.min(firstDepth, secondDepth),
    maximum: Math.max(firstDepth, secondDepth),
    mean: (first + second) / 2,
    variance: standardDeviation ** 2,
    standardDeviation
  };
}
