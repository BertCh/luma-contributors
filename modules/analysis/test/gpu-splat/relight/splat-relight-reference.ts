// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUSplatRelightLighting,
  GPUSplatRelightSettings
} from '../../../src/splat-analysis/relight/splat-relight-parameters';

export type Vector3 = readonly [number, number, number];
export type Color = readonly [number, number, number, number];

type SharedRow = {
  color: Color;
  normal: Vector3;
  kept?: boolean;
  solarTransmittance?: number;
  skyFactor?: number;
  solarValid?: boolean;
  skyValid?: boolean;
};

export type MaterialRow = SharedRow & {
  position: Vector3;
  roughness?: number;
  metallic?: number;
};

function project(first: Vector3, second: Vector3): number {
  return Math.min(
    1,
    Math.max(
      0,
      first.reduce((sum, value, axis) => sum + value * second[axis], 0)
    )
  );
}

function getDirection([first, second, third]: Vector3): Vector3 | undefined {
  const length = Math.hypot(first, second, third);
  return length > 0 && Number.isFinite(length)
    ? [first / length, second / length, third / length]
    : undefined;
}

function within(value: number, maximum = 1): boolean {
  return Number.isFinite(value) && value >= 0 && value <= maximum;
}

function getLight(lighting: GPUSplatRelightLighting) {
  const {sunDirection = [0, 0, 1], sunIrradiance = 1, skyRadiance = 0.2} = lighting;
  const direction = getDirection(sunDirection);
  return direction && within(sunIrradiance, 65_536) && within(skyRadiance, 65_536)
    ? {direction, sunIrradiance, skyRadiance}
    : undefined;
}

function getSunCosine(normal: Vector3, direction: Vector3): number {
  return direction[2] > 0 ? project(normal, direction) : 0;
}

function getReferenceInputs(row: SharedRow, settings: GPUSplatRelightSettings, colorLimit: number) {
  const {color, solarValid = true, skyValid = true, kept = true, solarTransmittance = 1} = row;
  const normal = getDirection(row.normal);
  const light = getLight(settings);
  if (!kept || !solarValid || !skyValid || !normal || !light) return undefined;
  const [red, green, blue, alpha] = color;
  const skyAperture = (1 + normal[2]) / 2;
  const skyFactor = row.skyFactor ?? skyAperture;
  if (
    ![red, green, blue].every(value => within(value, colorLimit)) ||
    !within(alpha) ||
    !within(solarTransmittance) ||
    !within(skyFactor)
  ) {
    return undefined;
  }
  return {normal, light, skyAperture, skyFactor, solarTransmittance};
}

/** Float64 reference that explicitly estimates the three diffuse reflectance channels first. */
export function shadeRatioReference(
  row: SharedRow,
  settings: GPUSplatRelightSettings
): Color | undefined {
  const inputs = getReferenceInputs(row, settings, 65_536);
  const original = getLight(settings.originalLighting ?? {});
  if (!inputs || !original) return undefined;
  const {normal, light, skyAperture, skyFactor, solarTransmittance} = inputs;
  const previousIrradiance =
    original.sunIrradiance * getSunCosine(normal, original.direction) +
    Math.PI * original.skyRadiance * skyAperture;
  if (previousIrradiance / Math.PI < 1 / 1024) return undefined;
  const nextIrradiance =
    light.sunIrradiance * solarTransmittance * getSunCosine(normal, light.direction) +
    Math.PI * light.skyRadiance * skyFactor;
  const [red, green, blue, alpha] = row.color;
  return [
    (red / previousIrradiance) * nextIrradiance,
    (green / previousIrradiance) * nextIrradiance,
    (blue / previousIrradiance) * nextIrradiance,
    alpha
  ];
}

function getSmithLambda(cosine: number, slope: number): number {
  const tangent = Math.tan(Math.acos(cosine));
  return (Math.hypot(1, slope * tangent) - 1) / 2;
}

/** Float64 angular oracle. Compute D from the half-angle and G2 from the two Smith lambdas. */
export function shadeMaterialReference(
  row: MaterialRow,
  settings: GPUSplatRelightSettings
): Color | undefined {
  const {roughness = 0.5, metallic = 0, position} = row;
  const {cameraPosition = [0, 0, 1]} = settings;
  const inputs = getReferenceInputs(row, settings, 1);
  const view = getDirection([
    cameraPosition[0] - position[0],
    cameraPosition[1] - position[1],
    cameraPosition[2] - position[2]
  ]);
  if (!inputs || !view || !within(roughness) || !within(metallic)) return undefined;

  const {light, normal, solarTransmittance, skyFactor} = inputs;
  const [red, green, blue, sourceAlpha] = row.color;
  const viewCosine = project(view, normal);
  if (viewCosine === 0) return [0, 0, 0, sourceAlpha];

  const lightCosine = getSunCosine(normal, light.direction);
  const illumination = (1 - metallic) * skyFactor * light.skyRadiance;
  const halfway = getDirection([
    light.direction[0] + view[0],
    light.direction[1] + view[1],
    light.direction[2] + view[2]
  ]);
  if (lightCosine === 0 || !halfway) {
    return [red * illumination, green * illumination, blue * illumination, sourceAlpha];
  }
  const slope = Math.max(roughness, 1 / 16) ** 2;
  const halfAngle = Math.acos(project(halfway, normal));
  const ellipseRadiusSquared = Math.sin(halfAngle) ** 2 + (slope * Math.cos(halfAngle)) ** 2;
  const density = (slope / ellipseRadiusSquared) ** 2 / Math.PI;
  const jointVisibility =
    1 / (1 + getSmithLambda(viewCosine, slope) + getSmithLambda(lightCosine, slope));
  const grazingWeight = (1 - project(view, halfway)) ** 5;
  const dielectricFresnel = 0.04 * (1 - grazingWeight) + grazingWeight;
  const beam = light.sunIrradiance * solarTransmittance;
  function channel(base: number): number {
    const metallicFresnel = base * (1 - grazingWeight) + grazingWeight;
    const diffuse = ((1 - metallic) * (1 - dielectricFresnel) * base) / Math.PI;
    const specular =
      (density *
        jointVisibility *
        ((1 - metallic) * dielectricFresnel + metallic * metallicFresnel)) /
      (4 * viewCosine * lightCosine);
    return base * illumination + beam * lightCosine * (diffuse + specular);
  }
  return [channel(red), channel(green), channel(blue), sourceAlpha];
}
