// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GUARDED_ATAN2_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {GPU_RASTER_FIRE_SPREAD_MAXIMUM_LENGTH_TO_BREADTH} from '../fire-spread-parameters';
import {
  MAXIMUM_BED_DEPTH_METERS,
  MAXIMUM_MOISTURE_OF_EXTINCTION,
  MAXIMUM_SURFACE_AREA_TO_VOLUME_PER_METER,
  MINIMUM_BED_DEPTH_METERS,
  MINIMUM_MOISTURE_OF_EXTINCTION,
  MINIMUM_SURFACE_AREA_TO_VOLUME_PER_METER
} from './fire-fuel-parameters';
import type {GPURasterFireFuelProps} from './gpu-raster-fire-fuel';

const OPERATION = 'GPURasterFireFuel';
/** Exclude trace loads and restrict the fit to fine surface-fuel beds. */
const MINIMUM_POSITIVE_FUEL_LOAD = 1e-6;
const MAXIMUM_FUEL_LOAD = 10;
/** Bound the midflame wind and grade inputs to the adapter's operating domain. */
const MAXIMUM_WIND_SPEED = 20;
const MAXIMUM_SLOPE_GRADIENT = 1;
/** Squaring this wind component still produces a normal float32 value. */
const MINIMUM_NONZERO_WIND_COMPONENT = 2 ** -63;

// Rothermel (1972), as summarized in Andrews (2018), RMRS-GTR-371, Table 3 with Albini's changes.
// The empirical coefficients take ft, min, lb and Btu. Only the internal calculation uses them.
const FUEL_UNITS_WGSL = /* wgsl */ `
const METERS_PER_FOOT: f32 = 0.3048;
const SECONDS_PER_MINUTE: f32 = 60.0;
`;

const FUEL_BED_WGSL = /* wgsl */ `
fn isInRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

// The state stores [no-wind rate in m/s, wind coefficient, slope coefficient, reaction intensity].
// Rate -1 denotes invalid data and rate 0 denotes valid but nonburnable fuel.
fn computeFuelBed(load: f32, moisture: f32, depth: f32, surfaceArea: f32, extinction: f32) -> vec4f {
  let invalidBed = vec4f(-1.0, 0.0, 0.0, 0.0);
  let hasFuelLoad = (bitcast<u32>(load) & 0x7fffffffu) != 0u;
  if (!isInRange(load, 0.0, ${getWGSLFloatLiteral(MAXIMUM_FUEL_LOAD)}) ||
      (hasFuelLoad && load < ${getWGSLFloatLiteral(MINIMUM_POSITIVE_FUEL_LOAD)}) ||
      !isInRange(moisture, 0.0, 1.0) ||
      !isInRange(depth, ${getWGSLFloatLiteral(MINIMUM_BED_DEPTH_METERS)}, ${getWGSLFloatLiteral(MAXIMUM_BED_DEPTH_METERS)}) ||
      !isInRange(surfaceArea, ${getWGSLFloatLiteral(MINIMUM_SURFACE_AREA_TO_VOLUME_PER_METER)}, ${getWGSLFloatLiteral(MAXIMUM_SURFACE_AREA_TO_VOLUME_PER_METER)}) ||
      !isInRange(extinction, ${getWGSLFloatLiteral(MINIMUM_MOISTURE_OF_EXTINCTION)}, ${getWGSLFloatLiteral(MAXIMUM_MOISTURE_OF_EXTINCTION)})) {
    return invalidBed;
  }

  let loadPoundsPerSquareFoot = load * (METERS_PER_FOOT * METERS_PER_FOOT / 0.45359237);
  let depthFeet = depth / METERS_PER_FOOT;
  let packing = loadPoundsPerSquareFoot / (depthFeet * 32.0);
  if (packing >= 1.0) { return invalidBed; }
  if (!hasFuelLoad || moisture >= extinction) { return vec4f(0.0); }

  let surfaceAreaPerFoot = surfaceArea * METERS_PER_FOOT;
  let optimalPacking = 3.348 * pow(surfaceAreaPerFoot, -0.8189);
  let relativePacking = packing / optimalPacking;
  let surfacePower = pow(surfaceAreaPerFoot, 1.5);
  let maximumReactionVelocity = surfacePower / (495.0 + 0.0594 * surfacePower);
  let reactionShape = 133.0 * pow(surfaceAreaPerFoot, -0.7913);
  let reactionVelocity = maximumReactionVelocity * exp(
    reactionShape * (log(relativePacking) + (1.0 - relativePacking))
  );
  let moistureRatio = moisture / extinction;
  // Take the difference before dividing so the rounded ratio cannot change the moisture deficit.
  let moistureDeficit = (extinction - moisture) / extinction;
  let moistureDamping = moistureDeficit * (1.0 + moistureRatio * (3.52 * moistureRatio - 1.59));
  let mineralDamping = 0.174 * pow(0.01, -0.19);
  let reactionPerLoad = reactionVelocity * (1.0 - 0.0555) * 8000.0 * moistureDamping * mineralDamping;
  let reactionIntensity = reactionPerLoad * loadPoundsPerSquareFoot;
  let propagatingFlux = exp((0.792 + 0.681 * sqrt(surfaceAreaPerFoot)) * (packing + 0.1)) /
    (192.0 + 0.2595 * surfaceAreaPerFoot);
  let effectiveHeating = exp(-138.0 / surfaceAreaPerFoot);
  let preignitionHeat = 250.0 + 1116.0 * moisture;
  // The dry load cancels from reaction intensity divided by bulk density.
  let baseRate = reactionPerLoad * propagatingFlux * depthFeet / (effectiveHeating * preignitionHeat) *
    (METERS_PER_FOOT / SECONDS_PER_MINUTE);
  let windDecay = 0.715 * exp(-0.000359 * surfaceAreaPerFoot);
  let windCoefficient = 7.47 * exp(-0.133 * pow(surfaceAreaPerFoot, 0.55)) * pow(relativePacking, -windDecay);
  let slopeCoefficient = 5.275 * pow(packing, -0.3);
  // Subnormal rates or intensities are too small to survive consistently across GPU stages.
  let minimumNormal = 0x1p-126f;
  if (!isFiniteValue(baseRate) || baseRate < minimumNormal ||
      !isFiniteValue(reactionIntensity) || reactionIntensity < minimumNormal ||
      !isFiniteValue(windCoefficient) || windCoefficient <= 0.0 || !isFiniteValue(slopeCoefficient)) {
    return invalidBed;
  }
  return vec4f(baseRate, windCoefficient, slopeCoefficient, reactionIntensity);
}
`;

const DIRECTIONAL_SPREAD_WGSL = /* wgsl */ `
fn isBoundedVector(value: vec2f, maximumLength: f32, minimumNonzeroComponent: f32) -> bool {
  // Sign-cleared float32 words sort by magnitude, with infinities and NaNs beyond the finite limit.
  let componentBits = bitcast<vec2u>(value) & vec2u(0x7fffffffu);
  let largerBits = max(componentBits.x, componentBits.y);
  let smallerBits = min(componentBits.x, componentBits.y);
  let maximumBits = bitcast<u32>(maximumLength);
  if (largerBits > maximumBits ||
      (largerBits != 0u && largerBits < bitcast<u32>(minimumNonzeroComponent))) {
    return false;
  }
  // A nonzero smaller component exceeds the allowance at the axis limit even if it squares to zero.
  if (largerBits == maximumBits) { return smallerBits == 0u; }
  let larger = bitcast<f32>(largerBits);
  let smaller = bitcast<f32>(smallerBits);
  return smaller * smaller <= (maximumLength - larger) * (maximumLength + larger);
}

fn computeDirectionalSpread(bed: vec4f, wind: vec2f, grade: vec2f, surfaceArea: f32) -> vec4f {
  let invalidCell = vec4f(0.0, 1.0, 0.0, 0.0);
  if (bed.x < 0.0 ||
      !isBoundedVector(wind, ${getWGSLFloatLiteral(MAXIMUM_WIND_SPEED)}, ${getWGSLFloatLiteral(MINIMUM_NONZERO_WIND_COMPONENT)}) ||
      !isBoundedVector(grade, ${getWGSLFloatLiteral(MAXIMUM_SLOPE_GRADIENT)}, 0.0)) {
    return invalidCell;
  }
  if (bed.x == 0.0) { return vec4f(0.0, 1.0, 0.0, 1.0); }

  let slopeContribution = grade * (bed.z * length(grade));
  let windSpeed = length(wind);
  let exponent = 0.02526 * pow(surfaceArea * METERS_PER_FOOT, 0.54);
  var combined = slopeContribution;
  if (windSpeed > 0.0) {
    let windFeetPerMinute = windSpeed * (SECONDS_PER_MINUTE / METERS_PER_FOOT);
    let windFactor = bed.y * pow(windFeetPerMinute, exponent);
    combined += windFactor * (wind / windSpeed);
  }
  // Original wind limit applied to the effective wind after vector addition. Inverting
  // phi = coefficient * speed^exponent gives speed = (phi / coefficient)^(1/exponent).
  let windLimit = 0.9 * bed.w;
  let factor = min(length(combined), bed.y * pow(windLimit, exponent));
  if (factor == 0.0) { return vec4f(bed.x, 1.0, 0.0, 1.0); }
  let rate = bed.x * (1.0 + factor);
  let effectiveWindFeetPerMinute = pow(factor / bed.y, 1.0 / exponent);
  let ratio = min(1.0 + 0.25 * (effectiveWindFeetPerMinute / 88.0), ${getWGSLFloatLiteral(GPU_RASTER_FIRE_SPREAD_MAXIMUM_LENGTH_TO_BREADTH)});
  let direction = guardedAtan2(combined.y, combined.x);
  if (!isFiniteValue(rate) || !isFiniteValue(ratio) || !isFiniteValue(direction)) { return invalidCell; }
  return vec4f(rate, ratio, direction, 1.0);
}
`;

/** Declares two cell-parallel passes and one scalar status write. */
export function getRasterFireFuelNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterFireFuelProps>,
  cellCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {fuelLoad, fuelMoisture, mask, parameters, windVelocity, slopeGradient, output} = props;
  const fuelState = createTransientView(graph, `${id}-fuel-state`, 'float32x4', cellCount);
  const optionalValidity = [
    ['fuelLoadValidity', fuelLoad.validity],
    ['fuelMoistureValidity', fuelMoisture.validity],
    ['mask', mask]
  ] as const;
  const validityBindings = optionalValidity.flatMap(([name, view]) =>
    view ? [getWGSLKernelBinding(name, view)] : []
  );
  const isIncluded =
    validityBindings.map(({name}) => `${name}[${name}Offset + index] != 0u`).join(' && ') || 'true';
  const bedParameters = getWGSLKernelBinding('parameters', parameters);

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-fuel-bed`,
      operation: OPERATION,
      variant: 'fuel-bed',
      invocationCount: cellCount,
      bindings: [
        bedParameters,
        getWGSLKernelBinding('fuelLoad', fuelLoad.storage.values),
        getWGSLKernelBinding('fuelMoisture', fuelMoisture.storage.values),
        ...validityBindings,
        getWGSLKernelBinding('fuelState', fuelState, 'read_write')
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}\n${FUEL_UNITS_WGSL}\n${FUEL_BED_WGSL}`,
      body: /* wgsl */ `
  var bed = vec4f(-1.0, 0.0, 0.0, 0.0);
  if (${isIncluded}) {
    bed = computeFuelBed(fuelLoad[fuelLoadOffset + index], fuelMoisture[fuelMoistureOffset + index],
      parameters[parametersOffset], parameters[parametersOffset + 1u], parameters[parametersOffset + 2u]);
  }
  let stateWord = fuelStateOffset + 4u * index;
  fuelState[stateWord] = bed.x;
  fuelState[stateWord + 1u] = bed.y;
  fuelState[stateWord + 2u] = bed.z;
  fuelState[stateWord + 3u] = bed.w;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-directional-spread`,
      operation: OPERATION,
      variant: 'directional-spread',
      invocationCount: cellCount,
      bindings: [
        bedParameters,
        getWGSLKernelBinding('fuelState', fuelState),
        getWGSLKernelBinding('windVelocity', windVelocity),
        getWGSLKernelBinding('slopeGradient', slopeGradient),
        getWGSLKernelBinding('headRate', output.headRate, 'read_write'),
        getWGSLKernelBinding('lengthToBreadth', output.lengthToBreadth, 'read_write'),
        getWGSLKernelBinding('headDirectionRadians', output.headDirectionRadians, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}\n${GUARDED_ATAN2_WGSL}\n${FUEL_UNITS_WGSL}\n${DIRECTIONAL_SPREAD_WGSL}`,
      body: /* wgsl */ `
  let stateWord = fuelStateOffset + 4u * index;
  let windWord = windVelocityOffset + 2u * index;
  let slopeWord = slopeGradientOffset + 2u * index;
  let bed = vec4f(fuelState[stateWord], fuelState[stateWord + 1u],
    fuelState[stateWord + 2u], fuelState[stateWord + 3u]);
  let result = computeDirectionalSpread(bed,
    vec2f(windVelocity[windWord], windVelocity[windWord + 1u]),
    vec2f(slopeGradient[slopeWord], slopeGradient[slopeWord + 1u]), parameters[parametersOffset + 1u]);
  headRate[headRateOffset + index] = result.x;
  lengthToBreadth[lengthToBreadthOffset + index] = result.y;
  headDirectionRadians[headDirectionRadiansOffset + index] = result.z;
  validity[validityOffset + index] = u32(result.w);`
    }),
    createFillNode(graph, {
      id: `${id}-approximation`,
      operation: OPERATION,
      view: output.status.approximation,
      type: 'u32',
      value: '1u'
    })
  ];
}
