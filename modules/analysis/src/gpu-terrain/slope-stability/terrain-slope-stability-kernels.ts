// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUTerrainSlopeStabilityProps} from './gpu-terrain-slope-stability';
import {SLOPE_CALIBRATION_WGSL} from './slope-calibration-wgsl';
import {
  GPU_TERRAIN_SLOPE_STABILITY_MAXIMUM_PERCENT_RISE,
  GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH,
  SLOPE_STABILITY_PARAMETER_SLOT
} from './terrain-slope-stability-parameters';

const SOIL_PARAMETER_FIELDS = Object.entries(SLOPE_STABILITY_PARAMETER_SLOT);

/** Builds one pointwise screening dispatch over the requested grid and optional scenario axis. */
export function createTerrainSlopeStabilityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  outputRowCount: number,
  {slope, slopeUnits, parameters, scenarioBatch, output}: Readonly<GPUTerrainSlopeStabilityProps>
): GPUCommandNode<Parameters> {
  const complete = output.status?.complete;
  const bindings: WGSLKernelBinding[] = [
    {name: 'slopeValues', view: slope.storage.values, type: 'u32', access: 'read'},
    {name: 'soilValues', view: parameters, type: 'f32', access: 'read'},
    {name: 'factorValues', view: output.factorOfSafety, type: 'f32', access: 'read_write'},
    {name: 'factorValidity', view: output.validity, type: 'u32', access: 'read_write'}
  ];
  if (slope.validity) {
    bindings.push({name: 'slopeValidity', view: slope.validity, type: 'u32', access: 'read'});
  }
  if (scenarioBatch) {
    bindings.push({name: 'batchWords', view: scenarioBatch.batch, type: 'u32', access: 'read'});
  }
  if (complete) {
    bindings.push({name: 'completeWord', view: complete, type: 'u32', access: 'read_write'});
  }

  const {noDataValue, scale = 1, offset = 0} = slope;
  const [scaleWord, offsetWord, noDataWord, maximumSlopeWord] = new Uint32Array(
    Float32Array.of(
      scale,
      offset,
      noDataValue ?? NaN,
      slopeUnits === 'percent' ? GPU_TERRAIN_SLOPE_STABILITY_MAXIMUM_PERCENT_RISE : 90
    ).buffer
  );
  const noDataCheck =
    noDataValue === undefined || Number.isNaN(noDataValue)
      ? ''
      : (noDataWord & 0x7fffffff) === 0
        ? ' || (rawSlopeWord & 0x7fffffffu) == 0u'
        : ` || rawSlopeWord == ${noDataWord}u`;
  const needsCalibration = scaleWord !== 0x3f800000 || (offsetWord & 0x7fffffff) !== 0;
  const calibratedSlope = needsCalibration
    ? `calibrateSlopeWord(rawSlopeWord, ${scaleWord}u, ${offsetWord}u)`
    : 'rawSlopeWord';
  const slopeUpperBoundCheck = `slopeWord ${slopeUnits === 'percent' ? '>' : '>='} ${maximumSlopeWord}u`;
  // Percent rise can exceed 100. Normalizing the pair (1, grade) after scaling its largest
  // component to one avoids squaring a large grade or rounding atan(grade) to pi/2.
  const slopeDirection =
    slopeUnits === 'percent'
      ? /* wgsl */ `
  let grade = slopeValue * 0.01;
  if (grade > 1.0) {
    let inverseGrade = 1.0 / grade;
    let lengthInverse = inverseSqrt(1.0 + inverseGrade * inverseGrade);
    return vec2<f32>(lengthInverse, inverseGrade * lengthInverse);
  }
  let lengthInverse = inverseSqrt(1.0 + grade * grade);
  return vec2<f32>(grade * lengthInverse, lengthInverse);`
      : /* wgsl */ `
  return vec2<f32>(sin(slopeValue * DEGREES_TO_RADIANS), sin((90.0 - slopeValue) * DEGREES_TO_RADIANS));`;
  const declarations = /* wgsl */ `
${scenarioBatch ? 'override CELL_COUNT: u32;' : ''}
const DEGREES_TO_RADIANS: f32 = 0.017453292519943295;
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${needsCalibration ? SLOPE_CALIBRATION_WGSL : ''}

struct SoilParameters {
  ${SOIL_PARAMETER_FIELDS.map(([name]) => `${name}: f32,`).join('\n  ')}
}

fn hasValidSoilParameters(soil: SoilParameters) -> bool {
  return ${SOIL_PARAMETER_FIELDS.map(([name]) => `isFiniteValue(soil.${name})`).join(' &&\n    ')} &&
    soil.soilDepth > 0.0 && soil.unsaturatedUnitWeight > 0.0 && soil.waterUnitWeight > 0.0 &&
    soil.saturatedUnitWeight >= soil.unsaturatedUnitWeight && soil.saturatedUnitWeight > soil.waterUnitWeight &&
    soil.cohesion >= 0.0 && soil.frictionAngleDegrees >= 0.0 && soil.frictionAngleDegrees < 90.0 &&
    soil.waterTableFraction >= 0.0 && soil.waterTableFraction <= 1.0;
}

fn getSlopeDirection(slopeValue: f32) -> vec2<f32> {
  ${slopeDirection}
}

fn getSlopeStabilityFactor(cellIndex: u32, soil: SoilParameters) -> f32 {
  ${slope.validity ? 'if (slopeValidity[slopeValidityOffset + cellIndex] == 0u) { return getNaN(); }' : ''}
  let rawSlopeWord = slopeValues[slopeValuesOffset + cellIndex];
  if (!isFiniteValueBits(rawSlopeWord)${noDataCheck}) { return getNaN(); }
  let slopeWord = ${calibratedSlope};
  // Positive float32 encodings increase with slope. The upper bound also excludes
  // negative, infinite and NaN words before any native slope arithmetic.
  if (slopeWord == 0u || ${slopeUpperBoundCheck}) {
    return getNaN();
  }
  let direction = getSlopeDirection(bitcast<f32>(slopeWord));
  let slopeSine = direction.x;
  let slopeCosine = direction.y;
  let unsaturatedFraction = 1.0 - soil.waterTableFraction;
  let bulkUnitWeight = unsaturatedFraction * soil.unsaturatedUnitWeight +
    soil.waterTableFraction * soil.saturatedUnitWeight;
  let effectiveUnitWeight = unsaturatedFraction * soil.unsaturatedUnitWeight +
    soil.waterTableFraction * (soil.saturatedUnitWeight - soil.waterUnitWeight);

  // Divide the forces on a unit-width vertical slice by its slip-plane area. Its total bulk
  // weight drives shear. Only the effective normal stress contributes to friction.
  let bulkOverburden = soil.soilDepth * bulkUnitWeight;
  if (!isFiniteValue(bulkOverburden)) { return getNaN(); }
  let drivingStress = bulkOverburden * (slopeSine * slopeCosine);
  if (drivingStress <= 0.0) { return getNaN(); }
  let effectiveNormalStress = (soil.soilDepth * effectiveUnitWeight) * (slopeCosine * slopeCosine);
  // Form tan(phi) as sin(phi) / cos(phi), using the complementary angle for cos(phi).
  let friction = sin(soil.frictionAngleDegrees * DEGREES_TO_RADIANS) /
    sin((90.0 - soil.frictionAngleDegrees) * DEGREES_TO_RADIANS);
  return (soil.cohesion + effectiveNormalStress * friction) / drivingStress;
}
`;
  return createWGSLKernelNode(graph, {
    id: `${id}-screen`,
    operation: id,
    invocationCount: outputRowCount,
    bindings,
    declarations,
    constants: scenarioBatch ? {CELL_COUNT: cellCount} : undefined,
    body: /* wgsl */ `
${
  scenarioBatch
    ? `let scenarioLane = index / CELL_COUNT;
// The second batch word is activeScenarioCount. The first word is an absolute scenario ID for RNG.
if (scenarioLane >= batchWords[batchWordsOffset + 1u]) { return; }
let cellIndex = index % CELL_COUNT;
let soilIndex = soilValuesOffset + scenarioLane * ${GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH}u;`
    : `let cellIndex = index;
let soilIndex = soilValuesOffset;`
}
let soil = SoilParameters(\n  ${SOIL_PARAMETER_FIELDS.map(([, slot]) => `soilValues[soilIndex + ${slot}u]`).join(',\n  ')}\n);
let soilValid = hasValidSoilParameters(soil);
${complete ? 'if (index == 0u) { completeWord[completeWordOffset] = select(0u, 1u, soilValid); }' : ''}
var factor = getNaN();
if (soilValid) { factor = getSlopeStabilityFactor(cellIndex, soil); }
let factorValid = isFiniteValue(factor);
factorValues[factorValuesOffset + index] = select(getNaN(), factor, factorValid);
factorValidity[factorValidityOffset + index] = select(0u, 1u, factorValid);
`
  });
}
