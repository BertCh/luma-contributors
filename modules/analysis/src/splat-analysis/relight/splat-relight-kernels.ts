// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_SH_DIRECTION_WGSL} from '../view-color/splat-sh-numerics-wgsl';
import type {SplatRelightPlan} from './gpu-splat-relight';
import {
  MAXIMUM_RELIGHT_INPUT_MAGNITUDE,
  MINIMUM_ORIGINAL_DIFFUSE_FACTOR,
  MINIMUM_RELIGHT_ROUGHNESS
} from './splat-relight-parameters';

const OPERATION = 'GPUSplatRelight';
const MAXIMUM_MAGNITUDE = getWGSLFloatLiteral(MAXIMUM_RELIGHT_INPUT_MAGNITUDE);

const ROW_PREPARATION_WGSL = /* wgsl */ `
const MASKED_ROW: f32 = -1.0;
const INVALID_ROW: f32 = -2.0;
`;

const UNIT_INTERVAL_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn isUnitInterval(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value <= 1.0;
}
`;

const LIGHTING_WGSL = /* wgsl */ `
${SPLAT_SH_DIRECTION_WGSL}
const INVERSE_PI: f32 = 0.3183098861837907;

fn isFiniteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn getUnitDirection(value: vec3f) -> vec3f {
  return getSplatSHViewDirection(bitcast<vec3u>(value), vec3u(0u));
}

fn readParameterVector(firstWord: u32) -> vec3f {
  let word = parametersOffset + firstWord;
  return bitcast<vec3f>(vec3u(parameters[word], parameters[word + 1u], parameters[word + 2u]));
}

struct SplatRelightLight {
  direction: vec3f,
  irradiance: f32,
  skyRadiance: f32,
  aboveHorizon: bool,
  valid: bool,
}

fn readRelightLight(firstWord: u32) -> SplatRelightLight {
  let direction = readParameterVector(firstWord);
  let upWord = parameters[parametersOffset + firstWord + 2u];
  let irradiance = bitcast<f32>(parameters[parametersOffset + firstWord + 3u]);
  let skyRadiance = bitcast<f32>(parameters[parametersOffset + firstWord + 4u]);
  let valid = isFiniteVector(direction) && isFiniteValue(irradiance) && isFiniteValue(skyRadiance) &&
    irradiance >= 0.0 && irradiance <= ${MAXIMUM_MAGNITUDE} &&
    skyRadiance >= 0.0 && skyRadiance <= ${MAXIMUM_MAGNITUDE};
  if (!valid) { return SplatRelightLight(vec3f(0.0), 0.0, 0.0, false, false); }
  let unitDirection = getUnitDirection(direction);
  // A positive subnormal z still defines daylight even when normalization rounds it to zero.
  let aboveHorizon = upWord > 0u && upWord < 0x7f800000u;
  return SplatRelightLight(
    unitDirection, irradiance, skyRadiance, aboveHorizon, any(unitDirection != vec3f(0.0)));
}

fn getSunCosine(normal: vec3f, lighting: SplatRelightLight) -> f32 {
  if (!lighting.aboveHorizon) { return 0.0; }
  return clamp(dot(normal, lighting.direction), 0.0, 1.0);
}

fn getClearSkyFactor(normal: vec3f) -> f32 {
  if (normal.z < 0.0) {
    // For a nearly downward normal, avoid losing the small projected sky cap to 1 + z.
    return dot(normal.xy, normal.xy) / (2.0 * (1.0 - normal.z));
  }
  return min(1.0, 0.5 * (1.0 + normal.z));
}
`;

const MATERIAL_WGSL = /* wgsl */ `
fn shadeRelightMaterial(
  base: vec3f, normal: vec3f, eyeDirection: vec3f, lighting: SplatRelightLight,
  sunTransmittance: f32, skyFactor: f32, perceptualRoughness: f32, metallic: f32
) -> vec3f {
  let normalView = clamp(dot(normal, eyeDirection), 0.0, 1.0);
  if (normalView <= 0.0) { return vec3f(0.0); }
  let dielectricWeight = 1.0 - metallic;
  let sky = base * (dielectricWeight * lighting.skyRadiance * skyFactor);
  let normalLight = getSunCosine(normal, lighting);
  let beam = lighting.irradiance * sunTransmittance;
  if (normalLight <= 0.0 || beam <= 0.0) { return sky; }
  let halfway = getUnitDirection(lighting.direction + eyeDirection);
  if (all(halfway == vec3f(0.0))) { return sky; }

  let normalHalf = clamp(dot(normal, halfway), 0.0, 1.0);
  let viewHalf = clamp(dot(eyeDirection, halfway), 0.0, 1.0);
  let roughnessValue = max(perceptualRoughness, ${getWGSLFloatLiteral(MINIMUM_RELIGHT_ROUGHNESS)});
  let alpha = roughnessValue * roughnessValue;
  let alphaSquared = alpha * alpha;
  let normalHalfSquared = normalHalf * normalHalf;
  // Cross-product sine keeps nearly aligned half vectors from losing the narrow lobe.
  let normalHalfCross = cross(normal, halfway);
  let distributionDenominator =
    dot(normalHalfCross, normalHalfCross) + alphaSquared * normalHalfSquared;
  let distribution = INVERSE_PI * alphaSquared / (distributionDenominator * distributionDenominator);

  // Correlated Smith visibility times N·L. Cancel a common cosine scale before division.
  let cosineScale = max(normalLight, normalView);
  let relativeLight = normalLight / cosineScale;
  let relativeView = normalView / cosineScale;
  let smithLight = sqrt(alphaSquared + (1.0 - alphaSquared) * normalLight * normalLight);
  let smithView = sqrt(alphaSquared + (1.0 - alphaSquared) * normalView * normalView);
  let projectedVisibility = 0.5 * relativeLight /
    (relativeView * smithLight + relativeLight * smithView);

  let fresnelBase = 1.0 - viewHalf;
  let fresnelSquared = fresnelBase * fresnelBase;
  let fresnelWeight = fresnelSquared * fresnelSquared * fresnelBase;
  let dielectricFresnel = 0.04 + 0.96 * fresnelWeight;
  let reflectance = mix(vec3f(0.04), base, metallic);
  let fresnel = reflectance + (vec3f(1.0) - reflectance) * fresnelWeight;
  let diffuse = base * (dielectricWeight * (1.0 - dielectricFresnel) * INVERSE_PI * normalLight);
  let specular = fresnel * (distribution * projectedVisibility);
  return sky + beam * (diffuse + specular);
}
`;

const RATIO_WGSL = /* wgsl */ `
fn getDiffuseFactor(
  normal: vec3f, lighting: SplatRelightLight, sunTransmittance: f32, skyFactor: f32
) -> f32 {
  return lighting.skyRadiance * skyFactor +
    lighting.irradiance * sunTransmittance * getSunCosine(normal, lighting) * INVERSE_PI;
}
`;

function getScalarRead(
  bindings: WGSLKernelBinding[],
  name: string,
  view: GraphDataView | undefined,
  index: string,
  fallback: string
): string {
  if (view === undefined) return fallback;
  bindings.push(getWGSLKernelBinding(name, view));
  return `${name}[${name}Offset + ${index}]`;
}

/** @internal Gather material and visibility columns in four interleaved words per Gaussian. */
export function createRelightPreparationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatRelightPlan,
  preparedRows: GraphDataView<'float32x4'>
) {
  const bindings: WGSLKernelBinding[] = [];
  const {mask, roughness, metallic, solarExposure, skyView} = plan;
  const kept = getScalarRead(bindings, 'inputMask', mask, 'index', '1u');
  const sun = getScalarRead(bindings, 'exposures', solarExposure?.exposures, 'index', '1.0');
  const sunValid = getScalarRead(bindings, 'solarValidity', solarExposure?.validity, 'index', '1u');
  const sky = getScalarRead(bindings, 'skyViewFactors', skyView?.skyViewFactors, 'index', '1.0');
  const skyValid = getScalarRead(bindings, 'skyValidity', skyView?.validity, 'index', '1u');
  const roughnessRead = getScalarRead(bindings, 'roughness', roughness, 'index', '0.5');
  const metallicRead = getScalarRead(bindings, 'metallic', metallic, 'index', '0.0');
  bindings.push(getWGSLKernelBinding('preparedRows', preparedRows, 'read_write'));
  return createWGSLKernelNode(graph, {
    id: `${plan.id}-prepare`,
    operation: OPERATION,
    invocationCount: plan.rowCount,
    bindings,
    declarations: ROW_PREPARATION_WGSL + UNIT_INTERVAL_WGSL,
    body: /* wgsl */ `
let word = preparedRowsOffset + 4u * index;
let direct = ${sun};
let skyFactor = ${sky};
let roughnessValue = ${roughnessRead};
let metallicValue = ${metallicRead};
let valid = ${sunValid} != 0u && ${skyValid} != 0u &&
  isUnitInterval(direct) && isUnitInterval(skyFactor) &&
  isUnitInterval(roughnessValue) && isUnitInterval(metallicValue);
preparedRows[word] = select(MASKED_ROW, select(INVALID_ROW, direct, valid), ${kept} != 0u);
preparedRows[word + 1u] = skyFactor;
preparedRows[word + 2u] = roughnessValue;
preparedRows[word + 3u] = metallicValue;
`
  });
}

/** @internal One invocation per Gaussian, with one writer per color, validity and invalid row. */
export function createRelightShadingNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatRelightPlan,
  preparedRows: GraphDataView<'float32x4'>,
  invalidRows: GraphDataView<'uint32'>
) {
  const {id, rowCount, normals, sourceColors, parameters, positions, material, skyView, output} =
    plan;
  return createWGSLKernelNode(graph, {
    id: `${id}-shade`,
    operation: OPERATION,
    invocationCount: rowCount,
    bindings: [
      getWGSLKernelBinding('normals', normals),
      getWGSLKernelBinding('sourceColors', sourceColors),
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      getWGSLKernelBinding('preparedRows', preparedRows),
      ...(positions ? [getWGSLKernelBinding('positions', positions)] : []),
      getWGSLKernelBinding('outputColors', output.colors, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write'),
      getWGSLKernelBinding('invalidRows', invalidRows, 'read_write')
    ],
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${ROW_PREPARATION_WGSL}
${UNIT_INTERVAL_WGSL}
${LIGHTING_WGSL}
${material ? MATERIAL_WGSL : RATIO_WGSL}

struct SplatRelightResult {
  color: vec4f,
  valid: bool,
}
const MISSING_RELIGHT_RESULT = SplatRelightResult(vec4f(0.0), false);

fn shadeRelightRow(rowIndex: u32, direct: f32) -> SplatRelightResult {
  let normalWord = normalsOffset + 3u * rowIndex;
  let rawNormal = vec3f(normals[normalWord], normals[normalWord + 1u], normals[normalWord + 2u]);
  let sourceWord = sourceColorsOffset + 4u * rowIndex;
  let base = vec3f(sourceColors[sourceWord], sourceColors[sourceWord + 1u], sourceColors[sourceWord + 2u]);
  let alpha = sourceColors[sourceWord + 3u];
  if (!isFiniteVector(rawNormal) || !isFiniteVector(base) || !isUnitInterval(alpha) ||
    any(base < vec3f(0.0)) || any(base > vec3f(${material ? '1.0' : MAXIMUM_MAGNITUDE}))) {
    return MISSING_RELIGHT_RESULT;
  }
  let normal = getUnitDirection(rawNormal);
  let lighting = readRelightLight(0u);
  if (all(normal == vec3f(0.0)) || !lighting.valid) { return MISSING_RELIGHT_RESULT; }
  let clearSky = getClearSkyFactor(normal);
  let preparedWord = preparedRowsOffset + 4u * rowIndex;
  let skyFactor = ${skyView ? 'preparedRows[preparedWord + 1u]' : 'clearSky'};
  ${
    material
      ? /* wgsl */ `
  let positionWord = positionsOffset + 3u * rowIndex;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let camera = readParameterVector(5u);
  if (!isFiniteVector(position) || !isFiniteVector(camera)) { return MISSING_RELIGHT_RESULT; }
  // The SH helper points away from the eye. Relight specular needs the opposite direction.
  let eyeDirection = -getSplatSHViewDirection(bitcast<vec3u>(position), bitcast<vec3u>(camera));
  if (all(eyeDirection == vec3f(0.0))) { return MISSING_RELIGHT_RESULT; }
  let color = shadeRelightMaterial(base, normal, eyeDirection, lighting, direct, skyFactor,
    preparedRows[preparedWord + 2u], preparedRows[preparedWord + 3u]);
`
      : /* wgsl */ `
  let original = readRelightLight(8u);
  if (!original.valid) { return MISSING_RELIGHT_RESULT; }
  let originalFactor = getDiffuseFactor(normal, original, 1.0, clearSky);
  if (originalFactor < ${getWGSLFloatLiteral(MINIMUM_ORIGINAL_DIFFUSE_FACTOR)}) {
    return MISSING_RELIGHT_RESULT;
  }
  let color = base * (getDiffuseFactor(normal, lighting, direct, skyFactor) / originalFactor);
`
  }
  if (!isFiniteVector(color)) { return MISSING_RELIGHT_RESULT; }
  return SplatRelightResult(vec4f(color, alpha), true);
}
`,
    body: /* wgsl */ `
let direct = preparedRows[preparedRowsOffset + 4u * index];
var color = vec4f(vec3f(getNaN()), 0.0);
var valid = false;
if (direct >= 0.0) {
  let shaded = shadeRelightRow(index, direct);
  valid = shaded.valid;
  if (valid) { color = shaded.color; }
}
let outputWord = outputColorsOffset + 4u * index;
outputColors[outputWord] = color.x;
outputColors[outputWord + 1u] = color.y;
outputColors[outputWord + 2u] = color.z;
outputColors[outputWord + 3u] = color.w;
validity[validityOffset + index] = u32(valid);
invalidRows[invalidRowsOffset + index] = u32(direct != MASKED_ROW && !valid);
`
  });
}

/** @internal Publish capacity loss and missing input certificates as separate scalar results. */
export function createRelightStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, normalStatus, solarExposure, skyView, output}: SplatRelightPlan
) {
  const bindings: WGSLKernelBinding[] = [];
  const losses: string[] = [];
  const certificateFailures: string[] = [];
  for (const [prefix, status] of [
    ['normal', normalStatus],
    ['solar', solarExposure?.status],
    ['sky', skyView?.status]
  ] as const) {
    if (status === undefined) continue;
    const overflow = getScalarRead(
      bindings,
      `${prefix}CandidateOverflow`,
      status.candidateOverflow,
      '0u',
      '0u'
    );
    const complete = getScalarRead(bindings, `${prefix}Complete`, status.complete, '0u', '1u');
    losses.push(`${overflow} != 0u`);
    certificateFailures.push(`${complete} != 1u`);
  }
  bindings.push(
    getWGSLKernelBinding('candidateOverflow', output.status.candidateOverflow, 'read_write'),
    getWGSLKernelBinding('inputIncomplete', output.status.inputIncomplete, 'read_write')
  );
  return createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings,
    body: /* wgsl */ `
candidateOverflow[candidateOverflowOffset] = u32(${losses.join(' || ') || 'false'});
inputIncomplete[inputIncompleteOffset] = u32(${certificateFailures.join(' || ') || 'false'});
`
  });
}

/** @internal Publish approximation independently within the portable storage binding budget. */
export function createRelightApproximationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, normalStatus, solarExposure, skyView, material, output}: SplatRelightPlan
) {
  const bindings: WGSLKernelBinding[] = [];
  const approximations = [String(!material || skyView !== undefined)];
  for (const [prefix, status] of [
    ['normal', normalStatus],
    ['solar', solarExposure?.status],
    ['sky', skyView?.status]
  ] as const) {
    if (status?.approximation === undefined) continue;
    const approximation = getScalarRead(
      bindings,
      `${prefix}Approximation`,
      status.approximation,
      '0u',
      '0u'
    );
    approximations.push(`${approximation} != 0u`);
  }
  bindings.push(getWGSLKernelBinding('approximation', output.status.approximation, 'read_write'));
  return createWGSLKernelNode(graph, {
    id: `${id}-approximation`,
    operation: OPERATION,
    invocationCount: 1,
    bindings,
    body: /* wgsl */ `
approximation[approximationOffset] = u32(${approximations.join(' || ')});
`
  });
}
