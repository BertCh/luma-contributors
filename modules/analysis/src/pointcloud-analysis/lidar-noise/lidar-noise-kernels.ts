// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPULidarNoiseModelProps} from './gpu-lidar-noise-model';
import {
  GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE,
  GPU_LIDAR_NOISE_MINIMUM_RANGE,
  LIDAR_NOISE_PARAMETER_WORD
} from './lidar-noise-parameters';
import {LIDAR_NOISE_RANDOM_PURPOSE, LIDAR_NOISE_RANDOM_STAGE} from './lidar-noise-random';

const OPERATION = 'GPULidarNoiseModel';

export type LidarNoisePlan = Required<Pick<GPULidarNoiseModelProps, 'id'>> &
  Pick<
    GPULidarNoiseModelProps,
    | 'pulseIds'
    | 'directions'
    | 'ranges'
    | 'sampleAttributes'
    | 'mask'
    | 'inputStatus'
    | 'parameters'
    | 'subRayCount'
    | 'maximumReturns'
    | 'output'
  >;

export type LidarNoiseScratch = {
  counts: GraphDataView<'uint32'>;
  offsets: GraphDataView<'uint32'>;
  echoes: GraphDataView<'float32x2'>;
};

const DIRECTION_WGSL = /* wgsl */ `
fn getLidarDirection(pulse: u32) -> vec3<f32> {
  let start = directionsOffset + pulse * 3u;
  return vec3<f32>(directions[start], directions[start + 1u], directions[start + 2u]);
}

fn getLidarDirectionScale(direction: vec3<f32>) -> f32 {
  let magnitude = abs(direction);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}
`;

const PARAMETER_WGSL = /* wgsl */ `
fn getLidarParameter(word: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + word]);
}
`;

export function createLidarNoiseClassifyNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: LidarNoisePlan,
  scratch: LidarNoiseScratch
): GPUCommandNode<Parameters> {
  const {id, pulseIds, directions, ranges, sampleAttributes, mask, parameters} = plan;
  const {counts, echoes} = scratch;
  const word = LIDAR_NOISE_PARAMETER_WORD;
  return createWGSLKernelNode(graph, {
    id: `${id}-classify`,
    operation: OPERATION,
    variant: 'sample-footprint',
    invocationCount: pulseIds.length,
    bindings: [
      {name: 'pulseIds', view: pulseIds, type: 'u32', access: 'read'},
      {name: 'directions', view: directions, type: 'f32', access: 'read'},
      {name: 'ranges', view: ranges, type: 'f32', access: 'read'},
      {name: 'sampleAttributes', view: sampleAttributes, type: 'f32', access: 'read'},
      ...(mask ? [{name: 'mask', view: mask, type: 'u32' as const, access: 'read' as const}] : []),
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      {name: 'counts', view: counts, type: 'u32', access: 'read_write'},
      {name: 'echoes', view: echoes, type: 'f32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
${PHILOX_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${IS_FINITE_VALUE_WGSL}
${DIRECTION_WGSL}
${PARAMETER_WGSL}
const SUB_RAY_COUNT = ${plan.subRayCount}u;
const MAXIMUM_RETURNS = ${plan.maximumReturns}u;
const MINIMUM_RANGE = ${GPU_LIDAR_NOISE_MINIMUM_RANGE}f;
const MAXIMUM_CLEAN_RANGE = ${GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE}.0;

fn getLidarHitSurvival(hit: vec3<f32>, angleDropout: f32, materialDropout: f32) -> f32 {
  if (hit.y <= 0.0 || hit.z <= 0.0) {
    return 0.0;
  }
  let angleSurvival = (1.0 - angleDropout) + angleDropout * hit.y;
  let materialSurvival = (1.0 - materialDropout) + materialDropout * hit.z;
  return angleSurvival * materialSurvival;
}

fn getLidarScaledHitIntensity(hit: vec3<f32>, significand: f32) -> f32 {
  // Apply the gain's significand first so weak material factors do not underflow prematurely.
  return (significand / (hit.x * hit.x)) * max(hit.y, hit.z) * min(hit.y, hit.z);
}

fn isLidarEchoRetained(randomWord: u32, retention: f32) -> bool {
  if (retention <= 0.0) {
    return false;
  }
  if (retention >= 1.0) {
    return true;
  }
  // Count the uint32 words with word / 2^32 strictly below retention.
  return randomWord < u32(ceil(retention * 4294967296.0));
}
`,
    body: /* wgsl */ `
  counts[countsOffset + index] = 0u;
  let pulseId = pulseIds[pulseIdsOffset + index];
  let direction = getLidarDirection(index);
  if (pulseId == 0xffffffffu || !isFiniteValue(direction.x) ||
      !isFiniteValue(direction.y) || !isFiniteValue(direction.z) ||
      getLidarDirectionScale(direction) < 1.17549435e-38) {
    return;
  }

  let halfAngle = getLidarParameter(${word.beamHalfAngleRadians}u);
  var footprintCount = 0u;
  var hitCount = 0u;
  var hits: array<vec3<f32>, SUB_RAY_COUNT>;
  // Stable insertion sort within the bounded clean sub-rays of this pulse.
  for (var sample = 0u; sample < SUB_RAY_COUNT; sample++) {
    let row = index * SUB_RAY_COUNT + sample;
    let attributeStart = sampleAttributesOffset + row * 3u;
    let offAxisAngle = sampleAttributes[attributeStart + 2u];
    if (!isFiniteValue(offAxisAngle) || offAxisAngle < 0.0 || offAxisAngle > halfAngle) {
      continue;
    }
    footprintCount++;
    ${mask ? 'if (mask[maskOffset + row] == 0u) { continue; }' : ''}
    let cleanRange = ranges[rangesOffset + row];
    let incidenceCosine = sampleAttributes[attributeStart];
    let reflectance = sampleAttributes[attributeStart + 1u];
    if (!isFiniteValue(cleanRange) || cleanRange < MINIMUM_RANGE ||
        cleanRange > MAXIMUM_CLEAN_RANGE || !isFiniteValue(incidenceCosine) ||
        incidenceCosine < 0.0 || incidenceCosine > 1.0 || !isFiniteValue(reflectance) ||
        reflectance < 0.0 || reflectance > 1.0) {
      continue;
    }

    var insertion = hitCount;
    for (; insertion > 0u; insertion--) {
      let previous = hits[insertion - 1u];
      if (previous.x <= cleanRange) {
        break;
      }
      hits[insertion] = previous;
    }
    hits[insertion] = vec3<f32>(cleanRange, incidenceCosine, reflectance);
    hitCount++;
  }
  if (hitCount == 0u) {
    return;
  }

  let resolution = getLidarParameter(${word.rangeResolution}u);
  let sigmaIntercept = getLidarParameter(${word.rangeSigmaIntercept}u);
  let sigmaSlope = getLidarParameter(${word.rangeSigmaSlope}u);
  let intensityScaleWord = parameters[parametersOffset + ${word.intensityScale}u];
  if (intensityScaleWord == 0u || (intensityScaleWord & 0x80000000u) != 0u) {
    return;
  }
  var intensitySignificand: f32;
  var intensityExponent = 0;
  if (intensityScaleWord < 0x00800000u) {
    // Decode a positive subnormal as a normal significand before any float operations.
    let leadingBit = i32(firstLeadingBit(intensityScaleWord));
    intensitySignificand = ldexp(f32(intensityScaleWord), -leadingBit);
    intensityExponent = leadingBit - 149;
  } else {
    intensitySignificand = bitcast<f32>(intensityScaleWord);
  }
  let incidenceDropout = getLidarParameter(${word.incidenceDropout}u);
  let reflectanceDropout = getLidarParameter(${word.reflectanceDropout}u);
  let seed = parameters[parametersOffset + ${word.seed}u];

  var cursor = 0u;
  var returnCount = 0u;
  // Each iteration consumes at least one hit. Both loops are bounded by SUB_RAY_COUNT.
  for (var group = 0u; cursor < hitCount && returnCount < MAXIMUM_RETURNS; group++) {
    let start = cursor;
    let anchor = hits[start];
    let nearest = anchor.x;
    var rangeOffsetSum = 0.0;
    var intensitySum = getLidarScaledHitIntensity(anchor, intensitySignificand);
    var survivalSum = getLidarHitSurvival(anchor, incidenceDropout, reflectanceDropout);
    for (cursor = start + 1u; cursor < hitCount; cursor++) {
      let hit = hits[cursor];
      let gap = hit.x - nearest;
      if (gap > resolution ||
          (gap == resolution && getAdditionRoundingError(hit.x, -nearest, gap) > 0.0)) {
        break;
      }
      rangeOffsetSum += gap;
      intensitySum += getLidarScaledHitIntensity(hit, intensitySignificand);
      survivalSum += getLidarHitSurvival(hit, incidenceDropout, reflectanceDropout);
    }
    let groupSize = f32(cursor - start);
    let retention = survivalSum / groupSize;
    let words = philox4x32(
      vec4<u32>(pulseId, group, ${LIDAR_NOISE_RANDOM_STAGE}u, 0u),
      vec2<u32>(seed, ${LIDAR_NOISE_RANDOM_PURPOSE}u)
    );
    if (!isLidarEchoRetained(words.x, retention)) {
      continue;
    }

    let radius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.y)));
    let phaseFraction = philoxOpenUnitFloat(words.z);
    // Cosine is symmetric about pi. Folding stays within WGSL's guaranteed error interval.
    let phase = 6.283185307179586 * min(phaseFraction, 1.0 - phaseFraction);
    let meanRange = nearest + rangeOffsetSum / groupSize;
    let sigma = sigmaIntercept + sigmaSlope * meanRange;
    let noisyRange = max(MINIMUM_RANGE, meanRange + sigma * radius * cos(phase));
    var intensity = intensitySum / f32(footprintCount);
    if (intensityExponent < 0) {
      // Each ldexp uses a normal power of two, including for the smallest packed gain.
      intensity = ldexp(ldexp(intensity, intensityExponent + 126), -126);
    }
    let scratchRow = echoesOffset + 2u * (index * MAXIMUM_RETURNS + returnCount);
    echoes[scratchRow] = noisyRange;
    echoes[scratchRow + 1u] = intensity;
    returnCount++;
  }
  counts[countsOffset + index] = returnCount;
`
  });
}

export function createLidarNoiseCardinalityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: LidarNoisePlan,
  scratch: LidarNoiseScratch | undefined
): GPUCommandNode<Parameters> {
  const {
    id,
    pulseIds,
    output: {ids, status}
  } = plan;
  return createWGSLKernelNode(graph, {
    id: `${id}-cardinality`,
    operation: OPERATION,
    variant: 'cardinality',
    invocationCount: 1,
    bindings: [
      ...(scratch
        ? [
            {name: 'counts', view: scratch.counts, type: 'u32' as const, access: 'read' as const},
            {name: 'offsets', view: scratch.offsets, type: 'u32' as const, access: 'read' as const}
          ]
        : []),
      {name: 'countOutput', view: status.count, type: 'u32', access: 'read_write'},
      {name: 'requiredCount', view: status.requiredCount, type: 'u32', access: 'read_write'},
      {name: 'overflow', view: status.overflow, type: 'u32', access: 'read_write'},
      {name: 'approximation', view: status.approximation, type: 'u32', access: 'read_write'}
    ],
    declarations: 'override OUTPUT_CAPACITY: u32;',
    constants: {OUTPUT_CAPACITY: ids.length},
    body: /* wgsl */ `
  let needed = ${
    scratch
      ? `counts[countsOffset + ${pulseIds.length - 1}u] + offsets[offsetsOffset + ${pulseIds.length - 1}u]`
      : '0u'
  };
  countOutput[countOutputOffset] = min(needed, OUTPUT_CAPACITY);
  requiredCount[requiredCountOffset] = needed;
  overflow[overflowOffset] = select(0u, 1u, needed > OUTPUT_CAPACITY);
  approximation[approximationOffset] = 1u;
`
  });
}

export function createLidarNoiseCompletenessNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: LidarNoisePlan
): GPUCommandNode<Parameters> {
  const {
    id,
    inputStatus,
    output: {status}
  } = plan;
  const inheritedBindings = Object.entries(inputStatus ?? {}).flatMap(([name, view]) =>
    view ? [{name: `input_${name}`, view, type: 'u32' as const, access: 'read' as const}] : []
  );
  const inheritedCapacityLoss = ['false'];
  const inheritedIncomplete = ['false'];
  for (const {name} of inheritedBindings) {
    const value = `${name}[${name}Offset]`;
    if (name === 'input_overflow' || name === 'input_candidateOverflow') {
      inheritedCapacityLoss.push(`${value} != 0u`);
    } else {
      inheritedIncomplete.push(`${value} ${name === 'input_complete' ? '== 0u' : '!= 0u'}`);
    }
  }
  return createWGSLKernelNode(graph, {
    id: `${id}-completeness`,
    operation: OPERATION,
    variant: 'completeness',
    invocationCount: 1,
    bindings: [
      ...inheritedBindings,
      {name: 'overflow', view: status.overflow, type: 'u32', access: 'read'},
      {
        name: 'candidateOverflow',
        view: status.candidateOverflow,
        type: 'u32',
        access: 'read_write'
      },
      {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'},
      ...(status.inputIncomplete
        ? [
            {
              name: 'inputIncomplete',
              view: status.inputIncomplete,
              type: 'u32' as const,
              access: 'read_write' as const
            }
          ]
        : [])
    ],
    body: /* wgsl */ `
  let capacityLoss = ${inheritedCapacityLoss.join(' || ')};
  let incompleteInput = ${inheritedIncomplete.join(' || ')};
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, capacityLoss);
  complete[completeOffset] = select(0u, 1u, !capacityLoss && !incompleteInput && overflow[overflowOffset] == 0u);
  ${status.inputIncomplete ? 'inputIncomplete[inputIncompleteOffset] = select(0u, 1u, incompleteInput);' : ''}
`
  });
}

export function createLidarNoiseScatterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: LidarNoisePlan,
  scratch: LidarNoiseScratch
): readonly GPUCommandNode<Parameters>[] {
  const {id, pulseIds, directions, parameters, maximumReturns, output} = plan;
  const {counts, offsets, echoes} = scratch;
  const word = LIDAR_NOISE_PARAMETER_WORD;
  const invocationCount = pulseIds.length;
  const prefixBindings = [
    {name: 'counts', view: counts, type: 'u32', access: 'read'},
    {name: 'offsets', view: offsets, type: 'u32', access: 'read'}
  ] as const;
  const scatterPrefix = /* wgsl */ `
  let start = offsets[offsetsOffset + index];
  if (start >= OUTPUT_CAPACITY) {
    return;
  }
  let returnCount = min(counts[countsOffset + index], OUTPUT_CAPACITY - start);
  if (returnCount == 0u) {
    return;
  }
`;
  const constants = {OUTPUT_CAPACITY: output.ids.length};
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-scatter-geometry`,
      operation: OPERATION,
      variant: 'scatter-geometry',
      invocationCount,
      bindings: [
        ...prefixBindings,
        {name: 'echoes', view: echoes, type: 'f32', access: 'read'},
        {name: 'directions', view: directions, type: 'f32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'positions', view: output.positions, type: 'f32', access: 'read_write'},
        {name: 'outputRanges', view: output.ranges, type: 'f32', access: 'read_write'},
        {name: 'intensities', view: output.intensities, type: 'f32', access: 'read_write'}
      ],
      declarations: `${DIRECTION_WGSL}${PARAMETER_WGSL}
override OUTPUT_CAPACITY: u32;
const MAXIMUM_RETURNS = ${maximumReturns}u;`,
      constants,
      body: /* wgsl */ `${scatterPrefix}
  let direction = getLidarDirection(index);
  // WGSL only guarantees division accuracy through a divisor of 2^126.
  let boundedDirection = select(direction, direction * 0.25, getLidarDirectionScale(direction) > 0x1p126f);
  let unitDirection = normalize(boundedDirection / getLidarDirectionScale(boundedDirection));
  let origin = vec3<f32>(
    getLidarParameter(${word.originX}u),
    getLidarParameter(${word.originY}u),
    getLidarParameter(${word.originZ}u)
  );
  for (var slot = 0u; slot < returnCount; slot++) {
    let row = start + slot;
    let scratchRow = echoesOffset + 2u * (index * MAXIMUM_RETURNS + slot);
    let measuredRange = echoes[scratchRow];
    let position = origin + measuredRange * unitDirection;
    let positionStart = positionsOffset + 3u * row;
    positions[positionStart] = position.x;
    positions[positionStart + 1u] = position.y;
    positions[positionStart + 2u] = position.z;
    outputRanges[outputRangesOffset + row] = measuredRange;
    intensities[intensitiesOffset + row] = echoes[scratchRow + 1u];
  }
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-scatter-identity`,
      operation: OPERATION,
      variant: 'scatter-identity',
      invocationCount,
      bindings: [
        ...prefixBindings,
        {name: 'pulseIds', view: pulseIds, type: 'u32', access: 'read'},
        {name: 'ids', view: output.ids, type: 'u32', access: 'read_write'},
        {name: 'sourcePulseRows', view: output.sourcePulseRows, type: 'u32', access: 'read_write'},
        {name: 'returnNumbers', view: output.returnNumbers, type: 'u32', access: 'read_write'}
      ],
      declarations: 'override OUTPUT_CAPACITY: u32;',
      constants,
      body: /* wgsl */ `${scatterPrefix}
  let pulseId = pulseIds[pulseIdsOffset + index];
  for (var slot = 0u; slot < returnCount; slot++) {
    let row = start + slot;
    ids[idsOffset + row] = pulseId;
    sourcePulseRows[sourcePulseRowsOffset + row] = index;
    returnNumbers[returnNumbersOffset + row] = slot + 1u;
  }
`
    })
  ];
}
