// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH,
  type GPUSplatDepthVarianceOutput,
  type GPUSplatDepthVariancePort,
  type GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY
} from './gpu-splat-depth-variance';
import {
  declareSplatCompositeNodes,
  getSplatCompositeNodes,
  prepareSplatComposite
} from './splat-composite-nodes';
import type {GPUSplatFramePort} from './splat-frame-port';
import {getSplatDepthHooks, getSplatDepthParameterNode} from './splat-depth-nodes';
import {GPU_SPLAT_CAMERA_PARAMETER_LENGTH} from './splat-limits';
import type {GPUSplatScene} from './splat-scene';

const OPERATION = 'GPUSplatDepthVariance';
const VALIDITY_BIT = 64;
// The 17-bit layer count and the seven low flag bits fit in one u32.
const LAYER_COUNT_SHIFT = 7;

type AmbiguityBits = typeof GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY;

/** Snapshotted shape and source of packed thresholds for the variance kernels. @internal */
export type SplatDepthVarianceNodeProps = {
  id: string;
  frame: GPUSplatFramePort;
  scene?: Readonly<GPUSplatScene>;
  depthKind: GPUSplatDepthVariancePort['depthKind'];
  maximumTileSplats?: number;
  output: GPUSplatDepthVarianceOutput;
  pixelCount: number;
  suppliedViews: readonly (GraphDataView | undefined)[];
  parameters?: GraphDataView<'float32'>;
  initialValues?: Float32Array;
};

const QUANTILE_WGSL = /* wgsl */ `
fn getVarianceOpacity(transparency: vec2f, roundingMask: u32) -> vec2f {
  let complement = getSplatComplement(transparency.x, false, roundingMask);
  let correction = getSplatRounded(complement.y - transparency.y, roundingMask);
  let high = getSplatRounded(complement.x + correction, roundingMask);
  return vec2f(high, getSplatTransparencyRoundingError(complement.x, correction, high));
}
`;

const MOMENTS_INITIALIZE = /* wgsl */ `
let layerGap = readParameters(2u);
let layerMinimumWeight = readParameters(3u);
var firstDepth = 0.0;
var meanOffset = 0.0;
var secondMoment = 0.0;
var totalWeight = 0.0;
var minimumSampleDepth = 0.0;
var maximumSampleDepth = 0.0;
var numericalFailure = false;
var layerCountValue = 0u;
var previousLayerDepth = 0.0;
var currentLayerWeight = 0.0;
var firstLayerWeight = 0.0;
var largestLayerWeight = 0.0;
var secondLargestLayerWeight = 0.0;
`;

const MOMENTS_VISIT = /* wgsl */ `
if (!isSplatFinite(sampleDepth)) {
  numericalFailure = numericalFailure || isSplatWeightGreater(visitWeight, vec2f(0.0));
} else {
  // A normal positive weight makes every online mean divisor finite and at least 2^-126.
  if (weight >= 0x1p-126f) {
    if (totalWeight == 0.0) {
      firstDepth = sampleDepth;
      totalWeight = weight;
      minimumSampleDepth = sampleDepth;
      maximumSampleDepth = sampleDepth;
    } else {
      minimumSampleDepth = min(minimumSampleDepth, sampleDepth);
      maximumSampleDepth = max(maximumSampleDepth, sampleDepth);
      let combinedWeight = totalWeight + weight;
      let weightFraction = weight / combinedWeight;
      let difference = (sampleDepth - firstDepth) - meanOffset;
      // The weighted parallel-variance formula for merging a single new sample.
      secondMoment += ((totalWeight * weightFraction) * difference) * difference;
      meanOffset += weightFraction * difference;
      totalWeight = combinedWeight;
    }
  }
  // A weight can be eligible for a layer even when it cannot change the moments.
  if (isSplatFinite(layerMinimumWeight) &&
      !isSplatWeightGreater(vec2f(layerMinimumWeight, 0.0), visitWeight)) {
    if (layerCountValue == 0u || abs(sampleDepth - previousLayerDepth) > layerGap) {
      if (layerCountValue == 1u) { firstLayerWeight = currentLayerWeight; }
      secondLargestLayerWeight = max(secondLargestLayerWeight, min(largestLayerWeight, currentLayerWeight));
      largestLayerWeight = max(largestLayerWeight, currentLayerWeight);
      layerCountValue++;
      currentLayerWeight = 0.0;
    }
    currentLayerWeight += weight;
    previousLayerDepth = sampleDepth;
  }
}
`;

/** Declares shared compositing and publishes raster values and the summed ambiguity indicator. @internal */
export function getSplatDepthVarianceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SplatDepthVarianceNodeProps,
  bits: AmbiguityBits
): GPUCommandNode<Parameters>[] {
  const {id, frame, scene, depthKind, output, pixelCount, maximumTileSplats, initialValues} = props;
  const {status, variance, standardDeviation, interval, layerCount, ambiguity, validity} = output;
  const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
  const rayMaximum = hasCandidates && scene !== undefined;
  const range = hasCandidates && depthKind === 'range';
  const usesCamera = rayMaximum || range;
  const primaryStatistic = variance ?? standardDeviation;
  const primaryWords = Number(primaryStatistic !== undefined);
  const transparencyLane = 1 + primaryWords;
  const packedWords = transparencyLane + (interval ? 2 : 0);
  const scratchBytes = pixelCount * Uint32Array.BYTES_PER_ELEMENT * (rayMaximum ? packedWords : 1);
  validateGraphViewsBelongToGraph(id, graph, props.suppliedViews);
  validateGraphChunkBindingRanges(graph, id, {
    'frame.records': hasCandidates ? frame.records : undefined,
    'frame.tileOffsets': hasCandidates ? frame.tileOffsets : undefined,
    'frame.sceneRows': hasCandidates ? frame.sceneRows : undefined,
    'frame.status.overflow': frame.status.overflow,
    'frame.status.precisionCullCount': frame.status.precisionCullCount,
    'frame.cameraParameters': usesCamera ? frame.cameraParameters : undefined,
    'scene.positions': rayMaximum ? scene.positions : undefined,
    'scene.scales': rayMaximum ? scene.scales : undefined,
    'scene.rotations': rayMaximum ? scene.rotations : undefined,
    'output.variance': variance,
    'output.standardDeviation': standardDeviation,
    'output.interval': interval,
    'output.layerCount': layerCount,
    'output.ambiguity': ambiguity,
    'output.validity': validity,
    'output.status.ambiguousCount': status.ambiguousCount,
    'output.status.candidateOverflow': status.candidateOverflow,
    parameters: props.parameters
  });
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'per-pixel scratch',
    scratchBytes,
    'reduce frame.width or frame.height'
  );
  validateCapacity(
    id,
    'per-pixel scratch byteLength',
    scratchBytes,
    0,
    graph.device.limits.maxBufferSize,
    'device.limits.maxBufferSize'
  );

  const nodes: GPUCommandNode<Parameters>[] = [];
  let parameters = props.parameters;
  if (usesCamera) {
    const values = parameters ?? initialValues;
    validateRequirement(id, values !== undefined, 'depth sampling requires packed settings');
    const settings = createSpatialStatisticsParameterNodes(graph, `${id}-settings`, values);
    nodes.push(...settings.nodes);
    const packed = createTransientView(
      graph,
      `${id}-packed-parameters`,
      'float32',
      GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH + GPU_SPLAT_CAMERA_PARAMETER_LENGTH
    );
    nodes.push(
      getSplatDepthParameterNode(graph, id, settings.parameters, frame.cameraParameters, packed)
    );
    parameters = packed;
  }

  // The ray-maximum walk already binds seven input views. Interleave its pixel state into
  // one binding. Centre sampling retains independent scalar planes at the core binding limit.
  const pixelState = createTransientView(
    graph,
    `${id}-pixel-state`,
    'uint32',
    pixelCount * (rayMaximum ? packedWords : 1)
  );
  const countedPixels = createTransientView(graph, `${id}-counted-pixels`, 'uint32', pixelCount);
  const transparencyHigh =
    interval && !rayMaximum
      ? createTransientView(graph, `${id}-transparency-high`, 'float32', pixelCount)
      : undefined;
  const transparencyLow =
    interval && !rayMaximum
      ? createTransientView(graph, `${id}-transparency-low`, 'float32', pixelCount)
      : undefined;
  const stateIndex = rayMaximum ? `index * ${packedWords}u` : 'index';
  const primaryValue = variance ? 'pixelVariance' : 'pixelStandardDeviation';

  // Depth supplies the same ray setup and maximum calculation used by GPUSplatDepth.
  const sampling = getSplatDepthHooks([], {
    rayMaximum,
    range,
    perspective: frame.cameraKind === 'perspective',
    hasCandidates,
    cameraParameterOffset: usesCamera ? GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH : undefined
  });
  const sampleDepth = /* wgsl */ `
var sampleDepth = ${
    rayMaximum
      ? 'getRayMaximumDepth(row, getSplatUnresolvedRayDepth(), rayOffset, pixelOriginOffset, rayDirection, rayUsable)'
      : 'depth'
  };
${range ? 'sampleDepth *= rangeFactor;' : ''}
`;
  const common = {
    frame,
    operation: OPERATION,
    maximumTileSplats,
    candidateOverflow: status.candidateOverflow,
    includePreciseCompositing: true,
    ...(rayMaximum
      ? {inputs: {positions: scene.positions, scales: scene.scales, rotations: scene.rotations}}
      : {})
  };
  const momentsPlan = prepareSplatComposite({
    ...common,
    id,
    parameters,
    initialParameterValues: usesCamera ? undefined : initialValues,
    outputs: {
      pixelState,
      ...(!rayMaximum && primaryStatistic ? {primaryStatistic} : {}),
      ...(transparencyHigh && transparencyLow ? {transparencyHigh, transparencyLow} : {})
    },
    declarations: sampling.declarations,
    initialize: hasCandidates ? sampling.initialize + MOMENTS_INITIALIZE : '',
    visit: sampleDepth + MOMENTS_VISIT,
    finish: hasCandidates
      ? /* wgsl */ `
let meetsOpacity = hasPositiveWeight &&
  splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask);
var flags = select(${bits.LOW_OPACITY}u, 0u, meetsOpacity);
${range ? 'numericalFailure = numericalFailure || (hasPositiveWeight && (!rayUsable || !isSplatFinite(rangeFactor)));' : ''}
var pixelVariance = 0.0;
var pixelStandardDeviation = 0.0;
if (totalWeight >= 0x1p-126f && isSplatFinite(totalWeight)) {
  pixelVariance = secondMoment / totalWeight;
  let meanDepth = firstDepth + meanOffset;
  if (isSplatFinite(pixelVariance) && pixelVariance >= 0.0 && isSplatFinite(meanDepth)) {
    pixelStandardDeviation = sqrt(pixelVariance);
    let relativeLimit = readParameters(7u) * abs(meanDepth);
    if (pixelStandardDeviation > readParameters(6u) || pixelStandardDeviation > relativeLimit) {
      flags |= ${bits.HIGH_DISPERSION}u;
    }
  } else {
    numericalFailure = true;
  }
  if (layerCountValue >= 2u) {
    if (firstLayerWeight < readParameters(4u) * totalWeight) {
      flags |= ${bits.FLOATER}u;
    }
    let lesserOfTwoLargest = max(
      secondLargestLayerWeight, min(largestLayerWeight, currentLayerWeight));
    if (lesserOfTwoLargest > readParameters(5u) * totalWeight) {
      flags |= ${bits.MULTIPLE_SURFACES}u;
    }
  }
}
${interval ? 'numericalFailure = numericalFailure || !isSplatFinite(maximumSampleDepth - minimumSampleDepth);' : ''}
let valid = meetsOpacity && !numericalFailure;
if (valid) { flags |= ${VALIDITY_BIT}u; }
if (numericalFailure) { flags |= ${bits.NUMERICAL_FAILURE}u; }
if (truncated && walkWouldContinue) { flags |= ${bits.TRUNCATED}u; }
writePixelState(${stateIndex}, flags | (select(0u, layerCountValue, valid) << ${LAYER_COUNT_SHIFT}u));
${
  primaryStatistic
    ? rayMaximum
      ? `writePixelState(${stateIndex} + 1u, bitcast<u32>(select(0.0, ${primaryValue}, valid)));`
      : `writePrimaryStatistic(index, select(0.0, ${primaryValue}, valid));`
    : ''
}
${
  interval
    ? `
let finalTransparency = select(vec2f(1.0, 0.0), remainingTransparency, valid);
${
  rayMaximum
    ? `
writePixelState(${stateIndex} + ${transparencyLane}u, bitcast<u32>(finalTransparency.x));
writePixelState(${stateIndex} + ${transparencyLane + 1}u, bitcast<u32>(finalTransparency.y));`
    : `
writeTransparencyHigh(index, finalTransparency.x);
writeTransparencyLow(index, finalTransparency.y);`
}`
    : ''
}
`
      : /* wgsl */ `
writePixelState(index, ${bits.LOW_OPACITY}u);
${primaryStatistic ? 'writePrimaryStatistic(index, 0.0);' : ''}
${interval ? 'writeTransparencyHigh(index, 1.0); writeTransparencyLow(index, 0.0);' : ''}
`
  });
  const moments = declareSplatCompositeNodes(graph, momentsPlan);
  nodes.push(...moments.nodes);

  if (interval) {
    const intervalPlan = prepareSplatComposite({
      ...common,
      id: `${id}-interval`,
      parameters: parameters ?? moments.initialParameters,
      inputs: {
        ...common.inputs,
        ...(transparencyHigh && transparencyLow ? {transparencyHigh, transparencyLow} : {})
      },
      outputs: rayMaximum ? {pixelState} : {interval},
      declarations: sampling.declarations + QUANTILE_WGSL,
      initialize: /* wgsl */ `
${sampling.initialize}
let finalTransparency = ${
        rayMaximum
          ? `vec2f(bitcast<f32>(readPixelState(${stateIndex} + ${transparencyLane}u)),
                  bitcast<f32>(readPixelState(${stateIndex} + ${transparencyLane + 1}u)))`
          : 'vec2f(readTransparencyHigh(index), readTransparencyLow(index))'
      };
let finalOpacity = getVarianceOpacity(finalTransparency, roundingMask);
let lowerTarget = multiplySplatTransparency(finalOpacity, vec2f(4.0, 0.0), roundingMask);
let upperTarget = multiplySplatTransparency(finalOpacity, vec2f(21.0, 0.0), roundingMask);
var foundLower = false;
var lowerDepth = 0.0;
var intervalValue = 0.0;
`,
      visit: /* wgsl */ `
if (!isSplatWeightGreater(finalOpacity, vec2f(0.0))) { break; }
if (isSplatWeightGreater(visitWeight, vec2f(0.0))) {
  // Compare 25 times the prefix against 4 or 21 times the final opacity.
  // Integer factors preserve the exact 16/100 and 84/100 quantile fractions.
  let prefix = getVarianceOpacity(transparencyAfterVisit, roundingMask);
  let scaledPrefix = multiplySplatTransparency(prefix, vec2f(25.0, 0.0), roundingMask);
  ${sampleDepth}
  if (!foundLower && !isSplatWeightGreater(lowerTarget, scaledPrefix)) {
    lowerDepth = sampleDepth;
    foundLower = true;
  }
  if (!isSplatWeightGreater(upperTarget, scaledPrefix)) {
    intervalValue = sampleDepth - lowerDepth;
    stop = true;
  }
}
`,
      finish: rayMaximum
        ? `writePixelState(${stateIndex} + ${transparencyLane}u, bitcast<u32>(intervalValue));`
        : 'writeInterval(index, intervalValue);'
    });
    nodes.push(...getSplatCompositeNodes(graph, intervalPlan));
  }

  const publishStandardDeviation = variance && standardDeviation;
  const countedBits =
    bits.FLOATER |
    bits.MULTIPLE_SURFACES |
    bits.HIGH_DISPERSION |
    bits.TRUNCATED |
    bits.NUMERICAL_FAILURE;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('pixelState', pixelState),
        getWGSLKernelBinding('countedPixels', countedPixels, 'read_write'),
        getWGSLKernelBinding('validity', validity, 'read_write'),
        ...(ambiguity ? [getWGSLKernelBinding('ambiguity', ambiguity, 'read_write')] : []),
        ...(layerCount ? [getWGSLKernelBinding('layerCount', layerCount, 'read_write')] : []),
        ...(rayMaximum && interval
          ? [getWGSLKernelBinding('interval', interval, 'read_write')]
          : []),
        ...(rayMaximum && variance
          ? [getWGSLKernelBinding('variance', variance, 'read_write')]
          : []),
        ...(rayMaximum && standardDeviation
          ? [getWGSLKernelBinding('standardDeviation', standardDeviation, 'read_write')]
          : []),
        ...(!rayMaximum && publishStandardDeviation
          ? [
              getWGSLKernelBinding('variance', variance),
              getWGSLKernelBinding('standardDeviation', standardDeviation, 'read_write')
            ]
          : [])
      ],
      body: /* wgsl */ `
let state = pixelState[pixelStateOffset + ${stateIndex}];
validity[validityOffset + index] = select(0u, 1u, (state & ${VALIDITY_BIT}u) != 0u);
countedPixels[countedPixelsOffset + index] = select(0u, 1u, (state & ${countedBits}u) != 0u);
${ambiguity ? `ambiguity[ambiguityOffset + index] = state & ${bits.LOW_OPACITY | countedBits}u;` : ''}
${layerCount ? `layerCount[layerCountOffset + index] = state >> ${LAYER_COUNT_SHIFT}u;` : ''}
${
  rayMaximum && interval
    ? `interval[intervalOffset + index] = bitcast<f32>(pixelState[pixelStateOffset + ${stateIndex} + ${transparencyLane}u]);`
    : ''
}
${
  rayMaximum && primaryStatistic
    ? `
let primaryValue = bitcast<f32>(pixelState[pixelStateOffset + ${stateIndex} + 1u]);
${variance ? 'variance[varianceOffset + index] = primaryValue;' : ''}
${standardDeviation ? `standardDeviation[standardDeviationOffset + index] = ${variance ? 'sqrt(primaryValue)' : 'primaryValue'};` : ''}
`
    : ''
}
${!rayMaximum && publishStandardDeviation ? 'standardDeviation[standardDeviationOffset + index] = sqrt(variance[varianceOffset + index]);' : ''}
`
    }),
    ...new GPUReduction({
      id: `${id}-ambiguity-count`,
      operation: 'sum',
      input: countedPixels,
      output: status.ambiguousCount
    }).getCommandNodes(graph)
  );
  return nodes;
}
