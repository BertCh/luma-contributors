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
import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatContributionOutput} from './gpu-splat-contribution';
import {getSplatCompositeNodes, prepareSplatComposite} from './splat-composite-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import type {GPUSplatFramePort} from './splat-frame-port';
import type {GPUSplatScene} from './splat-scene';

const OPERATION = 'GPUSplatContribution';
const STATISTICS_WORD_COUNT = 3;

type SplatContributionNodeProps = {
  id: string;
  scene: Readonly<GPUSplatScene>;
  frames: readonly GPUSplatFramePort[];
  maximumTileSplats: number;
  unitExponent: number;
  parameters?: GraphDataView<'float32'>;
  initialValues?: Float32Array;
  output: GPUSplatContributionOutput;
};

/** Declares one shared walk per frame and one final row publication. @internal */
export function getSplatContributionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SplatContributionNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, scene, frames, maximumTileSplats, initialValues, output, unitExponent} = props;
  const rowCount = scene.positions.length;
  const scratchWords = rowCount * (FIXED_POINT_WORD_COUNT + STATISTICS_WORD_COUNT);
  const scratchBytes = scratchWords * Uint32Array.BYTES_PER_ELEMENT;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'contribution scratch',
    scratchBytes,
    'reduce the scene row count'
  );
  validateCapacity(
    id,
    'contribution scratch byteLength',
    scratchBytes,
    0,
    graph.device.limits.maxBufferSize,
    'device.limits.maxBufferSize'
  );
  if (rowCount && initialValues) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'settings',
      initialValues.byteLength,
      'use a device that supports the packed contribution settings'
    );
  }
  const scratch = rowCount
    ? createTransientView(graph, `${id}-scratch`, 'uint32', scratchWords)
    : undefined;
  const uploaded =
    scratch && initialValues
      ? createSpatialStatisticsParameterNodes(graph, `${id}-settings`, initialValues)
      : undefined;
  const parameters = props.parameters ?? uploaded?.parameters;
  const frameLoss =
    frames.length > 1
      ? createTransientView(graph, `${id}-frame-loss`, 'uint32', frames.length)
      : undefined;

  // Fixed-point words occupy a dense prefix for the shared adder. The suffix stores the
  // pixel count, maximum float bits and scene eligibility for each row.
  const scratchLayout = /* wgsl */ `
fn getStatisticsOffset(row: u32) -> u32 {
  return scratchOffset + ${rowCount * FIXED_POINT_WORD_COUNT}u + row * ${STATISTICS_WORD_COUNT}u;
}`;
  const nodes: GPUCommandNode<Parameters>[] = uploaded?.nodes ?? [];
  if (scratch) {
    nodes.push(createClearNode(graph, id, scene, scratch, scratchLayout));
  }

  for (const [index, frame] of frames.entries()) {
    const candidateOverflow = frameLoss
      ? graph.createDataView(frameLoss.buffer, {format: 'uint32', length: 1, byteOffset: index * 4})
      : output.status.candidateOverflow;
    const activeScratch = frame.sceneRows.length ? scratch : undefined;
    const plan = prepareSplatComposite({
      id: frameLoss ? `${id}-frame-${index}` : id,
      operation: OPERATION,
      frame,
      parameters: activeScratch ? parameters : undefined,
      maximumTileSplats,
      candidateOverflow,
      atomicOutputs: activeScratch ? {scratch: activeScratch} : undefined,
      declarations: activeScratch
        ? `${scratchLayout}
${FIXED_POINT_WGSL}
${getFixedPointAtomicAddWGSL('scratch')}`
        : undefined,
      visit: activeScratch
        ? /* wgsl */ `
let statistics = getStatisticsOffset(row);
addFixedPointToScratch(row, quantizeFixedPoint(weight, ${unitExponent}));
atomicAdd(&scratch[statistics], 1u);
// Weights are nonnegative. Canonicalize negative zero before the integer comparison.
atomicMax(&scratch[statistics + 1u], bitcast<u32>(weight) & 0x7fffffffu); `
        : undefined,
      finish: ''
    });
    // An empty visit hook has no row output. Keep the shared frame-loss publication.
    nodes.push(...getSplatCompositeNodes(graph, activeScratch ? plan : {...plan, walk: undefined}));
  }

  if (frameLoss) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-candidate-loss`,
        operation: 'max',
        input: frameLoss,
        output: output.status.candidateOverflow
      }).getCommandNodes(graph)
    );
  }

  if (scratch && parameters) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-rows`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('scratch', scratch),
          getWGSLKernelBinding('weights', output.weights, 'read_write'),
          getWGSLKernelBinding('pixelCounts', output.pixelCounts, 'read_write'),
          getWGSLKernelBinding('maximumWeights', output.maximumWeights, 'read_write'),
          getWGSLKernelBinding('mask', output.mask, 'read_write'),
          getWGSLKernelBinding('parameters', parameters),
          getWGSLKernelBinding('candidateOverflow', output.status.candidateOverflow)
        ],
        declarations: `${scratchLayout}
${FIXED_POINT_WGSL}`,
        body: /* wgsl */ `
let statistics = getStatisticsOffset(index);
let eligible = scratch[statistics + 2u] != 0u;
let base = scratchOffset + index * ${FIXED_POINT_WORD_COUNT}u;
let decodedWeight = getFixedPointFloat(vec3u(scratch[base], scratch[base + 1u], scratch[base + 2u]), ${unitExponent});
let visits = scratch[statistics];
let maximumWeight = bitcast<f32>(scratch[statistics + 1u]);
// Recover the exact single visit. In a longer nonnegative sum, raising a rounded-down
// total to the largest visit cannot increase its error relative to the exact sum.
let weight = select(max(decodedWeight, maximumWeight), maximumWeight, visits == 1u);
let minimumWeight = parameters[parametersOffset + 1u];
let minimumMaximumWeight = parameters[parametersOffset + 2u];
// Global loss can affect a row through omitted visits or through their occlusion of other rows.
let incomplete = candidateOverflow[candidateOverflowOffset] != 0u;
weights[weightsOffset + index] = select(0.0, weight, eligible);
pixelCounts[pixelCountsOffset + index] = select(0u, visits, eligible);
maximumWeights[maximumWeightsOffset + index] = select(0.0, maximumWeight, eligible);
mask[maskOffset + index] =
  select(0u, 1u, eligible && (incomplete || (weight >= minimumWeight && maximumWeight >= minimumMaximumWeight))); `
      })
    );
  }

  nodes.push(
    ...new GPUReduction({
      id: `${id}-kept-count`,
      operation: 'sum',
      input: output.mask,
      output: output.status.keptCount
    }).getCommandNodes(graph)
  );
  return nodes;
}

function createClearNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  scene: Readonly<GPUSplatScene>,
  scratch: GraphDataView<'uint32'>,
  scratchLayout: string
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-clear-scratch`,
    operation: OPERATION,
    invocationCount: scene.positions.length,
    bindings: [
      getWGSLKernelBinding('scratch', scratch, 'read_write'),
      getWGSLKernelBinding('positions', scene.positions),
      getWGSLKernelBinding('scales', scene.scales),
      getWGSLKernelBinding('rotations', scene.rotations),
      getWGSLKernelBinding('opacities', scene.opacities),
      ...(scene.mask ? [getWGSLKernelBinding('mask', scene.mask)] : [])
    ],
    declarations: `${scratchLayout}
${SPLAT_COVARIANCE_WGSL}`,
    body: /* wgsl */ `
let base = scratchOffset + index * ${FIXED_POINT_WORD_COUNT}u;
scratch[base] = 0u;
scratch[base + 1u] = 0u;
scratch[base + 2u] = 0u;
let statistics = getStatisticsOffset(index);
scratch[statistics] = 0u;
scratch[statistics + 1u] = 0u;
${
  scene.mask
    ? `if (mask[maskOffset + index] == 0u) {
  scratch[statistics + 2u] = 0u;
  return;
}`
    : ''
}
let positionBase = positionsOffset + index * 3u;
let scaleBase = scalesOffset + index * 3u;
let rotationBase = rotationsOffset + index * 4u;
let position = vec3f(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
let scale = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
  rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
let eligible = isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index]);
scratch[statistics + 2u] = select(0u, 1u, eligible); `
  });
}
