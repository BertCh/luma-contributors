// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GUIDE_STACK_DIMENSIONS,
  PACK_GUIDE_MOMENTS,
  PACKED_PLANAR_GUIDE,
  SOLVE_GUIDE,
  SOLVE_GUIDE_DECLARATIONS
} from './guided-filter-kernels';
import {
  GUIDE_COEFFICIENT_PLANES,
  GUIDE_MOMENT_PLANES,
  type GuidedFilterParameters
} from './guided-filter-parameters';
import {createGuidedWindowMeans} from './guided-window-nodes';
import {SKY_RASTER_WORKGROUP_SIZE} from './sky-raster-validation';

export const MAXIMUM_SKY_REDUCTION_NODES = 6;
export const GUIDED_SIGNAL_SCALE = 4096;

export function createGuidedSignalScale<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  pixelCount: number,
  guide: GraphDataView<'float32'>,
  source: GraphDataView<'float32'>,
  sourceValidity: GraphDataView<'uint32'> | undefined,
  nodes: GPUCommandNode<Parameters>[]
) {
  const flags = createTransientView(graph, `${id}-signal-scale-flags`, 'uint32', pixelCount);
  const scale = createTransientView(graph, `${id}-signal-scale`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-flag-large-signals`,
      operation: id,
      invocationCount: pixelCount,
      workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
      declarations: GUIDE_STACK_DIMENSIONS + IS_FINITE_VALUE_WGSL,
      constants: {PIXEL_COUNT: pixelCount},
      bindings: [
        getWGSLKernelBinding('guide', guide),
        getWGSLKernelBinding('source', source),
        ...(sourceValidity ? [getWGSLKernelBinding('sourceValidity', sourceValidity)] : []),
        getWGSLKernelBinding('flags', flags, 'read_write')
      ],
      body: `
let signal = source[sourceOffset + index];
let valid = guide[guideOffset + 3u * PIXEL_COUNT + index] != 0.0 && isFiniteValue(signal)
  ${sourceValidity ? '&& sourceValidity[sourceValidityOffset + index] != 0u' : ''};
// Epsilon >= 1e-6 bounds ridge coefficient growth. Keep large signals below
// 2^116 while fitting and smoothing, in common units.
flags[flagsOffset + index] = u32(valid && abs(signal) > ${getWGSLFloatLiteral(2 ** 115)});
`
    }),
    ...new GPUReduction({
      id: `${id}-reduce-signal-scale`,
      input: flags,
      output: scale,
      operation: 'max'
    }).getCommandNodes(graph)
  );
  return scale;
}

export function createGuidedCoefficients<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: GuidedFilterParameters,
  guide: GraphDataView<'float32'>,
  source: GraphDataView<'float32'>,
  parameters: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>,
  signalScale?: GraphDataView<'uint32'>
) {
  const {pixelCount} = plan;
  const constants = {PIXEL_COUNT: pixelCount};
  const nodes: GPUCommandNode<Parameters>[] = [];
  const moments = createTransientView(
    graph,
    `${id}-moments`,
    'float32',
    GUIDE_MOMENT_PLANES * pixelCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-pack-moments`,
      operation: id,
      invocationCount: moments.length,
      workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
      constants,
      declarations:
        GUIDE_STACK_DIMENSIONS +
        PACKED_PLANAR_GUIDE +
        IS_FINITE_VALUE_WGSL +
        GET_NAN_WGSL +
        `fn sourceIsValid(pixel: u32) -> bool {
  return ${validity ? 'validity[validityOffset + pixel] != 0u' : 'true'};
}
fn scaleSignal(signal: f32) -> f32 {
  return ${
    signalScale
      ? `signal * select(1.0, 1.0 / f32(${GUIDED_SIGNAL_SCALE}), signalScale[signalScaleOffset] != 0u)`
      : 'signal'
  };
}`,
      bindings: [
        getWGSLKernelBinding('guide', guide),
        getWGSLKernelBinding('source', source),
        ...(validity ? [getWGSLKernelBinding('validity', validity)] : []),
        ...(signalScale ? [getWGSLKernelBinding('signalScale', signalScale)] : []),
        getWGSLKernelBinding('moments', moments, 'read_write')
      ],
      body: PACK_GUIDE_MOMENTS
    })
  );
  const ranges = plan.rangePasses.length
    ? createGuidedRanges(graph, id, plan, moments, nodes)
    : undefined;
  const momentMeans = createGuidedWindowMeans(graph, `${id}-moment`, plan.moments, moments, nodes);
  const coefficients = createTransientView(
    graph,
    `${id}-coefficients`,
    'float32',
    GUIDE_COEFFICIENT_PLANES * pixelCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-solve-coefficients`,
      operation: id,
      invocationCount: pixelCount,
      workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
      constants,
      declarations: SOLVE_GUIDE_DECLARATIONS + (ranges ? GUIDE_VARIES : ''),
      bindings: [
        getWGSLKernelBinding('moments', momentMeans),
        ...(ranges ? [getWGSLKernelBinding('ranges', ranges)] : []),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('coefficients', coefficients, 'read_write')
      ],
      body:
        (ranges
          ? `
let redVaries = guideVaries(index);
let greenVaries = guideVaries(PIXEL_COUNT + index);
let blueVaries = guideVaries(2u * PIXEL_COUNT + index);
`
          : 'let redVaries = false; let greenVaries = false; let blueVaries = false;') + SOLVE_GUIDE
    })
  );
  const smoothed = createGuidedWindowMeans(
    graph,
    `${id}-coefficient`,
    plan.coefficients,
    coefficients,
    nodes
  );
  return {nodes, coefficients: smoothed};
}

function createGuidedRanges<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: GuidedFilterParameters,
  moments: GraphDataView<'float32'>,
  nodes: GPUCommandNode<Parameters>[]
) {
  const {width, height, pixelCount, rangePasses} = plan;
  let current = createTransientView(graph, `${id}-range-samples`, 'float32', 6 * pixelCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-pack-ranges`,
      operation: id,
      invocationCount: 3 * pixelCount,
      workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
      declarations: IS_FINITE_VALUE_WGSL,
      bindings: [
        getWGSLKernelBinding('moments', moments),
        getWGSLKernelBinding('result', current, 'read_write')
      ],
      body: `
let colour = moments[momentsOffset + index];
let valid = isFiniteValue(colour);
result[resultOffset + 2u * index] = select(1.0, colour, valid);
result[resultOffset + 2u * index + 1u] = select(-1.0, colour, valid);
`
    })
  );
  for (const [pass, {vertical, distance}] of rangePasses.entries()) {
    const next = createTransientView(graph, `${id}-range-${pass}`, 'float32', current.length);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-expand-range-${pass}`,
        operation: id,
        invocationCount: 3 * pixelCount,
        workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
        declarations: GUIDE_RANGE_DECLARATIONS,
        constants: {WIDTH: width, HEIGHT: height, VERTICAL: Number(vertical), DISTANCE: distance},
        bindings: [
          getWGSLKernelBinding('source', current),
          getWGSLKernelBinding('result', next, 'read_write')
        ],
        body: EXPAND_GUIDE_RANGE
      })
    );
    current = next;
  }
  return current;
}

const GUIDE_VARIES = /* wgsl */ `
fn guideVaries(i: u32) -> bool {
  return ranges[rangesOffset + 2u * i] < ranges[rangesOffset + 2u * i + 1u];
}
`;

const GUIDE_RANGE_DECLARATIONS = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override VERTICAL: bool;
override DISTANCE: u32;
`;

// Each pass unions the existing window and two shifted copies. The shifts
// keep the union contiguous, and min/max can include overlapping cells.
const EXPAND_GUIDE_RANGE = /* wgsl */ `
let position = select(index % WIDTH, index / WIDTH % HEIGHT, VERTICAL);
let last = select(WIDTH, HEIGHT, VERTICAL) - 1u;
let stride = select(1u, WIDTH, VERTICAL);
let left = index - min(position, DISTANCE) * stride;
let right = index + min(last - position, DISTANCE) * stride;
let centerWord = sourceOffset + 2u * index;
let leftWord = sourceOffset + 2u * left;
let rightWord = sourceOffset + 2u * right;
result[resultOffset + 2u * index] = min(source[centerWord], min(source[leftWord], source[rightWord]));
result[resultOffset + 2u * index + 1u] =
  max(source[centerWord + 1u], max(source[leftWord + 1u], source[rightWord + 1u]));
`;

export function getSkyCompletenessNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  validity: GraphDataView<'uint32'>,
  pixelCount: number,
  complete: GraphDataView<'uint32'> | undefined
): readonly GPUCommandNode<Parameters>[] {
  if (!complete) return [];
  const pixels = graph.createDataView(validity.buffer, {
    format: 'uint32',
    length: pixelCount,
    byteOffset: validity.byteOffset
  });
  const minimum = createTransientView(graph, `${id}-minimum-validity`, 'uint32', 1);
  // Reduce to scratch so a caller can place complete and validity in disjoint views of one buffer.
  return [
    ...new GPUReduction({
      id: `${id}-reduce-validity`,
      input: pixels,
      output: minimum,
      operation: 'min'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-complete`,
      operation: id,
      invocationCount: 1,
      workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
      bindings: [
        getWGSLKernelBinding('minimum', minimum),
        getWGSLKernelBinding('complete', complete, 'read_write')
      ],
      body: 'complete[completeOffset] = minimum[minimumOffset];'
    })
  ];
}
