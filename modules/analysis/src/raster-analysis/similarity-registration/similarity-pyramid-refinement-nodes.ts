// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  SEGMENT_WORKGROUP_SIZE,
  createSegmentSumNode,
  getSegmentSumDispatchShape
} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  REGISTRATION_PYRAMID_FINITE_WGSL,
  REGISTRATION_PYRAMID_GRADIENT_WGSL
} from './registration-pyramid-kernels';
import type {RegistrationPyramidLevel} from './registration-pyramid-nodes';
import {
  SAMPLE_MOVING_WGSL,
  VALIDATE_PARAMETERS_WGSL,
  getRasterGeometryWGSL
} from './similarity-registration-kernels';
import {
  SIMILARITY_PYRAMID_REFINEMENT_ROUNDS,
  SIMILARITY_REGISTRATION_OPERATION
} from './similarity-registration-parameters';
import {
  SIMILARITY_LINEARIZATION_BODY,
  SIMILARITY_LINEARIZATION_WGSL,
  SIMILARITY_MOMENT_COUNT,
  SIMILARITY_PARTIAL_MOMENTS_BODY,
  SIMILARITY_PARTIAL_MOMENTS_WGSL,
  SIMILARITY_REFINE_WGSL,
  SIMILARITY_REFINEMENT_EXIT,
  SIMILARITY_REFINEMENT_STATE_COUNT,
  SIMILARITY_REFINEMENT_WARP_BODY,
  SIMILARITY_REFINEMENT_WORD_COUNT,
  getSimilarityRefineBody
} from './similarity-pyramid-refinement-kernels';

/** Initialization and offset declaration, then five nodes per fixed local refinement round. */
export const SIMILARITY_LEVEL_REFINEMENT_NODE_COUNT = 2 + 5 * SIMILARITY_PYRAMID_REFINEMENT_ROUNDS;

/** Returns a fit with translation stored in full-resolution pixels. */
export function refineSimilarityPyramidLevel<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  level: RegistrationPyramidLevel,
  spacing: number,
  seed: GraphDataView<'float32'>,
  parameters: GraphDataView<'float32'>,
  priorFit?: GraphDataView<'float32'>
): GraphDataView<'float32'> {
  const operation = SIMILARITY_REGISTRATION_OPERATION;
  const {width, height, cellCount} = level;
  const geometry = getRasterGeometryWGSL(width, height);
  const partialCount = Math.ceil(cellCount / SEGMENT_WORKGROUP_SIZE);
  const partialInvocations = partialCount * SIMILARITY_MOMENT_COUNT * SEGMENT_WORKGROUP_SIZE;
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation,
    shapes: [
      [cellCount],
      [partialInvocations, SEGMENT_WORKGROUP_SIZE],
      getSegmentSumDispatchShape(SIMILARITY_MOMENT_COUNT)
    ]
  });
  const state = createTransientView(
    graph,
    `${id}-state`,
    'float32',
    SIMILARITY_REFINEMENT_STATE_COUNT
  );
  const warped = createTransientView(graph, `${id}-warped`, 'float32', cellCount);
  const linearization = createTransientView(
    graph,
    `${id}-linearization`,
    'float32',
    cellCount * SIMILARITY_REFINEMENT_WORD_COUNT
  );
  const partials = createTransientView(
    graph,
    `${id}-partials`,
    'float32',
    partialCount * SIMILARITY_MOMENT_COUNT
  );
  const totals = createTransientView(graph, `${id}-totals`, 'float32', SIMILARITY_MOMENT_COUNT);
  const offsets = createTransientView(
    graph,
    `${id}-offsets`,
    'uint32',
    SIMILARITY_MOMENT_COUNT + 1
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation,
      invocationCount: 1,
      bindings: [
        binding('seed', seed),
        ...(priorFit ? [binding('priorFit', priorFit)] : []),
        binding('parameters', parameters),
        binding('state', state, 'read_write'),
        gate.binding
      ],
      declarations:
        RASTER_FINITE_WGSL + VALIDATE_PARAMETERS_WGSL + '\noverride SEED_MULTIPLIER: f32;',
      constants: {SEED_MULTIPLIER: spacing},
      body: `
var scale = seed[seedOffset];
var rotation = seed[seedOffset + 1u];
var columnShift = seed[seedOffset + 2u] * SEED_MULTIPLIER;
var rowShift = seed[seedOffset + 3u] * SEED_MULTIPLIER;
var previousLimit = 0.0;
${
  priorFit
    ? `
if (finite(priorFit[priorFitOffset])) {
  scale = priorFit[priorFitOffset];
  rotation = priorFit[priorFitOffset + 1u];
  columnShift = priorFit[priorFitOffset + 2u];
  rowShift = priorFit[priorFitOffset + 3u];
  previousLimit = priorFit[priorFitOffset + 7u];
}
`
    : ''
}
let valid = validParameters() && finite(scale) && finite(rotation) &&
  finite(columnShift) && finite(rowShift);
state[stateOffset] = select(missing(), scale, valid);
state[stateOffset + 1u] = rotation;
state[stateOffset + 2u] = columnShift;
state[stateOffset + 3u] = rowShift;
state[stateOffset + 4u] = 1.0;
state[stateOffset + 5u] = 0.0;
state[stateOffset + 6u] = select(${SIMILARITY_REFINEMENT_EXIT.unseeded}.0, ${SIMILARITY_REFINEMENT_EXIT.active}.0, valid);
state[stateOffset + 7u] = previousLimit;
if (valid) { ${gate.armWGSL} }
else { ${gate.disarmWGSL} }
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-partial-offsets`,
      operation,
      invocationCount: offsets.length,
      bindings: [binding('offsets', offsets, 'read_write')],
      declarations: 'override PARTIAL_COUNT: u32;',
      constants: {PARTIAL_COUNT: partialCount},
      body: 'offsets[offsetsOffset + index] = index * PARTIAL_COUNT;'
    })
  );
  for (let round = 0; round < SIMILARITY_PYRAMID_REFINEMENT_ROUNDS; round++) {
    const roundId = `${id}-round-${round}`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${roundId}-warp`,
        operation,
        invocationCount: cellCount,
        ...gate.getGate(0),
        bindings: [
          binding('moving', level.moving.storage.values),
          binding('state', state),
          binding('warped', warped, 'read_write')
        ],
        declarations:
          RASTER_FINITE_WGSL + geometry + SAMPLE_MOVING_WGSL + '\noverride PIXEL_SPACING: f32;',
        constants: {PIXEL_SPACING: spacing},
        body: SIMILARITY_REFINEMENT_WARP_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-linearize`,
        operation,
        invocationCount: cellCount,
        ...gate.getGate(0),
        bindings: [
          binding('reference', level.reference.storage.values),
          binding('warped', warped),
          binding('state', state),
          binding('linearization', linearization, 'read_write')
        ],
        declarations:
          REGISTRATION_PYRAMID_FINITE_WGSL +
          geometry +
          SIMILARITY_LINEARIZATION_WGSL +
          REGISTRATION_PYRAMID_GRADIENT_WGSL,
        constants: {PIXEL_SPACING: spacing},
        body: SIMILARITY_LINEARIZATION_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-partial-moments`,
        operation,
        invocationCount: partialInvocations,
        workgroupSize: SEGMENT_WORKGROUP_SIZE,
        guardIndex: false,
        ...gate.getGate(1),
        bindings: [
          binding('linearization', linearization),
          binding('partials', partials, 'read_write')
        ],
        declarations: SIMILARITY_PARTIAL_MOMENTS_WGSL,
        constants: {CELL_COUNT: cellCount, PARTIAL_COUNT: partialCount},
        body: SIMILARITY_PARTIAL_MOMENTS_BODY
      }),
      createSegmentSumNode(graph, {
        id: `${roundId}-sum-moments`,
        operation,
        segmentCount: SIMILARITY_MOMENT_COUNT,
        input: partials,
        segmentOffsets: offsets,
        output: totals,
        ...gate.getGate(2)
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-update`,
        operation,
        invocationCount: 1,
        bindings: [
          binding('state', state, 'read_write'),
          binding('totals', totals),
          binding('parameters', parameters),
          gate.binding
        ],
        declarations: SIMILARITY_REFINE_WGSL,
        constants: {
          PIXEL_SPACING: spacing,
          CELL_COUNT: cellCount,
          RASTER_RADIUS: Math.hypot(width - 1, height - 1) / 2,
          LAST_ROUND: Number(round === SIMILARITY_PYRAMID_REFINEMENT_ROUNDS - 1)
        },
        body: getSimilarityRefineBody(gate.disarmWGSL)
      })
    );
  }
  return state;
}

/** Publish refinement evidence only for a usable global result. */
export function createSimilarityRefinementStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: {
    fit: GraphDataView<'float32'>;
    validity: GraphDataView<'uint32'>;
    converged: GraphDataView<'uint32'>;
    iterationLimitReached: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id,
    operation: SIMILARITY_REGISTRATION_OPERATION,
    invocationCount: 1,
    bindings: [
      binding('fit', views.fit),
      binding('validity', views.validity),
      binding('converged', views.converged, 'read_write'),
      binding('iterationLimitReached', views.iterationLimitReached, 'read_write')
    ],
    body: `
let valid = validity[validityOffset] != 0u;
let exhausted = fit[fitOffset + 7u] != 0.0;
let finestConverged = fit[fitOffset + 6u] == ${SIMILARITY_REFINEMENT_EXIT.converged}.0;
converged[convergedOffset] = u32(valid && !exhausted && finestConverged);
iterationLimitReached[iterationLimitReachedOffset] = u32(valid && exhausted);
`
  });
}
