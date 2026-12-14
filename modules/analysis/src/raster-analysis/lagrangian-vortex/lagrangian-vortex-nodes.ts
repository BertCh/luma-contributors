// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import type {
  GPULagrangianVortexBoundariesOutput,
  GPULagrangianVortexCentres
} from './gpu-lagrangian-vortex-boundaries';
import {
  getVortexGridWGSL,
  getVortexIntegrationWGSL,
  getVortexScheduleWGSL,
  INTEGRATE_VORTEX_BODY,
  PREPARE_VORTEX_SLICE_BODY,
  PREPARE_VORTEX_SLICE_WGSL,
  VORTEX_CENTRE_FLAGS_BODY,
  VORTEX_PLAN_VALIDATION_BODY,
  VORTEX_PLAN_VALIDATION_WGSL,
  VORTEX_STATUS_BODY
} from './lagrangian-vortex-kernels';
import {
  ACCUMULATE_VORTICITY_BODY,
  getVorticityAccumulationWGSL,
  PUBLISH_VORTICITY_MEAN_BODY,
  PUBLISH_VORTICITY_MEAN_WGSL,
  VORTICITY_STATISTICS_LENGTH,
  VORTICITY_WORKGROUP_SIZE
} from './lagrangian-vortex-mean-wgsl';

const OPERATION = 'GPULagrangianVortexBoundaries';

export function getLagrangianVortexNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  slices: readonly {u: GPURasterBufferBand<'float32'>; v: GPURasterBufferBand<'float32'>}[],
  maximumIterations: number,
  parameters: GraphDataView<'float32'>,
  output: GPULagrangianVortexBoundariesOutput
): GPUCommandNode<Parameters>[] {
  const {width, height} = grid;
  const cellCount = width * height;
  const field = createTransientView(
    graph,
    `${id}-velocity-and-vorticity`,
    'float32x2',
    2 * cellCount * slices.length
  );
  const statistics = createTransientView(
    graph,
    `${id}-vorticity-statistics`,
    'sint32',
    VORTICITY_STATISTICS_LENGTH
  );
  const planValidity = createTransientView(graph, `${id}-plan-validity`, 'uint32', 1);
  const seedEvidence = createTransientView(graph, `${id}-seed-evidence`, 'uint32', cellCount);
  const seedEvidenceMaximum = createTransientView(
    graph,
    `${id}-seed-evidence-maximum`,
    'uint32',
    1
  );
  const parametersBinding = getWGSLKernelBinding('parameters', parameters);
  const rasterDeclarations = getVortexGridWGSL(width, height);
  const scheduleDeclarations =
    IS_FINITE_VALUE_WGSL +
    rasterDeclarations +
    getVortexScheduleWGSL(slices.length, maximumIterations);
  const {status} = output;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-validate-plan`,
      operation: OPERATION,
      variant: 'validate-plan',
      invocationCount: 1,
      bindings: [
        parametersBinding,
        getWGSLKernelBinding('planValidity', planValidity, 'read_write')
      ],
      declarations: scheduleDeclarations + VORTEX_PLAN_VALIDATION_WGSL,
      body: VORTEX_PLAN_VALIDATION_BODY
    })
  ];
  nodes.push(
    ...slices.flatMap(({u, v}, sliceIndex) => {
      const sliceId = `${id}-slice-${sliceIndex}`;
      const sourceU = getRasterBufferBandNodes(graph, `${sliceId}-u`, u, grid, 'reuse-canonical');
      const sourceV = getRasterBufferBandNodes(graph, `${sliceId}-v`, v, grid, 'reuse-canonical');
      return [
        ...sourceU.nodes,
        ...sourceV.nodes,
        createWGSLKernelNode(graph, {
          id: `${sliceId}-curl`,
          operation: OPERATION,
          variant: 'curl',
          invocationCount: cellCount,
          bindings: [
            parametersBinding,
            getWGSLKernelBinding('planValidity', planValidity),
            getWGSLKernelBinding('velocityU', sourceU.band.storage.values),
            getWGSLKernelBinding('velocityV', sourceV.band.storage.values),
            getWGSLKernelBinding('validityU', sourceU.band.validity!),
            getWGSLKernelBinding('validityV', sourceV.band.validity!),
            getWGSLKernelBinding('field', field, 'read_write')
          ],
          constants: {SLICE_INDEX: sliceIndex},
          declarations: rasterDeclarations + PREPARE_VORTEX_SLICE_WGSL,
          body: PREPARE_VORTEX_SLICE_BODY
        }),
        createWGSLKernelNode(graph, {
          id: `${sliceId}-clear-statistics`,
          operation: OPERATION,
          variant: 'clear-statistics',
          invocationCount: VORTICITY_STATISTICS_LENGTH,
          bindings: [getWGSLKernelBinding('vorticityStatistics', statistics, 'read_write')],
          body: 'vorticityStatistics[vorticityStatisticsOffset + index] = 0i;'
        }),
        createWGSLKernelNode(graph, {
          id: `${sliceId}-accumulate`,
          operation: OPERATION,
          variant: 'accumulate',
          invocationCount: cellCount,
          workgroupSize: VORTICITY_WORKGROUP_SIZE,
          guardIndex: false,
          bindings: [
            getWGSLKernelBinding('field', field),
            getWGSLKernelBinding('vorticityStatistics', statistics, 'atomic')
          ],
          constants: {SLICE_INDEX: sliceIndex},
          declarations: getVorticityAccumulationWGSL(cellCount),
          body: ACCUMULATE_VORTICITY_BODY
        }),
        createWGSLKernelNode(graph, {
          id: `${sliceId}-mean`,
          operation: OPERATION,
          variant: 'mean',
          // Each carry and division pass visits the fixed accumulator bins after the parallel cell reduction.
          // contract-allow: single-invocation three passes over VORTICITY_BIN_COUNT = 38 bins per slice.
          invocationCount: 1,
          bindings: [
            getWGSLKernelBinding('vorticityStatistics', statistics),
            getWGSLKernelBinding('meanVorticity', output.meanVorticity, 'read_write')
          ],
          constants: {SLICE_INDEX: sliceIndex},
          declarations: PUBLISH_VORTICITY_MEAN_WGSL,
          body: PUBLISH_VORTICITY_MEAN_BODY
        })
      ];
    })
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-integrate`,
      operation: OPERATION,
      variant: 'integrate',
      invocationCount: cellCount,
      bindings: [
        parametersBinding,
        getWGSLKernelBinding('field', field),
        getWGSLKernelBinding('meanVorticity', output.meanVorticity),
        getWGSLKernelBinding('ivd', output.ivd, 'read_write'),
        getWGSLKernelBinding('ivdValidity', output.ivdValidity, 'read_write'),
        getWGSLKernelBinding('lavd', output.lavd, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        getWGSLKernelBinding('seedEvidence', seedEvidence, 'read_write')
      ],
      declarations: getVortexIntegrationWGSL(width, height, slices.length, maximumIterations),
      body: INTEGRATE_VORTEX_BODY
    }),
    ...new GPUReduction({
      id: `${id}-completed-intervals`,
      input: seedEvidence,
      output: seedEvidenceMaximum,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      variant: 'status',
      invocationCount: 1,
      bindings: [
        parametersBinding,
        getWGSLKernelBinding('planValidity', planValidity),
        getWGSLKernelBinding('seedEvidenceMaximum', seedEvidenceMaximum),
        getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write'),
        getWGSLKernelBinding('converged', status.converged, 'read_write'),
        getWGSLKernelBinding('iterationLimitReached', status.iterationLimitReached, 'read_write'),
        getWGSLKernelBinding('approximation', status.approximation, 'read_write')
      ],
      declarations: scheduleDeclarations,
      body: VORTEX_STATUS_BODY
    })
  );
  if (output.centres) {
    nodes.push(
      ...getVortexCentreNodes(
        graph,
        id,
        cellCount,
        rasterDeclarations,
        parameters,
        output,
        output.centres
      )
    );
  }
  return nodes;
}

function getVortexCentreNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  rasterDeclarations: string,
  parameters: GraphDataView<'float32'>,
  output: GPULagrangianVortexBoundariesOutput,
  centres: GPULagrangianVortexCentres
): GPUCommandNode<Parameters>[] {
  const {ids, status} = centres;
  const flags = createTransientView(graph, `${id}-centre-flags`, 'uint32', cellCount);
  const offsets = createTransientView(graph, `${id}-centre-offsets`, 'uint32', cellCount);
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-centre-flags`,
      operation: OPERATION,
      variant: 'centre-flags',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('converged', output.status.converged),
        getWGSLKernelBinding('lavd', output.lavd),
        getWGSLKernelBinding('validity', output.validity),
        getWGSLKernelBinding('flags', flags, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL + rasterDeclarations,
      body: VORTEX_CENTRE_FLAGS_BODY
    }),
    ...new GPUScan({id: `${id}-centre-scan`, input: flags, output: offsets}).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-centre-count`,
      operation: OPERATION,
      variant: 'centre-count',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('flags', flags),
        getWGSLKernelBinding('offsets', offsets),
        getWGSLKernelBinding('count', status.count, 'read_write'),
        getWGSLKernelBinding('requiredCount', status.requiredCount, 'read_write'),
        getWGSLKernelBinding('overflow', status.overflow, 'read_write')
      ],
      declarations: 'override CAPACITY: u32; override LAST_CELL: u32;',
      constants: {CAPACITY: ids.length, LAST_CELL: cellCount - 1},
      body: /* wgsl */ `
  let required = offsets[offsetsOffset + LAST_CELL] + flags[flagsOffset + LAST_CELL];
  count[countOffset] = min(required, CAPACITY);
  requiredCount[requiredCountOffset] = required;
  overflow[overflowOffset] = u32(required > CAPACITY);
`
    }),
    ...(ids.length === 0
      ? []
      : [
          createWGSLKernelNode(graph, {
            id: `${id}-centre-scatter`,
            operation: OPERATION,
            variant: 'centre-scatter',
            invocationCount: cellCount,
            bindings: [
              getWGSLKernelBinding('flags', flags),
              getWGSLKernelBinding('offsets', offsets),
              getWGSLKernelBinding('ids', ids, 'read_write')
            ],
            declarations: 'override CAPACITY: u32;',
            constants: {CAPACITY: ids.length},
            body: /* wgsl */ `
  let destination = offsets[offsetsOffset + index];
  if (flags[flagsOffset + index] != 0u && destination < CAPACITY) {
    ids[idsOffset + destination] = index;
  }
`
          })
        ])
  ];
}
