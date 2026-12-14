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
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPoissonDiskSampleOutput} from './gpu-poisson-disk-sample';
import {
  getPoissonGridInitialization,
  getPoissonSettingsBody,
  POISSON_COVERAGE_BODY,
  POISSON_COVERAGE_DECLARATIONS,
  POISSON_DART_BODY,
  POISSON_DART_DECLARATIONS,
  POISSON_RASTER_SETTINGS_DECLARATIONS,
  POISSON_SCATTER_BODY,
  POISSON_SHUFFLE_DECLARATIONS,
  POISSON_SETTINGS_DECLARATIONS,
  POISSON_SETTINGS_LENGTH
} from './poisson-disk-sample-kernels';
import {
  POISSON_PHASE_STRIDE,
  POISSON_RASTER_INSET_FACTOR,
  type PoissonSampleLayout
} from './poisson-disk-sample-parameters';

const OPERATION = 'GPUPoissonDiskSample';
// GPUReduction documents one partial per 256 threads and one single-thread finalizer.
const REDUCTION_WORKGROUP_SIZE = 256;
// Allows the published scan hierarchy and its reverse offset passes at 2^20 cells.
export const POISSON_SCAN_NODE_ALLOWANCE = 12;

export function getPoissonReductionDispatchShapes(cellCount: number) {
  const shapes: (readonly [number, number?])[] = [];
  do {
    shapes.push([cellCount, REDUCTION_WORKGROUP_SIZE]);
    cellCount = Math.ceil(cellCount / REDUCTION_WORKGROUP_SIZE);
  } while (cellCount > 1);
  // The gate stores workgroup counts. Its default layout for one invocation is [1, 1, 1].
  shapes.push([1]);
  return shapes;
}

function storage(
  name: string,
  view: GraphDataView,
  access: WGSLKernelBinding['access'],
  type: WGSLKernelBinding['type'] = 'u32'
): WGSLKernelBinding {
  return {name, view, access, type};
}

export function getPoissonSampleNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    layout: PoissonSampleLayout;
    seed: number;
    parameters?: GraphDataView<'uint32'>;
    rasterParameters?: GraphDataView<'float32'>;
    attemptsPerRound: number;
    maximumIterations: number;
    output: GPUPoissonDiskSampleOutput;
  }
): GPUCommandNode<Parameters>[] {
  const {id, layout, parameters, rasterParameters, maximumIterations, output} = props;
  const {column, row, cellCount, mask} = layout;
  const gridConstants = {
    COLUMN_COUNT: column.cellCount,
    ROW_COUNT: row.cellCount,
    COLUMN_SUBDIVISIONS: column.subdivisions,
    ROW_SUBDIVISIONS: row.subdivisions
  };
  const phaseColumns = Math.min(column.cellCount, POISSON_PHASE_STRIDE);
  const phaseCount = phaseColumns * Math.min(row.cellCount, POISSON_PHASE_STRIDE);
  const dispatchColumns = Math.ceil(column.cellCount / POISSON_PHASE_STRIDE);
  const phaseInvocations = dispatchColumns * Math.ceil(row.cellCount / POISSON_PHASE_STRIDE);
  const occupied = createTransientView(graph, `${id}-occupied`, 'uint32', cellCount);
  const samples = createTransientView(graph, `${id}-samples`, 'float32x2', cellCount);
  const unresolved = createTransientView(graph, `${id}-unresolved`, 'uint32', cellCount);
  const remaining = createTransientView(graph, `${id}-remaining`, 'uint32', 1);
  const settings = createTransientView(graph, `${id}-settings`, 'uint32', POISSON_SETTINGS_LENGTH);
  const prefix = createTransientView(graph, `${id}-prefix`, 'uint32', cellCount);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const append = (
    suffix: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {id: `${id}-${suffix}`, operation: OPERATION, ...kernel})
    );
  };

  append('reset-settings', {
    variant: 'reset-settings',
    invocationCount: 1,
    bindings: [
      storage('settings', settings, 'read_write'),
      ...(parameters ? [storage('seedWords', parameters, 'read')] : []),
      ...(rasterParameters ? [storage('rasterWords', rasterParameters, 'read')] : [])
    ],
    declarations:
      POISSON_SETTINGS_DECLARATIONS +
      (rasterParameters ? POISSON_RASTER_SETTINGS_DECLARATIONS : ''),
    constants: {
      ...(parameters ? {} : {SEED: props.seed}),
      RADIUS: layout.radius,
      ...(rasterParameters
        ? {
            WIDTH: column.cellCount / column.subdivisions,
            HEIGHT: row.cellCount / row.subdivisions,
            COLUMN_PARTS: column.subdivisions,
            ROW_PARTS: row.subdivisions
          }
        : {
            ORIGIN_X: Math.fround(column.origin),
            ORIGIN_Y: Math.fround(row.origin),
            PARENT_STEP_X: Math.fround(column.parentStep),
            PARENT_STEP_Y: Math.fround(row.parentStep),
            TERMINAL_X: Math.fround(column.terminal),
            TERMINAL_Y: Math.fround(row.terminal)
          })
    },
    body: getPoissonSettingsBody(Boolean(parameters), Boolean(rasterParameters))
  });
  append('initialize-grid', {
    variant: 'initialize-grid',
    invocationCount: cellCount,
    bindings: [
      storage('occupied', occupied, 'read_write'),
      storage('unresolved', unresolved, 'read_write'),
      ...(mask
        ? [storage('settings', settings, 'read'), storage('mask', mask.storage.values, 'read')]
        : []),
      ...(mask?.validity ? [storage('validity', mask.validity, 'read')] : [])
    ],
    constants: mask
      ? {
          COLUMN_COUNT: gridConstants.COLUMN_COUNT,
          COLUMN_SUBDIVISIONS: gridConstants.COLUMN_SUBDIVISIONS,
          ROW_SUBDIVISIONS: gridConstants.ROW_SUBDIVISIONS,
          MASK_NODATA: mask.noDataValue ?? 0
        }
      : undefined,
    ...getPoissonGridInitialization(Boolean(mask), Boolean(mask?.validity))
  });

  const getReductionNodes = (suffix: string) =>
    new GPUReduction({
      id: `${id}-${suffix}`,
      input: unresolved,
      output: remaining,
      operation: 'sum'
    }).getCommandNodes(graph);
  nodes.push(...getReductionNodes('initial-remaining'));

  if (maximumIterations > 0) {
    const reductionShapes = getPoissonReductionDispatchShapes(cellCount);
    const phaseGateSlot = 0;
    const coverageGateSlot = 1;
    const firstReductionGateSlot = 2;
    const dispatch = createWGSLDispatchGate(graph, {
      id: `${id}-round-dispatch`,
      operation: OPERATION,
      shapes: [[phaseInvocations], [cellCount], ...reductionShapes]
    });
    // contract-allow: single-invocation phase permutation over POISSON_MAXIMUM_PHASE_COUNT = 25 colours
    append('open-rounds', {
      variant: 'open-rounds',
      invocationCount: 1,
      bindings: [
        storage('remaining', remaining, 'read'),
        storage('settings', settings, 'read_write'),
        dispatch.binding
      ],
      declarations: POISSON_SHUFFLE_DECLARATIONS,
      constants: {PHASE_COUNT: phaseCount},
      body: `
  let needsRound = remaining[remainingOffset] != 0u;
  settings[settingsOffset + 2u] = select(0u, 1u, needsRound);
  if (needsRound) { poissonShufflePhases(); ${dispatch.armWGSL} } else { ${dispatch.disarmWGSL} }`
    });

    for (let round = 0; round < maximumIterations; round++) {
      for (let phase = 0; phase < phaseCount; phase++) {
        append(`round-${round}-phase-${phase}`, {
          variant: 'throw-darts',
          invocationCount: phaseInvocations,
          bindings: [
            storage('settings', settings, 'read'),
            storage('unresolved', unresolved, 'read'),
            storage('occupied', occupied, 'read_write'),
            storage('samples', samples, 'read_write', 'f32')
          ],
          declarations: POISSON_DART_DECLARATIONS,
          constants: {
            ...gridConstants,
            PHASE_SLOT: phase,
            PHASE_COLUMNS: phaseColumns,
            RASTER_INSET: mask ? POISSON_RASTER_INSET_FACTOR : 0,
            DISPATCH_COLUMNS: dispatchColumns,
            ATTEMPTS_PER_ROUND: props.attemptsPerRound
          },
          body: POISSON_DART_BODY,
          ...dispatch.getGate(phaseGateSlot)
        });
      }
      append(`round-${round}-coverage`, {
        variant: 'check-coverage',
        invocationCount: cellCount,
        bindings: [
          storage('settings', settings, 'read'),
          storage('unresolved', unresolved, 'read_write'),
          storage('occupied', occupied, 'read'),
          storage('samples', samples, 'read', 'f32')
        ],
        declarations: POISSON_COVERAGE_DECLARATIONS,
        constants: {...gridConstants, RASTER_INSET: mask ? POISSON_RASTER_INSET_FACTOR : 0},
        body: POISSON_COVERAGE_BODY,
        ...dispatch.getGate(coverageGateSlot)
      });

      const reduction = getReductionNodes(`round-${round}-remaining`);
      validateRequirement(
        id,
        reduction.length === reductionShapes.length,
        'GPUReduction round dispatch layout must match the documented 256-row hierarchy and finalizer'
      );
      for (const [index, node] of reduction.entries()) {
        validateRequirement(
          id,
          node.type === 'compute',
          'GPUReduction round nodes must be compute nodes'
        );
        const gate = dispatch.getGate(firstReductionGateSlot + index);
        nodes.push({
          ...node,
          condition: gate.condition,
          resources: [...(node.resources ?? []), ...gate.extraResources]
        });
      }

      // The gate writer cannot itself be indirect. After convergence this scalar dispatch returns
      // immediately, and every later sampling, coverage and reduction pass launches zero groups.
      // contract-allow: single-invocation phase permutation over POISSON_MAXIMUM_PHASE_COUNT = 25 colours
      append(`round-${round}-close`, {
        variant: 'close-round',
        invocationCount: 1,
        bindings: [
          storage('remaining', remaining, 'read'),
          storage('settings', settings, 'read_write'),
          dispatch.binding
        ],
        declarations: POISSON_SHUFFLE_DECLARATIONS,
        constants: {PHASE_COUNT: phaseCount},
        body: `
  if (settings[settingsOffset + 2u] == 0u) { return; }
  settings[settingsOffset + 1u] += 1u;
  if (remaining[remainingOffset] == 0u) {
    settings[settingsOffset + 2u] = 0u;
    ${dispatch.disarmWGSL}
  } else { poissonShufflePhases(); }`
      });
    }
  }

  // Each cell contributes zero or one, so the sum and every prefix fit exactly in uint32.
  nodes.push(
    ...new GPUScan({
      id: `${id}-prefix-scan`,
      input: occupied,
      output: prefix,
      mode: 'inclusive'
    }).getCommandNodes(graph)
  );
  if (output.ids.length > 0) {
    append('scatter', {
      variant: 'compact-points',
      invocationCount: cellCount,
      bindings: [
        storage('occupied', occupied, 'read'),
        storage('samples', samples, 'read', 'f32'),
        storage('prefix', prefix, 'read'),
        storage('ids', output.ids, 'read_write'),
        storage('positions', output.positions, 'read_write', 'f32')
      ],
      declarations: 'override CAPACITY: u32;',
      constants: {CAPACITY: output.ids.length},
      body: POISSON_SCATTER_BODY
    });
  }
  const {status} = output;
  append('publish-cardinality', {
    variant: 'publish-cardinality',
    invocationCount: 1,
    bindings: [
      storage('prefix', prefix, 'read'),
      storage('remaining', remaining, 'read'),
      storage('count', status.count, 'read_write'),
      storage('requiredCount', status.requiredCount, 'read_write'),
      storage('overflow', status.overflow, 'read_write'),
      storage('complete', status.complete, 'read_write'),
      storage('settings', settings, 'read')
    ],
    declarations: 'override CELL_COUNT: u32; override CAPACITY: u32;',
    constants: {CELL_COUNT: cellCount, CAPACITY: output.ids.length},
    body: `
  let total = prefix[prefixOffset + CELL_COUNT - 1u];
  count[countOffset] = min(CAPACITY, total);
  requiredCount[requiredCountOffset] = total;
  overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);
  complete[completeOffset] = select(0u, 1u, total <= CAPACITY && remaining[remainingOffset] == 0u && settings[settingsOffset + 10u] != 0u);`
  });
  append('publish-progress', {
    variant: 'publish-progress',
    invocationCount: 1,
    bindings: [
      storage('remaining', remaining, 'read'),
      storage('settings', settings, 'read'),
      storage('unresolvedCount', status.unresolvedCount, 'read_write'),
      storage('iterationCount', status.iterationCount, 'read_write'),
      storage('converged', status.converged, 'read_write'),
      storage('iterationLimitReached', status.iterationLimitReached, 'read_write'),
      storage('approximation', status.approximation, 'read_write')
    ],
    body: `
  let pending = remaining[remainingOffset];
  unresolvedCount[unresolvedCountOffset] = pending;
  iterationCount[iterationCountOffset] = settings[settingsOffset + 1u];
  converged[convergedOffset] = select(0u, 1u, pending == 0u && settings[settingsOffset + 10u] != 0u);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, pending != 0u);
  approximation[approximationOffset] = 1u;`
  });
  return nodes;
}
