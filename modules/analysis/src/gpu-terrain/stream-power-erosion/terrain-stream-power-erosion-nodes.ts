// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphGPUIndirectCondition,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {GET_QUIET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding,
  preflightWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterGridWGSL} from '../../raster-analysis/cost-distance/raster-grid-utils';
import {
  EROSION_ACCUMULATE_MATERIAL_WGSL,
  EROSION_FINALIZE_MATERIAL_WGSL,
  EROSION_MATERIAL_BIN_WORDS
} from '../hydraulic-erosion/terrain-hydraulic-erosion-material';
import type {GPUTerrainStreamPowerErosionProps} from './gpu-terrain-stream-power-erosion';
import {
  getStreamPowerInitializers,
  getStreamPowerSettingsWGSL,
  STREAM_POWER_BED_WGSL,
  STREAM_POWER_FRONTIER_BODY,
  STREAM_POWER_GATHER_BODY,
  STREAM_POWER_INCISION_BODY,
  STREAM_POWER_INCISION_WGSL,
  STREAM_POWER_INITIALIZE_BODY,
  STREAM_POWER_LEVEL_WGSL,
  STREAM_POWER_TRANSFER_BODY
} from './terrain-stream-power-erosion-kernels';
import {STREAM_POWER_OPERATION} from './terrain-stream-power-erosion-parameters';

// The published reduction uses 256 input rows per workgroup, followed by a scalar finalizer.
const REDUCTION_WORKGROUP_SIZE = 256;
const DISPATCH_WORDS = 3;

export function getStreamPowerDispatchRowCount(maximumIterations: number): number {
  // Include a slot for the last advance to write even when it reaches the budget.
  return Math.floor(maximumIterations / 2) + 1;
}

export function getStreamPowerDispatchByteLength(rowCount: number, shapeCount: number): number {
  return rowCount * shapeCount * DISPATCH_WORDS * Uint32Array.BYTES_PER_ELEMENT;
}

export function getStreamPowerReductionShapes(cellCount: number): (readonly [number, number?])[] {
  const shapes: (readonly [number, number?])[] = [];
  do {
    shapes.push([cellCount, REDUCTION_WORKGROUP_SIZE]);
    cellCount = Math.ceil(cellCount / REDUCTION_WORKGROUP_SIZE);
  } while (cellCount > 1);
  shapes.push([1]);
  return shapes;
}

function createLevelDispatch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  rowCount: number,
  shapes: readonly (readonly [number, number?])[]
) {
  // Use the same layout as the guarded kernels and the dispatch-shape preflight.
  const layouts = shapes.map(
    ([invocationCount, workgroupSize]) =>
      preflightWGSLKernelNode(graph, {
        id,
        operation: STREAM_POWER_OPERATION,
        bindings: [],
        invocationCount,
        workgroupSize: workgroupSize ?? getAutomaticWGSLKernelWorkgroupSize(invocationCount)
      }).layout
  );
  // Every advance reads its round's indirect arguments and arms only the next round. Alternate
  // buffers because WebGPU forbids indirect use of a storage-written buffer in one dispatch.
  const wordsPerRow = DISPATCH_WORDS * shapes.length;
  const tables = ['even', 'odd'].map(parity =>
    createTransientView(
      graph,
      `${id}-${parity}`,
      'uint32',
      rowCount * wordsPerRow,
      Buffer.STORAGE | Buffer.INDIRECT
    )
  );
  return {
    initializationBindings: tables.map((table, index) =>
      getWGSLKernelBinding(index === 0 ? 'evenDispatch' : 'oddDispatch', table, 'read_write')
    ),
    initialize: /* wgsl */ `
  let rowOffset = index * ${wordsPerRow}u;
  ${layouts
    .map(
      ({x, y, z}, slot) => /* wgsl */ `
  evenDispatch[evenDispatchOffset + rowOffset + ${slot * DISPATCH_WORDS}u] = select(0u, ${x}u, start);
  evenDispatch[evenDispatchOffset + rowOffset + ${slot * DISPATCH_WORDS + 1}u] = ${y}u;
  evenDispatch[evenDispatchOffset + rowOffset + ${slot * DISPATCH_WORDS + 2}u] = ${z}u;
  oddDispatch[oddDispatchOffset + rowOffset + ${slot * DISPATCH_WORDS}u] = 0u;
  oddDispatch[oddDispatchOffset + rowOffset + ${slot * DISPATCH_WORDS + 1}u] = ${y}u;
  oddDispatch[oddDispatchOffset + rowOffset + ${slot * DISPATCH_WORDS + 2}u] = ${z}u;`
    )
    .join('')}`,
    advance: /* wgsl */ `
  if (hasNextLevel) {
    let rowOffset = (nextRound / 2u) * ${wordsPerRow}u;
    ${layouts
      .map(
        ({x}, slot) => `dispatch[dispatchOffset + rowOffset + ${slot * DISPATCH_WORDS}u] = ${x}u;`
      )
      .join('\n    ')}
  }`,
    nextBinding: (round: number) =>
      getWGSLKernelBinding('dispatch', tables[(round + 1) % 2], 'read_write'),
    getGate(round: number, slot: number) {
      const table = tables[round % 2];
      const condition: GPUCommandGraphGPUIndirectCondition = {
        id: `${id}-${round}-${slot}`,
        source: 'gpu',
        mode: 'indirect',
        buffer: table.buffer,
        byteOffset:
          table.byteOffset +
          getStreamPowerDispatchByteLength(Math.floor(round / 2), shapes.length) +
          getStreamPowerDispatchByteLength(1, slot)
      };
      return {condition, extraResources: [{buffer: table, usage: 'indirect' as const}]};
    }
  };
}

export function getStreamPowerNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTerrainStreamPowerErosionProps,
  cellCount: number
): GPUCommandNode<Parameters>[] {
  const {grid, elevation, flowDirections, drainageArea, parameters, output} = props;
  const maximumIterations = props.maximumIterations ?? 64;
  const cellSizeMode = props.cellSizeMode ?? 'uniform';
  const operation = STREAM_POWER_OPERATION;
  const geometry = getRasterGridWGSL({...grid, cellSizeMode});
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation, ...kernel}));
  };
  const source = read('source', elevation.storage.values);
  const settings = read('settings', parameters);
  const directions = read('directions', flowDirections);
  const area = read('drainageArea', drainageArea);
  const receivers = scratch('receivers', 'uint32', cellCount);
  const levels = scratch('levels', 'uint32', cellCount);
  const incised = scratch('incised', 'float32', cellCount);
  const flags = scratch('frontier-flags', 'uint32', cellCount);
  const frontier = scratch('frontier', 'uint32', 1);
  // [processed level count, reduced frontier code, reverse level].
  const control = scratch('control', 'uint32', 3);
  const reductionShapes = getStreamPowerReductionShapes(cellCount);
  const dispatchRowCount = getStreamPowerDispatchRowCount(maximumIterations);
  const forward = createLevelDispatch(graph, `${id}-forward-gate`, dispatchRowCount, [
    [cellCount],
    ...reductionShapes,
    [1]
  ]);
  const reverse = createLevelDispatch(graph, `${id}-reverse-gate`, dispatchRowCount, [
    [cellCount],
    [1]
  ]);

  append('initialize-routes', {
    invocationCount: cellCount,
    bindings: [
      source,
      settings,
      directions,
      area,
      ...(elevation.validity ? [read('inputMask', elevation.validity)] : []),
      write('receivers', receivers),
      write('levels', levels),
      write('incised', incised)
    ],
    declarations: geometry + getStreamPowerInitializers(Boolean(elevation.validity)),
    body: STREAM_POWER_INITIALIZE_BODY
  });

  const assessFrontier = (name: string, round?: number) => {
    append(`${name}-flags`, {
      variant: 'stream-power-frontier',
      invocationCount: cellCount,
      bindings: [
        read('receivers', receivers),
        read('levels', levels),
        write('flags', flags),
        settings
      ],
      declarations: geometry + STREAM_POWER_LEVEL_WGSL,
      body: STREAM_POWER_FRONTIER_BODY,
      ...(round === undefined ? {} : forward.getGate(round, 0))
    });
    const reduction = new GPUReduction({
      id: `${id}-${name}-maximum`,
      input: flags,
      output: frontier,
      operation: 'max'
    }).getCommandNodes(graph);
    validateRequirement(
      id,
      reduction.length === reductionShapes.length,
      'frontier reduction must match the published 256-row hierarchy and finalizer'
    );
    for (const [slot, node] of reduction.entries()) {
      if (round !== undefined) {
        validateRequirement(
          id,
          node.type === 'compute',
          'frontier reduction must declare compute nodes'
        );
        const gate = forward.getGate(round, slot + 1);
        nodes.push({
          ...node,
          condition: gate.condition,
          resources: [...(node.resources ?? []), ...gate.extraResources]
        });
      } else {
        nodes.push(node);
      }
    }
  };
  assessFrontier('initial-frontier');
  append('initialize-control', {
    invocationCount: dispatchRowCount,
    bindings: [
      settings,
      read('frontier', frontier),
      write('control', control),
      ...forward.initializationBindings
    ],
    declarations: geometry + STREAM_POWER_LEVEL_WGSL + getStreamPowerSettingsWGSL(cellSizeMode),
    body: /* wgsl */ `
  var start = false;
  if (index == 0u) {
    let state = select(LEVEL_INVALID, frontier[frontierOffset], hasValidStreamPowerSettings());
    control[controlOffset] = 0u;
    control[controlOffset + 1u] = state;
    control[controlOffset + 2u] = 0u;
    start = state == LEVEL_READY;
  }
  ${forward.initialize}`
  });

  for (let round = 0; round < maximumIterations; round++) {
    const name = `forward-${round}`;
    append(`${name}-assign-level`, {
      variant: 'stream-power-assign-level',
      invocationCount: cellCount,
      bindings: [read('flags', flags), read('control', control), write('levels', levels)],
      declarations: STREAM_POWER_LEVEL_WGSL,
      body: /* wgsl */ `
  if (flags[flagsOffset + index] == LEVEL_READY) {
    levels[levelsOffset + index] = control[controlOffset] + 1u;
  }`,
      ...forward.getGate(round, 0)
    });
    assessFrontier(name, round);
    append(`${name}-advance`, {
      variant: 'stream-power-advance-frontier',
      invocationCount: 1,
      bindings: [read('frontier', frontier), write('control', control), forward.nextBinding(round)],
      declarations: STREAM_POWER_LEVEL_WGSL,
      body: /* wgsl */ `
  let nextRound = control[controlOffset] + 1u;
  control[controlOffset] = nextRound;
  let state = frontier[frontierOffset];
  control[controlOffset + 1u] = state;
  let hasNextLevel = state == LEVEL_READY;
  ${forward.advance}`,
      ...forward.getGate(round, reductionShapes.length + 1)
    });
  }

  append('initialize-reverse', {
    invocationCount: dispatchRowCount,
    bindings: [write('control', control), ...reverse.initializationBindings],
    declarations: STREAM_POWER_LEVEL_WGSL,
    body: /* wgsl */ `
  var start = false;
  if (index == 0u) {
    let state = control[controlOffset + 1u];
    let level = control[controlOffset];
    start = level > 0u && (state == LEVEL_FINISHED || state == LEVEL_READY);
    control[controlOffset + 2u] = select(0u, level, start);
  }
  ${reverse.initialize}`
  });
  for (let round = 0; round < maximumIterations; round++) {
    append(`reverse-${round}-solve`, {
      variant: 'stream-power-solve-level',
      invocationCount: cellCount,
      bindings: [
        source,
        settings,
        directions,
        area,
        read('receivers', receivers),
        read('levels', levels),
        read('control', control),
        write('incised', incised)
      ],
      declarations: geometry + STREAM_POWER_INCISION_WGSL,
      body: STREAM_POWER_INCISION_BODY,
      ...reverse.getGate(round, 0)
    });
    append(`reverse-${round}-advance`, {
      variant: 'stream-power-advance-reverse',
      invocationCount: 1,
      bindings: [write('control', control), reverse.nextBinding(round)],
      body: /* wgsl */ `
  let level = control[controlOffset + 2u];
  control[controlOffset + 2u] = level - 1u;
  let nextRound = control[controlOffset] - level + 1u;
  let hasNextLevel = level > 1u;
  ${reverse.advance}`,
      ...reverse.getGate(round, 1)
    });
  }

  const transfers = scratch('transfers', 'float32', 8 * cellCount);
  const bed = [source, read('incised', incised), read('receivers', receivers), settings];
  const bedGeometry = geometry + STREAM_POWER_BED_WGSL;
  append('thermal-transfers', {
    invocationCount: cellCount,
    bindings: [...bed, read('control', control), write('transfers', transfers)],
    declarations: bedGeometry,
    body: STREAM_POWER_TRANSFER_BODY
  });
  append('thermal-gather', {
    invocationCount: cellCount,
    bindings: [
      ...bed,
      read('transfers', transfers),
      write('result', output.elevation),
      write('resultValidity', output.validity)
    ],
    declarations: bedGeometry + COMPENSATED_SUM_WGSL,
    body: STREAM_POWER_GATHER_BODY
  });

  const materialBins = scratch('thermal-material-bins', 'uint32', EROSION_MATERIAL_BIN_WORDS);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-thermal-ledger`,
      operation,
      view: materialBins,
      type: 'u32',
      value: '0u'
    })
  );
  append('measure-thermal-change', {
    invocationCount: cellCount,
    bindings: [
      ...bed,
      read('result', output.elevation),
      read('control', control),
      getWGSLKernelBinding('materialBins', materialBins, 'atomic')
    ],
    declarations: bedGeometry + EROSION_ACCUMULATE_MATERIAL_WGSL,
    body: /* wgsl */ `
  let state = control[controlOffset + 1u];
  if ((state != LEVEL_FINISHED && state != LEVEL_READY) ||
      receivers[receiversOffset + index] == ROUTE_ABSENT) { return; }
  let original = getBed(index);
  let stored = result[resultOffset + index];
  if (bitcast<u32>(stored) == bitcast<u32>(original)) { return; }
  let cellArea = getCellArea(index);
  // Subtract the before and after products in integers. A float subtraction here
  // would discard small losses when the elevation change is much larger.
  accumulateMaterialProduct(INITIAL_MATERIAL, original, cellArea);
  accumulateMaterialProduct(STORED_MATERIAL, stored, cellArea);`
  });
  const {status} = output;
  append('publish-status', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      read('materialBins', materialBins),
      write('iterationCount', status.iterationCount),
      write('converged', status.converged),
      write('iterationLimitReached', status.iterationLimitReached),
      write('validity', status.validity),
      write('massResidual', status.massResidual)
    ],
    declarations: GET_QUIET_NAN_WGSL + STREAM_POWER_LEVEL_WGSL + EROSION_FINALIZE_MATERIAL_WGSL,
    body: /* wgsl */ `
  let state = control[controlOffset + 1u];
  let complete = state == LEVEL_FINISHED;
  let limited = state == LEVEL_READY;
  iterationCount[iterationCountOffset] = control[controlOffset];
  converged[convergedOffset] = select(0u, 1u, complete);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, limited);
  let usable = complete || limited;
  validity[validityOffset] = u32(usable);
  if (usable) {
    let stored = readMaterial(1u);
    let original = readMaterial(0u);
    let residualBits = encodeMaterial(combineMaterial(stored, original, true));
    massResidual[massResidualOffset] = bitcast<f32>(residualBits);
  } else {
    massResidual[massResidualOffset] = getQuietNaN();
  }`
  });
  return nodes;
}
