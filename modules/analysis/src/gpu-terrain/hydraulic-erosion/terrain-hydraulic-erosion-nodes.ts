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
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterGridWGSL} from '../../raster-analysis/cost-distance/raster-grid-utils';
import type {GPUTerrainHydraulicErosionProps} from './gpu-terrain-hydraulic-erosion';
import {
  EROSION_ACTIVE_WGSL,
  getErosionAreaWGSL,
  EROSION_CHECKED_WGSL,
  EROSION_BED_GRADIENT_WGSL,
  EROSION_COMMIT_FLOW_BODY,
  EROSION_COMMIT_STATE_BODY,
  EROSION_EXCHANGE_BODY,
  EROSION_FINITE_VECTOR_WGSL,
  EROSION_REMAP_BODY,
  EROSION_REMAP_WGSL,
  EROSION_SETTINGS_WGSL,
  EROSION_THERMAL_GATHER_BODY,
  EROSION_THERMAL_TRANSFER_BODY,
  EROSION_VALIDATE_TRIAL_BODY,
  getErosionInitializeBody,
  getErosionLoadFlux,
  getErosionPipeBody,
  EROSION_ROUTE_WGSL,
  getErosionSettingsCheck
} from './terrain-hydraulic-erosion-kernels';
import {EROSION_OPERATION} from './terrain-hydraulic-erosion-parameters';
import {
  EROSION_ACCUMULATE_MATERIAL_WGSL,
  EROSION_FINALIZE_MATERIAL_WGSL,
  EROSION_MATERIAL_BIN_WORDS,
  EROSION_PUBLISH_MATERIAL_BODY
} from './terrain-hydraulic-erosion-material';

// Public GPUReduction hierarchy: 256 input rows per group at each level, then one finalizer.
const REDUCTION_WORKGROUP_SIZE = 256;

export function getErosionReductionShapes(cellCount: number): (readonly [number, number?])[] {
  const shapes: (readonly [number, number?])[] = [];
  do {
    shapes.push([cellCount, REDUCTION_WORKGROUP_SIZE]);
    cellCount = Math.ceil(cellCount / REDUCTION_WORKGROUP_SIZE);
  } while (cellCount > 1);
  shapes.push([1]);
  return shapes;
}

export function getHydraulicErosionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTerrainHydraulicErosionProps,
  cellCount: number
): GPUCommandNode<Parameters>[] {
  const {grid, output, parameters, stepCount} = props;
  const {elevation, waterDepth, sediment, outflowFlux, velocity, status} = output;
  const mass = status.massBalance;
  const cellSizeMode = props.cellSizeMode ?? 'uniform';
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
    nodes.push(
      createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: EROSION_OPERATION, ...kernel})
    );
  };

  const dimensions = getRasterGridWGSL({width: grid.width, height: grid.height, cellSizeMode});
  const geometry = dimensions + getErosionAreaWGSL(cellSizeMode);
  const settingsFunctions = IS_FINITE_VALUE_WGSL + EROSION_SETTINGS_WGSL;
  const activeGeometry = geometry + EROSION_ACTIVE_WGSL;
  const simulation = activeGeometry + EROSION_SETTINGS_WGSL + EROSION_CHECKED_WGSL;
  const open = props.boundary === 'open';
  const bed = elevation.storage.values;
  const ledger = scratch('ledger', 'float32', 3 * cellCount);
  const flags = scratch('cell-failure', 'uint32', cellCount);
  const failure = scratch('any-cell-failure', 'uint32', 1);
  const control = scratch('run-control', 'uint32', 3);
  const materialBins = scratch('material-bins', 'uint32', EROSION_MATERIAL_BIN_WORDS);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-material`,
      operation: EROSION_OPERATION,
      view: materialBins,
      type: 'u32',
      value: '0u'
    })
  );
  const reductionShapes = getErosionReductionShapes(cellCount);
  const dispatch = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: EROSION_OPERATION,
    shapes: [[cellCount], ...reductionShapes]
  });
  const reduceFailure = (name: string) =>
    new GPUReduction({
      id: `${id}-${name}`,
      input: flags,
      output: failure,
      operation: 'max'
    }).getCommandNodes(graph);

  append('initialize-cells', {
    invocationCount: cellCount,
    bindings: [
      read('bed', bed),
      read('water', waterDepth),
      read('sediment', sediment),
      read('previousFlux', outflowFlux),
      read('settings', parameters),
      ...(elevation.validity ? [read('mask', elevation.validity)] : []),
      write('ledger', ledger),
      write('flags', flags)
    ],
    declarations: geometry + EROSION_FINITE_VECTOR_WGSL + getErosionLoadFlux('previousFlux'),
    body: getErosionInitializeBody(Boolean(elevation.validity))
  });
  nodes.push(...reduceFailure('check-initial-state'));
  append('initialize-run', {
    invocationCount: 1,
    bindings: [
      read('settings', parameters),
      read('failure', failure),
      write('control', control),
      dispatch.binding
    ],
    declarations: settingsFunctions,
    body: /* wgsl */ `
  let usable = failure[failureOffset] == 0u && ${getErosionSettingsCheck(cellSizeMode === 'geographic')};
  control[controlOffset] = select(1u, 0u, usable);
  control[controlOffset + 1u] = 0u;
  if (usable) {
    ${dispatch.armWGSL}
  } else {
    ${dispatch.disarmWGSL}
  }`
  });

  if (stepCount > 0) {
    const trialFlux = scratch('trial-hydraulics', 'float32', 8 * cellCount);
    const exchange = scratch('hydraulic-exchange', 'float32', 4 * cellCount);
    const trialVelocity = scratch('trial-velocity', 'float32', 2 * cellCount);
    const next = scratch('trial-state', 'float32', 4 * cellCount);
    const thermalTransfers = props.thermalErosion
      ? scratch('thermal-transfers', 'float32', 8 * cellCount)
      : undefined;
    const gate = dispatch.getGate(0);

    for (let step = 0; step < stepCount; step++) {
      const prefix = `step-${step}`;
      append(`${prefix}-virtual-pipes`, {
        invocationCount: cellCount,
        bindings: [
          read('bed', bed),
          read('water', waterDepth),
          read('previousFlux', outflowFlux),
          read('ledger', ledger),
          read('settings', parameters),
          write('trialFlux', trialFlux),
          write('flags', flags)
        ],
        declarations: simulation + getErosionLoadFlux('previousFlux'),
        body: getErosionPipeBody(open),
        ...gate
      });
      append(`${prefix}-hydraulic-exchange`, {
        invocationCount: cellCount,
        bindings: [
          read('bed', bed),
          read('sediment', sediment),
          read('ledger', ledger),
          read('settings', parameters),
          read('trialFlux', trialFlux),
          write('exchange', exchange),
          write('trialVelocity', trialVelocity),
          write('flags', flags)
        ],
        declarations: simulation + EROSION_BED_GRADIENT_WGSL + getErosionLoadFlux('trialFlux'),
        body: EROSION_EXCHANGE_BODY,
        ...gate
      });
      append(`${prefix}-remap-sediment`, {
        invocationCount: cellCount,
        bindings: [
          read('ledger', ledger),
          read('settings', parameters),
          read('exchange', exchange),
          read('trialVelocity', trialVelocity),
          read('trialFlux', trialFlux),
          write('flags', flags),
          write('next', next)
        ],
        declarations: simulation + EROSION_ROUTE_WGSL + EROSION_REMAP_WGSL,
        body: EROSION_REMAP_BODY,
        ...gate
      });
      if (thermalTransfers) {
        append(`${prefix}-thermal-transfers`, {
          invocationCount: cellCount,
          bindings: [
            read('ledger', ledger),
            read('settings', parameters),
            read('exchange', exchange),
            write('flags', flags),
            write('thermalTransfers', thermalTransfers)
          ],
          declarations: simulation + EROSION_ROUTE_WGSL,
          body: EROSION_THERMAL_TRANSFER_BODY,
          ...gate
        });
        append(`${prefix}-thermal-gather`, {
          invocationCount: cellCount,
          bindings: [
            read('ledger', ledger),
            read('settings', parameters),
            read('thermalTransfers', thermalTransfers),
            write('flags', flags),
            write('next', next)
          ],
          declarations: activeGeometry + EROSION_CHECKED_WGSL,
          body: EROSION_THERMAL_GATHER_BODY,
          ...gate
        });
      }
      append(`${prefix}-validate-trial`, {
        invocationCount: cellCount,
        bindings: [
          read('ledger', ledger),
          read('next', next),
          read('trialFlux', trialFlux),
          read('trialVelocity', trialVelocity),
          write('flags', flags)
        ],
        declarations:
          EROSION_ACTIVE_WGSL +
          IS_FINITE_VALUE_WGSL +
          EROSION_FINITE_VECTOR_WGSL +
          getErosionLoadFlux('trialFlux'),
        body: EROSION_VALIDATE_TRIAL_BODY,
        ...gate
      });
      const reductions = reduceFailure(`${prefix}-check-trial`);
      validateRequirement(
        id,
        reductions.length === reductionShapes.length,
        'GPUReduction must match the documented 256-row hierarchy and finalizer'
      );
      for (const [level, node] of reductions.entries()) {
        validateRequirement(
          id,
          node.type === 'compute',
          'GPUReduction step nodes must be compute nodes'
        );
        const reductionGate = dispatch.getGate(level + 1);
        nodes.push({
          ...node,
          condition: reductionGate.condition,
          resources: [...(node.resources ?? []), ...reductionGate.extraResources]
        });
      }
      append(`${prefix}-accept`, {
        invocationCount: 1,
        bindings: [read('failure', failure), write('control', control), dispatch.binding],
        body: /* wgsl */ `
  if (control[controlOffset] != 0u) { return; }
  if (failure[failureOffset] != 0u) {
    control[controlOffset] = 1u;
    ${dispatch.disarmWGSL}
    return;
  }
  control[controlOffset + 1u] += 1u;`
      });
      append(`${prefix}-commit-state`, {
        invocationCount: cellCount,
        bindings: [
          read('next', next),
          read('ledger', ledger),
          write('bed', bed),
          write('water', waterDepth),
          write('sediment', sediment),
          read('settings', parameters),
          getWGSLKernelBinding('materialBins', materialBins, 'atomic')
        ],
        declarations: geometry + EROSION_ACCUMULATE_MATERIAL_WGSL,
        body: EROSION_COMMIT_STATE_BODY,
        ...gate
      });
      append(`${prefix}-commit-flow`, {
        invocationCount: cellCount,
        bindings: [
          read('ledger', ledger),
          read('trialFlux', trialFlux),
          read('trialVelocity', trialVelocity),
          write('previousFlux', outflowFlux),
          write('velocity', velocity)
        ],
        declarations: EROSION_ACTIVE_WGSL + getErosionLoadFlux('trialFlux'),
        body: EROSION_COMMIT_FLOW_BODY,
        ...gate
      });
    }
  }

  append('accumulate-material', {
    invocationCount: cellCount,
    bindings: [
      read('bed', bed),
      read('sediment', sediment),
      read('ledger', ledger),
      read('settings', parameters),
      getWGSLKernelBinding('materialBins', materialBins, 'atomic')
    ],
    declarations: activeGeometry + EROSION_ACCUMULATE_MATERIAL_WGSL,
    body: /* wgsl */ `
  if (!isActive(index) || !hasUsableSpacing(index)) { return; }
  let account = ledgerOffset + 3u * index;
  let initialSediment = ledger[account + 1u];
  let storedSediment = sediment[sedimentOffset + index];
  let area = getCellArea(index);
  accumulateMaterialProduct(INITIAL_MATERIAL, ledger[account], area);
  accumulateMaterialProduct(STORED_MATERIAL, bed[bedOffset + index], area);
  if (isFiniteValue(initialSediment) && isFiniteValue(storedSediment)) {
    accumulateMaterialProduct(INITIAL_MATERIAL, initialSediment, area);
    accumulateMaterialProduct(STORED_MATERIAL, storedSediment, area);
  }`
  });
  append('publish-material', {
    invocationCount: 1,
    bindings: [
      read('settings', parameters),
      read('materialBins', materialBins),
      write('control', control),
      write('initialMaterial', mass.initialMaterial),
      write('storedMaterial', mass.storedMaterial),
      write('outflow', mass.outflow),
      write('residual', mass.residual)
    ],
    declarations: settingsFunctions + EROSION_FINALIZE_MATERIAL_WGSL,
    body: EROSION_PUBLISH_MATERIAL_BODY
  });
  append('publish-status', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      write('complete', status.complete),
      write('approximation', status.approximation),
      write('iterations', status.iterationCount),
      write('validity', status.validity),
      write('massBalanceExceeded', status.massBalanceExceeded)
    ],
    body: /* wgsl */ `
  let usable = control[controlOffset] == 0u;
  let exceeded = control[controlOffset + 2u] != 0u;
  complete[completeOffset] = select(0u, 1u, usable && !exceeded);
  approximation[approximationOffset] = 1u;
  iterations[iterationsOffset] = control[controlOffset + 1u];
  validity[validityOffset] = select(0u, 1u, usable);
  massBalanceExceeded[massBalanceExceededOffset] = select(0u, 1u, exceeded);`
  });
  return nodes;
}
