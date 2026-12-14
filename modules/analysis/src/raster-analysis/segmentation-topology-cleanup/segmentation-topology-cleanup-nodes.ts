// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUScalarFieldPersistence} from '../scalar-field-persistence/gpu-scalar-field-persistence';
import type {GPUSegmentationTopologyCleanupProps} from './gpu-segmentation-topology-cleanup';
import {appendCleanupComponents} from './segmentation-topology-cleanup-components';
import {
  COLLECT_HOLE_BOUNDARIES_WGSL,
  FINISH_HOLE_REPAIR_WGSL,
  getCleanupGridWGSL,
  getForbiddenAdjacencyWGSL,
  getHoleDonorRuleWGSL,
  MARK_RETAINED_COMPONENTS_WGSL,
  MISSING_CLEANUP_VALUE_WGSL,
  PREPARE_PADDED_BACKGROUND_WGSL,
  PROTECT_MISSING_CONTACTS_WGSL,
  PRUNE_INSTANCES_WGSL,
  PUBLISH_CLEANUP_LABELS_WGSL,
  RESOLVE_ADJACENCIES_WGSL,
  SELECT_FOREGROUND_OWNERS_WGSL,
  SELECT_HOLE_DONORS_WGSL
} from './segmentation-topology-cleanup-kernels';
import {CLEANUP_PROBABILITY_WGSL} from './segmentation-topology-cleanup-parameters';

const OPERATION = 'GPUSegmentationTopologyCleanup';

/** Declares the two filtrations, four component solves and the cleanup passes. @internal */
export function getSegmentationTopologyCleanupNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Required<GPUSegmentationTopologyCleanupProps>,
  paddedGrid: GPURasterMetadata
): GPUCommandNode<Parameters>[] {
  const {id, grid, probability, instanceCount, maximumIterations, parameters, output} = props;
  const cellCount = grid.width * grid.height;
  const paddedCellCount = paddedGrid.width * paddedGrid.height;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const gridWGSL = getCleanupGridWGSL(grid.width, grid.height);
  const makeWords = (name: string, length = 1) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const atomic = (name: string, view: GraphDataView<'uint32'>) => read(name, view, 'atomic');
  const append = (
    name: string,
    invocationCount: number,
    bindings: WGSLKernelBinding[],
    body: string,
    declarations = ''
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        invocationCount,
        bindings,
        declarations,
        body
      })
    );
  };
  const clear = (name: string, view: GraphDataView<'uint32'>, value = '0u') => {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        view,
        type: 'u32',
        value
      })
    );
  };

  const parameterValidity = makeWords('parameter-validity');
  const persistenceSettings = createTransientView(
    graph,
    `${id}-persistence-settings`,
    'float32',
    1
  );
  append(
    'settings',
    1,
    [
      read('settings', parameters),
      write('parameterValidity', parameterValidity),
      write('persistenceSettings', persistenceSettings)
    ],
    /* wgsl */ `
  let usable = hasValidParameters();
  parameterValidity[parameterValidityOffset] = u32(usable);
  persistenceSettings[persistenceSettingsOffset] = select(-1.0, settings[settingsOffset + 1u], usable);`,
    CLEANUP_PROBABILITY_WGSL
  );

  const probabilities = probability.storage.values;
  const observations = makeWords('observations', cellCount);
  const foreground = makeWords('foreground-cut', cellCount);
  const noData = Math.fround(probability.noDataValue ?? NaN);
  // A subnormal sentinel cannot match an admitted sample. Omitting its float comparison
  // prevents a backend from flushing the sentinel and accidentally excluding a valid zero.
  const comparableNoData = noData === 0 || (noData >= 2 ** -126 && noData <= 1);
  const keepSample = comparableNoData ? ` && value != ${getWGSLFloatLiteral(noData)}` : '';
  append(
    'foreground-cut',
    cellCount,
    [
      read('probabilities', probabilities),
      read('settings', parameters),
      read('parameterValidity', parameterValidity),
      read('proposedClasses', props.classes),
      read('proposedInstances', props.instanceIds),
      write('observations', observations),
      write('foreground', foreground),
      ...(probability.validity ? [read('inputValidity', probability.validity)] : [])
    ],
    /* wgsl */ `
  let value = probabilities[probabilitiesOffset + index];
  let isForeground = value >= settings[settingsOffset];
  var usable = parameterValidity[parameterValidityOffset] != 0u && isProbability(value)${keepSample};
  ${probability.validity ? 'usable = usable && inputValidity[inputValidityOffset + index] != 0u;' : ''}
  if (usable && isForeground) {
    let classValue = proposedClasses[proposedClassesOffset + index];
    let instance = proposedInstances[proposedInstancesOffset + index];
    usable = classValue != 0u && classValue != MISSING && instance != 0u && instance <= ${instanceCount}u;
  }
  observations[observationsOffset + index] = u32(usable);
  foreground[foregroundOffset + index] = u32(usable && isForeground);`,
    `${MISSING_CLEANUP_VALUE_WGSL}${CLEANUP_PROBABILITY_WGSL}`
  );

  const front = appendCleanupFiltration(graph, nodes, {
    id: `${id}-foreground`,
    grid,
    values: probabilities,
    validity: observations,
    cut: foreground,
    maximumIterations,
    persistenceSettings,
    parameterValidity,
    filtration: 'superlevel',
    connectivity: 4
  });
  const owners = makeWords('foreground-owners', cellCount);
  append(
    'select-foreground-owners',
    cellCount,
    [
      read('foreground', foreground),
      read('roots', front.roots),
      read('retained', front.retained),
      read('foregroundComplete', front.complete),
      read('foregroundConverged', front.converged),
      write('owners', owners)
    ],
    SELECT_FOREGROUND_OWNERS_WGSL,
    MISSING_CLEANUP_VALUE_WGSL
  );

  const candidateClasses = makeWords('candidate-classes', cellCount);
  const candidateInstances = makeWords('candidate-instances', cellCount);
  append(
    'resolve-adjacencies',
    cellCount,
    [
      read('owners', owners),
      read('proposedClasses', props.classes),
      read('proposedInstances', props.instanceIds),
      read('probabilities', probabilities),
      write('candidateClasses', candidateClasses),
      write('candidateInstances', candidateInstances)
    ],
    RESOLVE_ADJACENCIES_WGSL,
    `${gridWGSL}${getForbiddenAdjacencyWGSL(props.forbiddenAdjacencies)}`
  );

  const instances = appendCleanupComponents(graph, nodes, {
    id: `${id}-instance-components`,
    width: grid.width,
    height: grid.height,
    connectivity: 4,
    categories: candidateInstances,
    enabled: parameterValidity,
    maximumIterations
  });

  const sizes = makeWords('instance-component-sizes', cellCount);
  const winningSizes = makeWords('instance-winning-sizes', instanceCount);
  const winningRoots = makeWords('instance-winning-roots', instanceCount);
  clear('reset-component-sizes', sizes);
  clear('reset-winning-sizes', winningSizes);
  clear('reset-winning-roots', winningRoots, '0xffffffffu');
  append(
    'count-instance-cells',
    cellCount,
    [
      read('roots', instances.roots),
      read('converged', instances.converged),
      atomic('sizes', sizes)
    ],
    /* wgsl */ `
  let root = roots[rootsOffset + index];
  if (converged[convergedOffset] != 0u && root != MISSING) {
    atomicAdd(&sizes[sizesOffset + root], 1u);
  }`,
    MISSING_CLEANUP_VALUE_WGSL
  );
  append(
    'select-largest-instance-component',
    cellCount,
    [
      read('sizes', sizes),
      read('candidates', candidateInstances),
      atomic('winningSizes', winningSizes)
    ],
    /* wgsl */ `
  let size = sizes[sizesOffset + index];
  if (size != 0u) {
    let instance = candidates[candidatesOffset + index];
    atomicMax(&winningSizes[winningSizesOffset + instance - 1u], size);
  }`
  );
  append(
    'break-instance-size-ties',
    cellCount,
    [
      read('sizes', sizes),
      read('candidates', candidateInstances),
      read('winningSizes', winningSizes),
      atomic('winningRoots', winningRoots)
    ],
    /* wgsl */ `
  let size = sizes[sizesOffset + index];
  if (size != 0u) {
    let instance = candidates[candidatesOffset + index];
    if (size == winningSizes[winningSizesOffset + instance - 1u]) {
      atomicMin(&winningRoots[winningRootsOffset + instance - 1u], index);
    }
  }`
  );
  const survivorClasses = makeWords('survivor-classes', cellCount);
  const survivorInstances = makeWords('survivor-instances', cellCount);
  append(
    'prune-instances',
    cellCount,
    [
      read('observations', observations),
      read('candidateClasses', candidateClasses),
      read('candidateInstances', candidateInstances),
      read('instanceRoots', instances.roots),
      read('winningRoots', winningRoots),
      read('instanceConverged', instances.converged),
      write('classes', survivorClasses),
      write('instances', survivorInstances)
    ],
    PRUNE_INSTANCES_WGSL,
    MISSING_CLEANUP_VALUE_WGSL
  );

  const paddedValues = createTransientView(
    graph,
    `${id}-padded-values`,
    'float32',
    paddedCellCount
  );
  const paddedValidity = makeWords('padded-validity', paddedCellCount);
  const background = makeWords('background-cut', paddedCellCount);
  append(
    'background-cut',
    paddedCellCount,
    [
      read('settings', parameters),
      read('parameterValidity', parameterValidity),
      read('probabilities', probabilities),
      read('observations', observations),
      read('survivorInstances', survivorInstances),
      write('paddedValues', paddedValues),
      write('paddedValidity', paddedValidity),
      write('background', background)
    ],
    PREPARE_PADDED_BACKGROUND_WGSL,
    gridWGSL
  );
  const back = appendCleanupFiltration(graph, nodes, {
    id: `${id}-background`,
    grid: paddedGrid,
    values: paddedValues,
    validity: paddedValidity,
    cut: background,
    maximumIterations,
    persistenceSettings,
    parameterValidity,
    filtration: 'sublevel',
    connectivity: 8
  });

  const repairReady = makeWords('repair-ready');
  append(
    'arm-hole-repair',
    1,
    [
      read('parameterValidity', parameterValidity),
      read('instanceConverged', instances.converged),
      read('backgroundConverged', back.converged),
      read('backgroundComplete', back.complete),
      write('repairReady', repairReady)
    ],
    /* wgsl */ `
  repairReady[repairReadyOffset] = parameterValidity[parameterValidityOffset] &
    instanceConverged[instanceConvergedOffset] & backgroundConverged[backgroundConvergedOffset] &
    backgroundComplete[backgroundCompleteOffset];`
  );
  append(
    'protect-missing-contacts',
    cellCount,
    [
      read('observations', observations),
      read('backgroundRoots', back.roots),
      atomic('backgroundKeep', back.retained)
    ],
    PROTECT_MISSING_CONTACTS_WGSL,
    gridWGSL
  );
  const eligibleHoles = makeWords('eligible-holes', cellCount);
  append(
    'select-eligible-holes',
    cellCount,
    [
      read('repairReady', repairReady),
      read('backgroundRoots', back.roots),
      read('backgroundKeep', back.retained),
      write('eligibleHoles', eligibleHoles)
    ],
    /* wgsl */ `
  let root = backgroundRoots[backgroundRootsOffset + toPaddedCell(index)];
  eligibleHoles[eligibleHolesOffset + index] = u32(
    repairReady[repairReadyOffset] != 0u && root != MISSING && backgroundKeep[backgroundKeepOffset + root] == 0u
  );`,
    gridWGSL
  );
  // The dual uses eight-connected holes. Repair their four-connected pieces separately:
  // pieces share no edges, and filling one with a single donor always connects to that donor.
  const repair = appendCleanupComponents(graph, nodes, {
    id: `${id}-repair-components`,
    width: grid.width,
    height: grid.height,
    connectivity: 4,
    categories: eligibleHoles,
    enabled: repairReady,
    maximumIterations
  });
  const firstContacts = makeWords('first-boundary-classes', cellCount);
  const secondContacts = makeWords('second-boundary-classes', cellCount);
  const holeOwners = makeWords('hole-owners', cellCount);
  clear('reset-first-boundary-classes', firstContacts);
  clear('reset-second-boundary-classes', secondContacts);
  clear('reset-hole-owners', holeOwners, '0xffffffffu');
  const donorWGSL = `${gridWGSL}${getHoleDonorRuleWGSL(props.forbiddenAdjacencies)}`;
  append(
    'collect-hole-boundaries',
    cellCount,
    [
      read('repairRoots', repair.roots),
      read('repairConverged', repair.converged),
      read('survivorClasses', survivorClasses),
      atomic('firstContacts', firstContacts),
      atomic('secondContacts', secondContacts)
    ],
    COLLECT_HOLE_BOUNDARIES_WGSL,
    donorWGSL
  );
  append(
    'select-hole-donors',
    cellCount,
    [
      read('repairRoots', repair.roots),
      read('repairConverged', repair.converged),
      read('survivorClasses', survivorClasses),
      read('firstContacts', firstContacts),
      read('secondContacts', secondContacts),
      atomic('holeOwners', holeOwners)
    ],
    SELECT_HOLE_DONORS_WGSL,
    donorWGSL
  );
  const repairComplete = makeWords('repair-complete');
  const donors = makeWords('repair-donors', cellCount);
  clear('reset-repair-complete', repairComplete, '1u');
  append(
    'finish-hole-repair',
    cellCount,
    [
      read('repairRoots', repair.roots),
      read('repairConverged', repair.converged),
      read('eligibleHoles', eligibleHoles),
      read('holeOwners', holeOwners),
      atomic('repairComplete', repairComplete),
      write('donors', donors)
    ],
    FINISH_HOLE_REPAIR_WGSL,
    MISSING_CLEANUP_VALUE_WGSL
  );
  append(
    'publish-labels',
    cellCount,
    [
      read('survivorClasses', survivorClasses),
      read('survivorInstances', survivorInstances),
      read('donors', donors),
      write('classes', output.classes),
      write('instances', output.instanceIds)
    ],
    PUBLISH_CLEANUP_LABELS_WGSL,
    MISSING_CLEANUP_VALUE_WGSL
  );
  append(
    'publish-validity',
    cellCount,
    [read('observations', observations), write('validity', output.validity)],
    'validity[validityOffset + index] = observations[observationsOffset + index];'
  );

  const filtrationStatus = makeWords('filtration-status', 3);
  append(
    'summarize-filtrations',
    1,
    [
      read('foregroundComplete', front.complete),
      read('backgroundComplete', back.complete),
      read('foregroundConverged', front.converged),
      read('backgroundConverged', back.converged),
      read('foregroundRounds', front.iterationCount),
      read('backgroundRounds', back.iterationCount),
      write('summary', filtrationStatus)
    ],
    /* wgsl */ `
  summary[summaryOffset] = max(foregroundRounds[foregroundRoundsOffset], backgroundRounds[backgroundRoundsOffset]);
  summary[summaryOffset + 1u] = foregroundConverged[foregroundConvergedOffset] &
    backgroundConverged[backgroundConvergedOffset];
  summary[summaryOffset + 2u] = foregroundComplete[foregroundCompleteOffset] &
    backgroundComplete[backgroundCompleteOffset];`
  );
  const selectionStatus = makeWords('selection-status', 2);
  append(
    'summarize-selection',
    1,
    [
      read('instanceConverged', instances.converged),
      read('repairConverged', repair.converged),
      read('instanceRounds', instances.iterationCount),
      read('repairRounds', repair.iterationCount),
      write('summary', selectionStatus)
    ],
    /* wgsl */ `
  summary[summaryOffset] = max(instanceRounds[instanceRoundsOffset], repairRounds[repairRoundsOffset]);
  summary[summaryOffset + 1u] = instanceConverged[instanceConvergedOffset] & repairConverged[repairConvergedOffset];`
  );

  const {status} = output;
  append(
    'publish-status',
    1,
    [
      read('parameterValidity', parameterValidity),
      read('filtrationStatus', filtrationStatus),
      read('selectionStatus', selectionStatus),
      read('repairComplete', repairComplete),
      write('iterationCount', status.iterationCount),
      write('converged', status.converged),
      write('iterationLimitReached', status.iterationLimitReached),
      write('complete', status.complete)
    ],
    /* wgsl */ `
  let usable = parameterValidity[parameterValidityOffset];
  let allConverged = filtrationStatus[filtrationStatusOffset + 1u] & selectionStatus[selectionStatusOffset + 1u];
  iterationCount[iterationCountOffset] = max(filtrationStatus[filtrationStatusOffset], selectionStatus[selectionStatusOffset]);
  converged[convergedOffset] = usable & allConverged;
  iterationLimitReached[iterationLimitReachedOffset] = usable & (1u - allConverged);
  complete[completeOffset] = usable & allConverged & filtrationStatus[filtrationStatusOffset + 2u] &
    repairComplete[repairCompleteOffset];`
  );
  return nodes;
}

function appendCleanupFiltration<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  props: {
    id: string;
    grid: GPURasterMetadata;
    values: GraphDataView<'float32'>;
    validity: GraphDataView<'uint32'>;
    cut: GraphDataView<'uint32'>;
    maximumIterations: number;
    persistenceSettings: GraphDataView<'float32'>;
    parameterValidity: GraphDataView<'uint32'>;
    filtration: 'sublevel' | 'superlevel';
    connectivity: 4 | 8;
  }
) {
  const {
    id,
    grid,
    values,
    validity,
    cut,
    maximumIterations,
    persistenceSettings,
    parameterValidity,
    filtration,
    connectivity
  } = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const makeWords = (name: string, length = 1) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const {roots, converged, iterationCount} = appendCleanupComponents(graph, nodes, {
    id: `${id}-cut-components`,
    width,
    height,
    connectivity,
    categories: cut,
    enabled: parameterValidity,
    maximumIterations
  });

  const births = makeWords('births', cellCount);
  const count = makeWords('pair-count');
  const complete = makeWords('persistence-complete');
  const persistence = new GPUScalarFieldPersistence({
    id: `${id}-persistence`,
    grid,
    connectivity,
    filtration,
    scalarField: {
      id: `${id}-field`,
      format: 'float32',
      storage: {kind: 'buffer', values},
      validity
    },
    parameters: persistenceSettings,
    output: {
      labels: makeWords('persistence-labels', cellCount),
      pairs: {
        ids: births,
        deathCells: makeWords('death-cells', cellCount),
        values: createTransientView(graph, `${id}-pair-values`, 'float32x2', cellCount),
        status: {
          count,
          complete,
          requiredCount: makeWords('required-count'),
          overflow: makeWords('overflow')
        }
      }
    }
  });
  nodes.push(...persistence.getCommandNodes(graph));

  // In a cut component, the elder birth survives the cutoff iff any birth survives it.
  // Every younger birth in that component has already died by the cut and was born no earlier.
  const retained = makeWords('retained-cut-components', cellCount);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-reset-retained-components`,
      operation: OPERATION,
      view: retained,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-mark-retained-components`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('count', count),
        getWGSLKernelBinding('births', births),
        getWGSLKernelBinding('roots', roots),
        getWGSLKernelBinding('retained', retained, 'atomic')
      ],
      declarations: MISSING_CLEANUP_VALUE_WGSL,
      body: MARK_RETAINED_COMPONENTS_WGSL
    })
  );
  return {roots, converged, iterationCount, complete, retained};
}
