// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  CLEANUP_STATUS_FIELDS,
  GPUSegmentationTopologyCleanup
} from '../segmentation-topology-cleanup/gpu-segmentation-topology-cleanup';
import {GPUTileSeamReconciliation} from './gpu-tile-seam-reconciliation';
import type {TiledSegmentationCleanupPlan} from './gpu-tiled-segmentation-topology-cleanup';
import {appendTiledCleanupObservations, getGlobalCellWGSL} from './tiled-segmentation-observations';

const MISSING = '0xffffffffu';
const PLANE_FIELDS = ['classes', 'instanceIds', 'validity'] as const;
const STATUS_EXPRESSIONS = {
  iterationCount: 'max(tileStatus[tileStatusOffset], max(seamWord, cleanupWord))',
  converged: 'tileStatus[tileStatusOffset + 1u] & seamWord & cleanupWord',
  iterationLimitReached: 'tileStatus[tileStatusOffset + 2u] | seamWord | cleanupWord',
  complete: 'seamWord & cleanupWord'
} as const;

const read = getWGSLKernelBinding;
const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');

/** Composes evidence-based reconciliation, dense assembly and global cleanup. @internal */
export function getTiledSegmentationCleanupNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TiledSegmentationCleanupPlan
): GPUCommandNode<Parameters>[] {
  const {id, operation, shape, tiles, probability, output} = plan;
  const {grid, cellCount, maximumIterations, forbiddenAdjacencies} = shape;
  if (tiles.length === 1) return getSingleTileCopyNodes(graph, plan);

  const makeWords = (name: string, length = 1) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const {observations, effectiveSettings, preparedTiles} = appendTiledCleanupObservations(
    graph,
    nodes,
    plan
  );
  const seamTiles = tiles.map(({cleanup, pixelBounds, seamEvidence, tileIndex}) => {
    const band = (name: string, values: GraphDataView<'uint32'>) => ({
      id: name,
      format: 'uint32' as const,
      storage: {kind: 'buffer' as const, values}
    });
    const prepared = preparedTiles[tileIndex];
    return {
      pixelBounds,
      labels: band('instances', prepared.labels),
      classes: {...band('classes', cleanup.classes), noDataValue: 0},
      seamEvidence,
      inputComplete: prepared.complete
    };
  });
  const seamDestinations = tiles.map(({width, height, tileIndex}) => ({
    labels: makeWords(`seam-labels-${tileIndex}`, width * height),
    validity: makeWords(`seam-validity-${tileIndex}`, width * height)
  }));
  const makeStatus = (name: string) => ({
    iterationCount: makeWords(`${name}-rounds`),
    converged: makeWords(`${name}-converged`),
    iterationLimitReached: makeWords(`${name}-limit-reached`),
    complete: makeWords(`${name}-complete`)
  });
  const seamStatus = {
    ...makeStatus('seam-result'),
    inputIncomplete: makeWords('seam-result-input-incomplete')
  };
  const reconciliation = new GPUTileSeamReconciliation({
    id: `${id}-seam`,
    grid,
    connectivity: 4,
    tiles: seamTiles,
    maximumIterations,
    localRegionKey: 'label',
    output: {tiles: seamDestinations, status: seamStatus}
  });

  const classes = makeWords('assembled-classes', cellCount);
  const instanceIds = makeWords('assembled-instances', cellCount);
  const tileStatus = makeWords('tile-status', 3);
  const effectiveProbabilities = createTransientView(
    graph,
    `${id}-assembled-probabilities`,
    'float32',
    cellCount
  );
  const cleanupStatus = makeStatus('global-result');
  const cleanup = new GPUSegmentationTopologyCleanup({
    id: `${id}-global`,
    grid,
    instanceCount: cellCount,
    maximumIterations,
    forbiddenAdjacencies,
    probability: {
      id: 'assembled-probabilities',
      format: 'float32',
      storage: {kind: 'buffer', values: effectiveProbabilities}
    },
    parameters: effectiveSettings,
    classes,
    instanceIds,
    output: {...output, status: cleanupStatus}
  });

  nodes.push(...reconciliation.getCommandNodes(graph));
  for (const [name, plane] of [
    ['classes', classes],
    ['instances', instanceIds]
  ] as const) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-${name}`,
        operation,
        view: plane,
        type: 'u32',
        value: MISSING
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-reset-tile-status`,
      operation,
      invocationCount: 1,
      bindings: [write('tileStatus', tileStatus)],
      body: /* wgsl */ `
  tileStatus[tileStatusOffset] = 0u;
  tileStatus[tileStatusOffset + 1u] = 1u;
  tileStatus[tileStatusOffset + 2u] = 0u;`
    })
  );
  for (const tile of tiles) {
    const {tileIndex, width, height, cleanup: local} = tile;
    const prepared = preparedTiles[tileIndex];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-assemble-tile-${tileIndex}`,
        operation,
        invocationCount: width * height,
        bindings: [
          read('sourceClasses', local.classes),
          read('sourceValidity', local.validity),
          read('observations', observations),
          read('seamLabels', seamDestinations[tileIndex].labels),
          write('classes', classes),
          write('instances', instanceIds)
        ],
        body: /* wgsl */ `${getGlobalCellWGSL(tile, grid.width)}
  if (sourceValidity[sourceValidityOffset + index] == 0u || observations[observationsOffset + cell] == 0u) { return; }
  let label = seamLabels[seamLabelsOffset + index];
  let classValue = sourceClasses[sourceClassesOffset + index];
  if (label != ${MISSING}) {
    classes[classesOffset + cell] = classValue;
    instances[instancesOffset + cell] = label + 1u;
  } else if (classValue == 0u) {
    classes[classesOffset + cell] = 0u;
    instances[instancesOffset + cell] = 0u;
  }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-summarize-tile-${tileIndex}`,
        operation,
        invocationCount: 1,
        bindings: [
          read('rounds', local.status.iterationCount),
          read('converged', local.status.converged),
          read('exhausted', local.status.iterationLimitReached),
          read('maskedRounds', prepared.iterationCount),
          read('maskedConverged', prepared.converged),
          write('tileStatus', tileStatus)
        ],
        body: /* wgsl */ `
  let maskFinished = maskedConverged[maskedConvergedOffset];
  tileStatus[tileStatusOffset] = max(tileStatus[tileStatusOffset], max(rounds[roundsOffset], maskedRounds[maskedRoundsOffset]));
  tileStatus[tileStatusOffset + 1u] &= converged[convergedOffset] & maskFinished;
  tileStatus[tileStatusOffset + 2u] |= exhausted[exhaustedOffset] | (1u - maskFinished);`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-probabilities`,
      operation,
      invocationCount: cellCount,
      declarations: GET_NAN_WGSL,
      bindings: [
        read('probabilities', probability.storage.values),
        read('classes', classes),
        read('settings', effectiveSettings),
        write('effectiveProbabilities', effectiveProbabilities)
      ],
      body: /* wgsl */ `
  let classValue = classes[classesOffset + index];
  let value = probabilities[probabilitiesOffset + index];
  var effective = getNaN();
  if (classValue != ${MISSING}) {
    let cut = settings[settingsOffset];
    let cutBits = bitcast<u32>(cut);
    let belowCut = bitcast<f32>(select(cutBits - 1u, 0u, cutBits == 0x00800000u));
    effective = select(max(value, cut), min(value, belowCut), classValue == 0u);
  }
  effectiveProbabilities[effectiveProbabilitiesOffset + index] = effective;`
    })
  );
  nodes.push(...cleanup.getCommandNodes(graph));
  for (const field of CLEANUP_STATUS_FIELDS) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-${field}`,
        operation,
        invocationCount: 1,
        bindings: [
          read('seamStatus', seamStatus[field]),
          read('cleanupStatus', cleanupStatus[field]),
          ...(field === 'complete' ? [] : [read('tileStatus', tileStatus)]),
          write('resultStatus', output.status[field])
        ],
        body: /* wgsl */ `let seamWord = seamStatus[seamStatusOffset];
  let cleanupWord = cleanupStatus[cleanupStatusOffset];
  resultStatus[resultStatusOffset] = ${STATUS_EXPRESSIONS[field]};`
      })
    );
  }
  return nodes;
}

function getSingleTileCopyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, operation, shape, tiles, output}: TiledSegmentationCleanupPlan
): GPUCommandNode<Parameters>[] {
  const tile = tiles[0];
  const {width, height, cleanup} = tile;
  const nodes: GPUCommandNode<Parameters>[] = [];
  for (const field of PLANE_FIELDS) {
    if (width * height !== shape.cellCount) {
      nodes.push(
        createFillNode(graph, {
          id: `${id}-clear-${field}`,
          operation,
          view: output[field],
          type: 'u32',
          value: field === 'validity' ? '0u' : MISSING
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-copy-${field}`,
        operation,
        invocationCount: width * height,
        bindings: [read('source', cleanup[field]), write('destination', output[field])],
        body: /* wgsl */ `${getGlobalCellWGSL(tile, shape.grid.width)}
  destination[destinationOffset + cell] = source[sourceOffset + index];`
      })
    );
  }
  for (const field of CLEANUP_STATUS_FIELDS) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-copy-${field}`,
        operation,
        invocationCount: 1,
        bindings: [
          read('source', cleanup.status[field]),
          write('destination', output.status[field])
        ],
        body: 'destination[destinationOffset] = source[sourceOffset];'
      })
    );
  }
  return nodes;
}
