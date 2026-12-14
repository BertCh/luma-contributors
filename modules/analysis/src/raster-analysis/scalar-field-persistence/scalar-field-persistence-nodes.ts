// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getParallelMergeTreeNodes} from '../../analysis-core/kernels/parallel-merge-tree';
import {GET_ORDERED_KEY_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createPublishNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {getRasterWatershedForestNodes} from '../raster-watershed-forest';
import type {GPUScalarFieldPersistenceProps} from './gpu-scalar-field-persistence';
import {
  getPersistenceEdgeWGSL,
  PERSISTENCE_ELDER_JUMP_WGSL
} from './scalar-field-persistence-kernels';
import {PERSISTENCE_THRESHOLD_WGSL} from './scalar-field-persistence-parameters';

const OPERATION = 'GPUScalarFieldPersistence';
const MISSING_CELL_WGSL = 'const NONE: u32 = 0xffffffffu;';

/** GPU-only construction of the ranked merge forest, elder reduction and result publication. @internal */
export function getScalarFieldPersistenceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Required<GPUScalarFieldPersistenceProps>
): GPUCommandNode<Parameters>[] {
  const {id, grid, scalarField, connectivity, filtration, parameters, output} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const edgeCount = cellCount * (connectivity / 2);
  const nodeCount = cellCount + edgeCount;
  const cellDeclarations = `const CELL_COUNT: u32 = ${cellCount}u;`;
  const edgeDeclarations = getPersistenceEdgeWGSL(width, height, connectivity);
  const source = getRasterBufferBandNodes(graph, id, scalarField, grid, 'reuse-canonical');
  const values = getWGSLKernelBinding('field', source.band.storage.values);
  const settings = getWGSLKernelBinding('settings', parameters);
  const makeWords = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const cellKeys = makeWords('cell-keys', cellCount);
  const cellIds = makeWords('cell-ids', cellCount);
  const sortedCellKeys = makeWords('sorted-cell-keys', cellCount);
  const sortedCells = makeWords('sorted-cells', cellCount);
  const ranks = makeWords('ranks', cellCount);
  const edgeKeys = makeWords('edge-keys', edgeCount);
  const edgeIds = makeWords('edge-ids', edgeCount);
  const sortedEdgeRanks = makeWords('sorted-edge-ranks', edgeCount);
  const sortedEdges = makeWords('sorted-edges', edgeCount);
  const prefixNodes = [
    ...source.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-cell-keys`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        values,
        getWGSLKernelBinding('validity', source.band.validity!),
        getWGSLKernelBinding('keys', cellKeys, 'read_write'),
        getWGSLKernelBinding('cells', cellIds, 'read_write')
      ],
      declarations: `${MISSING_CELL_WGSL}${GET_ORDERED_KEY_WGSL}${IS_FINITE_VALUE_WGSL}`,
      body: /* wgsl */ `
  let value = field[fieldOffset + index];
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  let orderedKey = getOrderedKey(select(value, 0.0, magnitude == 0u));
  let key = ${filtration === 'sublevel' ? 'orderedKey' : '~orderedKey'};
  let isValid = validity[validityOffset + index] != 0u && isFiniteValue(value);
  keys[keysOffset + index] = select(NONE, key, isValid);
  cells[cellsOffset + index] = index;`
    }),
    // Stable sorting keeps row-major order within a value, on either filtration.
    ...new GPUSort({
      id: `${id}-sort-cells`,
      keys: cellKeys,
      values: cellIds,
      outputKeys: sortedCellKeys,
      outputValues: sortedCells,
      algorithm: 'radix'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-invert-ranks`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('keys', sortedCellKeys),
        getWGSLKernelBinding('cells', sortedCells),
        getWGSLKernelBinding('ranks', ranks, 'read_write')
      ],
      declarations: MISSING_CELL_WGSL,
      body: /* wgsl */ `
  let cell = cells[cellsOffset + index];
  ranks[ranksOffset + cell] = select(index, NONE, keys[keysOffset + index] == NONE);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-edge-keys`,
      operation: OPERATION,
      invocationCount: edgeCount,
      bindings: [
        getWGSLKernelBinding('ranks', ranks),
        getWGSLKernelBinding('keys', edgeKeys, 'read_write'),
        getWGSLKernelBinding('edges', edgeIds, 'read_write')
      ],
      declarations: edgeDeclarations,
      body: /* wgsl */ `
  let neighbor = getPersistenceNeighbor(index);
  var rank = CELL_COUNT;
  if (neighbor != SPILL_NONE) {
    // Adding an edge when its later endpoint activates gives the lower or upper star.
    rank = min(CELL_COUNT, max(ranks[ranksOffset + index / EDGE_SLOTS], ranks[ranksOffset + neighbor]));
  }
  keys[keysOffset + index] = rank;
  edges[edgesOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-sort-edges`,
      keys: edgeKeys,
      values: edgeIds,
      outputKeys: sortedEdgeRanks,
      outputValues: sortedEdges,
      algorithm: 'radix',
      keyBits: Math.ceil(Math.log2(cellCount + 1))
    }).getCommandNodes(graph)
  ];

  const {nodes, parents, children, appendKernel, appendJumpNodes} = getParallelMergeTreeNodes(
    graph,
    {
      id: `${id}-tree`,
      operation: OPERATION,
      nodeCount,
      edgeCount,
      boundedSplicing: true,
      edgeBindings: [
        getWGSLKernelBinding('edgeRanks', sortedEdgeRanks),
        getWGSLKernelBinding('edges', sortedEdges)
      ],
      declarations: edgeDeclarations,
      edgeBody: /* wgsl */ `
  if (edgeRanks[edgeRanksOffset + index] == CELL_COUNT) { return; }
  let edge = edges[edgesOffset + index];
  let firstEndpoint = edge / EDGE_SLOTS;
  let secondEndpoint = getPersistenceNeighbor(edge);
  let node = CELL_COUNT + index;`
    }
  );

  const elders = makeWords('elders', nodeCount);
  const deaths = makeWords('deaths', cellCount);
  appendKernel(
    'initialize-reductions',
    nodeCount,
    [
      getWGSLKernelBinding('ranks', ranks),
      getWGSLKernelBinding('elders', elders, 'read_write'),
      getWGSLKernelBinding('deaths', deaths, 'read_write')
    ],
    /* wgsl */ `
  var elder = NONE;
  if (index < CELL_COUNT) {
    elder = ranks[ranksOffset + index];
    deaths[deathsOffset + index] = NONE;
  }
  elders[eldersOffset + index] = elder;`,
    cellDeclarations
  );
  const jumpRounds = Math.ceil(Math.log2(nodeCount)) + 1;
  appendJumpNodes('elders', nodeCount, 1, jumpRounds, parents, PERSISTENCE_ELDER_JUMP_WGSL, '', [
    getWGSLKernelBinding('elders', elders, 'atomic')
  ]);
  appendKernel(
    'record-deaths',
    edgeCount,
    [
      getWGSLKernelBinding('children', children),
      getWGSLKernelBinding('elders', elders),
      getWGSLKernelBinding('cells', sortedCells),
      getWGSLKernelBinding('edgeRanks', sortedEdgeRanks),
      getWGSLKernelBinding('deaths', deaths, 'read_write')
    ],
    /* wgsl */ `
  let node = CELL_COUNT + index;
  let first = children[childrenOffset + node * 2u];
  let second = children[childrenOffset + node * 2u + 1u];
  // Cycle edges have a single child.
  if (first == NONE || first == second) { return; }
  let deathRank = edgeRanks[edgeRanksOffset + index];
  let losingRank = max(elders[eldersOffset + first], elders[eldersOffset + second]);
  let losingCell = cells[cellsOffset + losingRank];
  // Every leaf loses at most once. A leaf that dies at its own activation is not a birth.
  deaths[deathsOffset + losingCell] = cells[cellsOffset + deathRank];`,
    cellDeclarations
  );

  const kept = makeWords('kept', cellCount);
  const offsets = makeWords('offsets', cellCount);
  const total = makeWords('filtered-total', 1);
  const markers = makeWords('markers', cellCount);
  const eligible = makeWords('forest-validity', cellCount);
  const forestLabels = makeWords('forest-labels', cellCount);
  const converged = makeWords('forest-converged', 1);
  const costs = createTransientView(graph, `${id}-forest-ranks`, 'float32', cellCount);
  appendKernel(
    'threshold',
    cellCount,
    [
      values,
      settings,
      getWGSLKernelBinding('deaths', deaths),
      getWGSLKernelBinding('ranks', ranks),
      getWGSLKernelBinding('kept', kept, 'read_write'),
      getWGSLKernelBinding('markers', markers, 'read_write'),
      getWGSLKernelBinding('eligible', eligible, 'read_write'),
      getWGSLKernelBinding('costs', costs, 'read_write')
    ],
    /* wgsl */ `
  let rank = ranks[ranksOffset + index];
  let isEligible = rank != NONE && hasValidThreshold();
  var keep = false;
  if (isEligible) {
    let death = deaths[deathsOffset + index];
    if (death != index) {
      keep = true;
      if (death != NONE) {
        keep = !isPersistenceBelowThreshold(field[fieldOffset + death], field[fieldOffset + index]);
      }
    }
  }
  kept[keptOffset + index] = u32(keep);
  markers[markersOffset + index] = select(0u, index + 1u, keep);
  eligible[eligibleOffset + index] = u32(isEligible);
  costs[costsOffset + index] = f32(select(0u, rank, isEligible));`,
    PERSISTENCE_THRESHOLD_WGSL
  );
  // Integer ranks are exactly representable within the cell cap. Reuse the raster watershed's
  // rooted Kruskal order to join regions through real adjacent edges, with retained births fixed.
  const rankedBand = {
    id: `${id}-ranked-band`,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: costs},
    validity: eligible
  };
  nodes.push(
    ...getRasterWatershedForestNodes(
      graph,
      `${id}-labels`,
      {
        grid,
        input: rankedBand,
        connectivity,
        markers,
        output: {labels: forestLabels, status: {converged}}
      },
      rankedBand
    )
  );
  appendKernel(
    'publish-labels',
    cellCount,
    [
      getWGSLKernelBinding('forestLabels', forestLabels),
      getWGSLKernelBinding('labels', output.labels, 'read_write')
    ],
    `let label = forestLabels[forestLabelsOffset + index];
  labels[labelsOffset + index] = select(NONE, label - 1u, label > 0u && label <= CELL_COUNT);`,
    cellDeclarations
  );
  nodes.push(
    ...new GPUScan({id: `${id}-scan`, input: kept, output: offsets}).getCommandNodes(graph)
  );
  appendKernel(
    'scan-total',
    1,
    [
      getWGSLKernelBinding('kept', kept),
      getWGSLKernelBinding('offsets', offsets),
      getWGSLKernelBinding('total', total, 'read_write')
    ],
    // Every input contributes zero or one and CELL_COUNT is far below uint32 saturation.
    'total[totalOffset] = offsets[offsetsOffset + CELL_COUNT - 1u] + kept[keptOffset + CELL_COUNT - 1u];',
    cellDeclarations
  );

  const {pairs} = output;
  const capacity = pairs.ids.length;
  if (capacity > 0) {
    appendKernel(
      'publish-pairs',
      cellCount,
      [
        values,
        getWGSLKernelBinding('deaths', deaths),
        getWGSLKernelBinding('kept', kept),
        getWGSLKernelBinding('offsets', offsets),
        getWGSLKernelBinding('birthCells', pairs.ids, 'read_write'),
        getWGSLKernelBinding('deathCells', pairs.deathCells, 'read_write'),
        // The float32x2 port keeps its public format. Store its IEEE-754 words directly so
        // WGSL constant evaluation never has to represent either infinity as an f32.
        {name: 'pairValues', view: pairs.values, type: 'u32', access: 'read_write'}
      ],
      /* wgsl */ `
  let row = offsets[offsetsOffset + index];
  if (kept[keptOffset + index] == 0u || row >= ${capacity}u) { return; }
  let death = deaths[deathsOffset + index];
  var deathBits = ${filtration === 'sublevel' ? '0x7f800000u' : '0xff800000u'};
  if (death != NONE) { deathBits = getPairValueBits(field[fieldOffset + death]); }
  birthCells[birthCellsOffset + row] = index;
  deathCells[deathCellsOffset + row] = death;
  pairValues[pairValuesOffset + 2u * row] = getPairValueBits(field[fieldOffset + index]);
  pairValues[pairValuesOffset + 2u * row + 1u] = deathBits;`,
      /* wgsl */ `
fn getPairValueBits(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`
    );
  }
  nodes.push(
    createPublishNode(graph, {
      id: `${id}-count`,
      operation: OPERATION,
      output: pairs,
      requiredCount: total
    })
  );
  appendKernel(
    'complete',
    1,
    [
      settings,
      getWGSLKernelBinding('total', total),
      getWGSLKernelBinding('converged', converged),
      getWGSLKernelBinding('complete', pairs.status.complete, 'read_write')
    ],
    `complete[completeOffset] = u32(hasValidThreshold() && converged[convergedOffset] != 0u && total[totalOffset] <= ${capacity}u);`,
    PERSISTENCE_THRESHOLD_WGSL
  );
  return [...prefixNodes, ...nodes];
}
