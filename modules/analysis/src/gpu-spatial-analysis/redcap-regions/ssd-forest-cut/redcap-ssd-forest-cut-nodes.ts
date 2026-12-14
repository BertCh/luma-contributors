// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUCompaction, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_NAN_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {createListRankingNodes} from '../../line-merge/list-ranking';
import type {GPURedcapSSDForestCutProps} from './gpu-redcap-ssd-forest-cut';
import {REDCAP_SSD_FOREST_CUT_ID} from './redcap-ssd-forest-cut-parameters';
import {
  REDCAP_SSD_CUT_WGSL,
  REDCAP_SSD_EXTENT_WGSL,
  REDCAP_SSD_FOREST_DECLARATIONS,
  REDCAP_SSD_FOREST_SELECTION_LENGTH,
  REDCAP_SSD_FOREST_STATE_LENGTH,
  REDCAP_SSD_MOMENTS_WGSL,
  REDCAP_SSD_NORMALIZE_DECLARATIONS,
  REDCAP_SSD_NORMALIZE_WGSL,
  REDCAP_SSD_RANGE_WGSL,
  REDCAP_SSD_REQUEST_WGSL,
  REDCAP_SSD_SCALE_WGSL,
  REDCAP_SSD_STORE_MOMENTS_WGSL,
  REDCAP_SSD_TILE_ROWS,
  REDCAP_SSD_VALIDATE_FOREST_WGSL
} from './redcap-ssd-forest-cut-wgsl';
import {
  REDCAP_SSD_PAIR_EDGE_COUNT_WORD,
  REDCAP_SSD_PAIR_GAIN_WGSL,
  REDCAP_SSD_PAIR_MOMENTS_WGSL,
  REDCAP_SSD_PAIR_ORDER_WGSL,
  REDCAP_SSD_PAIR_PLAN_LENGTH,
  REDCAP_SSD_PAIR_PLAN_WGSL,
  REDCAP_SSD_PLAN_PAIRS_WGSL,
  REDCAP_SSD_SCORE_PAIRS_WGSL
} from './redcap-ssd-pair-cut-wgsl';

function bind(
  name: string,
  view: GraphDataView,
  type: WGSLKernelBinding['type'] = 'u32',
  access: WGSLKernelBinding['access'] = 'read'
): WGSLKernelBinding {
  return {name, view, type, access};
}

const REGION_POSITION_WGSL = /* wgsl */ `
fn getRegionPosition(position: u32) -> u32 {
  // The later cut takes precedence when the selected subtrees are nested.
  let second = selection[selectionOffset + SECOND_CUT];
  if (second != MISSING && position >= second && position < subtreeEnds[subtreeEndsOffset + second]) {
    return second;
  }
  let cut = selection[selectionOffset + 1u];
  if (cut != MISSING && position >= cut && position < subtreeEnds[subtreeEndsOffset + cut]) {
    return cut;
  }
  return roots[rootsOffset + position];
}
`;

/** @internal Declares the graph for the validated supplied-forest scorer. */
export function createRedcapSSDForestCutNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURedcapSSDForestCutProps,
  rowCount: number,
  columnCount: number,
  tileLevels: number,
  pairCapacity: number
): GPUCommandNode<Parameters>[] {
  const {forest, output} = props;
  const tileCount = 2 ** tileLevels;
  const planPairs = pairCapacity > 0 || Boolean(output.status?.candidateOverflow);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const allocate = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const seen = allocate('seen-rows', 'uint32', rowCount);
  const rootPointers = [
    allocate('roots-first', 'uint32', rowCount),
    allocate('roots-second', 'uint32', rowCount)
  ] as const;
  const attributes = allocate('ordered-attributes', 'float32', rowCount * columnCount);
  // A complete heap with a spare slot at zero. Every (tile, column) has two f32 words.
  const tiles = allocate('tile-moments', 'float32', 4 * tileCount * columnCount);
  const state = allocate('forest-state', 'uint32', REDCAP_SSD_FOREST_STATE_LENGTH);
  const unresolvedGains = allocate('unresolved-gains', 'uint32', 1);
  const selection = allocate('cut-selection', 'uint32', REDCAP_SSD_FOREST_SELECTION_LENGTH);
  const candidates = allocate('candidate-keys', 'uint32', rowCount);
  const bestGain = allocate('best-gain', 'uint32', 1);
  const bestPosition = allocate('best-position', 'uint32', 1);
  const minima = allocate('region-minima', 'uint32', rowCount);
  const objectiveMagnitude = output.objective
    ? allocate('objective-magnitude', 'uint32', 1)
    : undefined;
  const rowOrder = bind('rowOrder', forest.rowOrder);
  const subtreeEnds = bind('subtreeEnds', forest.subtreeEnds);
  const parameters = bind('parameters', props.parameters);
  const values = bind('values', props.values, 'f32');
  const stateRead = bind('state', state);
  const stateAtomic = bind('state', state, 'atomic<u32>', 'read_write');
  const selectionRead = bind('selection', selection);
  const attributesRead = bind('attributes', attributes, 'f32');
  const tileRead = bind('tiles', tiles, 'f32');
  const tileWrite = bind('tiles', tiles, 'f32', 'read_write');
  const candidatesWrite = bind('candidates', candidates, 'u32', 'read_write');
  const declarations = /* wgsl */ `
const ROWS: u32 = ${rowCount}u;
const COLUMNS: u32 = ${columnCount}u;
const TILE_ROWS: u32 = ${REDCAP_SSD_TILE_ROWS}u;
const TILE_COUNT: u32 = ${tileCount}u;
const TILE_LEVELS: u32 = ${tileLevels}u;
${REDCAP_SSD_FOREST_DECLARATIONS}`;
  const addKernel = (
    name: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...kernel,
        id: `${id}-${name}`,
        operation: REDCAP_SSD_FOREST_CUT_ID,
        variant: kernel.variant ?? name,
        declarations: `${declarations}\n${kernel.declarations ?? ''}`
      })
    );
  };
  const forestStatus = forest.status;
  const evidence = [
    ['certificate', forestStatus?.complete, '=='],
    ['overflow', forestStatus?.overflow, '!='],
    ['candidateLoss', forestStatus?.candidateOverflow, '!='],
    ['inputLoss', forestStatus?.inputIncomplete, '!=']
  ] as const;
  const lossBindings = evidence.flatMap(([name, view]) => (view ? [bind(name, view)] : []));
  const isIncomplete =
    evidence
      .flatMap(([name, view, operator]) => (view ? [`${name}[${name}Offset] ${operator} 0u`] : []))
      .join(' || ') || 'false';

  addKernel('initialize', {
    invocationCount: Math.max(rowCount, REDCAP_SSD_FOREST_STATE_LENGTH),
    bindings: [
      ...lossBindings,
      bind('state', state, 'u32', 'read_write'),
      bind('gainDiagnostics', unresolvedGains, 'u32', 'read_write'),
      bind('seen', seen, 'u32', 'read_write'),
      bind('minima', minima, 'u32', 'read_write')
    ],
    body: /* wgsl */ `
  if (index < ROWS) {
    seen[seenOffset + index] = MISSING;
    minima[minimaOffset + index] = MISSING;
  }
  if (index < ${REDCAP_SSD_FOREST_STATE_LENGTH}u) {
    state[stateOffset + index] = select(0u, 1u, index == INPUT_INCOMPLETE && (${isIncomplete}));
  }
  if (index == 0u) { gainDiagnostics[gainDiagnosticsOffset] = 0u; }`
  });
  if (forestStatus?.unresolvedCount) {
    addKernel('import-unresolved', {
      invocationCount: 1,
      bindings: [
        bind('upstream', forestStatus.unresolvedCount),
        bind('state', state, 'u32', 'read_write')
      ],
      body: `state[stateOffset + UPSTREAM_UNRESOLVED] = upstream[upstreamOffset];`
    });
  }
  addKernel('validate-forest', {
    invocationCount: rowCount,
    bindings: [
      rowOrder,
      subtreeEnds,
      parameters,
      stateAtomic,
      bind('parentPositions', forest.parentPositions),
      bind('seen', seen, 'atomic<u32>', 'read_write'),
      bind('roots', rootPointers[0], 'u32', 'read_write')
    ],
    declarations: `const PLAN_PAIRS: bool = ${planPairs};`,
    body: REDCAP_SSD_VALIDATE_FOREST_WGSL
  });
  const ranking = createListRankingNodes(graph, {
    id: `${id}-resolve-roots`,
    operation: REDCAP_SSD_FOREST_CUT_ID,
    variant: 'resolve-roots',
    length: rowCount,
    pointers: rootPointers,
    values: []
  });
  nodes.push(...ranking.nodes);
  const roots = bind('roots', rootPointers[ranking.finalIndex]);

  addKernel('attribute-extent', {
    invocationCount: rowCount,
    bindings: [values, stateAtomic, rowOrder, roots],
    declarations: IS_FINITE_VALUE_WGSL,
    body: REDCAP_SSD_EXTENT_WGSL
  });
  addKernel('normalize', {
    invocationCount: rowCount,
    bindings: [
      values,
      stateAtomic,
      rowOrder,
      roots,
      bind('attributes', attributes, 'f32', 'read_write')
    ],
    declarations: REDCAP_SSD_NORMALIZE_DECLARATIONS,
    body: REDCAP_SSD_NORMALIZE_WGSL
  });
  const addTileNodes = (prefix: string) => {
    addKernel(`${prefix}leaf-tiles`, {
      invocationCount: tileCount * columnCount,
      bindings: [attributesRead, tileWrite],
      declarations: REDCAP_SSD_MOMENTS_WGSL + REDCAP_SSD_STORE_MOMENTS_WGSL,
      body: /* wgsl */ `
  let tile = index / COLUMNS;
  let column = index % COLUMNS;
  var moments = Moments(0u, 0.0, 0.0);
  for (var within = 0u; within < TILE_ROWS; within++) {
    let position = tile * TILE_ROWS + within;
    if (position >= ROWS) { break; }
    let value = attributes[attributesOffset + position * COLUMNS + column];
    moments = mergeMoments(moments, Moments(1u, value, 0.0));
  }
  storeTileMoments(tile + TILE_COUNT, column, moments);`
    });
    for (let level = tileLevels - 1; level >= 0; level--) {
      const levelStart = 2 ** level;
      addKernel(`${prefix}merge-tiles-${level}`, {
        variant: 'merge-tiles',
        invocationCount: levelStart * columnCount,
        bindings: [tileWrite],
        declarations: `override LEVEL_START: u32;
override BLOCK_ROWS: u32;
${REDCAP_SSD_MOMENTS_WGSL}${REDCAP_SSD_STORE_MOMENTS_WGSL}`,
        constants: {
          LEVEL_START: levelStart,
          BLOCK_ROWS: (REDCAP_SSD_TILE_ROWS * tileCount) / levelStart
        },
        body: /* wgsl */ `
  let column = index % COLUMNS;
  let block = index / COLUMNS;
  let first = block * BLOCK_ROWS;
  let split = min(ROWS, first + BLOCK_ROWS / 2u);
  let past = min(ROWS, first + BLOCK_ROWS);
  let heapIndex = LEVEL_START + block;
  let firstStats = getTileMoments(2u * heapIndex, column, split - min(ROWS, first));
  let secondStats = getTileMoments(2u * heapIndex + 1u, column, past - split);
  storeTileMoments(heapIndex, column, mergeMoments(firstStats, secondStats));`
      });
    }
  };
  addTileNodes('');
  addKernel('score-cuts', {
    invocationCount: rowCount,
    bindings: [
      stateRead,
      parameters,
      roots,
      subtreeEnds,
      attributesRead,
      tileRead,
      candidatesWrite,
      bind('gainDiagnostics', unresolvedGains, 'atomic<u32>', 'read_write')
    ],
    declarations: REDCAP_SSD_REQUEST_WGSL + REDCAP_SSD_RANGE_WGSL + REDCAP_SSD_CUT_WGSL,
    body: /* wgsl */ `
  candidates[candidatesOffset + index] = 0u;
  if (!isForestUsable() || parameters[parametersOffset] == state[stateOffset + FOREST_COUNT]) {
    return;
  }
  let root = roots[rootsOffset + index];
  if (root == index) { return; }
  let componentPast = subtreeEnds[subtreeEndsOffset + root];
  let cutPast = subtreeEnds[subtreeEndsOffset + index];
  let subtreeCount = cutPast - index;
  let componentCount = componentPast - root;
  let remainderCount = componentCount - subtreeCount;
  let floorSize = parameters[parametersOffset + 1u];
  if (subtreeCount < floorSize || remainderCount < floorSize) { return; }
  var squaredDifference = 0.0;
  for (var column = 0u; column < COLUMNS; column++) {
    let sides = getCutMoments(root, componentPast, index, cutPast, column);
    let delta = sides.subtree.mean - sides.remainder.mean;
    let deltaMagnitude = bitcast<u32>(delta) & 0x7fffffffu;
    // Below 2^-63 the squared gap can flush or underflow before the size weight is applied.
    if (deltaMagnitude != 0u && deltaMagnitude < 0x20000000u) {
      atomicAdd(&gainDiagnostics[gainDiagnosticsOffset], 1u);
      return;
    }
    squaredDifference += delta * delta;
  }
  let weight = (f32(subtreeCount) * f32(remainderCount)) / f32(componentCount);
  // Nonnegative finite float bits sort numerically. Key zero is reserved for ineligible cuts.
  candidates[candidatesOffset + index] = bitcast<u32>(squaredDifference * weight) + 1u;`
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-maximum-gain`,
      operation: 'max',
      input: candidates,
      output: bestGain
    }).getCommandNodes(graph)
  );
  addKernel('tie-break', {
    invocationCount: rowCount,
    bindings: [candidatesWrite, bind('gain', bestGain)],
    body: /* wgsl */ `
  let key = candidates[candidatesOffset + index];
  candidates[candidatesOffset + index] =
    select(MISSING, index, key != 0u && key == gain[gainOffset]);`
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-minimum-position`,
      operation: 'min',
      input: candidates,
      output: bestPosition
    }).getCommandNodes(graph)
  );
  addKernel('select-cut', {
    invocationCount: 1,
    bindings: [
      stateRead,
      parameters,
      bind('winner', bestPosition),
      bind('gainDiagnostics', unresolvedGains),
      bind('selection', selection, 'u32', 'read_write'),
      ...(objectiveMagnitude ? [bind('magnitude', objectiveMagnitude, 'u32', 'read_write')] : [])
    ],
    declarations: REDCAP_SSD_REQUEST_WGSL,
    body: /* wgsl */ `
  let requested = parameters[parametersOffset];
  let needsCut = requested != state[stateOffset + FOREST_COUNT];
  let cut = select(MISSING, winner[winnerOffset], needsCut);
  let valid = isForestUsable() && gainDiagnostics[gainDiagnosticsOffset] == 0u &&
    (!needsCut || cut != MISSING);
  selection[selectionOffset] = select(0u, 1u, valid);
  selection[selectionOffset + 1u] = select(MISSING, cut, valid);
  selection[selectionOffset + 2u] = select(0u, requested, valid);
  selection[selectionOffset + SECOND_CUT] = MISSING;
  ${objectiveMagnitude ? 'magnitude[magnitudeOffset] = 0u;' : ''}`
  });

  const pairPlan = planPairs
    ? allocate('internal-pair-plan', 'uint32', REDCAP_SSD_PAIR_PLAN_LENGTH)
    : undefined;
  if (pairPlan) {
    addKernel('plan-pairs', {
      invocationCount: 1,
      bindings: [stateRead, parameters, bind('plan', pairPlan, 'u32', 'read_write')],
      declarations: `const PAIR_CAPACITY: u32 = ${pairCapacity}u;
${REDCAP_SSD_PAIR_PLAN_WGSL}${REDCAP_SSD_REQUEST_WGSL}`,
      body: REDCAP_SSD_PLAN_PAIRS_WGSL
    });
  }
  if (pairPlan && pairCapacity > 0) {
    const edgeFlags = allocate('internal-pair-edge-flags', 'uint32', rowCount);
    const preorderPositions = allocate('internal-pair-preorder-positions', 'uint32', rowCount);
    const edgePositions = allocate('internal-pair-edge-positions', 'uint32', rowCount);
    const edgeCount = graph.createDataView(pairPlan.buffer, {
      format: 'uint32',
      byteOffset: 4 * REDCAP_SSD_PAIR_EDGE_COUNT_WORD,
      length: 1
    });
    // Contiguous leading and trailing planes fit in one shader binding. Each plane
    // is also a packed reduction input.
    const pairKeys = allocate('internal-pair-keys', 'uint32', 2 * pairCapacity);
    const leadingKeys = graph.createDataView(pairKeys.buffer, {
      format: 'uint32',
      length: pairCapacity
    });
    const trailingKeys = graph.createDataView(pairKeys.buffer, {
      format: 'uint32',
      byteOffset: 4 * pairCapacity,
      length: pairCapacity
    });
    const bestTrailingGain = allocate('internal-pair-best-trailing-gain', 'uint32', 1);
    const bestPair = allocate('internal-pair-best-key', 'uint32', 1);
    const plan = bind('plan', pairPlan);
    const edges = bind('edges', edgePositions);
    const keys = bind('candidates', pairKeys, 'u32', 'read_write');
    const pairCapacityDeclaration = `const PAIR_CAPACITY: u32 = ${pairCapacity}u;\n`;
    const pairOrder = /* wgsl */ `
const PAIR_SEARCH_STEPS: u32 = ${Math.ceil(Math.log2(rowCount))}u;
${REDCAP_SSD_PAIR_PLAN_WGSL}${REDCAP_SSD_PAIR_ORDER_WGSL}`;
    addKernel('flag-pair-edges', {
      invocationCount: rowCount,
      bindings: [
        plan,
        bind('parents', forest.parentPositions),
        bind('flags', edgeFlags, 'u32', 'read_write'),
        bind('positions', preorderPositions, 'u32', 'read_write')
      ],
      body: `positions[positionsOffset + index] = index;
  flags[flagsOffset + index] =
    select(0u, 1u, plan[planOffset] != 0u && parents[parentsOffset + index] != index);`
    });
    nodes.push(
      ...new GPUCompaction({
        id: `${id}-internal-pair-edge-compaction`,
        input: preorderPositions,
        flags: edgeFlags,
        output: edgePositions,
        count: edgeCount
      }).getCommandNodes(graph)
    );
    addKernel('score-pairs', {
      invocationCount: pairCapacity,
      bindings: [
        plan,
        edges,
        roots,
        subtreeEnds,
        attributesRead,
        tileRead,
        keys,
        bind('gainDiagnostics', unresolvedGains, 'atomic<u32>', 'read_write')
      ],
      declarations:
        pairCapacityDeclaration +
        pairOrder +
        REDCAP_SSD_RANGE_WGSL +
        REDCAP_SSD_CUT_WGSL +
        REDCAP_SSD_PAIR_MOMENTS_WGSL +
        ADDITION_ROUNDING_ERROR_WGSL +
        GET_ORDERED_KEY_FROM_BITS_WGSL +
        GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL +
        REDCAP_SSD_PAIR_GAIN_WGSL,
      body: REDCAP_SSD_SCORE_PAIRS_WGSL
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-internal-pair-maximum-gain`,
        operation: 'max',
        input: leadingKeys,
        output: bestGain
      }).getCommandNodes(graph)
    );
    addKernel('retain-best-pair-gains', {
      invocationCount: pairCapacity,
      bindings: [keys, bind('gain', bestGain)],
      declarations: pairCapacityDeclaration,
      body: `if (candidates[candidatesOffset + index] != gain[gainOffset]) {
    candidates[candidatesOffset + PAIR_CAPACITY + index] = 0u;
  }`
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-internal-pair-maximum-trailing-gain`,
        operation: 'max',
        input: trailingKeys,
        output: bestTrailingGain
      }).getCommandNodes(graph)
    );
    addKernel('tie-break-pairs', {
      invocationCount: pairCapacity,
      bindings: [keys, bind('gain', bestTrailingGain), plan],
      declarations: pairCapacityDeclaration + pairOrder,
      body: `let key = candidates[candidatesOffset + PAIR_CAPACITY + index];
  if (key == 0u || key != gain[gainOffset]) {
    candidates[candidatesOffset + index] = MISSING;
    return;
  }
  let ordinals = getPairOrdinals(index);
  // Pack the lexicographic rank in base edgeCount. The accepted pair budget bounds edgeCount^2.
  candidates[candidatesOffset + index] = ordinals.x * plan[planOffset + PAIR_EDGE_COUNT] + ordinals.y;`
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-internal-pair-minimum-key`,
        operation: 'min',
        input: leadingKeys,
        output: bestPair
      }).getCommandNodes(graph)
    );
    addKernel('select-pair', {
      invocationCount: 1,
      bindings: [
        plan,
        edges,
        parameters,
        bind('winner', bestPair),
        bind('gainDiagnostics', unresolvedGains),
        bind('selection', selection, 'u32', 'read_write')
      ],
      declarations: REDCAP_SSD_PAIR_PLAN_WGSL,
      body: `let key = winner[winnerOffset];
  let edgeCount = plan[planOffset + PAIR_EDGE_COUNT];
  if (edgeCount == 0u || key == MISSING || gainDiagnostics[gainDiagnosticsOffset] != 0u) { return; }
  selection[selectionOffset] = 1u;
  selection[selectionOffset + 1u] = edges[edgesOffset + key / edgeCount];
  selection[selectionOffset + 2u] = parameters[parametersOffset];
  selection[selectionOffset + SECOND_CUT] = edges[edgesOffset + key % edgeCount];`
    });
  }

  const regionBindings = [selectionRead, roots, rowOrder, subtreeEnds];
  addKernel('region-minima', {
    invocationCount: rowCount,
    bindings: [...regionBindings, bind('minima', minima, 'atomic<u32>', 'read_write')],
    declarations: REGION_POSITION_WGSL,
    body: /* wgsl */ `
  if (selection[selectionOffset] != 0u) {
    atomicMin(&minima[minimaOffset + getRegionPosition(index)], rowOrder[rowOrderOffset + index]);
  }`
  });
  addKernel('publish-labels', {
    invocationCount: rowCount,
    bindings: [
      ...regionBindings,
      bind('minima', minima),
      bind('labels', output.labels, 'u32', 'read_write')
    ],
    declarations: REGION_POSITION_WGSL,
    body: /* wgsl */ `
  if (selection[selectionOffset] == 0u) {
    labels[labelsOffset + index] = MISSING;
    return;
  }
  labels[labelsOffset + rowOrder[rowOrderOffset + index]] =
    minima[minimaOffset + getRegionPosition(index)];`
  });

  const scalarOutputs = [
    ['region-count', output.regionCount, selectionRead, 'selection[selectionOffset + 2u]'],
    ['complete', output.status?.complete, selectionRead, 'selection[selectionOffset]'],
    [
      'input-incomplete',
      output.status?.inputIncomplete,
      stateRead,
      'state[stateOffset + INPUT_INCOMPLETE]'
    ],
    ['invalid-count', output.status?.invalidCount, stateRead, 'state[stateOffset + INVALID_COUNT]']
  ] as const;
  for (const [name, view, binding, expression] of scalarOutputs) {
    if (!view) continue;
    addKernel(`publish-${name}`, {
      invocationCount: 1,
      bindings: [binding, bind('result', view, 'u32', 'read_write')],
      body: `result[resultOffset] = ${expression};`
    });
  }
  if (output.status?.candidateOverflow && pairPlan) {
    addKernel('publish-candidate-overflow', {
      invocationCount: 1,
      bindings: [
        bind('plan', pairPlan),
        bind('result', output.status.candidateOverflow, 'u32', 'read_write')
      ],
      declarations: REDCAP_SSD_PAIR_PLAN_WGSL,
      body: `result[resultOffset] = plan[planOffset + PAIR_OVERFLOW];`
    });
  }
  if (output.status?.unresolvedCount) {
    addKernel('publish-unresolved-count', {
      invocationCount: 1,
      bindings: [
        stateRead,
        bind('gainDiagnostics', unresolvedGains),
        bind('result', output.status.unresolvedCount, 'u32', 'read_write')
      ],
      body: `let inherited = state[stateOffset + UPSTREAM_UNRESOLVED];
  let localCount = state[stateOffset + UNRESOLVED_COUNT] + gainDiagnostics[gainDiagnosticsOffset];
  result[resultOffset] = inherited + min(0xffffffffu - inherited, localCount);`
    });
  }

  if (output.objective && objectiveMagnitude) {
    const componentObjectives = allocate('component-objectives', 'float32', rowCount);
    const totalObjective = allocate('total-objective', 'float32', 1);
    // Reread original attributes after selection. Constant columns within the final regions
    // no longer determine scaling, even if a large row was isolated by the cut.
    addKernel('final-region-extent', {
      invocationCount: rowCount,
      bindings: [
        ...regionBindings,
        values,
        bind('magnitude', objectiveMagnitude, 'atomic<u32>', 'read_write')
      ],
      declarations: REGION_POSITION_WGSL,
      body: /* wgsl */ `
  if (selection[selectionOffset] == 0u) { return; }
  let row = rowOrder[rowOrderOffset + index];
  let originRow = rowOrder[rowOrderOffset + getRegionPosition(index)];
  var maximum = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    let word = bitcast<u32>(values[valuesOffset + row * COLUMNS + column]);
    let origin = bitcast<u32>(values[valuesOffset + originRow * COLUMNS + column]);
    if (word != origin) {
      maximum = max(maximum, max(word & 0x7fffffffu, origin & 0x7fffffffu));
    }
  }
  if (maximum != 0u) { atomicMax(&magnitude[magnitudeOffset], maximum); }`
    });
    addKernel('center-final-regions', {
      invocationCount: rowCount,
      bindings: [
        ...regionBindings,
        bind('magnitude', objectiveMagnitude),
        values,
        bind('attributes', attributes, 'f32', 'read_write')
      ],
      declarations: REGION_POSITION_WGSL + REDCAP_SSD_NORMALIZE_DECLARATIONS,
      body: /* wgsl */ `
  let valid = selection[selectionOffset] != 0u;
  var row = 0u;
  var originRow = 0u;
  if (valid) {
    row = rowOrder[rowOrderOffset + index];
    originRow = rowOrder[rowOrderOffset + getRegionPosition(index)];
  }
  let shift = getScaleShift(magnitude[magnitudeOffset]);
  for (var column = 0u; column < COLUMNS; column++) {
    var difference = 0.0;
    if (valid) {
      let word = bitcast<u32>(values[valuesOffset + row * COLUMNS + column]);
      let origin = bitcast<u32>(values[valuesOffset + originRow * COLUMNS + column]);
      difference = getScaledDifference(word, origin, shift);
    }
    attributes[attributesOffset + index * COLUMNS + column] = difference;
  }`
    });
    addTileNodes('final-');
    addKernel('component-objectives', {
      invocationCount: rowCount,
      bindings: [
        selectionRead,
        subtreeEnds,
        roots,
        attributesRead,
        tileRead,
        bind('objectives', componentObjectives, 'f32', 'read_write')
      ],
      declarations: REDCAP_SSD_RANGE_WGSL + REDCAP_SSD_CUT_WGSL + REDCAP_SSD_PAIR_MOMENTS_WGSL,
      body: /* wgsl */ `
  var total = 0.0;
  if (selection[selectionOffset] != 0u && roots[rootsOffset + index] == index) {
    let componentPast = subtreeEnds[subtreeEndsOffset + index];
    let cut = selection[selectionOffset + 1u];
    let second = selection[selectionOffset + SECOND_CUT];
    let firstInComponent = cut > index && cut < componentPast;
    let secondInComponent = second > index && second < componentPast;
    for (var column = 0u; column < COLUMNS; column++) {
      if (firstInComponent && secondInComponent) {
        let regions = getPairMoments(index, componentPast, cut, subtreeEnds[subtreeEndsOffset + cut],
          second, subtreeEnds[subtreeEndsOffset + second], column);
        total += regions.firstRegion.squaredDeviations + regions.secondRegion.squaredDeviations +
          regions.remainder.squaredDeviations;
      } else if (firstInComponent || secondInComponent) {
        let position = select(second, cut, firstInComponent);
        let split = getCutMoments(index, componentPast, position, subtreeEnds[subtreeEndsOffset + position], column);
        total += split.subtree.squaredDeviations + split.remainder.squaredDeviations;
      } else {
        total += getRangeMoments(index, componentPast, column).squaredDeviations;
      }
    }
  }
  objectives[objectivesOffset + index] = total;`
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-sum-objectives`,
        operation: 'sum',
        input: componentObjectives,
        output: totalObjective
      }).getCommandNodes(graph)
    );
    addKernel('publish-objective', {
      invocationCount: 1,
      bindings: [
        bind('magnitude', objectiveMagnitude),
        selectionRead,
        bind('total', totalObjective, 'f32'),
        bind('result', output.objective, 'f32', 'read_write')
      ],
      declarations: GET_NAN_WGSL + REDCAP_SSD_SCALE_WGSL,
      body: /* wgsl */ `
  if (selection[selectionOffset] == 0u) {
    result[resultOffset] = getNaN();
    return;
  }
  let shift = getScaleShift(magnitude[magnitudeOffset]);
  let scale = bitcast<f32>(u32(127 + shift) << 23u);
  result[resultOffset] = (total[totalOffset] * scale) * scale;`
    });
  }
  return nodes;
}
