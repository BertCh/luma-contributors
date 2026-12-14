// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fp64arithmetic} from '@luma.gl/shaders';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {CLASS_BREAKS_EXTREMES, CLASS_BREAKS_STATE} from './class-breaks-kernels';
import {GPU_CLASS_BREAKS_METHOD_CODES} from './class-breaks-parameters';
import {COLUMN_ORDERED_KEY_WGSL} from './column-classification-shared';
import {createClassificationKernelNode} from './classification-kernel-node';
import {
  createClassBreaksInputSortViews,
  getClassBreaksInputSortNodes
} from './class-breaks-input-sort';
import {
  NATURAL_BREAKS_NUMBER_WGSL,
  NATURAL_BREAKS_NUMBER_WORDS,
  NATURAL_BREAKS_RANGE_COST_WGSL,
  NATURAL_BREAKS_SCORE_WGSL,
  NATURAL_BREAKS_SPLIT_PARTIAL_WORDS,
  NATURAL_BREAKS_SPLIT_TILE_SIZE,
  NATURAL_BREAKS_SPLIT_TILES_WGSL,
  NATURAL_BREAKS_SPLIT_WORKGROUP_SIZE,
  NATURAL_BREAKS_SUMMARY_READ_WGSL,
  NATURAL_BREAKS_SUMMARY_WORDS,
  NATURAL_BREAKS_SUMMARY_WORKGROUP_SIZE,
  NATURAL_BREAKS_SUMMARY_WRITE_WGSL
} from './divide-and-conquer-natural-breaks-wgsl';

const OPERATION = 'GPUClassBreaks';

/** The highest row-index bit determines which two summary blocks an interval intersects. @internal */
export function getNaturalBreaksSummaryLevelCount(rowCount: number): number {
  return Math.floor(Math.log2(Math.max(1, rowCount))) + 1;
}

/** Candidate tile count at one endpoint before applying the per-frame row mask. @internal */
export function getNaturalBreaksSplitTileCount(rowCount: number): number {
  return Math.ceil(rowCount / NATURAL_BREAKS_SPLIT_TILE_SIZE);
}

/** Storage preflight uses exactly the same lengths as the graph builder. @internal */
export function getDivideAndConquerNaturalBreaksScratch(
  rowCount: number,
  maximumClassCount: number
) {
  const levels = getNaturalBreaksSummaryLevelCount(rowCount);
  return {
    'divide-and-conquer run starts': rowCount,
    'divide-and-conquer run ranks': rowCount,
    'divide-and-conquer distinct rows': rowCount,
    'divide-and-conquer reciprocals': rowCount * 2,
    'divide-and-conquer summaries': rowCount * levels * NATURAL_BREAKS_SUMMARY_WORDS,
    'divide-and-conquer partitions': (maximumClassCount + 1) * (rowCount + 1),
    'divide-and-conquer scores': 2 * (rowCount + 1) * NATURAL_BREAKS_NUMBER_WORDS,
    'divide-and-conquer split partials':
      rowCount * getNaturalBreaksSplitTileCount(rowCount) * NATURAL_BREAKS_SPLIT_PARTIAL_WORDS,
    'divide-and-conquer frame': 4,
    'divide-and-conquer summary dispatch': 3,
    'divide-and-conquer search dispatch': 6
  };
}

/** Full-data Fisher-Jenks over distinct boundaries, with ordered, row-weighted interval costs. @internal */
export function getDivideAndConquerNaturalBreaksNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    values: GraphDataView<'float32'>;
    mask?: GraphDataView<'uint32'>;
    sortedKeys?: GraphDataView<'uint32'>;
    state: GraphDataView<'uint32'>;
    extremes: GraphDataView<'uint32'>;
    edges: GraphDataView<'float32'>;
    edgeState: GraphDataView<'uint32'>;
    maximumClassCount: number;
  }
): GPUCommandNode<Parameters>[] {
  const {values, mask, state, extremes, edges, edgeState, maximumClassCount} = props;
  const id = `${props.id}-divide-and-conquer-natural-breaks`;
  const rowCount = values.length;
  const levels = getNaturalBreaksSummaryLevelCount(rowCount);
  const maximumTileCount = getNaturalBreaksSplitTileCount(rowCount);
  const summaryWorkgroupSize = NATURAL_BREAKS_SUMMARY_WORKGROUP_SIZE;
  const splitWorkgroupSize = NATURAL_BREAKS_SPLIT_WORKGROUP_SIZE;
  const lengths = getDivideAndConquerNaturalBreaksScratch(rowCount, maximumClassCount);
  const make = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const inputSort = props.sortedKeys ?? createClassBreaksInputSortViews(graph, id, rowCount);
  const sortedKeys = 'sortedKeys' in inputSort ? inputSort.sortedKeys : inputSort;
  const runStarts = make('run-starts', lengths['divide-and-conquer run starts']);
  const runRanks = make('run-ranks', lengths['divide-and-conquer run ranks']);
  const distinctRows = make('distinct-rows', lengths['divide-and-conquer distinct rows']);
  const reciprocals = createTransientView(
    graph,
    `${id}-reciprocals`,
    'float32',
    lengths['divide-and-conquer reciprocals']
  );
  const summaries = make('summaries', lengths['divide-and-conquer summaries']);
  const partitions = make('partitions', lengths['divide-and-conquer partitions']);
  const scores = make('scores', lengths['divide-and-conquer scores']);
  const splitPartials = make('split-partials', lengths['divide-and-conquer split partials']);
  // Per-frame metadata: finite rows, distinct rows, produced classes, current class layer.
  const frame = make('frame', lengths['divide-and-conquer frame']);
  const summaryGate = createWGSLDispatchGate(graph, {
    id: `${id}-summary-dispatch`,
    operation: OPERATION,
    shapes: [[rowCount, summaryWorkgroupSize]]
  });
  const searchGate = createWGSLDispatchGate(graph, {
    id: `${id}-search-dispatch`,
    operation: OPERATION,
    shapes: [
      [rowCount * maximumTileCount * splitWorkgroupSize, splitWorkgroupSize],
      [rowCount, splitWorkgroupSize]
    ]
  });
  const binding = (
    name: string,
    view: GraphDataView,
    type: WGSLKernelBinding['type'] = 'u32',
    access: WGSLKernelBinding['access'] = 'read'
  ): WGSLKernelBinding => ({name, view, type, access});
  const finiteCount = `extremes[extremesOffset + ${CLASS_BREAKS_EXTREMES.finiteCount}u]`;
  const isNatural = `state[stateOffset + ${CLASS_BREAKS_STATE.method}u] == ${GPU_CLASS_BREAKS_METHOD_CODES['natural-breaks']}u`;
  const rowsDeclaration = `const ROW_COUNT: u32 = ${rowCount}u;`;
  const numberDeclarations = `${rowsDeclaration}\n${NATURAL_BREAKS_NUMBER_WGSL}`;
  const scoreDeclarations = `${numberDeclarations}\n${NATURAL_BREAKS_SCORE_WGSL}`;
  const summaryDeclarations = `${NATURAL_BREAKS_SUMMARY_READ_WGSL}\n${NATURAL_BREAKS_SUMMARY_WRITE_WGSL}`;
  const rangeDeclarations = `${NATURAL_BREAKS_SUMMARY_READ_WGSL}\n${NATURAL_BREAKS_RANGE_COST_WGSL}`;
  const splitDeclarations = /* wgsl */ `${scoreDeclarations}
const MAXIMUM_TILE_COUNT: u32 = ${maximumTileCount}u;
${NATURAL_BREAKS_SPLIT_TILES_WGSL}`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  if ('sortedKeys' in inputSort) {
    nodes.push(
      ...getClassBreaksInputSortNodes(graph, createClassificationKernelNode, inputSort, {
        id,
        variant: 'exact-keys',
        values,
        mask,
        declarations: COLUMN_ORDERED_KEY_WGSL
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-mark-runs`,
      operation: OPERATION,
      variant: 'divide-and-conquer-mark-runs',
      invocationCount: rowCount,
      bindings: [
        binding('state', state),
        binding('extremes', extremes),
        binding('sortedKeys', sortedKeys),
        binding('runStarts', runStarts, 'u32', 'read_write')
      ],
      declarations: COLUMN_ORDERED_KEY_WGSL,
      body: /* wgsl */ `
  var isStart = false;
  if ((${isNatural}) && index < ${finiteCount}) {
    isStart = index == 0u;
    if (index > 0u) {
      let previous = decodeOrderedKey(sortedKeys[sortedKeysOffset + index - 1u]);
      let current = decodeOrderedKey(sortedKeys[sortedKeysOffset + index]);
      isStart = getComparisonKey(previous) != getComparisonKey(current);
    }
  }
  runStarts[runStartsOffset + index] = u32(isStart);`
    }),
    ...new GPUScan({
      id: `${id}-ranks`,
      input: runStarts,
      output: runRanks,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      variant: 'divide-and-conquer-prepare',
      invocationCount: 1,
      bindings: [
        binding('state', state),
        binding('extremes', extremes),
        binding('runRanks', runRanks),
        binding('frame', frame, 'u32', 'read_write'),
        summaryGate.binding
      ],
      declarations: rowsDeclaration,
      body: /* wgsl */ `
  let distinctCount = runRanks[runRanksOffset + ROW_COUNT - 1u];
  let classes = min(distinctCount, state[stateOffset + ${CLASS_BREAKS_STATE.classCount}u]);
  frame[frameOffset] = ${finiteCount};
  frame[frameOffset + 1u] = distinctCount;
  frame[frameOffset + 2u] = classes;
  frame[frameOffset + 3u] = 1u;
  ${summaryGate.armWGSL}
  if (classes <= 1u || classes == distinctCount) { ${summaryGate.disarmWGSL} }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-scatter-runs`,
      operation: OPERATION,
      variant: 'divide-and-conquer-scatter-runs',
      invocationCount: rowCount,
      bindings: [
        binding('runStarts', runStarts),
        binding('runRanks', runRanks),
        binding('distinctRows', distinctRows, 'u32', 'read_write')
      ],
      body: /* wgsl */ `
  if (runStarts[runStartsOffset + index] != 0u) {
    distinctRows[distinctRowsOffset + runRanks[runRanksOffset + index] - 1u] = index;
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-seed-summaries`,
      operation: OPERATION,
      variant: 'divide-and-conquer-seed-summaries',
      invocationCount: rowCount,
      workgroupSize: summaryWorkgroupSize,
      ...summaryGate.getGate(0),
      modules: [fp64arithmetic],
      bindings: [
        binding('sortedKeys', sortedKeys),
        binding('frame', frame),
        binding('reciprocals', reciprocals, 'f32', 'read_write'),
        binding('summaries', summaries, 'u32', 'read_write')
      ],
      declarations: `${COLUMN_ORDERED_KEY_WGSL}\n${numberDeclarations}\n${summaryDeclarations}`,
      body: /* wgsl */ `
  if (index >= frame[frameOffset]) { return; }
  let reciprocal = div_fp64(vec2f(1.0, 0.0), vec2f(f32(index + 1u), 0.0));
  reciprocals[reciprocalsOffset + 2u * index] = reciprocal.x;
  reciprocals[reciprocalsOffset + 2u * index + 1u] = reciprocal.y;
  let value = readBreakValue(decodeOrderedKey(sortedKeys[sortedKeysOffset + index]));
  let summary = BreakSummary(value, BREAK_ZERO);
  writeBreakSummary(0u, index, 0u, summary);
  writeBreakSummary(0u, index, 1u, summary);`
    })
  );
  for (let level = 1; level < levels; level++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-summaries-${level}`,
        operation: OPERATION,
        variant: 'divide-and-conquer-summaries',
        invocationCount: rowCount,
        workgroupSize: summaryWorkgroupSize,
        ...summaryGate.getGate(0),
        modules: [fp64arithmetic],
        bindings: [
          binding('frame', frame),
          binding('reciprocals', reciprocals, 'f32'),
          binding('summaries', summaries, 'u32', 'read_write')
        ],
        constants: {SUMMARY_LEVEL: level},
        declarations: `${numberDeclarations}\n${summaryDeclarations}\noverride SUMMARY_LEVEL: u32;`,
        body: /* wgsl */ `
  let count = frame[frameOffset];
  if (index >= count) { return; }
  let previousLevel = SUMMARY_LEVEL - 1u;
  let halfWidth = 1u << previousLevel;
  let blockStart = (index >> SUMMARY_LEVEL) << SUMMARY_LEVEL;
  let middle = blockStart + halfWidth;
  var prefix = readBreakSummary(previousLevel, index, 0u);
  var suffix = readBreakSummary(previousLevel, index, 1u);
  if (index >= middle) {
    let left = readBreakSummary(previousLevel, middle - 1u, 0u);
    prefix = mergeBreakSummaries(left, prefix, halfWidth, index - middle + 1u);
  } else if (middle < count) {
    let right = readBreakSummary(previousLevel, middle, 1u);
    suffix = mergeBreakSummaries(suffix, right, middle - index, min(middle + halfWidth, count) - middle);
  }
  writeBreakSummary(SUMMARY_LEVEL, index, 0u, prefix);
  writeBreakSummary(SUMMARY_LEVEL, index, 1u, suffix);`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-first-layer`,
      operation: OPERATION,
      variant: 'divide-and-conquer-first-layer',
      invocationCount: rowCount,
      workgroupSize: summaryWorkgroupSize,
      ...summaryGate.getGate(0),
      modules: [fp64arithmetic],
      bindings: [
        binding('frame', frame),
        binding('distinctRows', distinctRows),
        binding('reciprocals', reciprocals, 'f32'),
        binding('summaries', summaries),
        binding('scores', scores, 'u32', 'read_write')
      ],
      declarations: `${scoreDeclarations}\n${rangeDeclarations}`,
      body: /* wgsl */ `
  let endpoints = frame[frameOffset + 1u] - frame[frameOffset + 2u] + 1u;
  let end = index + 1u;
  if (end <= endpoints) { writeBreakScore(1u, end, getBreakRangeCost(0u, end)); }`
    })
  );

  for (let layer = 2; layer <= Math.min(maximumClassCount, rowCount); layer++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prepare-layer-${layer}`,
        operation: OPERATION,
        variant: 'divide-and-conquer-prepare-layer',
        invocationCount: 1,
        bindings: [binding('frame', frame, 'u32', 'read_write'), searchGate.binding],
        declarations: /* wgsl */ `
fn resizeBreakDispatch(slot: u32, groups: u32) {
  let base = dispatchOffset + 3u * slot;
  let maximumX = dispatch[base];
  let maximumY = dispatch[base + 1u];
  let plane = maximumX * maximumY;
  // The shared linear index uses the maximum layout's strides. A shortened dimension only
  // occurs when every higher dimension is one, so it cannot introduce gaps in the indices.
  dispatch[base] = min(groups, maximumX);
  dispatch[base + 1u] = min((groups + maximumX - 1u) / maximumX, maximumY);
  dispatch[base + 2u] = (groups + plane - 1u) / plane;
}`,
        body: /* wgsl */ `
  let layer = frame[frameOffset + 3u] + 1u;
  frame[frameOffset + 3u] = layer;
  let distinctCount = frame[frameOffset + 1u];
  let classes = frame[frameOffset + 2u];
  ${searchGate.armWGSL}
  if (layer > classes || classes == distinctCount) {
    ${searchGate.disarmWGSL}
    return;
  }
  let domainWidth = distinctCount - classes + 1u;
  let endpoints = select(domainWidth, 1u, layer == classes);
  let tiles = (domainWidth + ${NATURAL_BREAKS_SPLIT_TILE_SIZE - 1}u) / ${NATURAL_BREAKS_SPLIT_TILE_SIZE}u;
  resizeBreakDispatch(0u, endpoints * tiles);
  resizeBreakDispatch(1u, (endpoints + ${splitWorkgroupSize - 1}u) / ${splitWorkgroupSize}u);`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-search-tiles-${layer}`,
        operation: OPERATION,
        variant: 'divide-and-conquer-search-tiles',
        invocationCount: rowCount * maximumTileCount * splitWorkgroupSize,
        workgroupSize: splitWorkgroupSize,
        guardIndex: false,
        ...searchGate.getGate(0),
        modules: [fp64arithmetic],
        bindings: [
          binding('frame', frame),
          binding('distinctRows', distinctRows),
          binding('reciprocals', reciprocals, 'f32'),
          binding('summaries', summaries),
          binding('scores', scores, 'u32', 'read_write'),
          binding('splitPartials', splitPartials, 'u32', 'read_write')
        ],
        declarations: /* wgsl */ `${splitDeclarations}
${rangeDeclarations}
var<workgroup> candidateCosts: array<BreakNumber, ${splitWorkgroupSize}>;
var<workgroup> candidateSplits: array<u32, ${splitWorkgroupSize}>;
var<workgroup> tileIsLive: u32;`,
        body: /* wgsl */ `
  if (workgroupIndex >= INVOCATION_COUNT / SPLIT_LANES) { return; }
  let lane = localInvocationIndex;
  let layer = frame[frameOffset + 3u];
  let domainWidth = frame[frameOffset + 1u] - frame[frameOffset + 2u] + 1u;
  let tileCount = getBreakTileCount(domainWidth);
  let ordinal = workgroupIndex / tileCount;
  let tile = workgroupIndex % tileCount;
  let end = getBreakEndpoint(layer, ordinal);
  let start = layer - 1u + tile * SPLIT_TILE_SIZE;
  // A rectangle of workgroups covers the triangular set of candidates. The reducer reads
  // only the live tiles, including the last partial tile of each endpoint.
  if (lane == 0u) { tileIsLive = u32(ordinal < getBreakEndpointCount(layer) && start < end); }
  if (workgroupUniformLoad(&tileIsLive) == 0u) { return; }
  let stop = min(start + SPLIT_TILE_SIZE, end);
  var best = BREAK_ZERO;
  var bestSplit = MISSING_SPLIT;
  for (var split = start + lane; split < stop; split += SPLIT_LANES) {
    let candidate = addBreakNumbers(readBreakScore(layer - 1u, split), getBreakRangeCost(split, end));
    if (isBetterBreak(candidate, split, best, bestSplit)) {
      best = candidate;
      bestSplit = split;
    }
  }
  candidateCosts[lane] = best;
  candidateSplits[lane] = bestSplit;
  workgroupBarrier();
  for (var delta = SPLIT_LANES / 2u; delta > 0u; delta >>= 1u) {
    if (lane < delta && isBetterBreak(candidateCosts[lane + delta], candidateSplits[lane + delta],
        candidateCosts[lane], candidateSplits[lane])) {
      candidateCosts[lane] = candidateCosts[lane + delta];
      candidateSplits[lane] = candidateSplits[lane + delta];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let selected = candidateCosts[0];
    let destination = getBreakPartialOffset(ordinal, tile);
    splitPartials[destination] = bitcast<u32>(selected.mantissa.x);
    splitPartials[destination + 1u] = bitcast<u32>(selected.mantissa.y);
    splitPartials[destination + 2u] = bitcast<u32>(selected.exponent);
    splitPartials[destination + 3u] = candidateSplits[0];
  }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-reduce-tiles-${layer}`,
        operation: OPERATION,
        variant: 'divide-and-conquer-reduce-tiles',
        invocationCount: rowCount,
        workgroupSize: splitWorkgroupSize,
        ...searchGate.getGate(1),
        modules: [fp64arithmetic],
        bindings: [
          binding('frame', frame),
          binding('splitPartials', splitPartials),
          binding('scores', scores, 'u32', 'read_write'),
          binding('partitions', partitions, 'u32', 'read_write')
        ],
        declarations: splitDeclarations,
        body: /* wgsl */ `
  let layer = frame[frameOffset + 3u];
  if (index >= getBreakEndpointCount(layer)) { return; }
  let end = getBreakEndpoint(layer, index);
  let tiles = getBreakTileCount(end - (layer - 1u));
  var best = BREAK_ZERO;
  var bestSplit = MISSING_SPLIT;
  // At most 64 tile winners per endpoint at the row cap.
  for (var tile = 0u; tile < tiles; tile++) {
    let source = getBreakPartialOffset(index, tile);
    let candidate = unpackBreakNumber(splitPartials[source], splitPartials[source + 1u], splitPartials[source + 2u]);
    let split = splitPartials[source + 3u];
    if (isBetterBreak(candidate, split, best, bestSplit)) {
      best = candidate;
      bestSplit = split;
    }
  }
  writeBreakScore(layer, end, best);
  partitions[partitionsOffset + layer * (ROW_COUNT + 1u) + end] = bestSplit;`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-backtrack`,
      operation: OPERATION,
      variant: 'divide-and-conquer-backtrack',
      invocationCount: maximumClassCount,
      bindings: [
        binding('state', state),
        binding('frame', frame),
        binding('partitions', partitions),
        binding('distinctRows', distinctRows),
        binding('sortedKeys', sortedKeys),
        binding('edges', edges, 'f32', 'read_write'),
        binding('edgeState', edgeState, 'u32', 'read_write')
      ],
      declarations: `${COLUMN_ORDERED_KEY_WGSL}\n${rowsDeclaration}`,
      body: /* wgsl */ `
  if (!(${isNatural})) { return; }
  let distinctCount = frame[frameOffset + 1u];
  let classes = frame[frameOffset + 2u];
  if (index == 0u) { edgeState[edgeStateOffset] = classes; }
  if (index == 0u || index >= classes) { return; }
  var boundary = index;
  if (classes < distinctCount) {
    boundary = distinctCount;
    for (var layer = classes; layer > index; layer--) {
      boundary = partitions[partitionsOffset + layer * (ROW_COUNT + 1u) + boundary];
    }
  }
  let splitRow = distinctRows[distinctRowsOffset + boundary];
  edges[edgesOffset + index] = decodeOrderedKey(sortedKeys[sortedKeysOffset + splitRow]);`
    })
  );
  return nodes;
}
