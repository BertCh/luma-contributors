// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/counter-random-stream-kernels';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPURasterTrainingSamplesProps,
  TrainingSamplesShape
} from './gpu-raster-training-samples';
import {
  MISSING_TRAINING_SAMPLE_ID,
  RASTER_TRAINING_SAMPLES_OPERATION,
  TRAINING_SAMPLE_PARAMETER_WORDS
} from './training-samples-parameters';

/** Use raw words for float bands as well, preserving every finite feature bit through the gather. */
function wordBinding(
  name: string,
  view: GraphDataView,
  access: WGSLKernelBinding['access'] = 'read'
): WGSLKernelBinding {
  return {name, view, type: 'u32', access};
}

/** Declares all sampler scratch, including the buffers reserved by its packed primitives. */
function declareTrainingSampleScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {cellCount, groupCount}: TrainingSamplesShape
) {
  const prefix = `${id}-internal`;
  const scratch = (name: string, length: number) =>
    createContributorTransientView(graph, `${prefix}-${name}`, 'uint32', length);
  const invalidFeatures = scratch('invalid-features', cellCount);
  const sourceGroups = scratch('source-groups', cellCount);
  const priorities = scratch('priorities', cellCount);
  const sourceRows = scratch('source-rows', cellCount);
  const sortedPriorities = scratch('sorted-priorities', cellCount);
  const priorityRows = scratch('priority-rows', cellCount);
  const priorityGroups = scratch('priority-groups', cellCount);
  const sortedGroups = scratch('sorted-groups', cellCount);
  const sortedRows = scratch('sorted-rows', cellCount);
  const groupStarts = scratch('group-starts', groupCount + 1);
  const selectedCounts = scratch('selected-counts', groupCount);
  const groupEnds = scratch('group-ends', groupCount);

  const prioritySortNodes = new GPUSort({
    id: `${prefix}-sort-priorities`,
    algorithm: 'radix',
    keys: priorities,
    values: sourceRows,
    outputKeys: sortedPriorities,
    outputValues: priorityRows
  }).getCommandNodes(graph);
  const groupSortNodes = new GPUSort({
    id: `${prefix}-sort-groups`,
    algorithm: 'radix',
    keyBits: 32 - Math.clz32(groupCount),
    keys: priorityGroups,
    values: priorityRows,
    outputKeys: sortedGroups,
    outputValues: sortedRows
  }).getCommandNodes(graph);
  const quotaScanNodes = new GPUScan({
    id: `${prefix}-scan-quotas`,
    input: selectedCounts,
    output: groupEnds,
    mode: 'inclusive'
  }).getCommandNodes(graph);
  return {
    invalidFeatures,
    sourceGroups,
    priorities,
    sourceRows,
    priorityRows,
    priorityGroups,
    sortedGroups,
    sortedRows,
    groupStarts,
    selectedCounts,
    groupEnds,
    prioritySortNodes,
    groupSortNodes,
    quotaScanNodes
  };
}

export function getTrainingSamplesNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterTrainingSamplesProps,
  shape: TrainingSamplesShape
): GPUCommandNode<Parameters>[] {
  const {output, featureBands, labelBand, blockIds, blockFolds, parameters, classCount, foldCount} =
    props;
  const {cellCount, groupCount, patchWidth, patchCellCount} = shape;
  const {width, height} = props.grid;
  const patchRadius = props.patchRadius ?? 0;
  const capacity = output.ids.length;
  const operation = RASTER_TRAINING_SAMPLES_OPERATION;
  const prefix = `${id}-internal`;
  const kernel = (
    variant: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => createWGSLKernelNode(graph, {...options, id: `${prefix}-${variant}`, operation, variant});

  const {
    invalidFeatures,
    sourceGroups,
    priorities,
    sourceRows,
    priorityRows,
    priorityGroups,
    sortedGroups,
    sortedRows,
    groupStarts,
    selectedCounts,
    groupEnds,
    prioritySortNodes,
    groupSortNodes,
    quotaScanNodes
  } = declareTrainingSampleScratch(graph, id, shape);

  const missing = `${MISSING_TRAINING_SAMPLE_ID}u`;
  const footprintWGSL = /* wgsl */ `
const GRID_WIDTH: u32 = ${width}u;
const PATCH_RADIUS: u32 = ${patchRadius}u;
const PATCH_WIDTH: u32 = ${patchWidth}u;
const PATCH_CELL_COUNT: u32 = ${patchCellCount}u;
fn getFootprintCell(center: u32, patchCell: u32) -> u32 {
  let firstCell = center - PATCH_RADIUS * GRID_WIDTH - PATCH_RADIUS;
  return firstCell + (patchCell / PATCH_WIDTH) * GRID_WIDTH + patchCell % PATCH_WIDTH;
}
`;

  return [
    // One pass per band combines validity without increasing the per-stage binding count or
    // repeating the band reads for every overlapping footprint. The first pass resets on replay.
    ...featureBands.map((band, bandIndex) =>
      kernel(`feature-validity-${bandIndex}`, {
        invocationCount: cellCount,
        bindings: [
          wordBinding('bandValues', band.storage.values),
          ...(band.validity ? [wordBinding('bandValidity', band.validity)] : []),
          wordBinding('invalidFeatures', invalidFeatures, 'read_write')
        ],
        declarations: IS_FINITE_VALUE_BITS_WGSL,
        body: /* wgsl */ `
let invalid = !isFiniteValueBits(bandValues[bandValuesOffset + index])${band.validity ? ' || bandValidity[bandValidityOffset + index] == 0u' : ''};
${
  bandIndex === 0
    ? 'invalidFeatures[invalidFeaturesOffset + index] = u32(invalid);'
    : 'if (invalid) { invalidFeatures[invalidFeaturesOffset + index] = 1u; }'
}`
      })
    ),
    kernel('eligible-groups', {
      invocationCount: cellCount,
      bindings: [
        wordBinding('labelValues', labelBand.storage.values),
        ...(labelBand.validity ? [wordBinding('labelValidity', labelBand.validity)] : []),
        wordBinding('blocks', blockIds),
        wordBinding('blockFolds', blockFolds),
        wordBinding('invalidFeatures', invalidFeatures),
        wordBinding('sourceGroups', sourceGroups, 'read_write')
      ],
      declarations: footprintWGSL,
      body: /* wgsl */ `
sourceGroups[sourceGroupsOffset + index] = ${groupCount}u;
let label = labelValues[labelValuesOffset + index];
if (label >= ${classCount}u${labelBand.validity ? ' || labelValidity[labelValidityOffset + index] == 0u' : ''}) {
  return;
}
let blockId = blocks[blocksOffset + index];
if (blockId >= ${blockFolds.length}u) {
  return;
}
let foldId = blockFolds[blockFoldsOffset + blockId];
if (foldId >= ${foldCount}u) {
  return;
}
let row = index / GRID_WIDTH;
let column = index % GRID_WIDTH;
if (row < PATCH_RADIUS || row + PATCH_RADIUS >= ${height}u ||
    column < PATCH_RADIUS || column + PATCH_RADIUS >= GRID_WIDTH) {
  return;
}
// contract-allow: single-invocation Construction caps patchRadius at 7 (225 footprint cells).
for (var patchCell = 0u; patchCell < PATCH_CELL_COUNT; patchCell++) {
  let cell = getFootprintCell(index, patchCell);
  if (blocks[blocksOffset + cell] != blockId || invalidFeatures[invalidFeaturesOffset + cell] != 0u) {
    return;
  }
}
sourceGroups[sourceGroupsOffset + index] = foldId * ${classCount}u + label;`
    }),
    kernel('counter-priorities', {
      invocationCount: cellCount,
      bindings: [
        wordBinding('parameters', parameters),
        wordBinding('priorities', priorities, 'read_write'),
        wordBinding('sourceRows', sourceRows, 'read_write')
      ],
      declarations: COUNTER_RANDOM_STREAM_WGSL,
      body: /* wgsl */ `
let seed = parameters[parametersOffset + ${TRAINING_SAMPLE_PARAMETER_WORDS.seed}u];
let scenario = parameters[parametersOffset + ${TRAINING_SAMPLE_PARAMETER_WORDS.scenario}u];
priorities[prioritiesOffset + index] =
  counterRandomUint32(CounterRandomKey(seed, scenario, index, 0u, 0u));
sourceRows[sourceRowsOffset + index] = index;`
    }),
    ...prioritySortNodes,
    kernel('permute-groups', {
      invocationCount: cellCount,
      bindings: [
        wordBinding('sourceGroups', sourceGroups),
        wordBinding('priorityRows', priorityRows),
        wordBinding('priorityGroups', priorityGroups, 'read_write')
      ],
      body: /* wgsl */ `
let sourceRow = priorityRows[priorityRowsOffset + index];
priorityGroups[priorityGroupsOffset + index] = sourceGroups[sourceGroupsOffset + sourceRow];`
    }),
    // Both sorts are stable. The second groups fold/class while retaining priority and the
    // original source-index tie order inside each group. The excluded key is groupCount.
    ...groupSortNodes,
    createSortedSegmentOffsetsNode(graph, {
      id: `${prefix}-group-starts`,
      operation,
      segmentCount: groupCount,
      sortedKeys: sortedGroups,
      segmentOffsets: groupStarts
    }),
    kernel('apply-quotas', {
      invocationCount: groupCount,
      bindings: [
        wordBinding('groupStarts', groupStarts),
        wordBinding('parameters', parameters),
        wordBinding('classCounts', output.classCounts, 'read_write'),
        wordBinding('selectedCounts', selectedCounts, 'read_write')
      ],
      body: /* wgsl */ `
let eligible = groupStarts[groupStartsOffset + index + 1u] - groupStarts[groupStartsOffset + index];
let quota = parameters[parametersOffset + ${TRAINING_SAMPLE_PARAMETER_WORDS.samplesPerClass}u];
classCounts[classCountsOffset + index] = eligible;
selectedCounts[selectedCountsOffset + index] = min(eligible, quota);`
    }),
    ...quotaScanNodes,
    kernel('publish-status', {
      invocationCount: 1,
      bindings: [
        wordBinding('groupEnds', groupEnds),
        wordBinding('writtenCount', output.status.count, 'read_write'),
        wordBinding('requiredCount', output.status.requiredCount, 'read_write'),
        wordBinding('overflow', output.status.overflow, 'read_write'),
        wordBinding('complete', output.status.complete, 'read_write')
      ],
      body: /* wgsl */ `
let total = groupEnds[groupEndsOffset + ${groupCount - 1}u];
writtenCount[writtenCountOffset] = min(total, ${capacity}u);
requiredCount[requiredCountOffset] = total;
overflow[overflowOffset] = u32(total > ${capacity}u);
complete[completeOffset] = u32(total <= ${capacity}u);`
    }),
    kernel('gather-rows', {
      invocationCount: capacity,
      bindings: [
        wordBinding('groupEnds', groupEnds),
        wordBinding('groupStarts', groupStarts),
        wordBinding('sortedRows', sortedRows),
        wordBinding('outputRows', output.ids, 'read_write'),
        wordBinding('outputLabels', output.labels, 'read_write'),
        wordBinding('outputFolds', output.foldIds, 'read_write'),
        wordBinding('outputValidity', output.validity, 'read_write')
      ],
      declarations: getBinarySearchWGSL('groupEnds'),
      body: /* wgsl */ `
if (index >= groupEnds[groupEndsOffset + ${groupCount - 1}u]) {
  outputRows[outputRowsOffset + index] = ${missing};
  outputLabels[outputLabelsOffset + index] = ${missing};
  outputFolds[outputFoldsOffset + index] = ${missing};
  outputValidity[outputValidityOffset + index] = 0u;
  return;
}
// Find the first exclusive end strictly above this slot, skipping every empty group.
let groupIndex = upperBoundGroupEnds(0u, ${groupCount}u, index);
var previousEnd = 0u;
if (groupIndex > 0u) {
  previousEnd = groupEnds[groupEndsOffset + groupIndex - 1u];
}
let sortedIndex = groupStarts[groupStartsOffset + groupIndex] + (index - previousEnd);
outputRows[outputRowsOffset + index] = sortedRows[sortedRowsOffset + sortedIndex];
outputLabels[outputLabelsOffset + index] = groupIndex % ${classCount}u;
outputFolds[outputFoldsOffset + index] = groupIndex / ${classCount}u;
outputValidity[outputValidityOffset + index] = 1u;`
    }),
    kernel('gather-blocks', {
      invocationCount: capacity,
      bindings: [
        wordBinding('outputRows', output.ids),
        wordBinding('blocks', blockIds),
        wordBinding('outputBlocks', output.blockIds, 'read_write')
      ],
      body: /* wgsl */ `
let sourceRow = outputRows[outputRowsOffset + index];
var blockId = ${missing};
if (sourceRow != ${missing}) {
  blockId = blocks[blocksOffset + sourceRow];
}
outputBlocks[outputBlocksOffset + index] = blockId;`
    }),
    ...featureBands.map((band, bandIndex) =>
      kernel(`gather-feature-${bandIndex}`, {
        invocationCount: capacity * patchCellCount,
        bindings: [
          wordBinding('outputRows', output.ids),
          wordBinding('bandValues', band.storage.values),
          wordBinding('outputFeatures', output.features, 'read_write')
        ],
        declarations: footprintWGSL,
        body: /* wgsl */ `
let sourceRow = outputRows[outputRowsOffset + index / PATCH_CELL_COUNT];
var featureWord = 0u;
if (sourceRow != ${missing}) {
  let cell = getFootprintCell(sourceRow, index % PATCH_CELL_COUNT);
  featureWord = bandValues[bandValuesOffset + cell];
}
outputFeatures[outputFeaturesOffset + index * ${featureBands.length}u + ${bandIndex}u] = featureWord;`
      })
    )
  ];
}
