// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import type {RecipeBuilder} from '../../analysis-core/graph-support/recipe-builder';
import {DEDUPLICATION_BACKGROUND} from '../instance-deduplication/instance-deduplication-layout';
import {INSTANCE_SEGMENTATION_MASK_THRESHOLD_WORD} from './instance-segmentation-parameters';
import type {
  GPUInstanceSegmentationDetections,
  GPUInstanceSegmentationOutput
} from './instance-segmentation-recipe';

const OPERATION = 'GPUInstanceSegmentation';
const BACKGROUND = `${DEDUPLICATION_BACKGROUND}u`;
const USABLE_MASK_THRESHOLD_WGSL = /* wgsl */ `
fn usableMaskThreshold(bits: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u && magnitude < 0x7f800000u);
}
`;

type UintView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;
type DetectorStatus = GPUInstanceSegmentationDetections['status'];

export function fillInstanceSegmentationView<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  view: UintView,
  value: string
): void {
  builder.addGlue(
    id,
    createFillNode(builder.graph, {id, operation: OPERATION, view, type: 'u32', value})
  );
}

export function addInstanceDetectorBox<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  boxes: GraphDataView<'float32x4'>,
  detectorRow: number,
  count: UintView | undefined,
  box: FloatView
): void {
  builder.addGlue(
    id,
    createWGSLKernelNode(builder.graph, {
      id,
      operation: OPERATION,
      invocationCount: 4,
      bindings: [
        binding('boxes', boxes),
        ...(count ? [binding('detectorCount', count)] : []),
        binding('box', box, 'read_write')
      ],
      body: /* wgsl */ `
var coordinate = 0.0;
${count ? `if (${detectorRow}u < detectorCount[detectorCountOffset]) {` : ''}
  coordinate = boxes[boxesOffset + ${4 * detectorRow}u + index];
${count ? '}' : ''}
box[boxOffset + index] = coordinate;`
    })
  );
}

export function addInstanceTileInputCertificate<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  encoded: UintView,
  inputComplete: UintView,
  detectorCapacity: number,
  detectorStatus: DetectorStatus
): void {
  const {count, requiredCount, complete, overflow, candidateOverflow} = detectorStatus ?? {};
  const liveCount = count ? 'detectorCount[detectorCountOffset]' : `${detectorCapacity}u`;
  builder.addGlue(
    id,
    createWGSLKernelNode(builder.graph, {
      id,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('encoded', encoded),
        ...(count ? [binding('detectorCount', count)] : []),
        ...(requiredCount ? [binding('detectorRequiredCount', requiredCount)] : []),
        ...(complete ? [binding('detectorComplete', complete)] : []),
        ...(overflow ? [binding('detectorOverflow', overflow)] : []),
        ...(candidateOverflow ? [binding('detectorCandidateOverflow', candidateOverflow)] : []),
        binding('inputComplete', inputComplete, 'read_write')
      ],
      body: /* wgsl */ `
let accepted = encoded[encodedOffset] == 1u
  ${count ? `&& ${liveCount} <= ${detectorCapacity}u` : ''}
  ${requiredCount ? `&& detectorRequiredCount[detectorRequiredCountOffset] == ${liveCount}` : ''}
  ${complete ? '&& detectorComplete[detectorCompleteOffset] == 1u' : ''}
  ${overflow ? '&& detectorOverflow[detectorOverflowOffset] == 0u' : ''}
  ${candidateOverflow ? '&& detectorCandidateOverflow[detectorCandidateOverflowOffset] == 0u' : ''};
inputComplete[inputCompleteOffset] &= u32(accepted);`
    })
  );
}

export function addInstancePromptMask<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  props: {
    firstPrompt: number;
    localPrompt: number;
    detectorRow?: number;
    detectorCount?: UintView;
    decoded: UintView;
    logits: FloatView;
    score: FloatView;
    promptScores: FloatView;
    labels: UintView;
    coverage: UintView;
    parameters: FloatView;
    invalidCount: UintView;
  }
): void {
  const {
    firstPrompt,
    localPrompt,
    detectorRow,
    detectorCount,
    decoded,
    logits,
    score,
    promptScores,
    labels,
    coverage,
    parameters,
    invalidCount
  } = props;
  const prompt = firstPrompt + localPrompt;
  builder.addGlue(id, [
    createWGSLKernelNode(builder.graph, {
      id: `${id}-score`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('decoded', decoded),
        binding('score', score),
        ...(detectorCount ? [binding('detectorCount', detectorCount)] : []),
        binding('promptScores', promptScores, 'read_write'),
        binding('invalidCount', invalidCount, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL + GET_NAN_WGSL,
      body: /* wgsl */ `
let isActive = ${detectorCount ? `${detectorRow}u < detectorCount[detectorCountOffset]` : 'true'};
let value = score[scoreOffset];
let accepted = decoded[decodedOffset] == 1u && isFiniteValue(value);
promptScores[promptScoresOffset + ${prompt}u] =
  select(getNaN(), value, isActive && accepted);
invalidCount[invalidCountOffset] += u32(isActive && !accepted);`
    }),
    createWGSLKernelNode(builder.graph, {
      id: `${id}-paint`,
      operation: OPERATION,
      invocationCount: labels.length,
      bindings: [
        binding('logits', logits),
        binding('promptScores', promptScores),
        {...binding('parameters', parameters), type: 'u32'},
        binding('labels', labels, 'read_write'),
        binding('coverage', coverage, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL + USABLE_MASK_THRESHOLD_WGSL,
      body: /* wgsl */ `
let value = promptScores[promptScoresOffset + ${prompt}u];
let threshold = parameters[parametersOffset + ${INSTANCE_SEGMENTATION_MASK_THRESHOLD_WORD}u];
if (!isFiniteValue(value) || !usableMaskThreshold(threshold) ||
    !(logits[logitsOffset + index] > bitcast<f32>(threshold))) { return; }
coverage[coverageOffset + index] |= 1u << ${localPrompt}u;
let previous = labels[labelsOffset + index];
if (previous != ${BACKGROUND}) {
  // Earlier (smaller) prompt indices win ties.
  if (value <= promptScores[promptScoresOffset + ${firstPrompt}u + previous]) { return; }
}
labels[labelsOffset + index] = ${localPrompt}u;`
    })
  ]);
}

export function addInstanceLabelingStatus<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  parameters: FloatView,
  inputComplete: UintView,
  status: GPUInstanceSegmentationOutput['status']['labeling']
): void {
  builder.addGlue(
    id,
    createWGSLKernelNode(builder.graph, {
      id,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        {...binding('parameters', parameters), type: 'u32'},
        binding('inputComplete', inputComplete),
        binding('invalidCount', status.invalidCount),
        binding('complete', status.complete, 'read_write')
      ],
      declarations: USABLE_MASK_THRESHOLD_WGSL,
      body: /* wgsl */ `
let threshold = parameters[parametersOffset + ${INSTANCE_SEGMENTATION_MASK_THRESHOLD_WORD}u];
complete[completeOffset] = u32(usableMaskThreshold(threshold) &&
  inputComplete[inputCompleteOffset] == 1u && invalidCount[invalidCountOffset] == 0u);`
    })
  );
}

export function addInstanceComponentScores<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  deduplicatedIds: UintView,
  mergedArea: UintView,
  promptScores: FloatView,
  componentKeys: UintView,
  componentScores: FloatView
): void {
  fillInstanceSegmentationView(builder, `${id}-clear-scores`, componentKeys, '0u');
  builder.addGlue(id, [
    createWGSLKernelNode(builder.graph, {
      id,
      operation: OPERATION,
      invocationCount: promptScores.length,
      bindings: [
        binding('deduplicatedIds', deduplicatedIds),
        binding('promptScores', promptScores),
        binding('mergedArea', mergedArea),
        binding('componentKeys', componentKeys, 'atomic')
      ],
      declarations: GET_ORDERED_KEY_WGSL,
      body: /* wgsl */ `
// Edges require a positive observed intersection. An empty prompt remains a singleton.
if (mergedArea[mergedAreaOffset + index] == 0u) { return; }
let root = deduplicatedIds[deduplicatedIdsOffset + index];
let value = promptScores[promptScoresOffset + index];
atomicMax(&componentKeys[componentKeysOffset + root], getOrderedKey(value));`
    }),
    createWGSLKernelNode(builder.graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: promptScores.length,
      bindings: [
        binding('componentKeys', componentKeys),
        binding('componentScores', componentScores, 'read_write')
      ],
      declarations: DECODE_ORDERED_KEY_WGSL + GET_NAN_WGSL,
      body: /* wgsl */ `
let key = componentKeys[componentKeysOffset + index];
if (key == 0u) {
  componentScores[componentScoresOffset + index] = getNaN();
  return;
}
componentScores[componentScoresOffset + index] = decodeOrderedKey(key);`
    })
  ]);
}

export function addInstanceMosaicTile<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  tile: {width: number; columnOffset: number; rowOffset: number; firstPrompt: number},
  gridWidth: number,
  tileLabels: UintView,
  deduplicatedIds: UintView,
  componentScores: FloatView,
  labels: UintView
): void {
  const {width, columnOffset, rowOffset, firstPrompt} = tile;
  builder.addGlue(
    id,
    createWGSLKernelNode(builder.graph, {
      id,
      operation: OPERATION,
      invocationCount: tileLabels.length,
      bindings: [
        binding('tileLabels', tileLabels),
        binding('deduplicatedIds', deduplicatedIds),
        binding('componentScores', componentScores),
        binding('labels', labels, 'read_write')
      ],
      body: /* wgsl */ `
let localLabel = tileLabels[tileLabelsOffset + index];
if (localLabel == ${BACKGROUND}) { return; }
let root = deduplicatedIds[deduplicatedIdsOffset + ${firstPrompt}u + localLabel];
let column = ${columnOffset}u + index % ${width}u;
let row = ${rowOffset}u + index / ${width}u;
let destination = labelsOffset + row * ${gridWidth}u + column;
let previous = labels[destination];
if (previous != ${BACKGROUND}) {
  let score = componentScores[componentScoresOffset + root];
  let previousScore = componentScores[componentScoresOffset + previous];
  if (score < previousScore || (score == previousScore && root >= previous)) { return; }
}
labels[destination] = root;`
    })
  );
}

export function addInstancePromptOverlap<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  tile: {
    width: number;
    columnOffset: number;
    rowOffset: number;
    firstPrompt: number;
    promptCount: number;
  },
  gridWidth: number,
  coverage: UintView,
  mergedArea: UintView,
  labels: UintView,
  promptOverlaps: UintView
): void {
  const {width, columnOffset, rowOffset, firstPrompt, promptCount} = tile;
  builder.addGlue(
    id,
    createWGSLKernelNode(builder.graph, {
      id,
      operation: OPERATION,
      invocationCount: coverage.length * promptCount,
      bindings: [
        binding('coverage', coverage),
        binding('mergedArea', mergedArea),
        binding('labels', labels),
        binding('promptOverlaps', promptOverlaps, 'atomic')
      ],
      body: /* wgsl */ `
let localPrompt = index % ${promptCount}u;
let prompt = ${firstPrompt}u + localPrompt;
let cell = index / ${promptCount}u;
if (mergedArea[mergedAreaOffset + prompt] != 0u ||
    (coverage[coverageOffset + cell] & (1u << localPrompt)) == 0u) { return; }
let column = ${columnOffset}u + cell % ${width}u;
let row = ${rowOffset}u + cell / ${width}u;
let root = labels[labelsOffset + row * ${gridWidth}u + column];
if (root != ${BACKGROUND}) {
  atomicAdd(&promptOverlaps[promptOverlapsOffset + prompt * ${mergedArea.length}u + root], 1u);
}`
    })
  );
}

export function addInstanceLineage<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  deduplicatedIds: UintView,
  mergedArea: UintView,
  promptScores: FloatView,
  promptOverlaps: UintView,
  lineage: GPUInstanceSegmentationOutput['lineage']
): void {
  const promptCount = promptScores.length;
  builder.addGlue(
    id,
    createWGSLKernelNode(builder.graph, {
      id,
      operation: OPERATION,
      invocationCount: promptCount,
      bindings: [
        binding('deduplicatedIds', deduplicatedIds),
        binding('mergedArea', mergedArea),
        binding('promptScores', promptScores),
        binding('promptOverlaps', promptOverlaps),
        binding('instanceIds', lineage.instanceIds, 'read_write'),
        binding('scores', lineage.scores, 'read_write'),
        binding('validity', lineage.validity, 'read_write'),
        binding('ownership', lineage.ownership, 'read_write')
      ],
      body: /* wgsl */ `
let ownsCells = mergedArea[mergedAreaOffset + index] != 0u;
var root = ${BACKGROUND};
if (ownsCells) {
  root = deduplicatedIds[deduplicatedIdsOffset + index];
} else {
  var largestOverlap = 0u;
  // At most eight root candidates. Ascending IDs break ties.
  for (var candidate = 0u; candidate < ${promptCount}u; candidate++) {
    let overlap = promptOverlaps[promptOverlapsOffset + index * ${promptCount}u + candidate];
    if (overlap > largestOverlap) {
      largestOverlap = overlap;
      root = candidate;
    }
  }
}
instanceIds[instanceIdsOffset + index] = root;
scores[scoresOffset + index] = promptScores[promptScoresOffset + index];
validity[validityOffset + index] = u32(root != ${BACKGROUND});
ownership[ownershipOffset + index] = u32(ownsCells);`
    })
  );
}

export function addInstancePolygonPublication<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  componentScores: FloatView,
  output: GPUInstanceSegmentationOutput
): void {
  const {polygons, status} = output;
  const polygonCapacity = polygons.polygonOffsets.length - 1;
  if (polygonCapacity > 0) {
    builder.addGlue(
      `${id}-scores`,
      createWGSLKernelNode(builder.graph, {
        id: `${id}-scores`,
        operation: OPERATION,
        invocationCount: polygonCapacity,
        bindings: [
          binding('componentScores', componentScores),
          binding('polygonCount', polygons.status.count),
          binding('classes', polygons.polygonClassValue),
          binding('scores', polygons.scores, 'read_write')
        ],
        body: /* wgsl */ `
if (index >= polygonCount[polygonCountOffset]) { return; }
let root = classes[classesOffset + index];
scores[scoresOffset + index] = componentScores[componentScoresOffset + root];`
      })
    );
  }
  builder.addGlue(
    id,
    createWGSLKernelNode(builder.graph, {
      id,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('labelComplete', status.labeling.complete),
        binding('deduplicationComplete', status.deduplication.complete),
        binding('polygonComplete', polygons.status.complete),
        binding('complete', status.complete, 'read_write')
      ],
      body: /* wgsl */ `
complete[completeOffset] = u32(labelComplete[labelCompleteOffset] == 1u &&
  deduplicationComplete[deduplicationCompleteOffset] == 1u &&
  polygonComplete[polygonCompleteOffset] == 1u);`
    })
  );
}
