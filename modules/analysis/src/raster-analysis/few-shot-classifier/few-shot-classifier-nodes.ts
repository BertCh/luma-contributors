// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {GPUSimilaritySearch} from '@luma.gl/graph/gpu-vector-search';
import {fp64arithmetic} from '@luma.gl/shaders';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createRasterEmbeddingMatrix} from '../raster-embeddings/raster-embedding-common';
import {RASTER_EMBEDDING_TRAINING_TILE_SIZE} from '../raster-embeddings/gpu-raster-embedding-knn-classifier';
import {rasterBinding} from '../remote-sensing/raster-kernel-utils';
import {
  FEW_SHOT_COMMIT_BODY,
  FEW_SHOT_COMMIT_DECLARATIONS,
  FEW_SHOT_DELTA_BODY,
  FEW_SHOT_DELTA_DECLARATIONS,
  FEW_SHOT_MAP_DECLARATIONS,
  FEW_SHOT_PROTOTYPE_BODY,
  FEW_SHOT_PROTOTYPE_DECLARATIONS,
  FEW_SHOT_TEMPERATURE_WGSL,
  getFewShotClassificationBody,
  getFewShotClassificationDeclarations,
  getFewShotMapBody
} from './few-shot-classifier-kernels';
import {
  FEW_SHOT_INVALID_COUNT_WORD,
  type getFewShotStateLayout
} from './few-shot-classifier-parameters';
import type {GPUEmbeddingFewShotClassifierProps} from './gpu-embedding-few-shot-classifier';

const OPERATION = 'GPUEmbeddingFewShotClassifier';
const RESET_WORKGROUP_SIZE = 64;

export function getFewShotClassifierNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUEmbeddingFewShotClassifierProps,
  pixelCount: number,
  layout: ReturnType<typeof getFewShotStateLayout>,
  inverseAffine: Float32Array
): GPUCommandNode<Parameters>[] {
  const {dimensions, classCount, labelCapacity, editCapacity, vectors, mask, state, output} = props;
  const useNeighbors = props.method === 'knn';
  const matchCount = props.neighborCount ?? classCount;
  const parameterBinding = rasterBinding('parameters', props.parameters);
  // Read, cache and decode embedding words by bits, preserving finite subnormal components.
  const vectorBinding = {...rasterBinding('vectors', vectors), type: 'u32'} as const;
  const editBinding = rasterBinding('edits', props.edits);
  const stateWords = state.words;
  const memoryClasses = state.memoryClasses;
  const memoryVectors = state.memoryVectors;
  const mappedPixels = createTransientView(graph, `${id}-mapped-pixels`, 'uint32', editCapacity);
  const changes = createTransientView(graph, `${id}-changes`, 'uint32', editCapacity * 4);
  const affine = createSpatialStatisticsParameterNodes(graph, `${id}-affine`, inverseAffine);
  const resetGate = createWGSLDispatchGate(graph, {
    id: `${id}-reset-dispatch`,
    operation: OPERATION,
    shapes: [[layout.wordCount, RESET_WORKGROUP_SIZE]]
  });
  const nodes: GPUCommandNode<Parameters>[] = [
    ...affine.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-select-reset`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [parameterBinding, resetGate.binding],
      body: /* wgsl */ `
if (parameters[parametersOffset + 2u] != 0u) {
  ${resetGate.armWGSL}
} else {
  ${resetGate.disarmWGSL}
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-reset`,
      operation: OPERATION,
      invocationCount: layout.wordCount,
      workgroupSize: RESET_WORKGROUP_SIZE,
      ...resetGate.getGate(0),
      bindings: [
        rasterBinding('stateWords', stateWords, true),
        rasterBinding('memoryClasses', memoryClasses, true)
      ],
      declarations: 'override LABEL_CAPACITY: u32;',
      constants: {LABEL_CAPACITY: labelCapacity},
      body: /* wgsl */ `
stateWords[stateWordsOffset + index] = 0u;
if (index < LABEL_CAPACITY) { memoryClasses[memoryClassesOffset + index] = 0u; }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-map-edits`,
      operation: OPERATION,
      invocationCount: editCapacity,
      bindings: [
        parameterBinding,
        rasterBinding('affine', affine.parameters),
        rasterBinding('positions', props.positions),
        editBinding,
        vectorBinding,
        ...(mask ? [rasterBinding('mask', mask)] : []),
        rasterBinding('mappedPixels', mappedPixels, true)
      ],
      declarations: FEW_SHOT_MAP_DECLARATIONS,
      modules: [fp64arithmetic],
      constants: {
        EDIT_CAPACITY: editCapacity,
        WIDTH: props.grid.width,
        HEIGHT: props.grid.height,
        DIMENSIONS: dimensions,
        PIXEL_CENTER_SHIFT: props.grid.pixelInterpretation === 'point' ? 0.5 : 0
      },
      body: getFewShotMapBody(mask !== undefined)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-commit-edits`,
      operation: OPERATION,
      // contract-allow: single-invocation commits at most 32 edits in caller order.
      invocationCount: 1,
      bindings: [
        parameterBinding,
        editBinding,
        rasterBinding('mappedPixels', mappedPixels),
        rasterBinding('stateWords', stateWords, true),
        rasterBinding('memoryClasses', memoryClasses, true),
        rasterBinding('changes', changes, true)
      ],
      declarations: FEW_SHOT_COMMIT_DECLARATIONS,
      constants: {
        EDIT_CAPACITY: editCapacity,
        LABEL_CAPACITY: labelCapacity,
        CLASS_COUNT: classCount,
        SLOT_PIXELS_BASE: layout.slotPixelsBase,
        PIXEL_OCCUPANCY_BASE: layout.pixelOccupancyBase
      },
      body: FEW_SHOT_COMMIT_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-apply-deltas`,
      operation: OPERATION,
      invocationCount: dimensions,
      bindings: [
        parameterBinding,
        editBinding,
        vectorBinding,
        rasterBinding('changes', changes),
        rasterBinding('stateWords', stateWords, true),
        {...rasterBinding('memoryVectors', memoryVectors, true), type: 'u32'}
      ],
      declarations: FEW_SHOT_DELTA_DECLARATIONS,
      constants: {EDIT_CAPACITY: editCapacity, DIMENSIONS: dimensions, SUMS_BASE: layout.sumsBase},
      body: FEW_SHOT_DELTA_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-prototypes`,
      operation: OPERATION,
      invocationCount: classCount * dimensions,
      bindings: [
        rasterBinding('stateWords', stateWords),
        {...rasterBinding('prototypes', output.prototypes, true), type: 'u32'},
        rasterBinding('classCounts', output.classCounts, true)
      ],
      declarations: FEW_SHOT_PROTOTYPE_DECLARATIONS,
      constants: {DIMENSIONS: dimensions, SUMS_BASE: layout.sumsBase},
      body: FEW_SHOT_PROTOTYPE_BODY
    })
  ];

  const matchIds = createTransientView(graph, `${id}-match-ids`, 'uint32', pixelCount * matchCount);
  const matchScores = createTransientView(
    graph,
    `${id}-match-scores`,
    'float32',
    pixelCount * matchCount
  );
  const resultCounts = createTransientView(graph, `${id}-match-counts`, 'uint32', pixelCount);
  const search = new GPUSimilaritySearch({
    id: `${id}-similarity`,
    dataset: useNeighbors
      ? createRasterEmbeddingMatrix(memoryVectors, labelCapacity, dimensions, memoryClasses)
      : createRasterEmbeddingMatrix(output.prototypes, classCount, dimensions, output.classCounts),
    queries: createRasterEmbeddingMatrix(vectors, pixelCount, dimensions, mask),
    outputIds: matchIds,
    outputScores: matchScores,
    resultCounts,
    k: matchCount,
    metric: 'cosine',
    tileSize: RASTER_EMBEDDING_TRAINING_TILE_SIZE
  });
  nodes.push(
    ...captureGraphCommandNodes(graph, () => search.addToGraph(graph)),
    createWGSLKernelNode(graph, {
      id: `${id}-classify`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        parameterBinding,
        rasterBinding('matchIds', matchIds),
        rasterBinding('matchScores', matchScores),
        ...(useNeighbors ? [rasterBinding('memoryClasses', memoryClasses)] : []),
        rasterBinding('labels', output.labels, true),
        rasterBinding('probabilities', output.probabilities, true),
        rasterBinding('margin', output.margin, true),
        rasterBinding('validity', output.validity, true)
      ],
      declarations: getFewShotClassificationDeclarations(classCount),
      constants: {MATCH_COUNT: matchCount},
      body: getFewShotClassificationBody(classCount, useNeighbors)
    })
  );

  const keys = createTransientView(graph, `${id}-margin-keys`, 'uint32', pixelCount);
  const pixelRows = createTransientView(graph, `${id}-pixel-rows`, 'uint32', pixelCount);
  const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', pixelCount);
  const sortedRows = createTransientView(graph, `${id}-sorted-rows`, 'uint32', pixelCount);
  const suggestions = output.suggestions;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-rank-keys`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        rasterBinding('stateWords', stateWords),
        rasterBinding('margin', output.margin),
        rasterBinding('validity', output.validity),
        rasterBinding('keys', keys, true),
        rasterBinding('pixelRows', pixelRows, true)
      ],
      declarations: 'override PIXEL_OCCUPANCY_BASE: u32;',
      constants: {PIXEL_OCCUPANCY_BASE: layout.pixelOccupancyBase},
      body: /* wgsl */ `
var key = 0xffffffffu;
if (validity[validityOffset + index] != 0u && stateWords[stateWordsOffset + PIXEL_OCCUPANCY_BASE + index] == 0u) {
  let value = margin[marginOffset + index];
  key = select(0u, bitcast<u32>(value), value > 0.0);
}
keys[keysOffset + index] = key;
pixelRows[pixelRowsOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-sort-uncertainty`,
      keys,
      values: pixelRows,
      outputKeys: sortedKeys,
      outputValues: sortedRows
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-suggestions`,
      operation: OPERATION,
      invocationCount: suggestions.ids.length,
      bindings: [
        rasterBinding('sortedKeys', sortedKeys),
        rasterBinding('sortedRows', sortedRows),
        rasterBinding('suggestionIds', suggestions.ids, true),
        rasterBinding('suggestionCount', suggestions.status.count, true),
        rasterBinding('requiredCount', suggestions.status.requiredCount, true),
        rasterBinding('overflow', suggestions.status.overflow, true)
      ],
      declarations: `override PIXEL_COUNT: u32;
override SUGGESTION_CAPACITY: u32;
${getBinarySearchWGSL('sortedKeys')}`,
      constants: {PIXEL_COUNT: pixelCount, SUGGESTION_CAPACITY: suggestions.ids.length},
      body: /* wgsl */ `
let eligible = sortedKeys[sortedKeysOffset + index] != 0xffffffffu;
suggestionIds[suggestionIdsOffset + index] = select(0xffffffffu, sortedRows[sortedRowsOffset + index], eligible);
if (index == 0u) {
  let available = lowerBoundSortedKeys(0u, PIXEL_COUNT, 0xffffffffu);
  suggestionCount[suggestionCountOffset] = min(available, SUGGESTION_CAPACITY);
  requiredCount[requiredCountOffset] = available;
  overflow[overflowOffset] = u32(available > SUGGESTION_CAPACITY);
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        parameterBinding,
        rasterBinding('stateWords', stateWords),
        rasterBinding('suggestionOverflow', suggestions.status.overflow),
        rasterBinding('invalidCount', output.status.invalidCount, true),
        rasterBinding('candidateOverflow', output.status.candidateOverflow, true),
        rasterBinding('complete', output.status.complete, true)
      ],
      declarations: `override EDIT_CAPACITY: u32;
${FEW_SHOT_TEMPERATURE_WGSL}`,
      constants: {EDIT_CAPACITY: editCapacity},
      body: /* wgsl */ `
let rejected = stateWords[stateWordsOffset + ${FEW_SHOT_INVALID_COUNT_WORD}u];
let lost = parameters[parametersOffset + 1u] > EDIT_CAPACITY;
let suggestionsLost = suggestionOverflow[suggestionOverflowOffset] != 0u;
invalidCount[invalidCountOffset] = rejected;
candidateOverflow[candidateOverflowOffset] = u32(lost);
complete[completeOffset] = u32(rejected == 0u && !lost && !suggestionsLost &&
  validTemperature(parameters[parametersOffset]));`
    })
  );
  return nodes;
}
