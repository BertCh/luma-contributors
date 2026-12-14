// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {MAXIMUM_RASTER_EMBEDDING_NEIGHBOR_COUNT} from '../raster-embeddings/gpu-raster-embedding-knn-classifier';
import {
  FEW_SHOT_CLASSIFIER_ID,
  getFewShotInverseAffine,
  getFewShotStateLayout,
  GPU_EMBEDDING_FEW_SHOT_MAXIMUM_EDIT_CAPACITY,
  GPU_EMBEDDING_FEW_SHOT_MAXIMUM_PIXEL_COUNT,
  GPU_EMBEDDING_FEW_SHOT_MAXIMUM_SEARCH_COMPONENT_COUNT,
  GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH
} from './few-shot-classifier-parameters';
import {getFewShotClassifierNodes} from './few-shot-classifier-nodes';

// One packed radix sort, with at most 2^20 keys, and a tiled cosine search over at most 1024 rows.
const SORT_NODE_ALLOWANCE = 128;
const SEARCH_NODE_ALLOWANCE = 32;
const LOCAL_NODE_COUNT = 11;

const STATUS_FIELDS = ['invalidCount', 'candidateOverflow', 'complete'] as const;
const SUGGESTION_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;

/** Caller-owned storage that persists across encodes. Initialize it with a reset submission. */
export type GPUEmbeddingFewShotClassifierState = {
  /** Opaque uint32 storage sized by getGPUEmbeddingFewShotClassifierStateWordCount. */
  words: GraphDataView<'uint32'>;
  /** Opaque float32 memory of length labelCapacity * dimensions. */
  memoryVectors: GraphDataView<'float32'>;
  /** Opaque uint32 memory of length labelCapacity. */
  memoryClasses: GraphDataView<'uint32'>;
};

/** Per-submission edit and classification status. */
export type GPUEmbeddingFewShotClassifierStatus = Required<
  GPUCandidateStatusPort &
    Pick<GPUInvalidStatusPort, 'invalidCount'> &
    Pick<GPUCompletenessStatusPort, 'complete'>
>;

/** All outputs use caller-owned storage. Pixel rows follow the input raster order. */
export type GPUEmbeddingFewShotClassifierOutput = {
  /** Winning class per pixel; 0xffffffff when classification is unavailable. */
  labels: GraphDataView<'uint32'>;
  /** Softmax mass in pixel-major, class-minor order; NaN for invalid pixels. */
  probabilities: GraphDataView<'float32'>;
  /** Largest probability minus second largest; zero for a tie, NaN when invalid. */
  margin: GraphDataView<'float32'>;
  /** One uint32 per pixel; 1 for a usable classification, 0 otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Class-major raw embedding means. Empty classes have NaN components. Must persist across encodes. */
  prototypes: GraphDataView<'float32'>;
  /** Number of occupied label slots per class. Must persist across encodes. */
  classCounts: GraphDataView<'uint32'>;
  /** Valid, unlabelled pixel indices in ascending margin order, then ascending pixel index. */
  suggestions: Pick<GPUCompactOutput, 'ids'> & {
    status: Required<Pick<GPUCompactOutput['status'], 'count' | 'requiredCount' | 'overflow'>>;
  };
  /**
   * invalidCount counts rejected rows in the submitted prefix. candidateOverflow indicates a count
   * above editCapacity. complete is 1 if all edits were accepted, the temperature was usable,
   * and all eligible suggestions fit. Individual pixels still need validity.
   */
  status: GPUEmbeddingFewShotClassifierStatus;
};

/** Fixed layouts and replayable inputs for {@link GPUEmbeddingFewShotClassifier}. */
export type GPUEmbeddingFewShotClassifierProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Positions use the grid's native CRS and axis order. Defaults to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  dimensions: number;
  classCount: number;
  labelCapacity: number;
  editCapacity: number;
  /** Class-prototype cosine softmax (default), or distance-weighted k-nearest neighbours. */
  method?: 'prototype' | 'knn';
  /** k for the 'knn' method (required for that method), bounded by labelCapacity and 16. */
  neighborCount?: number;
  /** Pack as vectors[pixel * dimensions + component]. Keep the raster fixed until the next reset. */
  vectors: GraphDataView<'float32'>;
  /** Optional pixel QA: zero excludes the raster row. Keep fixed until the next reset. */
  mask?: GraphDataView<'uint32'>;
  /** Packed float32 world X and Y pairs, one pair per edit row. Ignored for removals. */
  positions: GraphDataView<'float32'>;
  /** Packed uint32 [slot, class] pairs. Class 0xffffffff removes the slot. */
  edits: GraphDataView<'uint32'>;
  /** Three uint32 words from getGPUEmbeddingFewShotClassifierParameterValues. */
  parameters: GraphDataView<'uint32'>;
  state: GPUEmbeddingFewShotClassifierState;
  output: GPUEmbeddingFewShotClassifierOutput;
};

/**
 * Reference-tier interactive raster classification with an exact, fixed-capacity cosine search.
 *
 * A label is an occupied slot containing one sampled pixel and its class. A batch applies absolute
 * slot replacements/removals in input order. Invalid edits preserve the prior slot. Distinct slots
 * on one pixel count as distinct labels. Corrections update sums, memories, and occupancy only for
 * changed slots; the sums add and retract finite float32 values in exact signed integer units.
 * Changed classes publish float32 means. Classification and suggestion ranking visit the full
 * raster. The exhaustive search is limited by pixelCount times candidate capacity times dimensions.
 *
 * Prototype mode distributes mass over nonempty classes as softmax(-(1 - cosine) / temperature)
 * and labels the highest cosine score even if its probability rounds to a tie. kNN mode applies
 * the same softmax over up to k neighbours and labels the class with the most pooled mass. Inactive
 * classes get zero mass. Score and pooled mass ties choose the lowest class; neighbour score ties
 * choose the lowest slot.
 * Two zero vectors have cosine similarity one and one zero vector paired with a nonzero vector
 * has similarity zero. Unclassified pixels have a missing class, zero validity and NaN floats.
 * Portable cosine ranking supports zero and normal float32 components in query and candidate
 * vectors, including computed prototypes. Subnormal components can flush to zero during search.
 *
 * Replay the same graph on one queue with the same imported state, prototypes and classCounts.
 * Set reset on the first submission and whenever embeddings or their mask change. Reset clears
 * state before applying the same submission's edits. Do not write these persistent views externally.
 * Use distinct physical buffers for all writable ports, disjoint from the inputs.
 *
 * Compile-time: grid, spatial context, sizes, search method and view layouts. Per-frame: positions,
 * edits and the parameter record. Grid inversion uses split-precision origin subtraction
 * before applying the float32 inverse linear transform. Area pixels use floor and point pixels
 * use floor(inverse + 0.5). Interior edge ties round toward the higher index, subject to float32
 * coordinate precision. No reprojection or wrapping is applied.
 */
export class GPUEmbeddingFewShotClassifier implements GPUCommandNodeProducer {
  readonly id: string;
  readonly pixelCount: number;
  readonly estimatedCommandNodeCount =
    LOCAL_NODE_COUNT + SORT_NODE_ALLOWANCE + SEARCH_NODE_ALLOWANCE;
  private readonly props: GPUEmbeddingFewShotClassifierProps;
  private readonly inverseAffine: Float32Array;
  private readonly layout: ReturnType<typeof getFewShotStateLayout>;
  private readonly views: readonly GraphDataView[];
  // Graph identity keeps each cached node list paired with its own parameter type.
  private readonly commandNodes = new WeakMap<object, readonly unknown[]>();

  constructor(inputProps: GPUEmbeddingFewShotClassifierProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'spatialContext',
      'dimensions',
      'classCount',
      'labelCapacity',
      'editCapacity',
      'method',
      'neighborCount',
      'vectors',
      'mask',
      'positions',
      'edits',
      'parameters',
      'state',
      'output'
    ]);
    const id = fields.id ?? FEW_SHOT_CLASSIFIER_ID;
    this.id = id;
    validateRequirement(id, fields.grid != null, 'grid must supply raster metadata');
    const gridFields = captureConstructionFields(fields.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine),
      'grid.affine must have six finite coefficients'
    );
    validateRequirement(
      id,
      gridFields.levelZeroOrigin === undefined || Array.isArray(gridFields.levelZeroOrigin),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    const grid = snapshotRasterGrid(gridFields);
    validateRequirement(
      id,
      grid.level === undefined || (Number.isSafeInteger(grid.level) && grid.level >= 0),
      'grid.level must be a nonnegative safe integer'
    );
    validateRequirement(
      id,
      grid.levelZeroOrigin === undefined ||
        (grid.levelZeroOrigin.length === 2 && grid.levelZeroOrigin.every(Number.isFinite)),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    validateCapacity(id, 'grid.width', grid.width, 1, GPU_EMBEDDING_FEW_SHOT_MAXIMUM_PIXEL_COUNT);
    validateCapacity(id, 'grid.height', grid.height, 1, GPU_EMBEDDING_FEW_SHOT_MAXIMUM_PIXEL_COUNT);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    const spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, fields.spatialContext, {
      coordinateSpaces: ['planar', 'longitude-latitude'],
      metricsByCoordinateSpace: {planar: ['none', 'native'], 'longitude-latitude': ['none']}
    });
    this.pixelCount = grid.width * grid.height;
    const {dimensions, classCount, labelCapacity, editCapacity, neighborCount} = fields;
    this.layout = getFewShotStateLayout(id, this.pixelCount, dimensions, classCount, labelCapacity);
    this.inverseAffine = getFewShotInverseAffine(id, grid);
    validateCapacity(
      id,
      'editCapacity',
      editCapacity,
      1,
      GPU_EMBEDDING_FEW_SHOT_MAXIMUM_EDIT_CAPACITY
    );
    const method = fields.method === undefined ? 'prototype' : fields.method;
    validateRequirement(
      id,
      method === 'prototype' || method === 'knn',
      'method must be prototype or knn'
    );
    if (method === 'knn') {
      validateCapacity(
        id,
        'neighborCount',
        neighborCount ?? 0,
        1,
        Math.min(labelCapacity, MAXIMUM_RASTER_EMBEDDING_NEIGHBOR_COUNT)
      );
    } else {
      validateRequirement(
        id,
        neighborCount === undefined,
        'neighborCount is only accepted for knn'
      );
    }
    const searchRowCount = method === 'knn' ? labelCapacity : classCount;
    validateMaximumCount(
      id,
      `pixelCount times ${method === 'knn' ? 'labelCapacity' : 'classCount'} times dimensions`,
      this.pixelCount * searchRowCount * dimensions,
      GPU_EMBEDDING_FEW_SHOT_MAXIMUM_SEARCH_COMPONENT_COUNT
    );

    validateRequirement(
      id,
      fields.state != null,
      'state must supply words, memoryVectors and memoryClasses'
    );
    const state = captureConstructionFields(fields.state, [
      'words',
      'memoryVectors',
      'memoryClasses'
    ]);
    const output = captureFewShotOutput(id, fields.output);
    this.props = {...fields, grid, spatialContext, method, state, output};

    const inputs = {
      vectors: fields.vectors,
      mask: fields.mask,
      positions: fields.positions,
      edits: fields.edits,
      parameters: fields.parameters
    };
    const floatInputs = [
      ['vectors', inputs.vectors, this.pixelCount * dimensions],
      ['positions', inputs.positions, editCapacity * 2]
    ] as const;
    for (const [name, view, length] of floatInputs) {
      validateFewShotView(id, name, view, 'float32', length);
    }
    if (inputs.mask !== undefined) {
      validateFewShotView(id, 'mask', inputs.mask, 'uint32', this.pixelCount);
    }
    validateFewShotView(id, 'edits', inputs.edits, 'uint32', editCapacity * 2);
    validateFewShotView(
      id,
      'parameters',
      inputs.parameters,
      'uint32',
      GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH
    );

    const floatOutputs = [
      ['state.memoryVectors', state.memoryVectors, labelCapacity * dimensions],
      ['output.probabilities', output.probabilities, this.pixelCount * classCount],
      ['output.margin', output.margin, this.pixelCount],
      ['output.prototypes', output.prototypes, classCount * dimensions]
    ] as const;
    const uintOutputs = [
      ['state.words', state.words, this.layout.wordCount],
      ['state.memoryClasses', state.memoryClasses, labelCapacity],
      ['output.labels', output.labels, this.pixelCount],
      ['output.validity', output.validity, this.pixelCount],
      ['output.classCounts', output.classCounts, classCount],
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, output.status[name], 1] as const),
      ...SUGGESTION_STATUS_FIELDS.map(
        name => [`output.suggestions.status.${name}`, output.suggestions.status[name], 1] as const
      )
    ] as const;
    for (const [name, view, length] of floatOutputs) {
      validateFewShotView(id, name, view, 'float32', length);
    }
    for (const [name, view, length] of uintOutputs) {
      validateFewShotView(id, name, view, 'uint32', length);
    }
    const suggestionIds = output.suggestions.ids;
    validateSinglePackedView(suggestionIds, ['uint32'], `${id} output.suggestions.ids`, id);
    validateCapacity(id, 'output.suggestions.ids.length', suggestionIds.length, 1, this.pixelCount);

    const owners = new Map<object, string>();
    for (const [name, view] of Object.entries(inputs)) {
      if (view) owners.set(getGraphViewBufferIdentity(view), name);
    }
    const writableViews = [
      ...floatOutputs,
      ...uintOutputs,
      ['output.suggestions.ids', suggestionIds, suggestionIds.length]
    ] as const;
    for (const [name, view] of writableViews) {
      const buffer = getGraphViewBufferIdentity(view);
      const previous = owners.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a distinct physical buffer from ${previous}`
      );
      owners.set(buffer, name);
    }
    for (const [name, view] of [
      ['state.words', state.words],
      ['state.memoryVectors', state.memoryVectors],
      ['state.memoryClasses', state.memoryClasses],
      ['output.prototypes', output.prototypes],
      ['output.classCounts', output.classCounts]
    ] as const) {
      validateRequirement(
        id,
        !view.buffer.transient,
        `${name} must be imported persistent storage`
      );
    }
    this.views = [
      fields.vectors,
      fields.positions,
      fields.edits,
      fields.parameters,
      ...(fields.mask === undefined ? [] : [fields.mask]),
      ...writableViews.map(([, view]) => view)
    ];
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const {id, props, pixelCount} = this;
    const matchCount = props.neighborCount ?? props.classCount;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateMaximumCount(
      id,
      'kernel storage binding count',
      props.method === 'knn' ? 8 : 7,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    validateRasterStorageBindings(graph, id, this.views, {
      'similarity IDs or scores': 4 * pixelCount * matchCount,
      'query metadata or sort columns': 4 * pixelCount,
      'label changes': 16 * props.editCapacity,
      'mapped pixels': 4 * props.editCapacity,
      'reset dispatch': 12,
      'inverse affine': this.inverseAffine.byteLength
    });
    const nodes = getFewShotClassifierNodes(
      graph,
      id,
      props,
      pixelCount,
      this.layout,
      this.inverseAffine
    );
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

function validateFewShotView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}

function captureFewShotOutput(
  id: string,
  input: GPUEmbeddingFewShotClassifierOutput
): GPUEmbeddingFewShotClassifierOutput {
  validateRequirement(
    id,
    input != null,
    'output must supply classification, prototypes, suggestions and status'
  );
  const fields = captureConstructionFields(input, [
    'labels',
    'probabilities',
    'margin',
    'validity',
    'prototypes',
    'classCounts',
    'suggestions',
    'status'
  ]);
  validateRequirement(
    id,
    fields.status != null,
    'output.status must supply invalidCount, candidateOverflow and complete'
  );
  validateStatusFields(
    id,
    fields.status,
    STATUS_FIELDS,
    name =>
      `output.status.${String(name)} has no writer; supported fields are ${STATUS_FIELDS.join(', ')}`
  );
  validateRequirement(
    id,
    fields.suggestions != null,
    'output.suggestions must supply ids and status'
  );
  const suggestions = captureConstructionFields(fields.suggestions, ['ids', 'status']);
  validateRequirement(
    id,
    suggestions.status != null,
    'output.suggestions.status must supply count, requiredCount and overflow'
  );
  validateStatusFields(
    id,
    suggestions.status,
    SUGGESTION_STATUS_FIELDS,
    name =>
      `output.suggestions.status.${String(name)} has no writer; supported fields are ${SUGGESTION_STATUS_FIELDS.join(', ')}`
  );
  return {
    ...fields,
    status: captureConstructionFields(fields.status, STATUS_FIELDS),
    suggestions: {
      ...suggestions,
      status: captureConstructionFields(suggestions.status, SUGGESTION_STATUS_FIELDS)
    }
  };
}
