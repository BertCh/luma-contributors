// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  type GPUBoundedResultStatusPort,
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {GPU_FRAME_STAMP_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateWritableBuffersDisjointFromReadOnly} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUImageDenseFeaturesOutput} from '../image-dense-features/index';
import {createPlaceRecognitionNodes} from './place-recognition-nodes';
import {
  GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT,
  GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT,
  MAXIMUM_EMBEDDING_WIDTH,
  MAXIMUM_KEYFRAME_COUNT,
  MAXIMUM_PATCH_COUNT,
  MAXIMUM_RESULT_COUNT,
  PLACE_RECOGNITION_ID,
  SEARCH_TILE_SIZE
} from './place-recognition-parameters';

type FloatView = GraphDataView<'float32'>;
type IntegerView = GraphDataView<'uint32'>;
type FrameIndexView = GraphDataView<'uint32x2'>;
const STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;

export type GPUPlaceRecognitionStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>
>;

export type GPUPlaceRecognitionDatabase = {
  /** Up to 2048 retained keyframes. An insertion into a full database evicts the oldest. */
  capacity: number;
  /** Packed [capacity, descriptorWidth] float32 rows. */
  descriptors: FloatView;
  /** One [low, high] uint32 pair per slot. Only committed slots are readable. */
  frameIndices: FrameIndexView;
  /** Five private uint32 words. Clear before first use or to start a new database. */
  state: IntegerView;
};

export type GPUPlaceRecognitionWhitening = {
  /** Output descriptor width, in [1, embeddingWidth]. */
  dimensions: number;
  /**
   * Float32 row-major [dimensions, embeddingWidth] PCA projection with whitening scales baked in.
   * Keep each row's sum of absolute products with the centered descriptor at most 2^126.
   * One common positive rescaling of the matrix preserves the final normalized direction.
   */
  matrix: FloatView;
  /** Float32 mean of L2-normalized pooled descriptors. Centered components must be finite. */
  mean: FloatView;
};

export type GPUPlaceRecognitionOutput = {
  /** The unit descriptor for the current frame, or NaN per channel if unusable. */
  descriptor: FloatView;
  /** One uint32 for descriptor usability, independent of the source completeness certificate. */
  validity: IntegerView;
  /** One [low, high] uint32 pair per result. Only rows below status.count carry identities. */
  ids: FrameIndexView;
  /** Cosine similarities in descending order. Unfilled slots are negative infinity. */
  similarity: FloatView;
  /**
   * count and requiredCount count returned and eligible rows respectively.
   * overflow is one when more than ids.length are eligible.
   * complete certifies the requested top results and admission of any requested insertion.
   * It requires a source completeness word of exactly one.
   * An empty successful search sets complete. Overflow reports the deliberate top-k cutoff.
   */
  status: GPUPlaceRecognitionStatus;
};

export type GPUPlaceRecognitionProps = {
  id?: string;
  patchCount: number;
  embeddingWidth: number;
  /** Directly accepts GPUImageDenseFeatures.output. Only a certificate of one permits insertion. */
  patches: Pick<GPUImageDenseFeaturesOutput, 'patchEmbeddings' | 'patchValidity'> & {
    status?: GPUImageDenseFeaturesOutput['status'];
  };
  /** Four-word GPU_FRAME_STAMP_LAYOUT view. Frame identity and age use its two index words. */
  frameStamp: IntegerView;
  /** One live record packed by getGPUPlaceRecognitionParameterValues. */
  parameters: IntegerView;
  whitening?: GPUPlaceRecognitionWhitening;
  /** Caller-owned imported buffers, preserved across graph submissions. */
  database: GPUPlaceRecognitionDatabase;
  /** ids.length is the requested top-k, at most 32. */
  output: GPUPlaceRecognitionOutput;
};

/**
 * Retrieves bounded loop-closure candidates from resident patch feature rows. GeM pools each
 * channel over valid patches after clamping signed features at zero, then L2 normalizes.
 * Optional whitening subtracts the caller's mean, projects and L2 normalizes again.
 *
 * The reference-tier exact cosine search ranks previous frames outside the exclusion window.
 * The search sees the database before insertion. Accepted insertions use increasing frame
 * indices and replace the oldest retained frame at capacity. Query-only submissions may use
 * any frame index. A usable descriptor can publish provisional results with complete equal to
 * zero when source certification is absent or invalid. Such submissions leave the database
 * untouched. Clear the state words before changing the encoder, whitening values or
 * GeM power, or when restarting IDs.
 *
 * Compile-time: ID, dimensions, capacities, optional ports and view identities.
 * Per-frame: patch values/mask/certificate, frame stamp, parameters and persistent database state.
 */
export class GPUPlaceRecognition implements GPUCommandNodeProducer {
  readonly id: string;
  readonly descriptorWidth: number;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: PlaceRecognitionPlan;
  // A graph fixes the parameter type of its nodes.
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUPlaceRecognitionProps) {
    this.plan = resolvePlaceRecognitionProps(props);
    this.id = this.plan.id;
    this.descriptorWidth = this.plan.descriptorWidth;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = Object.freeze(createPlaceRecognitionNodes(graph, this.plan));
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

export type PlaceRecognitionPlan = ReturnType<typeof resolvePlaceRecognitionProps>;

function resolvePlaceRecognitionProps(props: GPUPlaceRecognitionProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'patchCount',
    'embeddingWidth',
    'patches',
    'frameStamp',
    'parameters',
    'whitening',
    'database',
    'output'
  ]);
  const {id = PLACE_RECOGNITION_ID, patchCount, embeddingWidth, parameters, frameStamp} = fields;
  validateCapacity(id, 'patchCount', patchCount, 1, MAXIMUM_PATCH_COUNT);
  validateCapacity(id, 'embeddingWidth', embeddingWidth, 1, MAXIMUM_EMBEDDING_WIDTH);
  validateRequirement(
    id,
    fields.patches !== null && typeof fields.patches === 'object',
    'patches must supply patchEmbeddings'
  );
  validateRequirement(
    id,
    fields.database !== null && typeof fields.database === 'object',
    'database must supply capacity, descriptors, frameIndices and state'
  );
  validateRequirement(
    id,
    fields.output !== null && typeof fields.output === 'object',
    'output must supply descriptor, validity, ids, similarity and status'
  );
  const patches = captureConstructionFields(fields.patches, [
    'patchEmbeddings',
    'patchValidity',
    'status'
  ]);
  const suppliedSourceStatus = patches.status;
  validateRequirement(
    id,
    suppliedSourceStatus === undefined ||
      (suppliedSourceStatus !== null && typeof suppliedSourceStatus === 'object'),
    'patches.status must supply complete when provided'
  );
  const sourceStatus =
    suppliedSourceStatus && captureConstructionFields(suppliedSourceStatus, ['complete']);
  validateRequirement(
    id,
    fields.whitening === undefined ||
      (fields.whitening !== null && typeof fields.whitening === 'object'),
    'whitening must supply dimensions, matrix and mean when provided'
  );
  const whitening =
    fields.whitening &&
    captureConstructionFields(fields.whitening, ['dimensions', 'matrix', 'mean']);
  if (whitening) {
    validateCapacity(id, 'whitening.dimensions', whitening.dimensions, 1, embeddingWidth);
  }
  const descriptorWidth = whitening?.dimensions ?? embeddingWidth;
  const database = captureConstructionFields(fields.database, [
    'capacity',
    'descriptors',
    'frameIndices',
    'state'
  ]);
  validateCapacity(id, 'database.capacity', database.capacity, 1, MAXIMUM_KEYFRAME_COUNT);
  const output = captureConstructionFields(fields.output, [
    'descriptor',
    'validity',
    'ids',
    'similarity',
    'status'
  ]);
  validateRequirement(
    id,
    output.status !== null && typeof output.status === 'object',
    'output.status must supply count, requiredCount, overflow and complete'
  );
  const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);

  let largestBindingByteLength = 0;
  let largestBufferByteLength = 0;
  const checkView = <Format extends 'float32' | 'uint32' | 'uint32x2'>(
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number
  ) => {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    validateViewLength(id, name, view, length);
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
    largestBindingByteLength = Math.max(
      largestBindingByteLength,
      length * view.rowByteLength + getViewElementOffset(view) * 4
    );
    largestBufferByteLength = Math.max(largestBufferByteLength, view.buffer.byteLength);
    return view;
  };
  checkView('parameters', parameters, 'uint32', GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT);
  const graph: object = parameters.buffer.graph;
  const inputs = {
    parameters,
    frameStamp: checkView('frameStamp', frameStamp, 'uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
    'patches.patchEmbeddings': checkView(
      'patches.patchEmbeddings',
      patches.patchEmbeddings,
      'float32',
      patchCount * embeddingWidth
    ),
    'patches.patchValidity':
      patches.patchValidity === undefined
        ? undefined
        : checkView('patches.patchValidity', patches.patchValidity, 'uint32', patchCount),
    'patches.status.complete':
      sourceStatus === undefined
        ? undefined
        : checkView('patches.status.complete', sourceStatus.complete, 'uint32', 1),
    'whitening.matrix':
      whitening &&
      checkView('whitening.matrix', whitening.matrix, 'float32', descriptorWidth * embeddingWidth),
    'whitening.mean':
      whitening && checkView('whitening.mean', whitening.mean, 'float32', embeddingWidth)
  };
  const stateViews = {
    'database.descriptors': checkView(
      'database.descriptors',
      database.descriptors,
      'float32',
      database.capacity * descriptorWidth
    ),
    'database.frameIndices': checkView(
      'database.frameIndices',
      database.frameIndices,
      'uint32x2',
      database.capacity
    ),
    'database.state': checkView(
      'database.state',
      database.state,
      'uint32',
      GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT
    )
  };
  for (const [name, view] of Object.entries(stateViews)) {
    validateRequirement(
      id,
      !view.buffer.transient,
      `${name} must use an imported persistent buffer`
    );
  }
  const resultCapacity = output.ids?.length;
  validateCapacity(id, 'output.ids length', resultCapacity, 1, MAXIMUM_RESULT_COUNT);
  const frameIds = {'output.ids': checkView('output.ids', output.ids, 'uint32x2', resultCapacity)};
  const scoringOutputs = {
    'output.similarity': checkView(
      'output.similarity',
      output.similarity,
      'float32',
      resultCapacity
    ),
    'output.status.count': checkView('output.status.count', status.count, 'uint32', 1)
  };
  const searchOutputs = {
    ...scoringOutputs,
    'output.status.requiredCount': checkView(
      'output.status.requiredCount',
      status.requiredCount,
      'uint32',
      1
    )
  };
  const normalizationOutputs = {
    'output.descriptor': checkView(
      'output.descriptor',
      output.descriptor,
      'float32',
      descriptorWidth
    ),
    'output.validity': checkView('output.validity', output.validity, 'uint32', 1)
  };
  const publishedStatus = {
    'output.status.overflow': checkView('output.status.overflow', status.overflow, 'uint32', 1),
    'output.status.complete': checkView('output.status.complete', status.complete, 'uint32', 1)
  };
  const writable = {
    ...frameIds,
    ...searchOutputs,
    ...normalizationOutputs,
    ...publishedStatus,
    ...stateViews
  };
  for (const [name, view] of Object.entries({...inputs, ...writable})) {
    validateRequirement(
      id,
      !view || view.buffer.graph === graph,
      `${name} must belong to the parameters graph`
    );
  }
  validatePlaceRecognitionLogicalRanges(id, writable, inputs);
  // Each group is written in one dispatch. Aligned prefixes may overlap across dispatches.
  for (const coBound of [normalizationOutputs, searchOutputs, publishedStatus, stateViews]) {
    validateDisjointWritableViews(id, coBound, {strictAlignedBindings: true});
  }
  const queryDescriptor = {'output.descriptor': output.descriptor};
  validateWritableBuffersDisjointFromReadOnly(id, searchOutputs, queryDescriptor);
  validateWritableBuffersDisjointFromReadOnly(id, scoringOutputs, {
    'database.descriptors': database.descriptors
  });
  validateWritableBuffersDisjointFromReadOnly(id, frameIds, {
    'database.frameIndices': database.frameIndices
  });
  validateWritableBuffersDisjointFromReadOnly(id, publishedStatus, {
    'output.status.count': status.count,
    'output.status.requiredCount': status.requiredCount
  });
  validateWritableBuffersDisjointFromReadOnly(id, stateViews, {
    ...queryDescriptor,
    'output.status.complete': status.complete,
    parameters,
    frameStamp
  });

  // Seven local passes, four optional whitening passes, and the published search's one
  // initialization plus prep, count and search passes for each bounded dataset tile.
  const estimatedCommandNodeCount =
    7 + (whitening ? 4 : 0) + 1 + 3 * Math.ceil(database.capacity / SEARCH_TILE_SIZE);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    graph,
    id,
    patchCount,
    embeddingWidth,
    patches: {
      embeddings: patches.patchEmbeddings,
      validity: patches.patchValidity,
      complete: sourceStatus?.complete
    },
    database,
    frameStamp,
    parameters,
    whitening,
    descriptorWidth,
    resultCapacity,
    output: {...output, status},
    largestBindingByteLength,
    largestBufferByteLength,
    estimatedCommandNodeCount
  };
}

function validatePlaceRecognitionLogicalRanges(
  id: string,
  writable: Record<string, GraphDataView>,
  inputs: Record<string, GraphDataView | undefined>
): void {
  const writableByBuffer = new Map<object, Record<string, GraphDataView>>();
  for (const [name, view] of Object.entries(writable)) {
    const physical = getGraphViewPhysicalBufferIdentity(view);
    const group = writableByBuffer.get(physical) ?? {};
    group[name] = view;
    writableByBuffer.set(physical, group);
  }
  for (const group of writableByBuffer.values()) {
    const [[firstName, firstView], ...others] = Object.entries(group);
    for (const [name, view] of others) {
      validateRequirement(
        id,
        firstView.buffer === view.buffer,
        `${name} and ${firstName} must use one graph handle for a writable buffer`
      );
    }
    validateDisjointWritableViews(id, group, {separateDispatches: true});
  }
  for (const [name, view] of Object.entries(inputs)) {
    if (!view) continue;
    const group = writableByBuffer.get(getGraphViewPhysicalBufferIdentity(view));
    if (!group) continue;
    const [outputName, outputView] = Object.entries(group)[0];
    validateRequirement(
      id,
      outputView.buffer === view.buffer,
      `${name} and ${outputName} must use one graph handle for a writable buffer`
    );
    validateDisjointWritableViews(id, {...group, [name]: view}, {separateDispatches: true});
  }
}
