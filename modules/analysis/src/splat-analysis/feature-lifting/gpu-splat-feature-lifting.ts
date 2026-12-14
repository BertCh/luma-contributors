// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUApproximationStatusPort,
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  FIXED_POINT_MAXIMUM_TERM_COUNT,
  FIXED_POINT_WORD_COUNT,
  getFixedPointMagnitudeUnitExponent
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT} from '../operations/splat-frame-nodes';
import {
  createSplatInputStatusReader,
  snapshotSplatFrameStatus,
  validateSplatFramePortSnapshot,
  type GPUSplatFramePort
} from '../operations/splat-frame-port';
import {
  GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from '../operations/splat-limits';
import {
  getSplatFeatureLiftingNodes,
  type SplatFeatureLiftingPlan
} from './splat-feature-lifting-kernels';
import {
  GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_ABSOLUTE_FEATURE,
  GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH,
  SPLAT_FEATURE_LIFTING_ID,
  getGPUSplatFeatureLiftingParameterValues,
  type GPUSplatFeatureLiftingSettings
} from './splat-feature-lifting-parameters';

/** Bounds command declarations and the summed projection-cull count across views. */
export const GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT = 64;
/** Bounds the per-pixel and per-row vector loops, including 384- and 768-channel features. */
export const GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT = 1024;
// Leave room in a uint32 shader address for the prefix of a 256-byte aligned binding.
const MAXIMUM_PACKED_WORD_COUNT = 0xffffffc0;
const STATUS_FIELDS = [
  'candidateOverflow',
  'precisionCullCount',
  'inputIncomplete',
  'complete',
  'approximation'
] as const;
const OUTPUT_FIELDS = [
  ['weightSum', 'float32'],
  ['scores', 'float32'],
  ['labels', 'uint32'],
  ['validity', 'uint32']
] as const;

type ImageFormat = 'float32' | 'uint32';
type ImageStatus = Required<Pick<GPUCompletenessStatusPort, 'complete'>>;

/** One pixel source aligned to the frame's top-left origin, row-major pixel grid. */
export type GPUSplatFeatureLiftingView<Format extends ImageFormat = ImageFormat> = {
  /** Perspective or orthographic projection of the same scene rows as every other view. */
  frame: GPUSplatFramePort;
  /** Pixel vectors with contiguous channels, or one float32 logit or uint32 flag per pixel. */
  values: GraphDataView<Format>;
  /** Optional uint32 pixel validity. Nonzero admits the pixel. */
  validity?: GraphDataView<'uint32'>;
  /** Supply the originating encoder or decoder certificate when it is available. */
  status?: ImageStatus;
};

/** Caller-owned packed results in the original Gaussian row order. */
export type GPUSplatFeatureLiftingOutput = {
  /** Sum of blending weights over usable pixels, or zero when there is no usable weight. */
  weightSum: GraphDataView<'float32'>;
  /** Cosine to the query or weighted foreground fraction. NaN where validity is zero. */
  scores: GraphDataView<'float32'>;
  /** Background = 0, foreground = 1, missing = 0xffffffff. */
  labels: GraphDataView<'uint32'>;
  /** One where a score and label are available, including for a partially observed batch. */
  validity: GraphDataView<'uint32'>;
  /** Feature mode requires row-major weighted mean vectors. Unobserved rows contain NaN. */
  mean?: GraphDataView<'float32'>;
  /** One uint32 row per field. Every field is rewritten on replay. */
  status: Required<Pick<GPUCandidateStatusPort, 'candidateOverflow'>> &
    Required<Pick<GPUCompletenessStatusPort, 'complete'>> & {
      /** Sum of projection precision culls over frames, counting a row once per view culled. */
      precisionCullCount: GPUStatusScalar;
      /** One if a supplied image certificate did not equal one. Such views are excluded. */
      inputIncomplete: GPUStatusScalar;
      /** Optional flag for a nonzero weight or weighted feature lost to accumulator resolution. */
      approximation?: GPUApproximationStatusPort['approximation'];
    };
};

/** View batch, query or mask selection, and caller-owned output for feature lifting. */
export type GPUSplatFeatureLiftingProps = GPUSplatFeatureLiftingSettings & {
  id?: string;
  /** Optional packed per-frame settings, taking precedence over constructor thresholds. */
  parameters?: GraphDataView<'float32'>;
  /** Maximum listed rows inspected per pixel, default 4096. */
  maximumTileSplats?: number;
} & (
    | {
        mode: 'feature';
        views: readonly GPUSplatFeatureLiftingView<'float32'>[];
        featureCount: number;
        query: GraphDataView<'float32'>;
        output: GPUSplatFeatureLiftingOutput & {mean: GraphDataView<'float32'>};
      }
    | {
        mode: 'mask';
        views: readonly GPUSplatFeatureLiftingView[];
        featureCount?: never;
        query?: never;
        output: GPUSplatFeatureLiftingOutput & {mean?: never};
      }
  );

/**
 * Lifts image features or masks onto scene rows through the same ordered alpha blending as
 * GPUSplatDepth. A pixel contributes weight T * alpha to each visited splat. In feature mode
 * the mean is `sum(weight * feature) / weightSum` and the score is its cosine similarity to
 * the supplied query.
 * In mask mode each value casts a binary vote (nonzero uint32 or float32 logit above
 * maskLogitThreshold); the score is the foreground weight divided by the total usable weight.
 *
 * All views must refer to the same scene rows and use the same embedding basis in feature mode.
 * Pixels are indexed directly on each calibrated frame grid. Zero pixel validity, any nonfinite
 * feature or logit, and a feature magnitude above GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_ABSOLUTE_FEATURE
 * exclude the entire pixel. Those exclusions and unseen rows are ordinary no-data. No-data has
 * zero weight, NaN mean and score, validity 0 and label 0xffffffff. A mean can be available when
 * cosine is undefined, for example when the mean cancels to zero or the query is zero.
 *
 * Complete certifies the bounded compositor result for the provided usable pixels. It requires
 * valid live settings, a finite nonzero query within the same feature bound in feature mode,
 * no capacity loss or projection precision culls, and all supplied image certificates equal to
 * one. A nonzero weight or weighted feature rounded to zero also clears complete and sets
 * optional status.approximation. Candidate and numerical loss retain the available partial
 * results. A failed image certificate excludes that view before aggregation.
 *
 * Per-frame: contents of frame, pixel, validity, certificate, query and parameter views.
 * Compile-time: id, mode, featureCount, maximumTileSplats, ordered view batch, buffer layouts,
 * bindings, and output selection. With no parameters view, validated defaults or literals are
 * uploaded as a graph-owned settings block. Inputs and outputs are single packed views.
 *
 * At most 64 frames, 1024 features, 65536 candidates per pixel and 2^32 - 1 total pixels.
 * The accumulation binding costs 12 * (featureCount + 1) bytes per Gaussian (24 in mask mode)
 * plus a four-byte numerical loss flag for a nonempty scene.
 * All bindings must fit the device limits. The compositor caps alpha at 0.99 and early terminates
 * below its 1e-4 transparency floor. Bounded signed 96-bit sums preserve deterministic scatter;
 * terms use float32 products and fixed-point round-to-nearest before accumulation. With h equal
 * to the bit length of the total pixel count, the absolute quantization error per term is at
 * most `2^(h - 95)` for weights and votes and `2^(h - 79)` for weighted feature components.
 * This excludes float32 product, decay and publication rounding. Division by a small weight sum
 * can amplify this absolute error in the reported mean. Cosine products and squared norms are
 * accumulated with the same fixed-point helper after scaling their component magnitudes to [0, 1].
 */
export class GPUSplatFeatureLifting implements GPUCommandNodeProducer {
  readonly id: string;
  /** Upper bound including frame walks, loss handling, setup and publication. */
  readonly estimatedCommandNodeCount: number;
  private readonly plan: SplatFeatureLiftingPlan;
  private readonly graphViews: readonly (GraphDataView | undefined)[];
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(sourceProps: GPUSplatFeatureLiftingProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'mode',
      'views',
      'featureCount',
      'query',
      'parameters',
      'maximumTileSplats',
      'minimumAlpha',
      'minimumSimilarity',
      'minimumMaskVote',
      'maskLogitThreshold',
      'output'
    ]);
    const id = props.id ?? SPLAT_FEATURE_LIFTING_ID;
    this.id = id;
    const mode = props.mode;
    validateRequirement(
      id,
      mode === 'feature' || mode === 'mask',
      "mode must be 'feature' or 'mask'"
    );
    const suppliedViews: readonly GPUSplatFeatureLiftingView[] = props.views;
    validateRequirement(id, Array.isArray(suppliedViews), 'views must be an array');
    const viewCount = suppliedViews.length;
    validateCapacity(
      id,
      'views count',
      viewCount,
      1,
      GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT,
      'GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT'
    );
    const sourceViews = Array.from(
      {length: viewCount},
      (_, index): GPUSplatFeatureLiftingView => suppliedViews[index]
    );
    const maximumTileSplats = props.maximumTileSplats ?? GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS;
    validateCapacity(
      id,
      'maximumTileSplats',
      maximumTileSplats,
      1,
      GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      'GPU_SPLAT_MAXIMUM_TILE_SPLATS'
    );

    const inputViews: Record<string, GraphDataView | undefined> = {parameters: props.parameters};
    const bindingViews: Record<string, GraphDataView | undefined> = {...inputViews};
    const query = props.query;
    const featureCount = mode === 'feature' ? (props.featureCount ?? 0) : 1;
    if (mode === 'feature') {
      validateCapacity(
        id,
        'featureCount',
        featureCount,
        1,
        GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT,
        'GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT'
      );
      validateRequirement(id, query != null, 'query must be a packed float32 feature vector');
      validateSinglePackedView(query, ['float32'], `${id} query`);
      validateViewLength(id, 'query', query, featureCount);
      inputViews['query'] = bindingViews['query'] = query;
    } else {
      validateRequirement(id, query === undefined, "query requires mode 'feature'");
      validateRequirement(
        id,
        props.featureCount === undefined,
        "featureCount requires mode 'feature'"
      );
    }
    const settings = props.parameters ?? getGPUSplatFeatureLiftingParameterValues(props, id);
    if (props.parameters) {
      validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
      validateViewLength(
        id,
        'parameters',
        props.parameters,
        GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH
      );
    }

    let totalPixels = 0;
    let rowCount = 0;
    const readImageStatus = createSplatInputStatusReader(id);
    const frameStatusSnapshots = new WeakMap<
      GPUSplatFramePort['status'],
      ReturnType<typeof snapshotSplatFrameStatus>
    >();
    const views = sourceViews.map((sourceView, viewIndex) => {
      const path = `views[${viewIndex}]`;
      validateRequirement(
        id,
        sourceView != null && typeof sourceView === 'object' && !Array.isArray(sourceView),
        `${path} must be given as an object`
      );
      const view = captureConstructionFields(sourceView, ['frame', 'values', 'validity', 'status']);
      validateRequirement(
        id,
        view.frame != null && typeof view.frame === 'object' && !Array.isArray(view.frame),
        `${path}.frame must be given as an object`
      );
      const frameFields = captureConstructionFields(view.frame, [
        'width',
        'height',
        'tileSize',
        'rowCount',
        'cameraKind',
        'cameraParameters',
        'records',
        'tileOffsets',
        'sceneRows',
        'status'
      ]);
      validateCapacity(
        id,
        `${path}.frame.rowCount`,
        frameFields.rowCount,
        0,
        GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT,
        'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'
      );
      let status = frameStatusSnapshots.get(frameFields.status);
      if (status === undefined) {
        status = snapshotSplatFrameStatus(id, frameFields.status);
        frameStatusSnapshots.set(frameFields.status, status);
      }
      const {frame} = validateSplatFramePortSnapshot(id, {...frameFields, status});
      validateRequirement(
        id,
        frame.cameraKind === 'perspective' || frame.cameraKind === 'orthographic',
        `${path}.frame.cameraKind must be 'perspective' or 'orthographic'`
      );
      if (viewIndex === 0) rowCount = frame.rowCount;
      validateRequirement(
        id,
        frame.rowCount === rowCount,
        `${path}.frame.rowCount must match views[0] (${rowCount})`
      );
      const pixelCount = frame.width * frame.height;
      totalPixels += pixelCount;
      const valueCount = pixelCount * featureCount;
      validateMaximumCount(id, `${path}.values word count`, valueCount, MAXIMUM_PACKED_WORD_COUNT);
      validateSinglePackedView(
        view.values,
        mode === 'feature' ? ['float32'] : ['float32', 'uint32'],
        `${id} ${path}.values`
      );
      validateViewLength(id, `${path}.values`, view.values, valueCount);
      if (view.validity !== undefined) {
        validateSinglePackedView(view.validity, ['uint32'], `${id} ${path}.validity`);
        validateViewLength(id, `${path}.validity`, view.validity, pixelCount);
      }
      const imageStatus = readImageStatus(`${path}.status`, view.status, ['complete']);
      if (view.status !== undefined) {
        validateRequirement(
          id,
          imageStatus.complete !== undefined,
          `${path}.status.complete must be given`
        );
      }
      for (const [name, scalar] of Object.entries(imageStatus)) {
        inputViews[`${path}.status.${name}`] = scalar;
      }
      bindingViews[`${path}.status.complete`] = imageStatus.complete;
      const hasCandidates = rowCount > 0 && frame.sceneRows.length > 0;
      for (const name of ['cameraParameters', 'records', 'tileOffsets', 'sceneRows'] as const) {
        inputViews[`${path}.frame.${name}`] = frame[name];
        if (hasCandidates && name !== 'cameraParameters') {
          bindingViews[`${path}.frame.${name}`] = frame[name];
        }
      }
      for (const [name, scalar] of Object.entries(status)) {
        inputViews[`${path}.frame.status.${name}`] = scalar;
      }
      bindingViews[`${path}.frame.status.overflow`] = frame.status.overflow;
      bindingViews[`${path}.frame.status.precisionCullCount`] = frame.status.precisionCullCount;
      inputViews[`${path}.values`] = view.values;
      inputViews[`${path}.validity`] = view.validity;
      if (hasCandidates) {
        bindingViews[`${path}.values`] = view.values;
        bindingViews[`${path}.validity`] = view.validity;
      }
      return {frame, values: view.values, validity: view.validity, complete: imageStatus.complete};
    });
    validateCapacity(
      id,
      'sum of view width * height',
      totalPixels,
      1,
      FIXED_POINT_MAXIMUM_TERM_COUNT,
      'FIXED_POINT_MAXIMUM_TERM_COUNT'
    );
    const scratchWords =
      rowCount * (featureCount + 1) * FIXED_POINT_WORD_COUNT + Number(rowCount > 0);
    validateMaximumCount(
      id,
      'accumulation scratch word count',
      scratchWords,
      MAXIMUM_PACKED_WORD_COUNT
    );

    validateRequirement(
      id,
      props.output != null && typeof props.output === 'object' && !Array.isArray(props.output),
      'output must be given as an object'
    );
    const outputFields = captureConstructionFields(props.output, [
      'weightSum',
      'scores',
      'labels',
      'validity',
      'mean',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null &&
        typeof outputFields.status === 'object' &&
        !Array.isArray(outputFields.status),
      'output.status must be given as an object'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};
    const outputViews: Record<string, GraphDataView> = {};
    for (const [name, format] of OUTPUT_FIELDS) {
      const path = `output.${name}`;
      const view = output[name];
      validateSinglePackedView(view, [format], `${id} ${path}`);
      validateViewLength(id, path, view, rowCount);
      outputViews[path] = view;
      if (rowCount > 0) bindingViews[path] = view;
    }
    if (mode === 'feature') {
      const mean = output.mean;
      validateRequirement(id, mean != null, 'output.mean must be a packed float32 feature matrix');
      validateSinglePackedView(mean, ['float32'], `${id} output.mean`);
      validateViewLength(id, 'output.mean', mean, rowCount * featureCount);
      outputViews['output.mean'] = mean;
      if (rowCount > 0) bindingViews['output.mean'] = mean;
    } else {
      validateRequirement(id, output.mean === undefined, "output.mean requires mode 'feature'");
    }
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      const view = status[name];
      if (view === undefined) {
        validateRequirement(id, name === 'approximation', `${path} must be a packed uint32 scalar`);
        continue;
      }
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, view, 1);
      outputViews[path] = bindingViews[path] = view;
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const writableBuffers = new Map<unknown, string>();
    for (const [path, view] of Object.entries(outputViews)) {
      const buffer = getGraphViewBufferIdentity(view);
      const previous = writableBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${path} must use a different buffer from ${previous}`
      );
      writableBuffers.set(buffer, path);
    }

    this.plan = {
      id,
      mode,
      views,
      query,
      output,
      settings,
      maximumTileSplats,
      rowCount,
      featureCount,
      scratchWords,
      weightUnit: getFixedPointMagnitudeUnitExponent(1, totalPixels),
      featureUnit: getFixedPointMagnitudeUnitExponent(
        mode === 'feature' ? GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_ABSOLUTE_FEATURE : 1,
        totalPixels
      )
    };
    this.graphViews = [...Object.values(inputViews), ...Object.values(outputViews)];
    this.bindingViews = bindingViews;
    // Per view: reset, optional tile overflow check, optional walk, and loss publication.
    // Global: optional settings upload, clear loss, prepare settings/query, publish status,
    // plus clear sums and publish rows when the scene has rows.
    this.estimatedCommandNodeCount =
      views.length * 4 + 3 + Number(!props.parameters) + (rowCount > 0 ? 2 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.graphViews);
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    return getSplatFeatureLiftingNodes(graph, this.plan);
  }
}
