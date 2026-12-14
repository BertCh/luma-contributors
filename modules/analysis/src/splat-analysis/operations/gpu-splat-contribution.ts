// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCandidateStatusPort, GPUStatusScalar} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  FIXED_POINT_MAXIMUM_TERM_COUNT,
  getFixedPointMagnitudeUnitExponent
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSplatCompositeThreshold} from './splat-composite-nodes';
import {getSplatContributionNodes} from './splat-contribution-nodes';
import {GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT} from './splat-frame-nodes';
import {
  snapshotSplatFrameStatus,
  validateSplatFramePortSnapshot,
  type GPUSplatFramePort
} from './splat-frame-port';
import {
  GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_MAXIMUM_ALPHA,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from './splat-limits';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-contribution';
const DEFAULT_MINIMUM_WEIGHT = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
const OUTPUT_FIELDS = [
  ['weights', 'float32'],
  ['pixelCounts', 'uint32'],
  ['maximumWeights', 'float32'],
  ['mask', 'uint32']
] as const;
const STATUS_FIELDS = ['keptCount', 'candidateOverflow'] as const;

/** Float32 words of `[minimumAlpha, minimumWeight, minimumMaximumWeight]`. */
export const GPU_SPLAT_CONTRIBUTION_PARAMETER_LENGTH = 3;

/** Largest number of frames in one submission, to bound the number of compositing dispatches. */
export const GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT = 64;

/** Largest batch pixel count, bounding the fixed-point term count and uint32 count per splat. */
export const GPU_SPLAT_CONTRIBUTION_MAXIMUM_PIXEL_COUNT = FIXED_POINT_MAXIMUM_TERM_COUNT;

/** Per-frame alpha acceptance and per-row pruning thresholds. */
export type GPUSplatContributionSettings = {
  /** Smallest contributing alpha, in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest summed blending weight in pixel units, finite and nonnegative. Defaults to 1 / 255. */
  minimumWeight?: number;
  /** Smallest maximum blending weight, in [0, 1]. Defaults to zero. */
  minimumMaximumWeight?: number;
};

/** Packs thresholds for a float32 `GPUParameterBuffer`, in alpha, sum, maximum order. */
export function getGPUSplatContributionParameterValues(
  settings: GPUSplatContributionSettings = {},
  id = IDENTIFIER
): Float32Array {
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const minimumWeight = settings.minimumWeight ?? DEFAULT_MINIMUM_WEIGHT;
  const minimumMaximumWeight = settings.minimumMaximumWeight ?? 0;
  validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
  validateFiniteNumber(id, 'minimumWeight', minimumWeight, 0);
  validateSplatCompositeThreshold(id, 'minimumMaximumWeight', minimumMaximumWeight);
  return new Float32Array([minimumAlpha, minimumWeight, minimumMaximumWeight]);
}

/** Caller-owned output columns. Each column has one element per scene row, in scene order. */
export type GPUSplatContributionOutput = {
  /** Fixed-point sum of blending weights in pixel units, published as float32. */
  weights: GraphDataView<'float32'>;
  /** Number of pixel visits that qualified by alpha and reached the row before termination. */
  pixelCounts: GraphDataView<'uint32'>;
  /** Largest blending weight at any submitted pixel, or zero for an unvisited row. */
  maximumWeights: GraphDataView<'float32'>;
  /** One for eligible rows meeting both thresholds or retained because of candidate loss. */
  mask: GraphDataView<'uint32'>;
  /** Kept-row tally and candidate loss, rewritten on replay. */
  status: Required<Pick<GPUCandidateStatusPort, 'candidateOverflow'>> & {
    /** Number of ones in mask. The result stays in scene order. */
    keptCount: GPUStatusScalar;
  };
};

/** Inputs, thresholds and caller-owned results of {@link GPUSplatContribution}. */
export type GPUSplatContributionProps = GPUSplatContributionSettings & {
  /** Contributor and graph node ID prefix. */
  id?: string;
  /** Frame produced from scene. Each frame may have its own camera and image shape. */
  frame: GPUSplatFramePort;
  /** Same packed scene and row order used by every frame. Read for validity and mask eligibility. */
  scene: GPUSplatScene;
  /** Optional local Cartesian spatial context. Defaults to planar/native. */
  spatialContext?: GPUSpatialContext;
  /** Opts into batch accumulation. Defaults to false. */
  accumulate?: boolean;
  /** Other frames of the same scene, used when accumulate is true. */
  additionalFrames?: readonly GPUSplatFramePort[];
  /** Packed float32 settings, taking precedence over the literal settings above. */
  parameters?: GraphDataView<'float32'>;
  /** Maximum listed rows inspected per pixel. Defaults to 4096. */
  maximumTileSplats?: number;
  /** Packed output columns and scalars, each in a separate buffer from the other views and inputs. */
  output: GPUSplatContributionOutput;
};

/**
 * Identifies how much each Gaussian splat contributes to one or more camera views of a local
 * Cartesian scene. At pixel centre p, the compositor uses `w = T * alpha`. For each row the
 * result is `sum_p w`, the count of visits at or above minimumAlpha before termination, and
 * `max_p w`. Slice frames use alpha weights and visit all qualifying rows within the tile cap.
 * Contribution accumulates the rounded float32 weights from the shared image walk, which uses
 * a two-word transparency product and the decimal 0.99 alpha cap. The minimumAlpha test uses
 * the rounded alpha, so a small off-centre falloff can pass a cutoff equal to the centre alpha.
 * The sum uses deterministic fixed-point accumulation and rounds to float32. If h is the bit
 * length of the total submitted pixel count, each visit adds at most `2^(h - 96)` absolute
 * quantization error before float32 publication. A single visit publishes its exact float32
 * weight, and longer sums publish at least the maximum visit. Thresholds compare against the
 * published values, so rounding can affect the mask close to a cutoff. The maximum is float32
 * and the counts are exact uint32. Identical inputs replay bit-identically on the same device.
 *
 * Per-frame: scene, frame and output buffer contents and the three thresholds in parameters.
 * Literal thresholds upload to a graph-owned settings view when parameters is absent. Compile-time:
 * scene and frame view identities and shapes, spatialContext, accumulate, additionalFrames,
 * maximumTileSplats, output view identities and id.
 *
 * GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds pixel coordinates per axis;
 * GPU_SPLAT_MAXIMUM_TILE_SIZE (64) bounds the tile edge; GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536)
 * bounds the walk per pixel. GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT (64) bounds the number of
 * walks. GPU_SPLAT_CONTRIBUTION_MAXIMUM_PIXEL_COUNT (4294967295) bounds the number of terms and
 * pixel visits per splat across those walks. GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT (4194304) bounds
 * the 32-byte record binding under core WebGPU limits. Scratch takes 24 bytes per scene row and
 * each bound view must fit its device binding limit. Scene and output columns are single packed views.
 *
 * Scratch starts at zero each submission, then subsequent frames add to the same scratch before
 * a finishing pass. Masked and invalid rows write zeros. With complete candidates, mask is one
 * when the published sum and maximum meet their respective thresholds, inclusively. An eligible
 * unseen row has three zero metrics and meets only zero thresholds. status.candidateOverflow is
 * one if any input frame reports pair capacity loss or precision culls, or any tile
 * exceeds maximumTileSplats. In that case metrics are partial and the mask conservatively keeps
 * every unmasked valid row. status.keptCount tallies the mask. GPUSplatFrame can report an invalid
 * input row count.
 *
 * Use a scene origin close to the data for float32 precision; GPUSplatTransform can move the
 * origin. The contributor scores rows for the given views without projecting, rendering,
 * modifying or compacting the scene, or carrying scores across graph submissions.
 */
export class GPUSplatContribution implements GPUCommandNodeProducer {
  /** Contributor and graph node ID prefix. */
  readonly id: string;
  /** Number of nodes for this batch, including scratch initialization, publication and reductions. */
  readonly estimatedCommandNodeCount: number;

  private readonly scene: Readonly<GPUSplatScene>;
  private readonly frames: readonly GPUSplatFramePort[];
  private readonly output: GPUSplatContributionOutput;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly initialValues?: Float32Array;
  private readonly maximumTileSplats: number;
  private readonly unitExponent: number;
  private readonly views: readonly (GraphDataView | undefined)[];
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  /** Validates and snapshots the scene, batch, parameters and outputs. */
  constructor(sourceProps: GPUSplatContributionProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'scene',
      'spatialContext',
      'accumulate',
      'additionalFrames',
      'parameters',
      'minimumAlpha',
      'minimumWeight',
      'minimumMaximumWeight',
      'maximumTileSplats',
      'output'
    ]);
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, props.scene != null, 'scene must be given');
    this.scene = snapshotSplatScene(props.scene);
    const rowCount = validateSplatScene(id, this.scene);
    validateCapacity(
      id,
      'scene rowCount',
      rowCount,
      0,
      GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT,
      'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'
    );
    resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });

    validateRequirement(
      id,
      props.accumulate === undefined || typeof props.accumulate === 'boolean',
      'accumulate must be boolean'
    );
    const additional = props.additionalFrames ?? [];
    validateCapacity(
      id,
      'frame count',
      1 + additional.length,
      1,
      GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT,
      'GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT'
    );
    validateRequirement(
      id,
      props.accumulate || additional.length === 0,
      'additionalFrames requires accumulate: true'
    );
    this.maximumTileSplats = props.maximumTileSplats ?? GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS;
    validateCapacity(
      id,
      'maximumTileSplats',
      this.maximumTileSplats,
      1,
      GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      'GPU_SPLAT_MAXIMUM_TILE_SPLATS'
    );

    const inputs: Record<string, GraphDataView | undefined> = {
      ...Object.fromEntries(
        Object.entries(this.scene).map(([name, view]) => [`scene.${name}`, view])
      ),
      parameters: props.parameters
    };
    const bindingViews: Record<string, GraphDataView | undefined> = rowCount
      ? {
          'scene.positions': this.scene.positions,
          'scene.scales': this.scene.scales,
          'scene.rotations': this.scene.rotations,
          'scene.opacities': this.scene.opacities,
          'scene.mask': this.scene.mask,
          parameters: props.parameters
        }
      : {};
    let pixels = 0;
    let compositeNodes = 0;
    this.frames = [props.frame, ...additional].map((port, index) => {
      validateRequirement(id, port != null, `frames[${index}] must be given`);
      const fields = captureConstructionFields(port, [
        'cameraKind',
        'width',
        'height',
        'tileSize',
        'rowCount',
        'cameraParameters',
        'records',
        'tileOffsets',
        'sceneRows',
        'status'
      ]);
      validateRequirement(id, fields.status != null, `frames[${index}].status must be given`);
      const status = snapshotSplatFrameStatus(id, fields.status);
      const {frame} = validateSplatFramePortSnapshot(id, {...fields, status});
      validateRequirement(
        id,
        frame.rowCount === rowCount,
        `frames[${index}].rowCount must match scene row count (${rowCount})`
      );
      pixels += frame.width * frame.height;
      const hasCandidates = rowCount > 0 && frame.sceneRows.length > 0;
      compositeNodes +=
        1 +
        Number(hasCandidates) +
        Number(hasCandidates && frame.sceneRows.length > this.maximumTileSplats);
      const prefix = `frames[${index}]`;
      for (const name of ['cameraParameters', 'records', 'tileOffsets', 'sceneRows'] as const) {
        inputs[`${prefix}.${name}`] = frame[name];
        if (hasCandidates && name !== 'cameraParameters') {
          bindingViews[`${prefix}.${name}`] = frame[name];
        }
      }
      for (const [name, view] of Object.entries(status)) {
        inputs[`${prefix}.status.${name}`] = view;
      }
      bindingViews[`${prefix}.status.overflow`] = frame.status.overflow;
      bindingViews[`${prefix}.status.precisionCullCount`] = frame.status.precisionCullCount;
      return frame;
    });
    validateCapacity(
      id,
      'sum of frame width * height',
      pixels,
      1,
      GPU_SPLAT_CONTRIBUTION_MAXIMUM_PIXEL_COUNT,
      'GPU_SPLAT_CONTRIBUTION_MAXIMUM_PIXEL_COUNT'
    );
    this.unitExponent = getFixedPointMagnitudeUnitExponent(GPU_SPLAT_MAXIMUM_ALPHA, pixels);

    this.parameters = props.parameters;
    if (this.parameters) {
      validateSinglePackedView(this.parameters, ['float32'], `${id} parameters`);
      validateViewLength(
        id,
        'parameters',
        this.parameters,
        GPU_SPLAT_CONTRIBUTION_PARAMETER_LENGTH
      );
    } else {
      this.initialValues = getGPUSplatContributionParameterValues(props, id);
    }

    validateRequirement(id, props.output != null, 'output must be given');
    const output = captureConstructionFields(props.output, [
      'weights',
      'pixelCounts',
      'maximumWeights',
      'mask',
      'status'
    ]);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    const outputs: Record<string, GraphDataView> = {};
    for (const [name, format] of OUTPUT_FIELDS) {
      const view = output[name];
      validateRequirement(id, view != null, `output.${name} must be given`);
      validateSinglePackedView(view, [format], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, rowCount);
      outputs[`output.${name}`] = view;
      if (rowCount > 0) bindingViews[`output.${name}`] = view;
    }
    for (const name of STATUS_FIELDS) {
      const view = status[name];
      validateRequirement(id, view != null, `output.status.${name} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
      outputs[`output.status.${name}`] = view;
      bindingViews[`output.status.${name}`] = view;
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const writableBuffers = new Map();
    for (const [name, view] of Object.entries(outputs)) {
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = writableBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a different buffer from ${previous}`
      );
      writableBuffers.set(buffer, name);
    }
    this.output = {...output, status};
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.bindingViews = bindingViews;
    // GPUReduction emits 256-way levels followed by publication (or one clear for empty input).
    const countNodes = rowCount ? 1 + Math.max(1, Math.ceil(Math.log2(rowCount) / 8)) : 1;
    const batchOverflowNodes = this.frames.length > 1 ? 2 : 0;
    this.estimatedCommandNodeCount =
      compositeNodes +
      Number(rowCount > 0) * 2 +
      Number(rowCount > 0 && this.initialValues !== undefined) +
      countNodes +
      batchOverflowNodes;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the shared compositing walks, deterministic accumulation and final publication. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.views);
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    return getSplatContributionNodes(graph, {
      id: this.id,
      scene: this.scene,
      frames: this.frames,
      maximumTileSplats: this.maximumTileSplats,
      unitExponent: this.unitExponent,
      parameters: this.parameters,
      initialValues: this.initialValues,
      output: this.output
    });
  }
}
