// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer
} from '@luma.gl/graph/gpu-core';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  prepareVolumeSplatFit,
  resolveVolumeSplatFitSpatialContext,
  validateVolumeSplatFitGraph,
  type GPUVolumeSplatFitOutput,
  type GPUVolumeSplatFitProps
} from '../gpu-volume-splat-fit';
import {getVolumeSplatFitNodes} from '../volume-fit-nodes';
import {
  getVolumeSplatFitSequenceErrorNodes,
  VOLUME_SPLAT_FIT_SEQUENCE_ERROR_NODE_ALLOWANCE,
  VOLUME_SPLAT_FIT_SEQUENCE_ERROR_WORD_COUNT
} from './volume-fit-sequence-error';

const VOLUME_SPLAT_FIT_SEQUENCE_ID = 'volume-splat-fit-sequence';
/** Bounds the number of frame subgraphs and caller-owned result sets in one encoding. */
export const GPU_VOLUME_SPLAT_FIT_SEQUENCE_MAXIMUM_FRAMES = 32;

export type GPUVolumeSplatFitSequenceOutput = GPUVolumeSplatFitOutput & {
  /**
   * Whole-frame reconstruction error over all usable voxels. Each field is one row.
   * All three metrics are NaN if validCount is zero or precisionLimited is one.
   * Precision is limited when any tile is flagged or a nonzero whole-frame RMSE
   * may fall below the float32 normal range.
   * Otherwise PSNR is +Infinity for an exact fit.
   */
  frameError: GPUVolumeSplatFitOutput['error'];
};

export type GPUVolumeSplatFitSequenceFrame = {
  volume: GPUVolumeSplatFitProps['volume'];
  output: GPUVolumeSplatFitSequenceOutput;
};

export type GPUVolumeSplatFitSequenceProps = Omit<GPUVolumeSplatFitProps, 'volume' | 'output'> & {
  /** Volumes in caller-supplied order, with one output set per frame. */
  frames: readonly GPUVolumeSplatFitSequenceFrame[];
};

const FRAME_ERROR_FIELDS = [
  'maximumAbsoluteError',
  'rootMeanSquaredError',
  'peakSignalToNoiseRatio',
  'validCount',
  'precisionLimited'
] as const;

type VolumeSplatFitSequencePlan = {
  fit: ReturnType<typeof prepareVolumeSplatFit>;
  frameError: GPUVolumeSplatFitSequenceOutput['frameError'];
};

/**
 * Fits a bounded sequence of scalar volumes on one local Cartesian grid. The first usable frame
 * uses the single-frame seeded initialization. Each subsequent fit starts with the last usable
 * frame's centres, log scales, and peak-relative amplitudes in the same Gaussian slots. Adam's
 * moments and iteration budget start fresh on every frame. A usable zero volume preserves the
 * inherited geometry and solves for zero amplitudes. Any frame with status.validity = 1 is
 * accepted, including fits that reached the iteration limit. An unusable frame writes its own
 * neutral result and leaves the accepted state available for the next frame.
 *
 * Reference tier, with the single-frame limits and the shared command-node budget applied to
 * the full sequence. Identity is the fixed slot index, with no sorting or matching between
 * frames. Frame order alone drives the fit. Each graph encoding starts a fresh sequence.
 * Compile-time: frame order, search, dimensions, spatialContext, splatCount, batchSize,
 * maximumIterations, id and view identities, shapes and presence. Per encoding: each volume's
 * values and validity and the common parameter view contents.
 */
export class GPUVolumeSplatFitSequence implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly plans: readonly VolumeSplatFitSequencePlan[];

  constructor(inputProps: GPUVolumeSplatFitSequenceProps) {
    const {
      id: inputId,
      frames,
      ...settings
    } = captureConstructionFields(inputProps, [
      'id',
      'frames',
      'search',
      'dimensions',
      'spatialContext',
      'splatCount',
      'batchSize',
      'maximumIterations',
      'parameters'
    ]);
    const id = inputId ?? VOLUME_SPLAT_FIT_SEQUENCE_ID;
    this.id = id;
    validateRequirement(id, Array.isArray(frames), 'frames must be an array of frame descriptors');
    const frameCount = frames.length;
    validateCapacity(
      id,
      'frames.length',
      frameCount,
      1,
      GPU_VOLUME_SPLAT_FIT_SEQUENCE_MAXIMUM_FRAMES,
      'GPU_VOLUME_SPLAT_FIT_SEQUENCE_MAXIMUM_FRAMES'
    );

    // Capture the shared grid metadata before inspecting frame port maps.
    const sharedDimensions = settings.dimensions;
    validateRequirement(
      id,
      Array.isArray(sharedDimensions) && sharedDimensions.length === 3,
      'dimensions must have 3 axes'
    );
    const dimensions = Object.freeze([
      sharedDimensions[0],
      sharedDimensions[1],
      sharedDimensions[2]
    ] as const);
    const spatialContext = resolveVolumeSplatFitSpatialContext(id, settings.spatialContext);
    this.spatialContext = spatialContext;
    this.plans = Array.from(
      {length: frameCount},
      (_, frameIndex): VolumeSplatFitSequencePlan => {
        const inputFrame = frames[frameIndex];
        const frameId = `${id}-frame-${frameIndex}`;
        validateRequirement(
          frameId,
          inputFrame != null && typeof inputFrame === 'object',
          'frames entry must be a frame descriptor'
        );
        const {volume, output} = captureConstructionFields(inputFrame, ['volume', 'output']);
        const fit = prepareVolumeSplatFit({
          ...settings,
          id: frameId,
          dimensions,
          spatialContext,
          volume,
          output
        });
        const {frameError: inputFrameError} = captureConstructionFields(output, ['frameError']);
        validateRequirement(
          frameId,
          inputFrameError != null && typeof inputFrameError === 'object',
          'output.frameError must be an object'
        );
        const frameError = captureConstructionFields(inputFrameError, FRAME_ERROR_FIELDS);
        for (const name of FRAME_ERROR_FIELDS) {
          const path = `output.frameError.${name}`;
          const format = name === 'validCount' || name === 'precisionLimited' ? 'uint32' : 'float32';
          validateSinglePackedView(frameError[name], [format], `${frameId} ${path}`, frameId);
          validateViewLength(frameId, path, frameError[name], 1);
        }
        const frameErrorViews = Object.fromEntries(
          FRAME_ERROR_FIELDS.map(name => [`output.frameError.${name}`, frameError[name]] as const)
        );
        validateDisjointWritableViews(frameId, frameErrorViews);
        validateWritableBuffersDisjointFromReadOnly(frameId, frameErrorViews, {
          'output.densityScale': fit.props.output.densityScale
        });
        return {fit, frameError};
      }
    );
    const inputs = Object.fromEntries(
      this.plans.flatMap(({fit}, frameIndex) =>
        Object.entries(fit.inputs).map(
          ([name, view]) => [`frames[${frameIndex}].${name}`, view] as const
        )
      )
    );
    const outputs = Object.fromEntries(
      this.plans.flatMap(({fit, frameError}, frameIndex) => [
        ...Object.entries(fit.outputs).map(
          ([name, view]) => [`frames[${frameIndex}].${name}`, view] as const
        ),
        ...FRAME_ERROR_FIELDS.map(
          name => [`frames[${frameIndex}].output.frameError.${name}`, frameError[name]] as const
        )
      ])
    );
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});

    // One reset and one retention pass after every frame with a successor, or neither for one.
    const sequenceStateNodeCount = this.plans.length > 1 ? this.plans.length : 0;
    this.estimatedCommandNodeCount = this.plans.reduce(
      (total, {fit}) =>
        total + fit.estimatedCommandNodeCount + VOLUME_SPLAT_FIT_SEQUENCE_ERROR_NODE_ALLOWANCE,
      sequenceStateNodeCount
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plans} = this;
    for (const {fit, frameError} of plans) {
      validateVolumeSplatFitGraph(graph, fit);
      validateGraphChunkBindingRanges(graph, fit.id, frameError);
    }
    // Per-tile scratch is at most the validated voxel scratch. The reduction scalars occupy
    // four words even on the smallest grid. The retained fit fits the validated batch scratch.
    const summaryByteLength =
      VOLUME_SPLAT_FIT_SEQUENCE_ERROR_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT;
    validateCapacity(
      id,
      'frameError reduction scratch byteLength',
      summaryByteLength,
      0,
      graph.device.limits.maxBufferSize,
      'device maxBufferSize'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'frameError reduction scratch',
      summaryByteLength,
      'use a device that supports a four-word storage binding'
    );

    const nodes: GPUCommandNode<Parameters>[] = [];
    const previousFit =
      plans.length > 1
        ? createTransientView(
            graph,
            `${id}-previous-fit`,
            'float32',
            1 + plans[0].fit.layout.weightCount
          )
        : undefined;
    if (previousFit) {
      nodes.push(
        createFillNode(graph, {
          id: `${id}-reset-accepted-fit`,
          operation: 'GPUVolumeSplatFitSequence',
          view: previousFit,
          type: 'f32',
          value: '0.0',
          componentCount: 1
        })
      );
    }
    for (const [frameIndex, {fit, frameError}] of plans.entries()) {
      const warmStart = previousFit && {
        previousFit,
        initialize: frameIndex > 0,
        retain: frameIndex + 1 < plans.length
      };
      const tileScaledSquares = createTransientView(
        graph,
        `${fit.id}-tile-scaled-squares`,
        'float32',
        fit.layout.tileCount
      );
      nodes.push(
        ...getVolumeSplatFitNodes(graph, fit.id, fit.props, fit.layout, {
          tileScaledSquares,
          warmStart
        }),
        ...getVolumeSplatFitSequenceErrorNodes(
          graph,
          fit.id,
          {...fit.props.output, frameError},
          tileScaledSquares
        )
      );
    }
    return nodes;
  }
}
