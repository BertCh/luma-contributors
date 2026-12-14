// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_ADAM_STEP_MAXIMUM_ITERATIONS,
  type GPUAdamStepOutput
} from '../../analysis-core/kernels/gpu-adam-step';
import {GPU_ADAM_STEP_PARAMETER_LENGTH} from '../../analysis-core/kernels/adam-step-parameters';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSplatTileLayout} from '../operations/splat-frame-port';
import {createSplatTrainingNodes, type SplatTrainingPlan} from './splat-training-nodes';
import {
  GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_TRAINING_MAXIMUM_SPLATS,
  GPU_SPLAT_TRAINING_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_TRAINING_WEIGHT_LENGTH,
  SPLAT_TRAINING_ID,
  SPLAT_TRAINING_PARTIAL_LENGTH,
  SPLAT_TRAINING_TAPE_LENGTH,
  SPLAT_TRAINING_TILE_SIZE
} from './splat-training-parameters';

const STATUS_FIELDS = ['complete', 'invalidCount', 'candidateOverflow', 'approximation'] as const;
const OPTIMIZER_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount'
] as const;
// Eight local kernels, one small bitonic sort, up to eight integer reduction nodes, up to twelve
// fixed-order float reduction nodes, and two Adam nodes.
const MAXIMUM_TRAINING_COMMAND_NODES = 31;
/** The render and status kernels each bind eight storage views. */
const TRAINING_STORAGE_BINDING_COUNT = 8;

export type GPUSplatTrainingStepStatus = Required<
  GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    GPUCandidateStatusPort &
    GPUApproximationStatusPort
>;

export type GPUSplatTrainingStepOutput = {
  /** Row-major RGB rendered before the update. Provisional if status.complete is zero. */
  renderedColors: GraphDataView<'float32x3'>;
  /** Mean absolute error over all pixels and RGB channels before the update, or NaN if incomplete. */
  loss: GraphDataView<'float32'>;
  /** Per input splat: [R, G, B, opacity, meanX, meanY, covarianceXX, covarianceXY, covarianceYY]. */
  gradients: GraphDataView<'float32'>;
  /** Same order as optimizer.weights, ready for Adam. Both gradient views are NaN if incomplete. */
  optimizerGradients: GraphDataView<'float32'>;
  /**
   * Each field holds one uint32, rewritten every submission. complete certifies the pre-update
   * render, loss and gradients. invalidCount counts rejected splats and supervision pixels.
   * candidateOverflow marks a tile whose conservative list exceeded maximumTileSplats.
   * approximation is one because Gaussians have finite four-sigma support.
   */
  status: GPUSplatTrainingStepStatus;
  /**
   * Persistent Adam state. weights is read before any update and written in place. Per splat:
   * [R, G, B, opacityLogit, meanX, meanY, logDiagonalX, skew, logDiagonalY], where the
   * covariance is L L^T for lower-triangular L = [[exp(logDiagonalX), 0], [skew, exp(logDiagonalY)]].
   * Initialize firstMoment, secondMoment and all optimizer status scalars to zero for a new run.
   * Adam records losses by update count in lossHistory and may stop on plateau, budget or invalidity.
   * Accepted updates project weights into their supported ranges and keep Adam's updated moments.
   */
  optimizer: GPUAdamStepOutput;
};

export type GPUSplatTrainingStepProps = {
  id?: string;
  /** Explicit opt-in to a bounded scan of projected rows to construct each tile's candidate list. */
  search: 'exhaustive';
  /** Image shape in pixels, each axis from 1 to 256. Origin is the top-left pixel corner. */
  width: number;
  height: number;
  /** One finite camera-space depth per splat. Smaller depths compose first, ties use input order. */
  depths: GraphDataView<'float32'>;
  /** Row-major linear RGB reference image, with finite components in [0, 1]. */
  targetColors: GraphDataView<'float32x3'>;
  /** Native planar coordinates in image pixels. */
  spatialContext?: GPUSpatialContext;
  /** Tile candidate capacity, 1 through 64, default min(depths.length, 64). */
  maximumTileSplats?: number;
  /** Persistent Adam update budget, 1 through 10000. One submission attempts at most one update. */
  maximumIterations: number;
  /** Packed float32 view from getGPUAdamStepParameterValues. */
  optimizerParameters: GraphDataView<'float32'>;
  output: GPUSplatTrainingStepOutput;
};

/**
 * Reference-tier training for up to 256 already projected 2D Gaussian splats. Each 8×8 tile
 * composites a depth-ordered list over black, with alpha equal to sigmoid(opacityLogit) times
 * the unnormalized Gaussian inside four Mahalanobis standard deviations. Pixels sample at
 * [column + 0.5, row + 0.5]. L1 uses the zero subgradient for an exactly matched channel.
 *
 * The adjoint differentiates the projected model at fixed depth order and support membership,
 * using the interior branch's derivative exactly at the support boundary.
 * The physical covariance gradient's XY entry is for the single symmetric off-diagonal parameter.
 * An incomplete step publishes NaN loss and gradients and leaves weights and moments untouched.
 * The underlying Adam invalid state is sticky across replay. Reset optimizer state for a new fit.
 * RGB accumulation retains rounding residuals and scores supervision before rounding the public RGB.
 *
 * Compile-time: search, dimensions, spatialContext, view identities and shapes, maximumTileSplats,
 * and maximumIterations. Per-frame: depths, supervision, Adam settings and state contents.
 */
export class GPUSplatTrainingStep implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUSplatTrainingStepOutput;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount = MAXIMUM_TRAINING_COMMAND_NODES;

  private readonly plan: SplatTrainingPlan;
  private readonly bindings: Record<string, GraphDataView>;

  constructor(inputProps: GPUSplatTrainingStepProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'search',
      'width',
      'height',
      'depths',
      'targetColors',
      'spatialContext',
      'maximumTileSplats',
      'maximumIterations',
      'optimizerParameters',
      'output'
    ]);
    const id = props.id ?? SPLAT_TRAINING_ID;
    this.id = id;
    validateRequirement(id, props.search === 'exhaustive', "search must be 'exhaustive'");
    const {width, height, depths, targetColors, optimizerParameters, maximumIterations} = props;
    for (const [name, value] of [
      ['width', width],
      ['height', height]
    ] as const) {
      validateCapacity(id, name, value, 1, GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS);
    }
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['native']
    });
    validateRequirement(
      id,
      this.spatialContext.frame === undefined,
      'spatialContext.frame must be omitted for image pixels'
    );
    validateSinglePackedView(depths, ['float32'], `${id} depths`, id);
    const splatCount = depths.length;
    validateCapacity(id, 'depths.length', splatCount, 1, GPU_SPLAT_TRAINING_MAXIMUM_SPLATS);
    const maximumTileSplats =
      props.maximumTileSplats ?? Math.min(splatCount, GPU_SPLAT_TRAINING_MAXIMUM_TILE_SPLATS);
    validateCapacity(
      id,
      'maximumTileSplats',
      maximumTileSplats,
      1,
      GPU_SPLAT_TRAINING_MAXIMUM_TILE_SPLATS
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      1,
      GPU_ADAM_STEP_MAXIMUM_ITERATIONS
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateRequirement(id, props.output != null, 'output must be given');
    const capturedOutput = captureConstructionFields(props.output, [
      'renderedColors',
      'loss',
      'gradients',
      'optimizerGradients',
      'status',
      'optimizer'
    ]);
    validateRequirement(
      id,
      capturedOutput.status != null && typeof capturedOutput.status === 'object',
      'output.status must be an object'
    );
    const status = captureWritableStatusFields(id, capturedOutput.status, STATUS_FIELDS);
    validateRequirement(id, capturedOutput.optimizer != null, 'output.optimizer must be given');
    const capturedOptimizer = captureConstructionFields(capturedOutput.optimizer, [
      'weights',
      'firstMoment',
      'secondMoment',
      'lossHistory',
      'status'
    ]);
    validateRequirement(
      id,
      capturedOptimizer.status != null && typeof capturedOptimizer.status === 'object',
      'output.optimizer.status must be an object'
    );
    const optimizerStatus = captureWritableStatusFields(
      id,
      capturedOptimizer.status,
      OPTIMIZER_STATUS_FIELDS,
      'output.optimizer.status'
    );
    const optimizer = Object.freeze({...capturedOptimizer, status: optimizerStatus});
    const output = Object.freeze({...capturedOutput, status, optimizer});
    const pixelCount = width * height;
    const weightCount = splatCount * GPU_SPLAT_TRAINING_WEIGHT_LENGTH;
    const outputLayouts = [
      ['output.renderedColors', output.renderedColors, 'float32x3', pixelCount],
      ['output.loss', output.loss, 'float32', 1],
      ['output.gradients', output.gradients, 'float32', weightCount],
      ['output.optimizerGradients', output.optimizerGradients, 'float32', weightCount],
      ['output.optimizer.weights', optimizer.weights, 'float32', weightCount],
      ['output.optimizer.firstMoment', optimizer.firstMoment, 'float32', weightCount],
      ['output.optimizer.secondMoment', optimizer.secondMoment, 'float32', weightCount],
      ['output.optimizer.lossHistory', optimizer.lossHistory, 'float32', maximumIterations + 1],
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, status[name], 'uint32', 1] as const),
      ...OPTIMIZER_STATUS_FIELDS.map(
        name => [`output.optimizer.status.${name}`, optimizerStatus[name], 'uint32', 1] as const
      )
    ] as const;
    for (const [name, view, format, length] of [
      ['targetColors', targetColors, 'float32x3', pixelCount],
      ['optimizerParameters', optimizerParameters, 'float32', GPU_ADAM_STEP_PARAMETER_LENGTH],
      ...outputLayouts
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    const inputs = {depths, targetColors, optimizerParameters};
    const outputs = Object.fromEntries(outputLayouts.map(([name, view]) => [name, view]));
    // Read-only inputs can share bytes with each other. Each must be logically disjoint from
    // every writable port, regardless of which dispatch accesses those bytes.
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    for (const [name, view] of Object.entries(inputs)) {
      validateDisjointWritableViews(id, {...outputs, [name]: view}, {separateDispatches: true});
    }
    const validateDispatch = (
      writable: Record<string, GraphDataView>,
      readOnly: Record<string, GraphDataView> = {}
    ) => {
      validateDisjointWritableViews(id, writable);
      validateWritableBuffersDisjointFromReadOnly(id, writable, readOnly);
    };
    validateDispatch({'output.renderedColors': output.renderedColors}, {targetColors});
    validateDispatch({
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount,
      'output.status.candidateOverflow': status.candidateOverflow,
      'output.loss': output.loss
    });
    validateDispatch(
      {
        'output.gradients': output.gradients,
        'output.optimizerGradients': output.optimizerGradients,
        'output.status.approximation': status.approximation
      },
      {'output.status.complete': status.complete}
    );
    validateDispatch(
      {
        'output.optimizer.lossHistory': optimizer.lossHistory,
        ...Object.fromEntries(
          OPTIMIZER_STATUS_FIELDS.map(name => [
            `output.optimizer.status.${name}`,
            optimizerStatus[name]
          ])
        )
      },
      {'output.loss': output.loss, optimizerParameters}
    );
    validateDispatch(
      {
        'output.optimizer.firstMoment': optimizer.firstMoment,
        'output.optimizer.secondMoment': optimizer.secondMoment
      },
      {
        'output.optimizerGradients': output.optimizerGradients,
        optimizerParameters,
        'output.optimizer.status.iterationCount': optimizerStatus.iterationCount
      }
    );

    this.output = output;
    this.bindings = {...inputs, ...outputs};
    this.plan = {
      id,
      width,
      height,
      pixelCount,
      splatCount,
      maximumTileSplats,
      maximumIterations,
      depths,
      targetColors,
      optimizerParameters,
      output,
      ...getSplatTileLayout(width, height, SPLAT_TRAINING_TILE_SIZE)
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plan} = this;
    validateGraphChunkBindingRanges(graph, id, this.bindings);
    validateMaximumCount(
      id,
      'storage bindings per training kernel',
      TRAINING_STORAGE_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    for (const [name, wordCount] of [
      ['pixelTape', plan.pixelCount * plan.maximumTileSplats * SPLAT_TRAINING_TAPE_LENGTH],
      ['tileGradientPartials', plan.tileCount * plan.splatCount * SPLAT_TRAINING_PARTIAL_LENGTH]
    ] as const) {
      const byteLength = wordCount * Float32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce the image, splat count or tile candidate capacity'
      );
      validateCapacity(id, `${name} byteLength`, byteLength, 0, graph.device.limits.maxBufferSize);
    }
    return createSplatTrainingNodes(graph, plan);
  }
}
