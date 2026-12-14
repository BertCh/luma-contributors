// luma.gl contributors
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
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  validateWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {SEGMENT_WORKGROUP_SIZE} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  ABSOLUTE_POSE_CONSENSUS_ID,
  ABSOLUTE_POSE_PARAMETER_LENGTH,
  ABSOLUTE_POSE_TRANSFORM_LENGTH,
  ABSOLUTE_POSE_WORKGROUP_SIZE,
  DEFAULT_ABSOLUTE_POSE_HYPOTHESIS_BATCH_SIZE,
  DEFAULT_ABSOLUTE_POSE_ITERATIONS,
  MAXIMUM_ABSOLUTE_POSE_CORRESPONDENCE_COUNT,
  MAXIMUM_ABSOLUTE_POSE_INVOCATION_COUNT,
  POSE_STATISTIC_COUNT,
  getPoseLocalIterationBudget,
  validateAbsolutePoseMode,
  type GPUAbsolutePoseConsensusMode
} from './absolute-pose-consensus-parameters';
import {POSE_MODEL_WORDS} from './absolute-pose-consensus-kernels';
import {getAbsolutePoseConsensusNodes} from './absolute-pose-consensus-nodes';

const STATUS_FIELDS = ['iterationCount', 'converged', 'iterationLimitReached'] as const;

/** Optional auditing buffers in sample order (four slots per P3P sample, otherwise one). */
export type GPUAbsolutePoseHypothesisOutput = {
  /** Packed transform records. Unusable slots contain NaN in every component. */
  transforms: GraphDataView<'float32'>;
  inlierCount: GraphDataView<'uint32'>;
  /** Squared residuals truncated at the squared threshold. Unusable slots contain NaN. */
  truncatedCost: GraphDataView<'float32'>;
  /** Original row IDs for each draw, packed hypothesis-major with three or six IDs per sample. */
  sampleRows?: GraphDataView<'uint32'>;
};

export type GPUAbsolutePoseConsensusOutput = {
  /** 13 scalars: three consecutive [rotation row, translation component] tuples, then focal scale. */
  transform: GraphDataView<'float32'>;
  /** One word per correspondence, one iff it is an eligible inlier of the published transform. */
  inliers: GraphDataView<'uint32'>;
  inlierCount: GraphDataView<'uint32'>;
  truncatedCost: GraphDataView<'float32'>;
  /** One when a usable model has at least as many inliers as the solver's sample size. */
  validity: GraphDataView<'uint32'>;
  /** Refinement attempts and stopping flags. Sampling is separately bounded by hypothesisCount. */
  status: Required<GPUIterationStatusPort>;
  hypotheses?: GPUAbsolutePoseHypothesisOutput;
};

export type GPUAbsolutePoseConsensusProps = {
  mode: GPUAbsolutePoseConsensusMode;
  /** Pixel XY for cameras or Cartesian XYZ in the same linear units for rigid fitting. */
  target: GraphDataView<'float32x2'> | GraphDataView<'float32x3'>;
  id?: string;
  spatialContext?: GPUSpatialContext;
  /** Cartesian XYZ in a local, right-handed frame. Use a nearby origin for float32. */
  source: GraphDataView<'float32x3'>;
  /** Optional packed, one word per correspondence. Nonzero keeps a row. */
  mask?: GraphDataView<'uint32'>;
  /** Number of distinct-within-sample draws; rows may recur across draws. */
  hypothesisCount: number;
  /** Number of draws generated and scored in one batch. Defaults to 256 or hypothesisCount if smaller. */
  hypothesisBatchSize?: number;
  /** Total LO and final-refinement attempts. Zero publishes the consensus winner. */
  maximumIterations?: number;
  /** Packed by getGPUAbsolutePoseConsensusParameterValues. */
  parameters: GraphDataView<'uint32'>;
  output: GPUAbsolutePoseConsensusOutput;
};

/**
 * Fits world-to-camera pose (OpenCV axes) or source-to-target proper rigid motion.
 * Compile-time: mode, spatialContext, hypothesisCount, maximumIterations and view shapes.
 * Per-frame: source, target, optional mask and all packed parameter words.
 * Nonfinite and masked rows are excluded. A failed solve publishes zero validity/count/mask
 * and NaN transform/cost. A valid estimate survives refinement budget exhaustion.
 */
export class GPUAbsolutePoseConsensus implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUAbsolutePoseConsensusProps>;
  readonly maximumIterations: number;
  readonly hypothesisSlotCount: number;
  readonly hypothesisBatchSize: number;
  readonly correspondenceTileCount: number;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUAbsolutePoseConsensusProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'mode',
      'source',
      'target',
      'mask',
      'spatialContext',
      'hypothesisCount',
      'hypothesisBatchSize',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = snapshot.id ?? ABSOLUTE_POSE_CONSENSUS_ID;
    this.id = id;
    validateAbsolutePoseMode(id, snapshot.mode);
    validateRequirement(id, snapshot.output != null, 'output must supply the caller-owned views');
    validateRequirement(id, snapshot.source != null, 'source must be a packed float32x3 view');
    const output = captureConstructionFields(snapshot.output, [
      'transform',
      'inliers',
      'inlierCount',
      'truncatedCost',
      'validity',
      'status',
      'hypotheses'
    ]);
    validateRequirement(
      id,
      output.status != null,
      'output.status must supply iterationCount, converged and iterationLimitReached'
    );
    validateWritableStatusFields(id, output.status, STATUS_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    const hypotheses =
      output.hypotheses &&
      captureConstructionFields(output.hypotheses, [
        'transforms',
        'inlierCount',
        'truncatedCost',
        'sampleRows'
      ]);
    const spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      snapshot.spatialContext,
      {
        coordinateSpaces: ['planar'],
        metrics: ['native'],
        measure: 'distance'
      }
    );
    this.props = Object.freeze({
      ...snapshot,
      spatialContext,
      output: Object.freeze({...output, status, hypotheses})
    });
    this.maximumIterations = snapshot.maximumIterations ?? DEFAULT_ABSOLUTE_POSE_ITERATIONS;

    const rowCount = snapshot.source.length;
    const sampleSize = snapshot.mode === 'dlt' ? 6 : 3;
    const slotsPerSample = snapshot.mode === 'p3p' ? 4 : 1;
    this.correspondenceTileCount = Math.ceil(rowCount / ABSOLUTE_POSE_WORKGROUP_SIZE);
    validateCapacity(
      id,
      'source.length',
      rowCount,
      sampleSize,
      MAXIMUM_ABSOLUTE_POSE_CORRESPONDENCE_COUNT
    );
    const hypothesisLimit = Math.floor(
      MAXIMUM_ABSOLUTE_POSE_INVOCATION_COUNT /
        (this.correspondenceTileCount * ABSOLUTE_POSE_WORKGROUP_SIZE * slotsPerSample)
    );
    validateCapacity(id, 'hypothesisCount', snapshot.hypothesisCount, 1, hypothesisLimit);
    this.hypothesisSlotCount = slotsPerSample * snapshot.hypothesisCount;
    this.hypothesisBatchSize =
      snapshot.hypothesisBatchSize ??
      Math.min(snapshot.hypothesisCount, DEFAULT_ABSOLUTE_POSE_HYPOTHESIS_BATCH_SIZE);
    validateCapacity(
      id,
      'hypothesisBatchSize',
      this.hypothesisBatchSize,
      1,
      snapshot.hypothesisCount
    );

    validateCapacity(id, 'maximumIterations', this.maximumIterations, 0, Number.MAX_SAFE_INTEGER);
    const batchCount = Math.ceil(snapshot.hypothesisCount / this.hypothesisBatchSize);
    this.estimatedCommandNodeCount = getCommandNodeCount(
      this.correspondenceTileCount,
      slotsPerSample * this.hypothesisBatchSize,
      batchCount,
      this.maximumIterations,
      Boolean(hypotheses),
      snapshot.mode === 'rigid'
    );
    validateCommandNodeBudget(
      `${id} maximumIterations and hypothesisBatchSize`,
      this.estimatedCommandNodeCount
    );

    const inputs = [
      this.checkView('source', snapshot.source, 'float32x3', rowCount),
      this.checkView(
        'target',
        snapshot.target,
        snapshot.mode === 'rigid' ? 'float32x3' : 'float32x2',
        rowCount
      ),
      this.checkView('parameters', snapshot.parameters, 'uint32', ABSOLUTE_POSE_PARAMETER_LENGTH),
      ...(snapshot.mask ? [this.checkView('mask', snapshot.mask, 'uint32', rowCount)] : [])
    ];
    const outputs = [
      this.checkView(
        'output.transform',
        output.transform,
        'float32',
        ABSOLUTE_POSE_TRANSFORM_LENGTH
      ),
      this.checkView('output.inliers', output.inliers, 'uint32', rowCount),
      this.checkView('output.inlierCount', output.inlierCount, 'uint32', 1),
      this.checkView('output.truncatedCost', output.truncatedCost, 'float32', 1),
      this.checkView('output.validity', output.validity, 'uint32', 1),
      ...STATUS_FIELDS.map(field =>
        this.checkView(`output.status.${field}`, status[field], 'uint32', 1)
      ),
      ...(hypotheses
        ? [
            this.checkView(
              'output.hypotheses.transforms',
              hypotheses.transforms,
              'float32',
              this.hypothesisSlotCount * ABSOLUTE_POSE_TRANSFORM_LENGTH
            ),
            this.checkView(
              'output.hypotheses.inlierCount',
              hypotheses.inlierCount,
              'uint32',
              this.hypothesisSlotCount
            ),
            this.checkView(
              'output.hypotheses.truncatedCost',
              hypotheses.truncatedCost,
              'float32',
              this.hypothesisSlotCount
            ),
            ...(hypotheses.sampleRows
              ? [
                  this.checkView(
                    'output.hypotheses.sampleRows',
                    hypotheses.sampleRows,
                    'uint32',
                    snapshot.hypothesisCount * sampleSize
                  )
                ]
              : [])
          ]
        : [])
    ];
    const outputNames = new Map<ReturnType<typeof getGraphViewBufferIdentity>, string>();
    for (const [name, view] of outputs) {
      const identity = getGraphViewBufferIdentity(view);
      const previous = outputNames.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `output views must use distinct buffers: ${previous} and ${name} share storage`
      );
      outputNames.set(identity, name);
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      outputs.map(([, view]) => view),
      inputs.map(([, view]) => view)
    );
    this.views = [...inputs, ...outputs];
  }

  /** Builds the 3D–3D entry point using an XYZ target view. */
  static fromRigidCorrespondences(
    props: Omit<GPUAbsolutePoseConsensusProps, 'mode' | 'target'> & {
      target: GraphDataView<'float32x3'>;
    }
  ): GPUAbsolutePoseConsensus {
    return new GPUAbsolutePoseConsensus({...props, mode: 'rigid'});
  }

  private readonly views: readonly (readonly [name: string, view: GraphDataView])[];

  private checkView(
    name: string,
    view: GraphDataView,
    format: 'float32' | 'float32x2' | 'float32x3' | 'uint32',
    length: number
  ): readonly [string, GraphDataView] {
    validateRequirement(
      this.id,
      view != null,
      `${name} must be a packed ${format} view of length ${length}`
    );
    validateSinglePackedView(view, [format], `${this.id} ${name}`);
    validateCapacity(this.id, `${name}.length`, view.length, length, length);
    return [name, view];
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, Object.fromEntries(this.views));
    const validateStorage = (name: string, byteLength: number) => {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        name,
        byteLength,
        'Reduce hypothesisBatchSize or correspondence count'
      );
      validateCapacity(
        this.id,
        `${name} byteLength (device.limits.maxBufferSize)`,
        byteLength,
        0,
        graph.device.limits.maxBufferSize
      );
    };
    const batchSlots = (this.props.mode === 'p3p' ? 4 : 1) * this.hypothesisBatchSize;
    validateStorage('hypothesisBatchSize transform slots', batchSlots * POSE_MODEL_WORDS * 4);
    validateStorage(
      'hypothesisBatchSize score tiles',
      batchSlots * this.correspondenceTileCount * 2 * 4
    );
    if (this.maximumIterations > 0) {
      validateStorage(
        'source.length refinement tiles',
        POSE_STATISTIC_COUNT * Math.ceil(this.props.source.length / SEGMENT_WORKGROUP_SIZE) * 4
      );
    }
    return getAbsolutePoseConsensusNodes(graph, this);
  }
}

function getReductionPassCount(count: number): number {
  let passes = 0;
  while (count > 1) {
    count = Math.ceil(count / ABSOLUTE_POSE_WORKGROUP_SIZE);
    passes++;
  }
  return passes;
}

function getCommandNodeCount(
  tiles: number,
  batchSlots: number,
  batchCount: number,
  iterations: number,
  audit: boolean,
  rigid: boolean
): number {
  const tilePasses = getReductionPassCount(tiles);
  // Each upstream rank reduction uses at most one pass per 256-way level and a publication
  // pass. Bound it by the larger number of 64-way levels plus two scalar/copy passes.
  const rankPassAllowance = 3 * (getReductionPassCount(batchSlots) + 2);
  // Each batch generates and scores, writes three rank keys, and opens refinement.
  const batchPasses = 6 + tilePasses + Number(audit);
  const refinementPassAllowance = 5 + 3 * tilePasses + (rigid ? 1 + tilePasses : 0);
  const localBudget = getPoseLocalIterationBudget(iterations);
  const scheduledRounds = batchCount * Math.ceil(localBudget / batchCount) + iterations;
  return (
    4 + batchCount * (batchPasses + rankPassAllowance) + scheduledRounds * refinementPassAllowance
  );
}
