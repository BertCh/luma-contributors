// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateSpatialStatisticsBindings} from './spatial-statistics-bindings';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {createSpatialStatisticsRowNode} from './spatial-statistics-row-dispatch';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  describeGPUSpatialWeights,
  type GPUSpatialWeights,
  type GPUSpatialWeightsInformation
} from './spatial-weights';
import {
  snapshotWeightsFields,
  snapshotWeightsPort,
  snapshotWeightsDescription,
  type WeightsPortSnapshot
} from './weights-construction-snapshot';
import {validateWeightsLogicalAliases} from './spatial-weights-aliases';
import {
  getGPUSpatialWeightsChunkDispatches,
  getGPUSpatialWeightsOrChunksViews,
  isGPUChunkedSpatialWeights,
  validateGPUSpatialWeightsOrChunks,
  type GPUChunkedSpatialWeights
} from './gpu-chunked-spatial-weights';
import {
  resolveSpatialWeightsValidationOptions,
  type SpatialWeightsValidationOptions
} from './spatial-weights-validation-options';

const OPERATION = 'GPUSpatialWeightsValidation';
const CHUNKED_OPERATION = 'GPUChunkedSpatialWeightsValidation';

/**
 * Bits of the per-row flags written by {@link GPUSpatialWeightsValidation}. A row's flags are the
 * bitwise OR of the violations found in it; 0 means the row satisfies every invariant.
 */
export const GPU_SPATIAL_WEIGHTS_VIOLATION = {
  /**
   * Bad offsets: `offsets[0] != 0` (reported on row 0), an offset that decreases (`offsets[i] >
   * offsets[i + 1]`, reported on row `i`), or `offsets[rows]` above the slot capacity (reported on
   * the last row).
   */
  offsets: 1,
  /** A neighbor row `>= columnCount` (the target-row count by default). */
  neighborRange: 2,
  /** Neighbor IDs of the row are not strictly ascending (a duplicate or a descending pair). */
  order: 4,
  /** Diagonal policy violation: forbidden self slot, or missing/nonunit required diagonal. */
  self: 8,
  /** A weight is NaN, infinite or negative. */
  weight: 16
} as const;

/** Properties for {@link GPUSpatialWeightsValidation}. */
export type GPUSpatialWeightsValidationProps<
  Weights extends GPUSpatialWeights | GPUChunkedSpatialWeights = GPUSpatialWeights
> = SpatialWeightsValidationOptions & {
  /** Prefix for generated node and transient IDs. Defaults to `'spatial-weights-validation'`. */
  id?: string;
  /**
   * Weights to check. Read only. Chunked weights run one rows dispatch per chunk (chunk `c`
   * checks its own offsets and capacity, and neighbor rows against columnCount), with the
   * per-row flags and the invalid count in global row order; the result does not depend on the
   * chunking.
   */
  weights: Weights;
  /** Caller-owned outputs. */
  output: GPUSpatialWeightsValidationOutput;
};

/** Caller-owned outputs of {@link GPUSpatialWeightsValidation}. */
export type GPUSpatialWeightsValidationOutput = {
  /**
   * Optional uint32 per row (length equal to the row count) receiving the violation bits of
   * {@link GPU_SPATIAL_WEIGHTS_VIOLATION}.
   */
  flags?: GraphDataView<'uint32'>;
  status: {
    /**
     * One-row uint32 receiving the number of rows with at least one violation. Zero means the
     * weights satisfy the declared CSR invariants, including columnCount and diagonal policy.
     */
    invalidCount: GraphDataView<'uint32'>;
  };
};

type ValidatedWeightsStatus<Status> = (Status extends object
  ? Omit<Status, 'invalidCount'>
  : Omit<NonNullable<GPUSpatialWeights['status']>, 'invalidCount'>) &
  GPUSpatialWeightsValidationOutput['status'];

type ValidatedWeights<Weights extends GPUSpatialWeights | GPUChunkedSpatialWeights> =
  Weights extends unknown
    ? Omit<Weights, 'information' | 'status'> & {
        information: GPUSpatialWeightsInformation;
        status: ValidatedWeightsStatus<Weights['status']>;
      }
    : never;

/**
 * Checks the {@link GPUSpatialWeights} invariants on the GPU, for CSR that was built elsewhere
 * and uploaded (producers in this package already guarantee them).
 *
 * Uploaded CSR must satisfy the invariants, because consumers rely on them without checking:
 * `findWeight` binary-searches the neighbor IDs of a row, so unsorted or duplicate IDs give wrong
 * `S1`, `S2` and symmetry counts. Run this node once after upload (the CSR rarely changes) and
 * read `output.status.invalidCount` before using the weights. There is no GPU sort or dedupe: fix the CSR on
 * the CPU (sort each row by neighbor row, merge duplicates by summing, repair the declared diagonal) and upload
 * it again.
 *
 * Checked per row `i`: `offsets[0] = 0`, offsets non-decreasing and `offsets[rows] <=
 * neighbors.length`; every neighbor row `< columnCount` (defaults to target-row count); neighbor rows strictly ascending within the row
 * (sorted, no duplicates); diagonal policy (defaults to forbid; allow accepts self slots;
 * require-unit requires one diagonal weight of exactly 1 per target row); every weight finite and `>= 0`. Slots past
 * `offsets[rows]` are not inspected.
 *
 * {@link GPUSpatialWeightsValidation.outputWeights} is `weights` with `invalidCount` attached to
 * its `status`.
 */
export class GPUSpatialWeightsValidation<
  Weights extends GPUSpatialWeights | GPUChunkedSpatialWeights = GPUSpatialWeights
> implements GPUCommandNodeProducer
{
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUSpatialWeightsValidationProps<Weights>;
  /** The checked weights with `status.invalidCount` attached. */
  readonly outputWeights: ValidatedWeights<Weights>;
  private readonly bindingProps: Readonly<
    GPUSpatialWeightsValidationProps<
      WeightsPortSnapshot<GPUSpatialWeights | GPUChunkedSpatialWeights>
    >
  >;

  constructor(props: GPUSpatialWeightsValidationProps<Weights>) {
    props = snapshotWeightsFields(props, ['id', 'weights', 'output', 'columnCount', 'diagonal']);
    const capturedWeights = snapshotWeightsDescription(props.weights);
    const capturedOutput = snapshotWeightsFields(props.output, ['flags', 'status']);
    props = Object.freeze({
      ...props,
      weights: capturedWeights,
      output: Object.freeze({
        ...capturedOutput,
        status: snapshotWeightsFields(capturedOutput.status, ['invalidCount'])
      })
    });
    const id =
      props.id ??
      (isGPUChunkedSpatialWeights(props.weights)
        ? 'chunked-spatial-weights-validation'
        : 'spatial-weights-validation');
    this.id = id;
    this.props = props;
    const rows = validateGPUSpatialWeightsOrChunks(id, props.weights);
    const options = resolveSpatialWeightsValidationOptions(id, rows, props);
    const bindingWeights: GPUSpatialWeights | GPUChunkedSpatialWeights = capturedWeights;
    this.bindingProps = Object.freeze({
      ...props,
      ...options,
      weights: snapshotWeightsPort(bindingWeights)
    });
    validateSinglePackedView(props.output.status.invalidCount, ['uint32'], `${id} invalidCount`);
    validateRequirement(
      id,
      props.output.status.invalidCount.length === 1,
      'output.status.invalidCount must hold exactly one uint32 row; use a one-word view'
    );
    if (props.output.flags) {
      validateSinglePackedView(props.output.flags, ['uint32'], `${id} flags`);
      if (props.output.flags.length !== rows) {
        throw new Error(`${id} flags length must equal the weights row count`);
      }
    }
    validateDisjointWritableViews(id, {
      flags: props.output.flags,
      invalidCount: props.output.status.invalidCount
    });
    validateGraphOutputsDisjointFromInputs(
      id,
      [props.output.status.invalidCount, props.output.flags],
      getGPUSpatialWeightsChunkDispatches(props.weights).flatMap(chunk => [
        chunk.weights.offsets,
        chunk.weights.neighbors,
        chunk.weights.weights
      ])
    );
    const statuses = [
      props.weights.status,
      ...getGPUSpatialWeightsChunkDispatches(props.weights).map(chunk => chunk.weights.status)
    ];
    validateWeightsLogicalAliases(
      id,
      {flags: props.output.flags, invalidCount: props.output.status.invalidCount},
      Object.fromEntries([
        ...getGPUSpatialWeightsOrChunksViews(props.weights, true).map((view, index) => [
          `input view ${index}`,
          view
        ]),
        ...statuses.flatMap((status, index) =>
          Object.entries(status ?? {}).map(([name, view]) => [
            `input status ${index}.${name}`,
            view
          ])
        )
      ])
    );
    const information = props.weights.information ?? {
      rowCount: rows,
      transform: 'unknown' as const,
      symmetric: 'unknown' as const
    };
    const describedWeights: Omit<Weights, 'information' | 'status'> = props.weights;
    // Both branches preserve the topology and replace the same metadata and status fields.
    this.outputWeights = (
      isGPUChunkedSpatialWeights(props.weights)
        ? {
            ...describedWeights,
            information,
            status: {...props.weights.status, invalidCount: props.output.status.invalidCount}
          }
        : describeGPUSpatialWeights(props.weights, {
            information,
            status: {invalidCount: props.output.status.invalidCount}
          })
    ) as ValidatedWeights<Weights>;
  }

  /** Returns the validation nodes in dependency order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateSpatialStatisticsBindings(graph, this.id, this.bindingProps, {
      'row scratch':
        getGPUSpatialWeightsChunkDispatches(this.bindingProps.weights).reduce(
          (total, dispatch) => total + dispatch.rowCount,
          0
        ) * 4
    });
    const {id} = this;
    const props = this.bindingProps;
    const {weights} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      ...getGPUSpatialWeightsOrChunksViews(weights, true),
      props.output.status.invalidCount,
      props.output.flags
    ]);
    const dispatches = getGPUSpatialWeightsChunkDispatches(weights);
    const rows = dispatches.reduce((total, dispatch) => total + dispatch.rowCount, 0);
    const {columnCount, diagonal} = resolveSpatialWeightsValidationOptions(id, rows, props);
    const violated = createTransientView(graph, `${id}-violated`, 'uint32', rows);
    const flags = props.output.flags ?? createTransientView(graph, `${id}-flags`, 'uint32', rows);
    const bits = GPU_SPATIAL_WEIGHTS_VIOLATION;
    const operation = isGPUChunkedSpatialWeights(weights) ? CHUNKED_OPERATION : OPERATION;
    const nodes: GPUCommandNode<Parameters>[] = dispatches.map(dispatch =>
      createSpatialStatisticsRowNode<Parameters>(graph, {
        rowBase: dispatch.rowStart,
        id: `${id}-rows${dispatch.isWhole ? '' : dispatch.idSuffix}`,
        operation,
        variant: 'rows',
        bindings: [
          {name: 'offsets', view: dispatch.weights.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: dispatch.weights.neighbors, type: 'u32', access: 'read'},
          {name: 'weights', view: dispatch.weights.weights, type: 'f32', access: 'read'},
          {name: 'flags', view: flags, type: 'u32', access: 'read_write'},
          {name: 'violated', view: violated, type: 'u32', access: 'read_write'}
        ],
        invocationCount: dispatch.rowCount,
        declarations: `${IS_FINITE_FLOAT_WGSL}
const COLUMNS: u32 = ${columnCount}u;
`,
        // `index` is the row inside the dispatch's chunk; `row` is the global row.
        body: `let row = index; let localRow = index - WEIGHTS_ROW_START;
  let begin = offsets[offsetsOffset + localRow];
  let end = offsets[offsetsOffset + localRow + 1u];
  var rowFlags = 0u;
  if ((localRow == 0u && begin != 0u) || begin > end || (localRow + 2u == arrayLength(&offsets) - offsetsOffset && end > CAPACITY)) {
    rowFlags |= ${bits.offsets}u;
  }
  var previous = 0u;
  var hasUnitDiagonal = false;
  for (var slot = begin; slot < min(end, CAPACITY); slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let weight = weights[weightsOffset + slot];
    if (neighbor >= COLUMNS) {
      rowFlags |= ${bits.neighborRange}u;
    }
    if (neighbor == row) {
      ${diagonal === 'forbid' ? `rowFlags |= ${bits.self}u;` : ''}
      ${diagonal === 'require-unit' ? `if (weight != 1.0) { rowFlags |= ${bits.self}u; }` : ''}
      hasUnitDiagonal = hasUnitDiagonal || weight == 1.0;
    }
    if (slot > begin && neighbor <= previous) {
      rowFlags |= ${bits.order}u;
    }
    if (!isFiniteFloat(weight) || weight < 0.0) {
      rowFlags |= ${bits.weight}u;
    }
    previous = neighbor;
  }
  ${diagonal === 'require-unit' ? `if (!hasUnitDiagonal) { rowFlags |= ${bits.self}u; }` : ''}
  flags[flagsOffset + row] = rowFlags;
  violated[violatedOffset + row] = select(0u, 1u, rowFlags != 0u);`
      })
    );
    nodes.push(
      ...new GPUReduction({
        id: `${id}-count`,
        input: violated,
        output: props.output.status.invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    return nodes;
  }
}
