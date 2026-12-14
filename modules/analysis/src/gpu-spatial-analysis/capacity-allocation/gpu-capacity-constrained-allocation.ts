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
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  CAPACITY_ALLOCATION_ID,
  CAPACITY_ALLOCATION_PARAMETER_LENGTH,
  GPU_CAPACITY_ALLOCATION_MAXIMUM_FACILITY_COUNT,
  GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS,
  GPU_CAPACITY_ALLOCATION_MAXIMUM_POINT_COUNT
} from './capacity-allocation-parameters';
import {createCapacityAllocationNodes} from './capacity-allocation-kernels';

const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'validity'
] as const;

export type GPUCapacityConstrainedAllocationStatus = Required<
  GPUIterationStatusPort & GPUApproximationStatusPort
> & {
  /** One when parameters, rows and total mass balance were usable. */
  validity: GPUStatusScalar;
};

export type GPUCapacityConstrainedAllocationOutput = {
  /** Facility row per point. Equal scores favor the lower row. Invalid solves write 0xffffffff. */
  facilityIds: GraphDataView<'uint32'>;
  /** Exact assigned mass per facility rounded to float32. Invalid solves write zero. */
  achievedMass: GraphDataView<'float32'>;
  /**
   * Power weights in squared coordinate units, with the first positive-capacity site's weight
   * fixed at zero. Zero-capacity sites have weight -Infinity. Invalid solves write NaN.
   */
  weights: GraphDataView<'float32'>;
  /**
   * Maximum absolute capacity deficit divided by capacity, measured before rounding
   * achievedMass, over positive capacities. Infinity for an invalid solve or float32 overflow.
   */
  maximumRelativeCapacityError: GraphDataView<'float32'>;
  status: GPUCapacityConstrainedAllocationStatus;
};

export type GPUCapacityConstrainedAllocationProps = {
  id?: string;
  /** Packed planar weighted point coordinates, e.g. cell centers with masses supplied separately. */
  demandPositions: GraphDataView<'float32x2'>;
  /** Nonnegative point mass, one per position. Each point's entire mass stays together. */
  demandMass: GraphDataView<'float32'>;
  /** Packed planar facility coordinates, in the same native coordinate space as the demand. */
  facilityPositions: GraphDataView<'float32x2'>;
  /** Nonnegative target mass, one per facility. Zero disables a site. */
  capacities: GraphDataView<'float32'>;
  /** Two float32 rows from getGPUCapacityConstrainedAllocationParameterValues. */
  parameters: GraphDataView<'float32'>;
  spatialContext?: GPUSpatialContext;
  /** Number of dual updates after the initial unweighted assignment. Defaults to 64. */
  maximumIterations?: number;
  output: GPUCapacityConstrainedAllocationOutput;
};

/**
 * Assigns weighted planar points to fixed facilities using squared-Euclidean power distance.
 * Damped dual subgradient ascent targets the supplied capacities. The facility search is
 * exhaustive under the named facility cap. Indivisible points may make the tolerance infeasible.
 * A valid solve always publishes a coherent assignment, even on budget exhaustion.
 *
 * Compile-time: id, view identities and shapes, spatialContext and maximumIterations.
 * Per-frame: demandPositions, demandMass, facilityPositions, capacities and parameters contents.
 * All outputs are caller-owned, in distinct buffers disjoint from inputs.
 */
export class GPUCapacityConstrainedAllocation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUCapacityConstrainedAllocationProps>;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(inputProps: GPUCapacityConstrainedAllocationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'demandPositions',
      'demandMass',
      'facilityPositions',
      'capacities',
      'parameters',
      'spatialContext',
      'maximumIterations',
      'output'
    ]);
    this.id = props.id ?? CAPACITY_ALLOCATION_ID;
    const id = this.id;
    const identity = {id, contributor: 'GPUCapacityConstrainedAllocation'};
    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must supply caller-owned views'
    );
    const output = captureConstructionFields(props.output, [
      'facilityIds',
      'achievedMass',
      'weights',
      'maximumRelativeCapacityError',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must supply five uint32 scalar views'
    );
    validateStatusFields(
      id,
      output.status,
      STATUS_FIELDS,
      field =>
        `output.status.${String(field)} has no writer; supported fields are ${STATUS_FIELDS.join(', ')}`
    );
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    this.props = Object.freeze({...props, output: Object.freeze({...output, status})});
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    this.maximumIterations = props.maximumIterations ?? 64;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS
    );
    // Three setup nodes, two publication nodes, four evaluation passes per diagram, and
    // one weight-update node for each diagram after the initial unweighted one.
    this.estimatedCommandNodeCount = 9 + 5 * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const inputViews = {
      demandPositions: props.demandPositions,
      demandMass: props.demandMass,
      facilityPositions: props.facilityPositions,
      capacities: props.capacities,
      parameters: props.parameters
    };
    const outputViews = {
      'output.facilityIds': output.facilityIds,
      'output.achievedMass': output.achievedMass,
      'output.weights': output.weights,
      'output.status.iterationCount': status.iterationCount,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.approximation': status.approximation,
      'output.status.validity': status.validity,
      'output.maximumRelativeCapacityError': output.maximumRelativeCapacityError
    };
    validateSinglePackedView(props.demandPositions, ['float32x2'], identity, 'demandPositions');
    validateSinglePackedView(props.facilityPositions, ['float32x2'], identity, 'facilityPositions');
    const pointCount = props.demandPositions.length;
    const facilityCount = props.facilityPositions.length;
    validateCapacity(
      id,
      'demandPositions.length',
      pointCount,
      1,
      GPU_CAPACITY_ALLOCATION_MAXIMUM_POINT_COUNT
    );
    validateCapacity(
      id,
      'facilityPositions.length',
      facilityCount,
      1,
      GPU_CAPACITY_ALLOCATION_MAXIMUM_FACILITY_COUNT
    );

    for (const [name, view, format, length] of [
      ['demandMass', props.demandMass, 'float32', pointCount],
      ['capacities', props.capacities, 'float32', facilityCount],
      ['parameters', props.parameters, 'float32', CAPACITY_ALLOCATION_PARAMETER_LENGTH],
      ['output.facilityIds', output.facilityIds, 'uint32', pointCount],
      ['output.achievedMass', output.achievedMass, 'float32', facilityCount],
      ['output.weights', output.weights, 'float32', facilityCount],
      ['output.status.iterationCount', status.iterationCount, 'uint32', 1],
      ['output.status.converged', status.converged, 'uint32', 1],
      ['output.status.iterationLimitReached', status.iterationLimitReached, 'uint32', 1],
      ['output.status.approximation', status.approximation, 'uint32', 1],
      ['output.status.validity', status.validity, 'uint32', 1],
      ['output.maximumRelativeCapacityError', output.maximumRelativeCapacityError, 'float32', 1]
    ] as const) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, length);
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const namesByBuffer = new Map<ReturnType<typeof getGraphViewBufferIdentity>, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      const buffer = getGraphViewBufferIdentity(view);
      const previous = namesByBuffer.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a buffer distinct from ${previous}`
      );
      namesByBuffer.set(buffer, name);
    }
    this.views = Object.freeze({...inputViews, ...outputViews});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    return createCapacityAllocationNodes(graph, this.id, this.props, this.maximumIterations);
  }
}
