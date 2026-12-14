// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureContributorProps,
  captureWritableStatusFields
} from '../analysis-core/kernels/construction-snapshot';
import {snapshotRasterGrid} from './raster-band-utils';
import {validateRasterStorageBindings} from './raster-grid/raster-storage-preflight';
import {validateGPUStatusPort} from '../analysis-core/contracts/status';
import {
  getGraphOutputViews,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../analysis-core/kernels/gpu-contributor-utils';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {createWGSLKernelNode} from '../analysis-core/kernels/wgsl-kernel-nodes';
import {
  requireRasterLength,
  validateRasterExpansionViews,
  validateRasterExpansionPorts,
  validateRasterExpansionGraph,
  type RasterIterationStatusOutputs
} from './raster-expansion-utils';
import {
  createIterationGateNode,
  createIterationResetNode,
  createIterationState,
  getIterationCondition
} from '../analysis-core/kernels/iteration-gate/index';
import {GPU_DISTANCE_FIELD_MAXIMUM_DIMENSION} from './distance-field/distance-field-parameters';
import {getRasterMedialAxisNodes} from './raster-medial-axis';

/** Default number of thinning iterations, each made of two Zhang-Suen sub-iterations. */
const DEFAULT_MAXIMUM_ITERATIONS = 64;

export type GPURasterSkeletonProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: GraphDataView<'uint32'>;
  /** Thinning iterations before the run stops unconverged. Default 64; at most 10,920 (the command node budget). */
  maximumIterations?: number;
  output: {skeleton: GraphDataView<'uint32'>; status: RasterIterationStatusOutputs};
};
/**
 * Zhang–Suen two-subiteration thinning. Foreground is nonzero; the exterior is background.
 * The conditions are those of Zhang and Suen (1984) unchanged, so the result has the known
 * properties of that algorithm: an isolated 2 x 2 block is deleted completely (each of its pixels
 * has three neighbours and one 0-to-1 transition, and each sub-iteration removes two of them),
 * two-pixel-thick strokes can vanish, and the ends of a thick bar are eroded. Use
 * `GPURasterMedialAxis` when every component must keep a centre.
 * Iterations after convergence dispatch no work, and the current skeleton is always published;
 * check `status.converged` to know whether thinning finished. One extra iteration after the
 * budget only tests for a fixed point and never thins: the published skeleton is the state after
 * at most `maximumIterations` iterations, and `status.iterationCount` counts that test too.
 */
export class GPURasterSkeleton implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPURasterSkeletonProps;
  /** Command nodes `getCommandNodes` returns; checked against the node budget. */
  readonly estimatedCommandNodeCount: number;
  private readonly roundCount: number;

  constructor(inputProps: GPURasterSkeletonProps) {
    const {id, props} = captureContributorProps(inputProps, 'raster-skeleton', {
      grid: snapshotRasterGrid,
      input: true,
      maximumIterations: true,
      output: {
        skeleton: true,
        status: (status, contributorId) =>
          captureWritableStatusFields(contributorId, status, [
            'iterationCount',
            'converged',
            'iterationLimitReached'
          ])
      }
    });
    this.id = id;
    this.props = props;
    validateRasterExpansionPorts(
      id,
      props,
      {
        input: ['uint32'],
        'output.skeleton': ['uint32'],
        'output.status.converged': ['uint32'],
        'output.status.iterationLimitReached': ['uint32'],
        'output.status.iterationCount': ['uint32']
      },
      ['output.status.iterationLimitReached', 'output.status.iterationCount']
    );
    const count = validateRasterExpansionViews(
      id,
      props.grid,
      [props.input],
      getGraphOutputViews(props.output)
    );
    requireRasterLength(props.input, count, id, 'input');
    requireRasterLength(props.output.skeleton, count, id, 'output.skeleton');
    requireRasterLength(props.output.status.converged, 1, id, 'output.status.converged');
    requireRasterLength(
      props.output.status.iterationLimitReached,
      1,
      id,
      'output.status.iterationLimitReached'
    );
    requireRasterLength(props.output.status.iterationCount, 1, id, 'output.status.iterationCount');
    validateGPUStatusPort(id, props.output.status);
    const maximumIterations = props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    validateRequirement(
      id,
      Number.isInteger(maximumIterations) && maximumIterations > 0,
      'maximumIterations must be a positive integer'
    );
    // Initialize, reset, status and publish, plus two sub-iterations and one gate per iteration.
    this.roundCount = maximumIterations + 1;
    this.estimatedCommandNodeCount = 4 + 3 * this.roundCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    const storageCellCount = storageProps.grid.width * storageProps.grid.height;
    validateRasterStorageBindings(
      graph,
      this.id,
      [storageProps.input, ...getRasterPreflightOutputViews(storageProps.output)],
      {'thinning planes': storageCellCount * 4, 'iteration state': 16}
    );

    const {id, props, roundCount} = this;
    const {grid, output} = props;
    const count = grid.width * grid.height;
    validateRasterExpansionGraph(id, graph, [props.input, ...getGraphOutputViews(output)]);
    const first = createTransientView(graph, `${id}-first`, 'uint32', count);
    const second = createTransientView(graph, `${id}-second`, 'uint32', count);
    const operation = 'GPURasterSkeleton';
    const state = createIterationState<Parameters>(graph, `${id}-rounds`, operation, count);
    const declarations = `const WIDTH: u32 = ${grid.width}u;
const HEIGHT: u32 = ${grid.height}u;

// Value of the neighbor on side 0..7 (clockwise from north); outside the raster is background.
fn getNeighborValue(index: u32, side: u32) -> u32 {
  let columns = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
  let rows = array<i32, 8>(-1, -1, 0, 1, 1, 1, 0, -1);
  let column = i32(index % WIDTH) + columns[side];
  let row = i32(index / WIDTH) + rows[side];
  if (column < 0 || row < 0 || column >= i32(WIDTH) || row >= i32(HEIGHT)) { return 0u; }
  return previous[previousOffset + u32(row) * WIDTH + u32(column)];
}

// Zhang-Suen deletion test for sub-iteration phase 0 or 1.
fn shouldRemove(index: u32, phase: u32) -> bool {
  var neighborhood: array<u32, 8>;
  var neighbors = 0u;
  var transitions = 0u;
  for (var side = 0u; side < 8u; side++) {
    neighborhood[side] = getNeighborValue(index, side);
    neighbors += neighborhood[side];
  }
  for (var side = 0u; side < 8u; side++) {
    transitions += u32(neighborhood[side] == 0u && neighborhood[(side + 1u) % 8u] != 0u);
  }
  if (neighbors < 2u || neighbors > 6u || transitions != 1u) { return false; }
  if (phase == 0u) {
    return neighborhood[0] * neighborhood[2] * neighborhood[4] == 0u
      && neighborhood[2] * neighborhood[4] * neighborhood[6] == 0u;
  }
  return neighborhood[0] * neighborhood[2] * neighborhood[6] == 0u
    && neighborhood[0] * neighborhood[4] * neighborhood[6] == 0u;
}`;
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode(graph, {
        id: `${id}-initialize`,
        operation,
        invocationCount: count,
        bindings: [
          {name: 'input', view: props.input, type: 'u32', access: 'read'},
          {name: 'first', view: first, type: 'u32', access: 'read_write'}
        ],
        body: 'first[firstOffset+index]=u32(input[inputOffset+index]!=0u);'
      }),
      createIterationResetNode<Parameters>(graph, {id: `${id}-reset`, operation, state})
    ];
    // One extra iteration tests whether the final skeleton is a fixed point. Each iteration is
    // two dependent sub-iterations, so the loop gates per iteration, not per group of rounds.
    // The test reads the budgeted plane and writes neither plane, so the published skeleton is
    // the state after at most maximumIterations iterations. Both of its phases read `first`: when
    // phase 0 finds a deletion the plane is not a fixed point whatever phase 1 sees, and when it
    // finds none, phase 1 would have read the same plane.
    for (let iteration = 0; iteration < roundCount; iteration++) {
      const verification = iteration === roundCount - 1;
      for (let phase = 0; phase < 2; phase++) {
        const nodeId = `${id}-${iteration}-${phase}`;
        const {condition, extraResources} = getIterationCondition<Parameters>(state, nodeId);
        nodes.push(
          createWGSLKernelNode(graph, {
            id: nodeId,
            operation,
            variant: `${verification ? 'verification' : 'thinning'}-phase-${phase}`,
            invocationCount: count,
            bindings: [
              {
                name: 'previous',
                view: phase === 0 || verification ? first : second,
                type: 'u32',
                access: 'read'
              },
              ...(!verification
                ? [
                    {
                      name: 'next',
                      view: phase === 0 ? second : first,
                      type: 'u32',
                      access: 'read_write'
                    } as const
                  ]
                : []),
              {name: 'status', view: state.status, type: 'atomic<u32>', access: 'read_write'}
            ],
            declarations,
            body: `let original = previous[previousOffset + index];
  let remove = original != 0u && shouldRemove(index, ${phase}u);
  ${verification ? '' : 'next[nextOffset + index] = select(original, 0u, remove);'}
  if (remove) { atomicOr(&status[statusOffset], 1u); }`,
            condition,
            extraResources
          })
        );
      }
      nodes.push(
        createIterationGateNode<Parameters>(graph, {
          id: `${id}-gate-${iteration}`,
          operation,
          state,
          maximumIterations: roundCount
        })
      );
    }
    const statusBindings = [
      {name: 'status', view: state.status, type: 'u32' as const, access: 'read' as const},
      {
        name: 'converged',
        view: output.status.converged,
        type: 'u32' as const,
        access: 'read_write' as const
      },
      ...(output.status.iterationLimitReached
        ? [
            {
              name: 'iterationLimitReached',
              view: output.status.iterationLimitReached,
              type: 'u32' as const,
              access: 'read_write' as const
            }
          ]
        : []),
      ...(output.status.iterationCount
        ? [
            {
              name: 'iterationCount',
              view: output.status.iterationCount,
              type: 'u32' as const,
              access: 'read_write' as const
            }
          ]
        : [])
    ];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-status`,
        operation,
        variant: 'iteration-status',
        invocationCount: 1,
        bindings: statusBindings,
        body: `converged[convergedOffset] = status[statusOffset + 3u];
  ${output.status.iterationLimitReached ? 'iterationLimitReached[iterationLimitReachedOffset] = 1u - status[statusOffset + 3u];' : ''}
  ${output.status.iterationCount ? 'iterationCount[iterationCountOffset] = status[statusOffset + 2u];' : ''}`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation,
        invocationCount: count,
        bindings: [
          {name: 'first', view: first, type: 'u32', access: 'read'},
          {name: 'skeleton', view: output.skeleton, type: 'u32', access: 'read_write'}
        ],
        // The current skeleton is always published; status.converged says whether thinning finished.
        body: 'skeleton[skeletonOffset+index]=first[firstOffset+index];'
      })
    );
    return nodes;
  }
}

export type GPURasterMedialAxisProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: GraphDataView<'uint32'>;
  output: {medialAxis: GraphDataView<'uint32'>; radius: GraphDataView<'float32'>};
};
/**
 * Discrete maximal-inscribed-disk centers and their Euclidean radii in pixel units. All exterior
 * pixels are background. A disk center is removed only when its disk is contained in another
 * foreground disk; even-width plateaus can retain several centers. This is a maximal-disk medial
 * axis, distinct from topology-preserving one-pixel thinning. An exact banded distance transform
 * finds the nearest background center, then an integer primitive-lattice-step test classifies
 * each disk independently. Storage is linear in the number of cells; each dimension is at most
 * 32768 and the distance-transform scratch must fit the device's storage binding limits.
 *
 * Containment uses exact integer squared distances, correcting the previous all-pairs float32
 * comparison at tangent disks. Radii are correctly rounded float32 values in pixel units;
 * the grid affine does not rescale them. No thinning or approximate distance transform is used.
 */
export class GPURasterMedialAxis implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPURasterMedialAxisProps;
  constructor(inputProps: GPURasterMedialAxisProps) {
    const {id, props} = captureContributorProps(inputProps, 'raster-medial-axis', {
      grid: snapshotRasterGrid,
      input: true,
      output: {medialAxis: true, radius: true}
    });
    this.id = id;
    this.props = props;
    validateRasterExpansionPorts(this.id, props, {
      input: ['uint32'],
      'output.medialAxis': ['uint32'],
      'output.radius': ['float32']
    });
    const count = validateRasterExpansionViews(
      this.id,
      props.grid,
      [props.input],
      getGraphOutputViews(props.output)
    );
    // Squared pixel offsets, including the virtual exterior, must fit uint32 exactly.
    validateMaximumCount(
      this.id,
      'grid.width',
      props.grid.width,
      GPU_DISTANCE_FIELD_MAXIMUM_DIMENSION
    );
    validateMaximumCount(
      this.id,
      'grid.height',
      props.grid.height,
      GPU_DISTANCE_FIELD_MAXIMUM_DIMENSION
    );
    requireRasterLength(props.input, count, this.id, 'input');
    requireRasterLength(props.output.medialAxis, count, this.id, 'output.medialAxis');
    requireRasterLength(props.output.radius, count, this.id, 'output.radius');
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateRasterExpansionGraph(id, graph, [props.input, ...getGraphOutputViews(props.output)]);
    return getRasterMedialAxisNodes(graph, id, props);
  }
}
