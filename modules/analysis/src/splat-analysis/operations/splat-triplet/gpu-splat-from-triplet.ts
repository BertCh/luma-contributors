// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUReduction,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUInvalidStatusPort,
  GPUUncertaintyStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode, createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSplatTransformReductionNodeCount} from '../gpu-splat-transform-validity';
import {validateSplatWritableStatus} from '../splat-scene';
import {getSplatFromTripletBody, SPLAT_FROM_TRIPLET_WGSL} from './splat-triplet-kernels';
import {GPU_SPLAT_TRIPLET_MAXIMUM_ROWS} from './splat-triplet-limits';
import {
  createSplatTripletIdentityNode,
  preflightSplatTripletBindings,
  validateSplatTripletOutputBuffers,
  validateSplatTripletView,
  type GPUSplatTripletIdentity,
  type GPUSplatTripletInput
} from './splat-triplet-ports';

const DEFAULT_IDENTIFIER = 'gpu-splat-from-triplet';
const OPERATION = 'GPUSplatFromTriplet';
const STATUS_FIELDS = ['invalidCount', 'unresolvedCount'] as const;

/** Caller-owned Gaussian moments, oriented normals, metadata, and triplet diagnostics. */
export type GPUSplatFromTripletOutput = GPUSplatTripletIdentity & {
  /** One float32x3 centre per triplet. */
  positions: GraphDataView<'float32x3'>;
  /** Two float32x3 rows per triplet: [xx, xy, xz] followed by [yy, yz, zz]. */
  covariance: GraphDataView<'float32x3'>;
  /** One float32x3 unit normal per usable triplet, oriented by its point order. */
  normals: GraphDataView<'float32x3'>;
  /** One uint32 row per triplet. One for usable moments, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** One uint32 row per triplet. One on unmasked degenerate geometry, zero otherwise. */
  degenerate: GraphDataView<'uint32'>;
  /** invalidCount counts unmasked numeric failures. unresolvedCount sums degenerate rows. */
  status: Required<
    Pick<GPUInvalidStatusPort & GPUUncertaintyStatusPort, (typeof STATUS_FIELDS)[number]>
  >;
};

/** Construction props for {@link GPUSplatFromTriplet}. */
export type GPUSplatFromTripletProps = {
  /** Graph node and scratch resource ID prefix. */
  id?: string;
  /** Deformed points in the original triplet order, with associated IDs. */
  triplets: GPUSplatTripletInput;
  /** Local Cartesian context, defaulting to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Packed destinations on separate buffers, disjoint from inputs. */
  output: GPUSplatFromTripletOutput;
};

/**
 * Reconstructs each flat Gaussian from the centre point and two displaced one-sigma
 * endpoints. In the GASP inverse, the first edge a is retained and the second edge is projected
 * perpendicular to a. With the projected edge bPerpendicular, the flat covariance is
 * a a^T + bPerpendicular bPerpendicular^T. The normal follows the deformed winding after
 * reflection. The mathematical covariance has zero variance along that normal.
 *
 * Geometry is degenerate when an edge is zero or the sine of the winding angle is at
 * most 2^-12. Nonfinite points or differences, or nonzero edges whose largest component is
 * outside [2^-63, 2^63], are invalid. The range applies to float32 differences of the packed
 * points. For finite edges, a zero edge takes precedence over the magnitude check.
 * Degenerate output carries the centre and zero normal/covariance.
 * Packed covariances must certify positive semidefiniteness and retain at least two positive
 * variances. A rounding-induced negative eigenvalue, loss of the second variance, or an
 * indeterminate determinant sign counts as invalid, including for a usable input triangle.
 * Masked and invalid geometry is zero. All paths preserve row and ID order.
 *
 * Compile-time: id, spatialContext, packed view identities and sizes, and presence of a mask.
 * Per-frame: all view contents. Use forward validity as the input mask when reconstructing
 * triplets produced by GPUSplatToTriplet and consult that pass's invalidCount separately.
 */
export class GPUSplatFromTriplet implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly props: Readonly<GPUSplatFromTripletProps>;
  private readonly views;

  constructor(props: GPUSplatFromTripletProps) {
    const fields = captureConstructionFields(props, ['id', 'triplets', 'spatialContext', 'output']);
    const identifier = fields.id ?? DEFAULT_IDENTIFIER;
    const identity = {id: identifier, contributor: OPERATION};
    validateRequirement(identifier, fields.triplets != null, 'triplets must be given');
    validateRequirement(identifier, fields.output != null, 'output must be given');
    const triplets = captureConstructionFields(fields.triplets, [
      'positions',
      'materialIds',
      'sourceIds',
      'mask'
    ]);
    const outputPorts = captureConstructionFields(fields.output, [
      'positions',
      'covariance',
      'normals',
      'validity',
      'degenerate',
      'materialIds',
      'sourceIds',
      'status'
    ]);
    validateSplatWritableStatus(identifier, outputPorts.status, STATUS_FIELDS);
    const status = captureWritableStatusFields(identifier, outputPorts.status, STATUS_FIELDS);
    const output = Object.freeze({...outputPorts, status});
    validateSplatTripletView(identity, 'triplets.sourceIds', triplets.sourceIds, 'uint32');
    const rowCount = triplets.sourceIds.length;
    validateCapacity(
      identifier,
      'triplets.sourceIds.length',
      rowCount,
      0,
      GPU_SPLAT_TRIPLET_MAXIMUM_ROWS
    );
    validateSplatTripletView(
      identity,
      'triplets.positions',
      triplets.positions,
      'float32x3',
      3 * rowCount
    );
    validateSplatTripletView(
      identity,
      'triplets.materialIds',
      triplets.materialIds,
      'uint32',
      rowCount
    );
    if (triplets.mask !== undefined) {
      validateSplatTripletView(identity, 'triplets.mask', triplets.mask, 'uint32', rowCount);
    }
    validateSplatTripletView(identity, 'output.positions', output.positions, 'float32x3', rowCount);
    validateSplatTripletView(
      identity,
      'output.covariance',
      output.covariance,
      'float32x3',
      2 * rowCount
    );
    validateSplatTripletView(identity, 'output.normals', output.normals, 'float32x3', rowCount);
    validateSplatTripletView(identity, 'output.validity', output.validity, 'uint32', rowCount);
    validateSplatTripletView(identity, 'output.degenerate', output.degenerate, 'uint32', rowCount);
    validateSplatTripletView(identity, 'output.materialIds', output.materialIds, 'uint32', rowCount);
    validateSplatTripletView(identity, 'output.sourceIds', output.sourceIds, 'uint32', rowCount);
    validateSplatTripletView(
      identity,
      'output.status.invalidCount',
      status.invalidCount,
      'uint32',
      1
    );
    validateSplatTripletView(
      identity,
      'output.status.unresolvedCount',
      status.unresolvedCount,
      'uint32',
      1
    );
    this.views = {
      inputs: {
        'triplets.positions': triplets.positions,
        'triplets.materialIds': triplets.materialIds,
        'triplets.sourceIds': triplets.sourceIds,
        'triplets.mask': triplets.mask
      },
      outputs: {
        'output.positions': output.positions,
        'output.covariance': output.covariance,
        'output.normals': output.normals,
        'output.validity': output.validity,
        'output.degenerate': output.degenerate,
        'output.materialIds': output.materialIds,
        'output.sourceIds': output.sourceIds
      },
      status: {
        'output.status.invalidCount': status.invalidCount,
        'output.status.unresolvedCount': status.unresolvedCount
      }
    };
    validateSplatTripletOutputBuffers(identifier, this.views.inputs, {
      ...this.views.outputs,
      ...this.views.status
    });
    const spatialContext = resolveGPUSpatialContext(identifier, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    this.id = identifier;
    this.props = Object.freeze({...fields, triplets, output, spatialContext});
    this.estimatedCommandNodeCount =
      rowCount === 0 ? 2 : 2 + 2 * getSplatTransformReductionNodeCount(rowCount);
    validateCommandNodeBudget(identifier, this.estimatedCommandNodeCount);
  }

  /** Declares triplet recovery, identity copies, and the parallel diagnostic totals. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {triplets, output} = this.props;
    const rowCount = triplets.sourceIds.length;
    const {invalidCount, unresolvedCount} = output.status;
    const {inputs, outputs, status} = this.views;
    preflightSplatTripletBindings(
      graph,
      this.id,
      inputs,
      outputs,
      status,
      rowCount,
      triplets.mask ? 8 : 7
    );
    if (rowCount === 0) {
      return STATUS_FIELDS.map(field =>
        createFillNode(graph, {
          id: `${this.id}-clear-${field}`,
          operation: OPERATION,
          view: output.status[field],
          type: 'u32',
          value: '0u'
        })
      );
    }
    const invalidRows = createTransientView(graph, `${this.id}-invalid-rows`, 'uint32', rowCount);
    return [
      createWGSLKernelNode(graph, {
        id: `${this.id}-reconstruct`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          {name: 'tripletPositions', view: triplets.positions, type: 'f32', access: 'read'},
          ...(triplets.mask
            ? [{name: 'tripletMask', view: triplets.mask, type: 'u32', access: 'read'} as const]
            : []),
          {name: 'outputPositions', view: output.positions, type: 'f32', access: 'read_write'},
          {name: 'outputCovariance', view: output.covariance, type: 'u32', access: 'read_write'},
          {name: 'outputNormals', view: output.normals, type: 'f32', access: 'read_write'},
          {name: 'outputValidity', view: output.validity, type: 'u32', access: 'read_write'},
          {name: 'outputDegenerate', view: output.degenerate, type: 'u32', access: 'read_write'},
          {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read_write'}
        ],
        declarations: SPLAT_FROM_TRIPLET_WGSL,
        body: getSplatFromTripletBody(Boolean(triplets.mask))
      }),
      createSplatTripletIdentityNode(graph, this.id, OPERATION, triplets, output),
      ...new GPUReduction({
        id: `${this.id}-sum-invalid`,
        input: invalidRows,
        output: invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${this.id}-sum-unresolved`,
        input: output.degenerate,
        output: unresolvedCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    ];
  }
}
