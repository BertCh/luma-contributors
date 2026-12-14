// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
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
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSplatTransformReductionNodeCount} from '../gpu-splat-transform-validity';
import {validateSplatWritableStatus} from '../splat-scene';
import {
  getSplatFromTripletBody,
  getSplatTripletMotionBody,
  SPLAT_FROM_TRIPLET_WGSL,
  SPLAT_TRIPLET_MOTION_WGSL
} from './splat-triplet-kernels';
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

/** Reference points in the same Cartesian frame and ordered source rows as the deformed points. */
export type GPUSplatTripletReference = Pick<
  GPUSplatTripletInput,
  'positions' | 'sourceIds' | 'mask'
>;

/** Caller-owned differences between the deformed and reference triplets. */
export type GPUSplatTripletMotionOutput = {
  /**
   * Three packed float32x3 rows per source row hold the centre displacement and changes
   * to the first and second axes, in that order. Each is deformed minus reference. The axes
   * are the first edge and the perpendicular component of the second edge used to reconstruct
   * covariance. Unavailable vectors are zero.
   */
  vectors: GraphDataView<'float32x3'>;
  /**
   * One uint32 per source row. Bit 0 certifies the centre displacement; bit 1 certifies both
   * axis changes; bit 2 marks a degenerate triplet; bit 3 marks an invalid pair. Higher bits
   * are zero. Rows masked by either input have word 0. Degenerate pairs with finite centre
   * displacement publish 5. Valid pairs publish 3. Invalid pairs publish 8, including source
   * ID mismatches, rejected geometry on either input and displacement outside finite float32 range.
   */
  rowStatus: GraphDataView<'uint32'>;
};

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
  /** Optional motion destinations. Supply together with referenceTriplets. */
  motion?: GPUSplatTripletMotionOutput;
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
  /** Optional same-frame reference triplets with matching source IDs at the same row indices. */
  referenceTriplets?: GPUSplatTripletReference;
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
 * An optional motion pass compares corresponding rows in the same Cartesian frame. It uses
 * both masks and checks source ID equality at each row. A degenerate pair can still publish
 * centre displacement. An invalid pair withholds all three vectors and takes precedence over
 * degeneracy. Motion row status describes the pair; the scalar status counts deformed rows.
 *
 * Compile-time fields include id, spatialContext, packed view identities and sizes, and optional
 * port presence. All view contents are per-frame. Use forward validity as the input mask when
 * reconstructing triplets produced by GPUSplatToTriplet and consult that pass's invalidCount
 * separately.
 */
export class GPUSplatFromTriplet implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly props: Readonly<GPUSplatFromTripletProps>;
  private readonly views;

  constructor(props: GPUSplatFromTripletProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'triplets',
      'referenceTriplets',
      'spatialContext',
      'output'
    ]);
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
      'motion',
      'materialIds',
      'sourceIds',
      'status'
    ]);
    validateRequirement(
      identity,
      fields.referenceTriplets === undefined ||
        (fields.referenceTriplets !== null && typeof fields.referenceTriplets === 'object'),
      'referenceTriplets must be a port object when supplied'
    );
    validateRequirement(
      identity,
      outputPorts.motion === undefined ||
        (outputPorts.motion !== null && typeof outputPorts.motion === 'object'),
      'output.motion must be a port object when supplied'
    );
    validateRequirement(
      identity,
      (fields.referenceTriplets === undefined) === (outputPorts.motion === undefined),
      'referenceTriplets and output.motion must be supplied together'
    );
    const referenceTriplets =
      fields.referenceTriplets &&
      captureConstructionFields(fields.referenceTriplets, ['positions', 'sourceIds', 'mask']);
    const motion =
      outputPorts.motion && captureConstructionFields(outputPorts.motion, ['vectors', 'rowStatus']);
    validateSplatWritableStatus(identifier, outputPorts.status, STATUS_FIELDS);
    const status = captureWritableStatusFields(identifier, outputPorts.status, STATUS_FIELDS);
    const output = Object.freeze({...outputPorts, ...(motion && {motion}), status});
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
    if (referenceTriplets && motion) {
      validateSplatTripletView(
        identity,
        'referenceTriplets.positions',
        referenceTriplets.positions,
        'float32x3',
        3 * rowCount
      );
      validateSplatTripletView(
        identity,
        'referenceTriplets.sourceIds',
        referenceTriplets.sourceIds,
        'uint32',
        rowCount
      );
      if (referenceTriplets.mask !== undefined) {
        validateSplatTripletView(
          identity,
          'referenceTriplets.mask',
          referenceTriplets.mask,
          'uint32',
          rowCount
        );
      }
      validateSplatTripletView(
        identity,
        'output.motion.vectors',
        motion.vectors,
        'float32x3',
        3 * rowCount
      );
      validateSplatTripletView(
        identity,
        'output.motion.rowStatus',
        motion.rowStatus,
        'uint32',
        rowCount
      );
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
    validateSplatTripletView(
      identity,
      'output.materialIds',
      output.materialIds,
      'uint32',
      rowCount
    );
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
        'triplets.mask': triplets.mask,
        'referenceTriplets.positions': referenceTriplets?.positions,
        'referenceTriplets.sourceIds': referenceTriplets?.sourceIds,
        'referenceTriplets.mask': referenceTriplets?.mask
      },
      outputs: {
        'output.positions': output.positions,
        'output.covariance': output.covariance,
        'output.normals': output.normals,
        'output.validity': output.validity,
        'output.degenerate': output.degenerate,
        'output.materialIds': output.materialIds,
        'output.sourceIds': output.sourceIds,
        'output.motion.vectors': motion?.vectors,
        'output.motion.rowStatus': motion?.rowStatus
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
    this.props = Object.freeze({
      ...fields,
      triplets,
      ...(referenceTriplets && {referenceTriplets}),
      output,
      spatialContext
    });
    this.estimatedCommandNodeCount =
      rowCount === 0
        ? 2
        : 2 + Number(Boolean(motion)) + 2 * getSplatTransformReductionNodeCount(rowCount);
    validateCommandNodeBudget(identifier, this.estimatedCommandNodeCount);
  }

  /** Declares triplet recovery, identity copies, status reductions and the optional motion pass. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {triplets, referenceTriplets, output} = this.props;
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
      // The motion pass has six bindings plus up to two masks, always within this bound.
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
    const invalidRows = createContributorTransientView(
      graph,
      `${this.id}-internal-invalid-rows`,
      'uint32',
      rowCount
    );
    const {motion} = output;
    const nodes: GPUCommandNode<Parameters>[] = [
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
      createSplatTripletIdentityNode(
        graph,
        this.id,
        OPERATION,
        triplets,
        output,
        referenceTriplets && motion
          ? {referenceSourceIds: referenceTriplets.sourceIds, rowStatus: motion.rowStatus}
          : undefined
      ),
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
    if (referenceTriplets && motion) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${this.id}-measure-motion`,
          operation: OPERATION,
          invocationCount: rowCount,
          bindings: [
            {name: 'tripletPositions', view: triplets.positions, type: 'f32', access: 'read'},
            {name: 'deformedValidity', view: output.validity, type: 'u32', access: 'read'},
            {name: 'deformedDegenerate', view: output.degenerate, type: 'u32', access: 'read'},
            {
              name: 'referencePositions',
              view: referenceTriplets.positions,
              type: 'f32',
              access: 'read'
            },
            ...(triplets.mask
              ? [{name: 'tripletMask', view: triplets.mask, type: 'u32', access: 'read'} as const]
              : []),
            ...(referenceTriplets.mask
              ? [
                  {
                    name: 'referenceMask',
                    view: referenceTriplets.mask,
                    type: 'u32',
                    access: 'read'
                  } as const
                ]
              : []),
            {name: 'motionVectors', view: motion.vectors, type: 'f32', access: 'read_write'},
            {name: 'motionRowStatus', view: motion.rowStatus, type: 'u32', access: 'read_write'}
          ],
          declarations: SPLAT_TRIPLET_MOTION_WGSL,
          body: getSplatTripletMotionBody(Boolean(triplets.mask), Boolean(referenceTriplets.mask))
        })
      );
    }
    return nodes;
  }
}
