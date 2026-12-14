// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPUCompactPairPort} from '../../analysis-core/contracts/ports';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUPolygonOverlay,
  type GPUPolygonOverlayOutput,
  type GPUPolygonOverlayProps
} from '../polygon-overlay/gpu-polygon-overlay';
import {
  getOverlayOutputViews,
  snapshotOverlayStatusFields
} from '../polygon-overlay/overlay-storage-validation';
import {
  GPUSpatialPredicateJoin,
  preflightGPUSpatialPredicateJoin,
  type GPUSpatialPredicateJoinProps
} from '../spatial-join/gpu-spatial-predicate-join';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'uncertainCount',
  'complete'
] as const;

// Reserve for the complete overlay, including noding and ring assembly at uint32 bounds.
// This covers 16 packed sorts (at most 72 nodes each in the installed radix path),
// scan hierarchies, BVH refits, pointer-jumping rounds and the fixed geometry passes.
const OVERLAY_COMMAND_NODE_ALLOWANCE = 4096;

/** Compact (output polygon row, input feature row) membership for one operand. */
export type GPUPolygonOverlayMembership = Omit<GPUCompactPairPort, 'status'> & {
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

export type GPUPolygonOverlayWithMembershipOutput = GPUPolygonOverlayOutput & {
  membership: {
    left: GPUPolygonOverlayMembership;
    /** Required for a binary overlay. Omit for dissolve. */
    right?: GPUPolygonOverlayMembership;
  };
};

export type GPUPolygonOverlayWithMembershipProps = Omit<
  GPUPolygonOverlayProps,
  'output' | 'fillRule'
> & {
  /** Optional bounding-box candidate capacities, using the predicate join's defaults when omitted. */
  candidateCapacity?: {left?: number; right?: number};
  output: GPUPolygonOverlayWithMembershipOutput;
};

/**
 * Runs the ordinary even-odd planar polygon overlay and indexes each original operand to publish
 * every positive-area intersection with the assembled polygons. Each relation is sorted by output
 * polygon row, then input feature row. Use those row indices to join back to arbitrary input
 * attributes, including features wholly inside a dissolved polygon and coincident features.
 *
 * Membership compares the snapped output against the original operand polygons in their supplied
 * coordinates. Snap-induced positive-area slivers can change membership. Source polygons must
 * meet the spatial predicate join's simple polygon/multipolygon contract. Point and edge contacts
 * alone do not create rows. The relation describes spatial membership of dissolved output polygons.
 *
 * Each operand has its own candidate and pair capacity. On candidate loss or an uncertified
 * classification the retained pairs are provisional and `complete` is zero. Upstream geometry
 * loss also clears the certificate and is reported by the join as candidate loss. `requiredCount`
 * sizes the retained matches before final truncation and can undercount after candidate loss.
 * Compile-time: view shapes, capacities, overlay operation, precision and context. Per-frame:
 * input buffer contents.
 */
export class GPUPolygonOverlayWithMembership implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUPolygonOverlayWithMembershipOutput;
  /** Upper bound for the overlay, all membership join pages, and their certificates. */
  readonly estimatedCommandNodeCount: number;
  private readonly overlay: GPUPolygonOverlay;
  private readonly membershipViews: Readonly<
    Record<string, GPUPolygonOverlayMembership['leftRows']>
  >;
  private readonly joins: ReadonlyArray<{
    join: GPUSpatialPredicateJoin;
    membership: GPUPolygonOverlayMembership;
  }>;

  constructor(inputProps: GPUPolygonOverlayWithMembershipProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'rightSpatialContext',
      'left',
      'right',
      'operation',
      'capacity',
      'vertexTolerance',
      'spatialSort',
      'leafCapacity',
      'candidateCapacity',
      'output'
    ]);
    this.id = fields.id ?? 'polygon-overlay-with-membership';
    const output = captureConstructionFields(fields.output, [
      'geometry',
      'boundary',
      'status',
      'featureSources',
      'membership'
    ]);
    validateRequirement(this.id, Boolean(output.membership), 'output.membership is required');
    const membershipFields = captureConstructionFields(output.membership, ['left', 'right']);
    const candidateCapacity = fields.candidateCapacity
      ? captureConstructionFields(fields.candidateCapacity, ['left', 'right'])
      : undefined;
    const geometry: GPUPolygonOverlayOutput['geometry'] & {
      sourceIds?: GPUPolygonOverlayMembership['leftRows'];
    } = output.geometry;
    const captureOperand = (operand: GPUPolygonOverlayProps['left']) =>
      captureConstructionFields(operand, [
        'kind',
        'positions',
        'featureOffsets',
        'polygonOffsets',
        'ringOffsets',
        'sourceIds'
      ]);
    const leftOperand = captureOperand(fields.left);
    const rightOperand = fields.right && captureOperand(fields.right);
    const capturedBoundary = captureConstructionFields(output.boundary, [
      'endpoints',
      'operandIds',
      'sourceFeatureIds',
      'status'
    ]);
    const statusFields = snapshotOverlayStatusFields(this.id, {
      ...output,
      boundary: capturedBoundary
    });
    const overlayOutput = {
      geometry: captureOperand(geometry),
      boundary: Object.freeze({...capturedBoundary, status: statusFields.boundaryStatus}),
      status: statusFields.status,
      featureSources:
        output.featureSources &&
        captureConstructionFields(output.featureSources, ['sourceRows', 'operandIds', 'mixed'])
    };
    for (const [path, status] of [
      ['output.status', overlayOutput.status],
      ['output.boundary.status', overlayOutput.boundary.status]
    ] as const) {
      for (const [name, view] of Object.entries(status)) {
        if (view) validateCapacity(this.id, `${path}.${name}.length`, view.length, 1, 1);
      }
    }
    const inputViews = {
      'left.positions': leftOperand.positions,
      'left.featureOffsets': leftOperand.featureOffsets,
      'left.polygonOffsets': leftOperand.polygonOffsets,
      'left.ringOffsets': leftOperand.ringOffsets,
      'left.sourceIds': leftOperand.sourceIds,
      'right.positions': rightOperand?.positions,
      'right.featureOffsets': rightOperand?.featureOffsets,
      'right.polygonOffsets': rightOperand?.polygonOffsets,
      'right.ringOffsets': rightOperand?.ringOffsets,
      'right.sourceIds': rightOperand?.sourceIds
    };
    const overlayViews = getOverlayOutputViews(overlayOutput);
    validateGraphOutputsDisjointFromInputs(this.id, overlayViews, inputViews);
    this.overlay = new GPUPolygonOverlay({
      ...fields,
      id: this.id,
      left: leftOperand,
      right: rightOperand,
      capacity: captureConstructionFields(fields.capacity, ['intersections', 'nodedSegments']),
      output: overlayOutput
    });
    const {id, overlay} = this;
    validateRequirement(
      id,
      Boolean(overlay.props.right) === Boolean(membershipFields.right),
      'output.membership.right must be supplied exactly when the right operand is present'
    );
    validateRequirement(
      id,
      overlay.props.right !== undefined || candidateCapacity?.right === undefined,
      'candidateCapacity.right requires the right operand'
    );

    const outputs: Record<string, GPUPolygonOverlayMembership['leftRows']> = {};
    const captureMembership = (operand: 'left' | 'right', input: GPUPolygonOverlayMembership) => {
      const path = `output.membership.${operand}`;
      validateRequirement(id, Boolean(input), `${path} is required`);
      const pairs = captureConstructionFields(input, ['leftRows', 'rightRows', 'status']);
      validateRequirement(id, Boolean(pairs.status), `${path}.status is required`);
      const status = captureWritableStatusFields(id, pairs.status, STATUS_FIELDS, `${path}.status`);
      for (const [name, view] of [
        ['leftRows', pairs.leftRows],
        ['rightRows', pairs.rightRows],
        ...STATUS_FIELDS.map(key => [`status.${key}`, status[key]] as const)
      ] as const) {
        const port = `${path}.${name}`;
        validateRequirement(id, Boolean(view), `${port} is required`);
        validateSinglePackedView(view, ['uint32'], `${id} ${port}`);
        validateCapacity(
          id,
          `${port}.length`,
          view.length,
          1,
          name.startsWith('status.') ? 1 : undefined
        );
        outputs[port] = view;
      }
      validateRequirement(
        id,
        pairs.leftRows.length === pairs.rightRows.length,
        `${path}.rightRows.length must equal leftRows.length`
      );
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {[`${path}.status.complete`]: status.complete},
        {
          [`${path}.status.overflow`]: status.overflow,
          [`${path}.status.candidateOverflow`]: status.candidateOverflow,
          [`${path}.status.uncertainCount`]: status.uncertainCount
        }
      );
      return Object.freeze({...pairs, status});
    };

    const left = captureMembership('left', membershipFields.left);
    const right = membershipFields.right && captureMembership('right', membershipFields.right);
    validateDisjointWritableViews(id, outputs);
    this.membershipViews = Object.freeze(outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, [
      ...Object.values(inputViews),
      ...overlayViews
    ]);
    this.output = Object.freeze({
      ...overlay.props.output,
      membership: Object.freeze({left, right})
    });

    const {geometry: assembled, status} = overlay.props.output;
    const createJoin = (
      operand: 'left' | 'right',
      input: GPUPolygonOverlayProps['left'],
      membership: GPUPolygonOverlayMembership
    ) => {
      const {kind, positions, featureOffsets, polygonOffsets, ringOffsets} = input;
      const joinProps: GPUSpatialPredicateJoinProps = {
        id: `${id}-membership-${operand}`,
        left: assembled,
        leftFeatureCount: status.count,
        leftStatus: {overflow: status.overflow, candidateOverflow: status.candidateOverflow},
        right: {kind, positions, featureOffsets, polygonOffsets, ringOffsets},
        spatialContext: overlay.spatialContext,
        predicate: 'relate',
        pattern: '2********',
        candidateCapacity: candidateCapacity?.[operand],
        output: {
          pairs: {
            leftRows: membership.leftRows,
            rightRows: membership.rightRows,
            status: {
              count: membership.status.count,
              requiredCount: membership.status.requiredCount,
              overflow: membership.status.overflow,
              candidateOverflow: membership.status.candidateOverflow
            }
          },
          status: {uncertainCount: membership.status.uncertainCount}
        }
      };
      return {join: new GPUSpatialPredicateJoin(joinProps), membership};
    };
    this.joins = [createJoin('left', overlay.props.left, left)];
    if (right && overlay.props.right) {
      this.joins = [...this.joins, createJoin('right', overlay.props.right, right)];
    }
    this.estimatedCommandNodeCount = this.joins.reduce(
      (count, {join}) => count + join.estimatedCommandNodeCount + 1,
      OVERLAY_COMMAND_NODE_ALLOWANCE
    );
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.membershipViews);
    this.overlay.preflight(graph);
    for (const {join} of this.joins) preflightGPUSpatialPredicateJoin(join, graph);
    return [
      ...this.overlay.getCommandNodes(graph),
      ...this.joins.flatMap(({join, membership: {status}}) => [
        ...join.getCommandNodes(graph),
        createWGSLKernelNode(graph, {
          id: `${join.id}-complete`,
          operation: 'GPUPolygonOverlayWithMembership',
          invocationCount: 1,
          bindings: [
            getWGSLKernelBinding('overflow', status.overflow),
            getWGSLKernelBinding('candidateOverflow', status.candidateOverflow),
            getWGSLKernelBinding('uncertainCount', status.uncertainCount),
            getWGSLKernelBinding('complete', status.complete, 'read_write')
          ],
          body: `complete[completeOffset] = select(0u, 1u,
  (overflow[overflowOffset] | candidateOverflow[candidateOverflowOffset] |
   uncertainCount[uncertainCountOffset]) == 0u);`
        })
      ])
    ];
  }
}
