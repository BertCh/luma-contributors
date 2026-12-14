// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPULonLatPolygonStatusPort,
  GPUOverflowStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validatePointCloudScratchBindings} from '../operations/pointcloud-kernel-nodes';
import {
  getPointCloudRasterizeGridValues,
  type GPUPointCloudRasterizeGrid
} from '../rasterize/pointcloud-rasterize-parameters';
import {getPlotMetricsStatusSources, getPointCloudPlotMetricsNodes} from './plot-metrics-kernels';
import {
  GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT,
  GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT,
  GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_PERCENTILE_COUNT,
  GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT,
  POINT_CLOUD_PLOT_METRICS_ID
} from './plot-metrics-parameters';

// An upper bound for eight radix digits with parallel scan stages, or a small bitonic sort.
const SORT_COMMAND_NODE_ALLOWANCE = 128;
const MEMBERSHIP_STATUS_FIELDS = [
  'complete',
  'overflow',
  'candidateOverflow',
  'unresolvedCount',
  'uncertainCount',
  'antimeridianUncertainCount',
  'poleUncertainCount'
] as const;

/** Loss evidence for the supplied membership rows. */
export type GPUPointCloudPlotMembershipStatus = GPUCompletenessStatusPort &
  Partial<GPUOverflowStatusPort> &
  GPUCandidateStatusPort &
  GPULonLatPolygonStatusPort &
  Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> & {
    /** Legacy GPUPointInPolygonJoin word counting unresolved pairs, valid for polygon membership. */
    uncertainCount?: GPUUncertaintyStatusPort['uncertainCount'];
  };

export type GPUPointCloudPlotMembership = (
  | {
      kind: 'cells';
      /** Bin grid with the same row order and affine convention as GPUPointCloudRasterize. */
      grid: GPUPointCloudRasterizeGrid;
      /** One containing cell row per membership point. 0xffffffff represents no cell. */
      cellRows: GraphDataView<'uint32'>;
    }
  | {
      kind: 'polygons';
      /** GPUPointInPolygonJoin's packed point-major matrix, with nonzero entries included. */
      featurePolygonMembership: GraphDataView<'uint32'>;
    }
) & {
  /** Pass join status for polygons. candidateOverflow, when supplied, supersedes overflow. */
  status?: GPUPointCloudPlotMembershipStatus;
};

/** Dense caller-owned columns in cell row or polygon feature row order. */
export type GPUPointCloudPlotMetricsOutput = {
  /** Number of admitted finite elevations in each group. */
  pointCount: GraphDataView<'uint32'>;
  /** One when a group has an admitted elevation, zero when empty. */
  validity: GraphDataView<'uint32'>;
  /** Fraction of admitted elevations strictly above the threshold. Empty groups are NaN. */
  canopyCover: GraphDataView<'float32'>;
  /** Point count / area, up to 2^127. Invalid areas and larger densities yield NaN. */
  pointDensity: GraphDataView<'float32'>;
  /** Group-major type-7 quantiles. Empty groups and nonzero subnormal interpolation weights yield NaN. */
  heightPercentile: GraphDataView<'float32'>;
  /** Group-major, return numbers 1 through 15. Empty groups or an absent column give NaN. */
  returnRatio: GraphDataView<'float32'>;
  /** One uint32 word, certifying the reduction and accounting for supplied loss evidence. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPUPointCloudPlotMetricsProps = {
  id?: string;
  membership: GPUPointCloudPlotMembership;
  /** Source elevations, in the same units and datum as heightThreshold. */
  elevations: GraphDataView<'float32'>;
  /** Optional map from membership point rows to source elevations, mask and return numbers. */
  sourceRows?: GraphDataView<'uint32'>;
  /** The coordinate-view producer's complete scalar when available. */
  sourceStatus?: Pick<GPUCompletenessStatusPort, 'complete'>;
  /** Optional source-aligned mask. Zero excludes a point from every metric. */
  mask?: GraphDataView<'uint32'>;
  /** Source-aligned LAS return numbers. Values outside 1–15 have no numerator. */
  returnNumber?: GraphDataView<'uint32'>;
  /** Explicit area per group in consistent square units. Nonpositive or nonfinite gives NaN density. */
  areas: GraphDataView<'float32'>;
  /** Packed [heightThreshold, ...percentileProbabilities]. */
  parameters: GraphDataView<'float32'>;
  output: GPUPointCloudPlotMetricsOutput;
};

const OUTPUT_FIELDS = [
  ['pointCount', 'uint32'],
  ['validity', 'uint32'],
  ['canopyCover', 'float32'],
  ['pointDensity', 'float32'],
  ['heightPercentile', 'float32'],
  ['returnRatio', 'float32']
] as const;

/**
 * Compute exact order statistics and integer counts over known memberships. A point in overlapping
 * plots contributes independently to each plot. Finite elevations with missing return numbers
 * remain in the denominator of every return ratio. Heights, cover and ratios use that same
 * admitted population. Both signs of zero represent the same height.
 *
 * Per-frame: the contents of all input views. Invalid runtime thresholds and probabilities
 * produce NaN in their affected metrics. Incomplete source or membership status leaves the
 * available results readable and writes complete = 0.
 * Compile-time: ID, membership kind, the bin grid declaration, view shapes and optional ports.
 * This contributor receives memberships and physical areas, and does no coordinate arithmetic.
 */
export class GPUPointCloudPlotMetrics implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUPointCloudPlotMetricsProps>;
  private readonly membershipCount: number;

  constructor(inputProps: GPUPointCloudPlotMetricsProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'membership',
      'elevations',
      'sourceRows',
      'sourceStatus',
      'mask',
      'returnNumber',
      'areas',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? POINT_CLOUD_PLOT_METRICS_ID;
    this.id = id;
    const identity = {id, contributor: 'GPUPointCloudPlotMetrics'};
    validateRequirement(
      id,
      captured.membership != null && typeof captured.membership === 'object',
      "membership.kind must be 'cells' or 'polygons'"
    );
    const membershipKind = captureConstructionFields(captured.membership, ['kind', 'status']);
    validateRequirement(
      id,
      membershipKind.status === undefined ||
        (membershipKind.status !== null && typeof membershipKind.status === 'object'),
      'membership.status must be a record'
    );
    const membershipStatus =
      membershipKind.status &&
      captureConstructionFields(membershipKind.status, MEMBERSHIP_STATUS_FIELDS);
    validateRequirement(
      id,
      membershipKind.kind === 'cells' || membershipKind.kind === 'polygons',
      "membership.kind must be 'cells' or 'polygons'"
    );
    let membership: GPUPointCloudPlotMembership;
    if (membershipKind.kind === 'cells') {
      validateRequirement(
        id,
        membershipStatus?.uncertainCount === undefined,
        'membership.status.uncertainCount is supported only for the polygon join legacy status'
      );
      for (const name of ['antimeridianUncertainCount', 'poleUncertainCount'] as const) {
        validateRequirement(
          id,
          membershipStatus?.[name] === undefined,
          `membership.status.${name} is supported only for polygon membership`
        );
      }
      const {grid, cellRows} = captureConstructionFields(
        captured.membership as Extract<GPUPointCloudPlotMembership, {kind: 'cells'}>,
        ['grid', 'cellRows']
      );
      validateRequirement(
        id,
        grid != null && typeof grid === 'object',
        'grid must be provided for cell membership'
      );
      const gridFields = captureConstructionFields(grid, [
        'width',
        'height',
        'affine',
        'pixelInterpretation'
      ]);
      const affine = Array.isArray(gridFields.affine)
        ? (Object.freeze([...gridFields.affine]) as typeof gridFields.affine)
        : gridFields.affine;
      const gridSnapshot = Object.freeze({...gridFields, affine});
      getPointCloudRasterizeGridValues(id, gridSnapshot);
      membership = Object.freeze({
        kind: 'cells',
        grid: gridSnapshot,
        cellRows,
        status: membershipStatus
      });
    } else {
      const {featurePolygonMembership} = captureConstructionFields(
        captured.membership as Extract<GPUPointCloudPlotMembership, {kind: 'polygons'}>,
        ['featurePolygonMembership']
      );
      membership = Object.freeze({
        kind: 'polygons',
        featurePolygonMembership,
        status: membershipStatus
      });
    }
    validateRequirement(
      id,
      captured.sourceStatus === undefined ||
        (captured.sourceStatus !== null && typeof captured.sourceStatus === 'object'),
      'sourceStatus must be a record'
    );
    const sourceStatus =
      captured.sourceStatus && captureConstructionFields(captured.sourceStatus, ['complete']);
    validateRequirement(
      id,
      captured.output != null && typeof captured.output === 'object',
      'output must contain packed destinations'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'pointCount',
      'validity',
      'canopyCover',
      'pointDensity',
      'heightPercentile',
      'returnRatio',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must contain a one-row uint32 complete view'
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureWritableStatusFields(id, outputFields.status, ['complete'])
    });
    const props = Object.freeze({...captured, membership, sourceStatus, output});
    this.props = props;

    validateSinglePackedView(props.elevations, ['float32'], identity, 'elevations');
    validateSinglePackedView(props.areas, ['float32'], identity, 'areas');
    validateSinglePackedView(props.parameters, ['float32'], identity, 'parameters');
    validateCapacity(
      id,
      'elevations.length',
      props.elevations.length,
      0,
      GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT
    );
    validateCapacity(
      id,
      'areas.length',
      props.areas.length,
      0,
      GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT
    );
    validateCapacity(
      id,
      'parameters.length',
      props.parameters.length,
      2,
      1 + GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_PERCENTILE_COUNT
    );
    if (props.sourceRows !== undefined) {
      validateSinglePackedView(props.sourceRows, ['uint32'], identity, 'sourceRows');
    }
    const pointCount = props.sourceRows?.length ?? props.elevations.length;
    validateCapacity(
      id,
      'membership point rows',
      pointCount,
      0,
      GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT
    );
    if (membership.kind === 'cells') {
      validateSinglePackedView(membership.cellRows, ['uint32'], identity, 'membership.cellRows');
      validateViewLength(id, 'membership.cellRows', membership.cellRows, pointCount);
      validateViewLength(id, 'areas', props.areas, membership.grid.width * membership.grid.height);
      this.membershipCount = pointCount;
    } else {
      validateSinglePackedView(
        membership.featurePolygonMembership,
        ['uint32'],
        identity,
        'membership.featurePolygonMembership'
      );
      this.membershipCount = pointCount * props.areas.length;
      validateMaximumCount(
        id,
        'membership.featurePolygonMembership row count',
        this.membershipCount,
        GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT
      );
      validateViewLength(
        id,
        'membership.featurePolygonMembership',
        membership.featurePolygonMembership,
        this.membershipCount
      );
    }
    for (const name of ['mask', 'returnNumber'] as const) {
      const view = props[name];
      if (view === undefined) continue;
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, props.elevations.length);
    }
    for (const [name, format] of OUTPUT_FIELDS) {
      const view = output[name];
      validateSinglePackedView(view, [format], identity, `output.${name}`);
      const stride =
        name === 'heightPercentile'
          ? props.parameters.length - 1
          : name === 'returnRatio'
            ? GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT
            : 1;
      validateViewLength(id, `output.${name}`, view, props.areas.length * stride);
    }
    validateSinglePackedView(
      output.status.complete,
      ['uint32'],
      identity,
      'output.status.complete'
    );
    validateViewLength(id, 'output.status.complete', output.status.complete, 1);
    for (const [name, view] of Object.entries(this.getInputStatusViews())) {
      if (view === undefined) continue;
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, 1);
    }
    const outputs = this.getBoundOutputViews();
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    if (props.areas.length > 0) {
      // Only the population dispatch writes multiple caller destinations together.
      validateDisjointWritableViews(
        id,
        {
          'output.pointCount': output.pointCount,
          'output.validity': output.validity,
          'output.canopyCover': output.canopyCover,
          'output.pointDensity': output.pointDensity
        },
        {strictAlignedBindings: true}
      );
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, this.getInputViews());
    // Clear histogram, pack memberships, two sorts, offsets, three publications, status.
    this.estimatedCommandNodeCount =
      this.membershipCount > 0 ? 2 * SORT_COMMAND_NODE_ALLOWANCE + 7 : 4;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const inputs = this.getInputViews();
    const outputs = this.getOutputViews();
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(inputs),
      ...Object.values(outputs)
    ]);
    const {areas, elevations} = this.props;
    const activeMembershipCount = elevations.length > 0 ? this.membershipCount : 0;
    const boundInputs =
      activeMembershipCount > 0 ? this.getDataInputViews() : areas.length > 0 ? {areas} : {};
    const boundStatus = Object.fromEntries(
      getPlotMetricsStatusSources(this.props).map(([path, , view]) => [path, view])
    );
    validateGraphChunkBindingRanges(graph, this.id, {
      ...boundInputs,
      ...boundStatus,
      ...this.getBoundOutputViews()
    });
    if (activeMembershipCount > 0) {
      validatePointCloudScratchBindings(graph, this.id, {
        'membership sort words': activeMembershipCount * 4,
        'group offsets': (this.props.areas.length + 1) * 4,
        ...(this.props.returnNumber
          ? {
              'return counts':
                this.props.areas.length * GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT * 4
            }
          : {})
      });
    }
    return getPointCloudPlotMetricsNodes(graph, this.id, this.props, activeMembershipCount);
  }

  private getInputStatusViews() {
    const {membership, sourceStatus} = this.props;
    return {
      'sourceStatus.complete': sourceStatus?.complete,
      'membership.status.complete': membership.status?.complete,
      'membership.status.overflow': membership.status?.overflow,
      'membership.status.candidateOverflow': membership.status?.candidateOverflow,
      'membership.status.unresolvedCount': membership.status?.unresolvedCount,
      'membership.status.uncertainCount': membership.status?.uncertainCount,
      'membership.status.antimeridianUncertainCount': membership.status?.antimeridianUncertainCount,
      'membership.status.poleUncertainCount': membership.status?.poleUncertainCount
    };
  }

  private getInputViews() {
    return {...this.getDataInputViews(), ...this.getInputStatusViews()};
  }

  private getDataInputViews() {
    const {membership, elevations, sourceRows, mask, returnNumber, areas, parameters} = this.props;
    return {
      ...(membership.kind === 'cells'
        ? {'membership.cellRows': membership.cellRows}
        : {'membership.featurePolygonMembership': membership.featurePolygonMembership}),
      elevations,
      sourceRows,
      mask,
      returnNumber,
      areas,
      parameters
    };
  }

  private getBoundOutputViews() {
    return this.props.areas.length > 0
      ? this.getOutputViews()
      : {'output.status.complete': this.props.output.status.complete};
  }

  private getOutputViews() {
    const {output} = this.props;
    const {pointCount, validity, canopyCover, pointDensity, heightPercentile, returnRatio, status} =
      output;
    return {
      'output.pointCount': pointCount,
      'output.validity': validity,
      'output.canopyCover': canopyCover,
      'output.pointDensity': pointDensity,
      'output.heightPercentile': heightPercentile,
      'output.returnRatio': returnRatio,
      'output.status.complete': status.complete
    };
  }
}
