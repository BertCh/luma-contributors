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
  GPUApproximationStatusPort,
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUOverflowStatusPort,
  GPUStatusScalar,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext,
  validateWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {SEGMENT_TABLE_STRIDE} from '../segment-intersection/segment-intersection-wgsl';
import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';
import {
  CARTOGRAM_QUALITY_ID,
  GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH,
  MAXIMUM_CARTOGRAM_QUALITY_VERTEX_COUNT,
  MAXIMUM_CARTOGRAM_QUALITY_REGION_COUNT,
  MAXIMUM_CARTOGRAM_QUALITY_SHAPE_GRID_SIZE,
  MAXIMUM_CARTOGRAM_QUALITY_RASTER_EDGE_TESTS,
  MAXIMUM_CARTOGRAM_QUALITY_TOPOLOGY_GRID_SIZE,
  MAXIMUM_CARTOGRAM_QUALITY_CROSSING_PAIRS,
  MAXIMUM_CARTOGRAM_QUALITY_GRADIENT_COUNT,
  MAXIMUM_CARTOGRAM_QUALITY_SHAPE_SHIFT_CELLS,
  MAXIMUM_CARTOGRAM_QUALITY_TRANSLATION_SAMPLES
} from './cartogram-quality-parameters';
import {CARTOGRAM_MOMENT_WORDS} from './cartogram-quality-kernels';
import {createCartogramQualityMetricNodes} from './cartogram-quality-metric-nodes';
import {
  createCartogramQualityTopologyNodes,
  getCrossingWordCount
} from './cartogram-quality-topology-nodes';
import {createCartogramQualityDistortionNodes} from './cartogram-quality-distortion-nodes';

import {createCartogramGeometryValidationNodes} from './cartogram-quality-geometry-nodes';
import {createCartogramQualityPaperNodes} from './cartogram-quality-paper-nodes';

// Per geometry, two direct checks and two reductions with at most two levels and finalization.
const GEOMETRY_VALIDATION_NODE_ALLOWANCE = 12;
// Per side, edge setup, three reductions, the published grid build, and the indexed probe.
const TOPOLOGY_NODE_ALLOWANCE = 48;
// Includes final reductions and optional scan/compaction diagnostics.
const CROSSING_OUTPUT_NODE_ALLOWANCE = 16;
// Moment, raster, exact target-total, regional metric, and summary passes.
const METRIC_NODE_ALLOWANCE = 32;
// Polygon moments and raster passes, segmented and aggregate reductions, a parallel
// feature-offset comparison and hierarchy reduction, and publication.
const PAPER_NODE_ALLOWANCE = 44;
// Five hierarchical reductions and Tissot scoring/publication.
const TISSOT_NODE_ALLOWANCE = 24;

export type GPUCartogramQualityGeometry = {
  positions: GraphDataView<'float32x2'>;
  /** GeoArrow feature-to-polygon offsets with a terminal offset. */
  featureOffsets: GraphDataView<'uint32'>;
  /** GeoArrow polygon-to-ring offsets. The shell comes first and holes follow in any winding. */
  polygonOffsets: GraphDataView<'uint32'>;
  /** GeoArrow ring-to-vertex offsets. Rings close implicitly. */
  ringOffsets: GraphDataView<'uint32'>;
};

export type GPUCartogramQualityCrossings = {
  /** Start-vertex rows in after.positions, ordered by left row and then right row. */
  leftRows: GraphDataView<'uint32'>;
  rightRows: GraphDataView<'uint32'>;
  /**
   * Required count is before truncation. Unresolved count includes uncertified orientation
   * candidates and the number of output regions that could not be checked.
   * Complete certifies the transverse-crossing count and the entire pair list.
   */
  status: Required<
    GPUCardinalityPort &
      GPUOverflowStatusPort &
      GPUCompletenessStatusPort &
      Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
  >;
};

export type GPUCartogramQualityDistortionOutput = {
  /** Sample mean and maximum of ln(major / minor). NaN when no samples are valid. */
  meanLogAxisRatio: GraphDataView<'float32'>;
  maximumLogAxisRatio: GraphDataView<'float32'>;
  /** Sample mean and maximum of 2 asin((major - minor) / (major + minor)), in radians. */
  meanAngularDistortion: GraphDataView<'float32'>;
  maximumAngularDistortion: GraphDataView<'float32'>;
  /** Number of finite, numerically nonsingular gradients used. */
  validCount: GPUStatusScalar;
  /** Count of missing or singular samples omitted from the finite sample aggregates. */
  unresolvedCount: GPUStatusScalar;
  /** One when every supplied gradient contributed to the aggregates. */
  complete: GPUStatusScalar;
};

export type GPUCartogramQualityPaperOutput = {
  /** Sum of corresponding polygon Hamming minima over the bounded grid translations. */
  totalShapeError: GraphDataView<'float32'>;
  /** Mean angle change of usable polygon-centroid pairs, divided by pi. */
  relativePositionError: GraphDataView<'float32'>;
  /** Number of polygons with a sampled shape minimum. */
  shapeValidCount: GPUStatusScalar;
  /** Number of unordered pairs with two nonzero inter-centroid vectors. */
  positionPairCount: GPUStatusScalar;
};

export type GPUCartogramQualityReportOutput = {
  /** |output area / target area - 1|, by feature row. */
  relativeAreaError: GraphDataView<'float32'>;
  /** Unweighted mean and maximum over finite relative area errors. */
  meanAreaError: GraphDataView<'float32'>;
  maximumAreaError: GraphDataView<'float32'>;
  /** Centroid-aligned, equal-area grid Hamming distance, by feature row. */
  shapeError: GraphDataView<'float32'>;
  /** Centroid displacement divided by positionScale, by feature row. */
  positionError: GraphDataView<'float32'>;
  /** One where all three polygon metrics are finite. Unavailable scores are individually NaN. */
  validity: GraphDataView<'uint32'>;
  /** First transverse crossings, including within a ring and at subdivided edges. */
  crossings: GPUCartogramQualityCrossings;
  tissot?: GPUCartogramQualityDistortionOutput;
  /** Pairs polygons in input order within each feature. Unequal per-feature counts yield NaNs and zero counts. */
  paper?: GPUCartogramQualityPaperOutput;
  /** Invalid region count and an approximation flag (1 for grid-sampled shape). */
  status: Required<GPUInvalidStatusPort & GPUApproximationStatusPort>;
};

export type GPUCartogramQualityReportProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  before: GPUCartogramQualityGeometry;
  after: GPUCartogramQualityGeometry;
  /** One target weight per region. Positive finite weights in [1e-12, 1e12] are used. */
  values: GraphDataView<'float32'>;
  /** Use getGPUCartogramQualityReportParameterValues to pack the position scale. */
  parameters: GraphDataView<'float32'>;
  /** Square, per-region sampling grid side, in [2, 128]. Default 32. */
  shapeGridSize?: number;
  /** Maximum side of the adaptive midpoint grid, in [2, 128]. Default 32. */
  topologyGridSize?: number;
  /** Integer search radius per grid axis for output.paper, default min(8, shapeGridSize - 1). */
  maximumShapeShiftCells?: number;
  /** Maximum number of crossing pairs to write, in [0, 65536]. Defaults to output capacity. */
  maximumCrossingPairs?: number;
  /** Optional row-major planar Jacobians [dX/dx, dX/dy, dY/dx, dY/dy] on an equal-area sampling grid. */
  deformationGradients?: GraphDataView<'float32x4'>;
  output: GPUCartogramQualityReportOutput;
};

const GEOMETRY_FIELDS = ['positions', 'featureOffsets', 'polygonOffsets', 'ringOffsets'] as const;
const REPORT_FIELDS = [
  'relativeAreaError',
  'meanAreaError',
  'maximumAreaError',
  'shapeError',
  'positionError',
  'validity',
  'crossings',
  'tissot',
  'paper',
  'status'
] as const;
const REPORT_STATUS_FIELDS = ['invalidCount', 'approximation'] as const;
const CROSSING_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'unresolvedCount'
] as const;
const DISTORTION_FIELDS = [
  'meanLogAxisRatio',
  'maximumLogAxisRatio',
  'meanAngularDistortion',
  'maximumAngularDistortion',
  'validCount',
  'unresolvedCount',
  'complete'
] as const;
const PAPER_FIELDS = [
  'totalShapeError',
  'relativePositionError',
  'shapeValidCount',
  'positionPairCount'
] as const;

function validateRequiredContainer(id: string, name: string, value: unknown): void {
  validateRequirement(id, value !== null && typeof value === 'object', `${name} must be an object`);
}

function validateView(
  id: string,
  name: string,
  view: GraphDataView,
  format: GraphDataView['format'],
  length: number
): void {
  validateRequirement(
    id,
    Boolean(view),
    `${name} must be a packed ${format} view with ${length} rows`
  );
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}

/**
 * Reports area, shape and position error for paired, planar polygon or multipolygon features.
 * Features pair by row. Vertex, ring and polygon layouts can differ between the two geometries.
 *
 * Per-frame: contents of all input views. Compile-time: view shapes, grid sizes, crossing capacity
 * and presence of Tissot and paper ports. Shape uses center samples. The topology check detects
 * transverse intersections at segment interiors and nonadjacent incident edges at shared
 * vertices. It excludes tangencies, collinear shared borders and zero-length segments.
 */
export class GPUCartogramQualityReport implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly regionCount: number;
  readonly shapeGridSize: number;
  readonly topologyGridSize: number;
  readonly maximumCrossingPairs: number;
  readonly maximumShapeShiftCells: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props;
  private readonly inputs;
  private readonly outputs;
  private readonly paperPolygonCount: number;

  constructor(input: GPUCartogramQualityReportProps) {
    validateRequiredContainer(CARTOGRAM_QUALITY_ID, 'props', input);
    const captured = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'before',
      'after',
      'values',
      'parameters',
      'shapeGridSize',
      'topologyGridSize',
      'maximumShapeShiftCells',
      'maximumCrossingPairs',
      'deformationGradients',
      'output'
    ]);
    const id = captured.id ?? CARTOGRAM_QUALITY_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext),
      GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT
    );
    validateRequiredContainer(id, 'before', captured.before);
    validateRequiredContainer(id, 'after', captured.after);
    validateRequiredContainer(id, 'output', captured.output);
    const before = captureConstructionFields(captured.before, GEOMETRY_FIELDS);
    const after = captureConstructionFields(captured.after, GEOMETRY_FIELDS);
    const report = captureConstructionFields(captured.output, REPORT_FIELDS);
    validateRequiredContainer(id, 'output.crossings', report.crossings);
    const crossings = captureConstructionFields(report.crossings, [
      'leftRows',
      'rightRows',
      'status'
    ]);
    validateRequiredContainer(id, 'output.status', report.status);
    validateRequiredContainer(id, 'output.crossings.status', crossings.status);
    validateWritableStatusFields(id, report.status, REPORT_STATUS_FIELDS);
    validateWritableStatusFields(
      id,
      crossings.status,
      CROSSING_STATUS_FIELDS,
      'output.crossings.status'
    );
    const output = {
      ...report,
      crossings: {
        ...crossings,
        status: captureConstructionFields(crossings.status, CROSSING_STATUS_FIELDS)
      },
      status: captureConstructionFields(report.status, REPORT_STATUS_FIELDS),
      tissot: report.tissot && captureConstructionFields(report.tissot, DISTORTION_FIELDS),
      paper: report.paper && captureConstructionFields(report.paper, PAPER_FIELDS)
    };
    const props = {...captured, before, after, output};
    this.props = props;
    for (const [name, geometry] of [
      ['before', before],
      ['after', after]
    ] as const) {
      for (const field of GEOMETRY_FIELDS) {
        validateSinglePackedView(
          geometry[field],
          [field === 'positions' ? 'float32x2' : 'uint32'],
          `${id} ${name}.${field}`
        );
      }
    }
    validateSinglePackedView(crossings.leftRows, ['uint32'], `${id} output.crossings.leftRows`);
    this.regionCount = before.featureOffsets.length - 1;
    validateCapacity(
      id,
      'before.featureOffsets region count',
      this.regionCount,
      1,
      MAXIMUM_CARTOGRAM_QUALITY_REGION_COUNT
    );
    for (const [name, geometry] of [
      ['before', before],
      ['after', after]
    ] as const) {
      validateCapacity(
        id,
        `${name}.positions rows`,
        geometry.positions.length,
        3,
        MAXIMUM_CARTOGRAM_QUALITY_VERTEX_COUNT
      );
      validateCapacity(
        id,
        `${name}.polygonOffsets rows`,
        geometry.polygonOffsets.length,
        2,
        geometry.positions.length + 1
      );
      validateCapacity(
        id,
        `${name}.ringOffsets rows`,
        geometry.ringOffsets.length,
        2,
        geometry.positions.length + 1
      );
      validateViewLength(
        id,
        `${name}.featureOffsets`,
        geometry.featureOffsets,
        this.regionCount + 1
      );
    }
    this.shapeGridSize = captured.shapeGridSize ?? 32;
    this.topologyGridSize = captured.topologyGridSize ?? 32;
    this.maximumCrossingPairs = captured.maximumCrossingPairs ?? crossings.leftRows.length;
    validateCapacity(
      id,
      'shapeGridSize',
      this.shapeGridSize,
      2,
      MAXIMUM_CARTOGRAM_QUALITY_SHAPE_GRID_SIZE
    );
    validateCapacity(
      id,
      'topologyGridSize',
      this.topologyGridSize,
      2,
      MAXIMUM_CARTOGRAM_QUALITY_TOPOLOGY_GRID_SIZE
    );
    validateCapacity(
      id,
      'maximumCrossingPairs',
      this.maximumCrossingPairs,
      0,
      MAXIMUM_CARTOGRAM_QUALITY_CROSSING_PAIRS
    );
    validateMaximumCount(
      id,
      'shapeGridSize squared times total before and after positions rows',
      this.shapeGridSize ** 2 * (before.positions.length + after.positions.length),
      MAXIMUM_CARTOGRAM_QUALITY_RASTER_EDGE_TESTS
    );
    validateRequirement(
      id,
      Boolean(output.paper) || captured.maximumShapeShiftCells === undefined,
      'maximumShapeShiftCells requires output.paper'
    );
    this.maximumShapeShiftCells = output.paper
      ? (captured.maximumShapeShiftCells ?? Math.min(8, this.shapeGridSize - 1))
      : 0;
    const beforePolygonCount = before.polygonOffsets.length - 1;
    const afterPolygonCount = after.polygonOffsets.length - 1;
    this.paperPolygonCount =
      output.paper &&
      beforePolygonCount === afterPolygonCount &&
      3 * beforePolygonCount <= Math.min(before.positions.length, after.positions.length)
        ? beforePolygonCount
        : 0;
    if (output.paper) {
      validateCapacity(
        id,
        'maximumShapeShiftCells',
        this.maximumShapeShiftCells,
        0,
        Math.min(MAXIMUM_CARTOGRAM_QUALITY_SHAPE_SHIFT_CELLS, this.shapeGridSize - 1)
      );
      validateMaximumCount(
        id,
        'output.paper translation sample count',
        this.paperPolygonCount *
          this.shapeGridSize ** 2 *
          (2 * this.maximumShapeShiftCells + 1) ** 2,
        MAXIMUM_CARTOGRAM_QUALITY_TRANSLATION_SAMPLES
      );
      for (const name of PAPER_FIELDS) {
        validateView(
          id,
          `output.paper.${name}`,
          output.paper[name],
          name === 'shapeValidCount' || name === 'positionPairCount' ? 'uint32' : 'float32',
          1
        );
      }
    }
    this.estimatedCommandNodeCount =
      2 * (GEOMETRY_VALIDATION_NODE_ALLOWANCE + TOPOLOGY_NODE_ALLOWANCE) +
      CROSSING_OUTPUT_NODE_ALLOWANCE +
      METRIC_NODE_ALLOWANCE +
      (output.tissot ? TISSOT_NODE_ALLOWANCE : 0) +
      (output.paper ? PAPER_NODE_ALLOWANCE : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateView(id, 'values', props.values, 'float32', this.regionCount);
    validateView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH
    );
    for (const name of [
      'relativeAreaError',
      'shapeError',
      'positionError',
      'meanAreaError',
      'maximumAreaError'
    ] as const) {
      validateView(
        id,
        `output.${name}`,
        output[name],
        'float32',
        name === 'meanAreaError' || name === 'maximumAreaError' ? 1 : this.regionCount
      );
    }
    validateView(id, 'output.validity', output.validity, 'uint32', this.regionCount);
    validateView(
      id,
      'output.crossings.leftRows',
      crossings.leftRows,
      'uint32',
      this.maximumCrossingPairs
    );
    validateView(
      id,
      'output.crossings.rightRows',
      crossings.rightRows,
      'uint32',
      this.maximumCrossingPairs
    );
    for (const name of REPORT_STATUS_FIELDS)
      validateView(id, `output.status.${name}`, output.status[name], 'uint32', 1);
    for (const name of CROSSING_STATUS_FIELDS)
      validateView(
        id,
        `output.crossings.status.${name}`,
        output.crossings.status[name],
        'uint32',
        1
      );
    validateRequirement(
      id,
      Boolean(props.deformationGradients) === Boolean(output.tissot),
      'deformationGradients and output.tissot must be supplied together'
    );
    if (props.deformationGradients && output.tissot) {
      validateCapacity(
        id,
        'deformationGradients rows',
        props.deformationGradients.length,
        1,
        MAXIMUM_CARTOGRAM_QUALITY_GRADIENT_COUNT
      );
      validateView(
        id,
        'deformationGradients',
        props.deformationGradients,
        'float32x4',
        props.deformationGradients.length
      );
      for (const name of DISTORTION_FIELDS) {
        validateView(
          id,
          `output.tissot.${name}`,
          output.tissot[name],
          name === 'validCount' || name === 'unresolvedCount' || name === 'complete'
            ? 'uint32'
            : 'float32',
          1
        );
      }
    }
    this.inputs = {
      'before.positions': before.positions,
      'before.featureOffsets': before.featureOffsets,
      'before.polygonOffsets': before.polygonOffsets,
      'before.ringOffsets': before.ringOffsets,
      'after.positions': after.positions,
      'after.featureOffsets': after.featureOffsets,
      'after.polygonOffsets': after.polygonOffsets,
      'after.ringOffsets': after.ringOffsets,
      values: props.values,
      parameters: props.parameters,
      deformationGradients: props.deformationGradients
    };
    this.outputs = {
      relativeAreaError: output.relativeAreaError,
      shapeError: output.shapeError,
      positionError: output.positionError,
      meanAreaError: output.meanAreaError,
      maximumAreaError: output.maximumAreaError,
      validity: output.validity,
      'crossings.leftRows': crossings.leftRows,
      'crossings.rightRows': crossings.rightRows,
      ...Object.fromEntries(
        Object.entries(output.status).map(([name, view]) => [`status.${name}`, view])
      ),
      ...Object.fromEntries(
        Object.entries(output.crossings.status).map(([name, view]) => [
          `crossings.status.${name}`,
          view
        ])
      ),
      ...Object.fromEntries(
        Object.entries(output.paper ?? {}).map(([name, view]) => [`paper.${name}`, view])
      ),
      ...Object.fromEntries(
        Object.entries(output.tissot ?? {}).map(([name, view]) => [`tissot.${name}`, view])
      )
    };
    validateGraphOutputsDisjointFromInputs(id, this.outputs, this.inputs);
    validateSpatialOutputViews(id, this.outputs, [
      [output.relativeAreaError, output.validity],
      [output.shapeError, output.positionError],
      [
        output.meanAreaError,
        output.maximumAreaError,
        output.status.invalidCount,
        output.status.approximation
      ],
      [crossings.leftRows, crossings.rightRows],
      Object.values(output.crossings.status),
      Object.values(output.tissot ?? {}),
      Object.values(output.paper ?? {})
    ]);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, regionCount, shapeGridSize, topologyGridSize, paperPolygonCount} = this;
    const views = [...Object.values(this.inputs), ...Object.values(this.outputs)];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateGraphChunkBindingRanges(graph, id, {...this.inputs, ...this.outputs});
    for (const [name, bytes] of [
      [
        'after.positions crossing bitset',
        this.maximumCrossingPairs > 0 ? getCrossingWordCount(props.after.positions.length) * 4 : 0
      ],
      ['topologyGridSize index offsets', (topologyGridSize ** 2 + 1) * 4],
      ['shapeGridSize raster samples', regionCount * shapeGridSize ** 2 * 4],
      ['region moments', regionCount * CARTOGRAM_MOMENT_WORDS * 4],
      [
        'segment tables',
        Math.max(props.before.positions.length, props.after.positions.length) *
          SEGMENT_TABLE_STRIDE *
          4
      ],
      [
        'output.paper overlap rows',
        paperPolygonCount * shapeGridSize * (2 * this.maximumShapeShiftCells + 1) ** 2 * 4
      ],
      ['output.paper raster samples', paperPolygonCount * shapeGridSize ** 2 * 4],
      ['output.paper polygon moments', paperPolygonCount * CARTOGRAM_MOMENT_WORDS * 4],
      [
        'geometry validation',
        Math.max(
          props.before.positions.length + 1,
          props.after.positions.length + 1,
          regionCount + 1
        ) * 4
      ],
      ['deformationGradients reduction scratch', (props.deformationGradients?.length ?? 0) * 4]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce the input or grid size'
      );
    }
    const before = createCartogramGeometryValidationNodes(graph, id, `${id}-before`, props.before);
    const after = createCartogramGeometryValidationNodes(graph, id, `${id}-after`, props.after);
    const beforeTopology = createCartogramQualityTopologyNodes(
      graph,
      id,
      props.before,
      before.invalidRegions,
      before.incompleteCount,
      `${id}-before`,
      topologyGridSize,
      0
    );
    const afterTopology = createCartogramQualityTopologyNodes(
      graph,
      id,
      props.after,
      after.invalidRegions,
      after.incompleteCount,
      id,
      topologyGridSize,
      this.maximumCrossingPairs,
      props.output.crossings
    );
    const beforeDiagnostics = {...before, selfCrossings: beforeTopology.selfCrossings};
    const afterDiagnostics = {...after, selfCrossings: afterTopology.selfCrossings};
    const metrics = createCartogramQualityMetricNodes(
      graph,
      id,
      props,
      regionCount,
      shapeGridSize,
      beforeDiagnostics,
      afterDiagnostics
    );
    return [
      ...before.nodes,
      ...after.nodes,
      ...beforeTopology.nodes,
      ...afterTopology.nodes,
      ...metrics,
      ...(props.deformationGradients && props.output.tissot
        ? createCartogramQualityDistortionNodes(
            graph,
            id,
            props.deformationGradients,
            props.output.tissot
          )
        : []),
      ...(props.output.paper
        ? createCartogramQualityPaperNodes(
            graph,
            id,
            props,
            beforeDiagnostics,
            afterDiagnostics,
            paperPolygonCount,
            shapeGridSize,
            this.maximumShapeShiftCells,
            props.output.paper
          )
        : [])
    ];
  }
}
