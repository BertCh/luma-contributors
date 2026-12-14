// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {validateSegmentIntersectionScratch} from '../../analysis-core/graph-support/segment-storage-validation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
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
  GPU_LINE_SIMPLIFICATION_DEFAULT_MAXIMUM_ITERATIONS,
  GPU_LINE_SIMPLIFICATION_MAXIMUM_ITERATIONS,
  GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH
} from '../line-simplification/index';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {
  GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT,
  type GPURasterMaskPolygonsOutput
} from '../../raster-analysis/mask-polygons/gpu-raster-mask-polygons';
import {
  MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS,
  createMaskPolygonSimplificationNodes
} from './mask-polygon-simplification-nodes';
import {MASK_POLYGON_STATUS_FIELDS} from '../../raster-analysis/mask-polygons/mask-polygons-kernels';

// A ring has at least four lattice corners and one explicit closure. The polygonizer
// supports up to four directed side slots and at most one extra closure per cell overall.
const MAXIMUM_VERTEX_CAPACITY = 5 * GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT;
const COVERAGE_TOPOLOGY_ROUNDS = 4;
const COVERAGE_BASE_NODE_ALLOWANCE = 1536; // Includes seven radix sorts and their supporting scans.
const COVERAGE_ROUND_NODE_ALLOWANCE = 512; // Includes the segment BVH, sort and scans of one round.
const LINE_NODES_PER_ITERATION = 5;
const REQUIRED_STORAGE_BINDINGS = 8;

const GEOMETRY_COLUMNS = [
  'positions',
  'ringOffsets',
  'polygonOffsets',
  'polygonClassValue'
] as const;
const INPUT_FIELDS = [...GEOMETRY_COLUMNS, 'polygonArea', 'sourceFeatureRows', 'status'] as const;
const OUTPUT_FIELDS = [
  ...GEOMETRY_COLUMNS,
  'sourcePolygonArea',
  'sourceFeatureRows',
  'status'
] as const;

/** Each field is exactly one uint32 row. */
export type GPURasterMaskPolygonSimplificationStatus = Required<
  Pick<
    GPUGeneratedGeometryStatusPort & {
      /** One when the source did not certify complete mask polygonization. */
      inputIncomplete: GraphDataView<'uint32'>;
    },
    (typeof MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS)[number]
  >
>;

/** Caller-owned closed-ring geometry and source columns. Only the status-delimited prefix is live. */
export type GPURasterMaskPolygonSimplificationOutput = Omit<
  GPURasterMaskPolygonsOutput,
  'polygonArea' | 'status'
> & {
  /** Original class-cell area in square CRS units, even when the simplified geometry changes area. */
  sourcePolygonArea: GraphDataView<'float32'>;
  /**
   * Counts include explicit ring closures. Required counts use the geometry reaching this stage
   * before final truncation, including when the source supplies only a partial prefix.
   * `overflow` reports a drop at the final output, `inputIncomplete` reports upstream loss,
   * and `candidateOverflow` reports a coverage topology pair overflow. `complete` certifies
   * the published geometry for the whole tile, including a safe fallback to the original rings.
   * `approximation` reports that a shortcut was accepted in the retained prefix.
   * `converged` and `iterationLimitReached` describe the line solver when run. Pass-through
   * without a solve publishes 1 and 0 respectively.
   */
  status: GPURasterMaskPolygonSimplificationStatus;
};

export type GPURasterMaskPolygonSimplificationProps = {
  id?: string;
  /** The output of GPURasterMaskPolygons, with all its live counts and completeness status. */
  input: GPURasterMaskPolygonsOutput;
  /** Coordinates and the tolerance are planar, in the same units. */
  spatialContext?: GPUSpatialContext;
  /** Use getGPULineSimplificationParameterValues with the Douglas-Peucker tolerance. */
  parameters: GraphDataView<'float32'>;
  /** Simplify unshared boundary arcs too. Defaults to false to keep the tile perimeter fixed. */
  simplifyBoundary?: boolean;
  /** Douglas-Peucker round cap. Defaults to the line simplifier's default. */
  maximumIterations?: number;
  /** Capacity of the coverage topology pair list. Defaults to max(256, 4 * input position capacity). */
  topologyPairCapacity?: number;
  output: GPURasterMaskPolygonSimplificationOutput;
};

/**
 * Adapts a live mask-polygon stream to GPUCoverageSimplification and republishes GeoArrow-compatible
 * closed rings. Add it after the producer in the same GPUCommandGraph. Every polygon is one
 * coverage feature, including its holes. Simplification uses exact shared XY identity.
 *
 * A zero tolerance or incomplete source passes through the original ring words. Candidate loss,
 * remaining topology conflicts, a coincident shortcut without shared source edges, a changed ring
 * winding or a change to a ring that revisits a point also select the original geometry.
 * Positive tolerance requires all nonzero coordinate magnitudes to be in [2^-16, 2^22] in the
 * packed planar frame. Outside that range the adapter bypasses the line solver and copies the
 * original geometry. The final output retains the longest prefix of whole polygons.
 *
 * Compile-time: spatialContext, simplifyBoundary, maximumIterations, topologyPairCapacity and the
 * supplied view shapes. Per-frame: input view contents, including live status; packed tolerance.
 */
export class GPURasterMaskPolygonSimplification implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly spatialContext: GPUSpatialContext;
  private readonly input: GPURasterMaskPolygonsOutput;
  private readonly output: GPURasterMaskPolygonSimplificationOutput;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly simplifyBoundary: boolean;
  private readonly maximumIterations: number;
  private readonly topologyPairCapacity: number;

  constructor(props: GPURasterMaskPolygonSimplificationProps) {
    const {
      id = 'raster-mask-polygon-simplification',
      input,
      output,
      spatialContext,
      parameters,
      simplifyBoundary = false,
      maximumIterations = GPU_LINE_SIMPLIFICATION_DEFAULT_MAXIMUM_ITERATIONS,
      topologyPairCapacity
    } = captureConstructionFields(props, [
      'id',
      'input',
      'output',
      'spatialContext',
      'parameters',
      'simplifyBoundary',
      'maximumIterations',
      'topologyPairCapacity'
    ]);
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    validateRequirement(
      id,
      input && typeof input === 'object',
      'input must be a mask polygon port'
    );
    validateRequirement(
      id,
      output && typeof output === 'object',
      'output must be a caller-owned polygon port'
    );
    const inputFields = captureConstructionFields(input, INPUT_FIELDS);
    const outputFields = captureConstructionFields(output, OUTPUT_FIELDS);
    validateRequirement(
      id,
      inputFields.status && typeof inputFields.status === 'object',
      'input.status must provide the mask polygon status views'
    );
    validateRequirement(
      id,
      outputFields.status && typeof outputFields.status === 'object',
      'output.status must provide the simplification status views'
    );
    this.input = {
      ...inputFields,
      status: captureConstructionFields(inputFields.status, MASK_POLYGON_STATUS_FIELDS)
    };
    this.output = {
      ...outputFields,
      status: captureWritableStatusFields(
        id,
        outputFields.status,
        MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS
      )
    };
    this.parameters = parameters;
    this.simplifyBoundary = simplifyBoundary;
    this.maximumIterations = maximumIterations;
    validateRequirement(
      id,
      typeof simplifyBoundary === 'boolean',
      'simplifyBoundary must be a boolean'
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      1,
      GPU_LINE_SIMPLIFICATION_MAXIMUM_ITERATIONS
    );
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateRequirement(
      id,
      parameters.length >= GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH,
      `parameters must have at least ${GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH} float32 rows`
    );
    validateMaskPolygonViews(
      id,
      'input',
      this.input,
      this.input.polygonArea,
      'polygonArea',
      MASK_POLYGON_STATUS_FIELDS
    );
    validateMaskPolygonViews(
      id,
      'output',
      this.output,
      this.output.sourcePolygonArea,
      'sourcePolygonArea',
      MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS
    );
    this.topologyPairCapacity =
      topologyPairCapacity ?? Math.max(256, 4 * this.input.positions.length);
    validateCapacity(id, 'topologyPairCapacity', this.topologyPairCapacity, 1);
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    validateDisjointWritableViews(id, this.outputViews, {separateDispatches: true});
    this.estimatedCommandNodeCount =
      COVERAGE_BASE_NODE_ALLOWANCE +
      (COVERAGE_TOPOLOGY_ROUNDS + 1) * COVERAGE_ROUND_NODE_ALLOWANCE +
      LINE_NODES_PER_ITERATION * maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      input,
      output,
      parameters,
      spatialContext,
      simplifyBoundary,
      maximumIterations,
      topologyPairCapacity
    } = this;
    const views = [...Object.values(this.inputViews), ...Object.values(this.outputViews)];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateMaximumCount(
      id,
      'required storage bindings',
      REQUIRED_STORAGE_BINDINGS,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    const vertexCapacity = Math.max(1, input.positions.length);
    validateSegmentIntersectionScratch(
      graph,
      id,
      vertexCapacity,
      vertexCapacity,
      topologyPairCapacity
    );
    validateRasterStorageBindings(
      graph,
      id,
      views.filter(view => view.length > 0),
      {
        'coverage arc positions': 16 * vertexCapacity,
        'source span links': 16 * vertexCapacity,
        'coverage ring offsets': 4 * Math.max(2, input.ringOffsets.length),
        'coverage feature offsets': 4 * Math.max(2, input.polygonOffsets.length)
      }
    );
    return createMaskPolygonSimplificationNodes(graph, {
      id,
      input,
      output,
      parameters,
      spatialContext,
      simplifyBoundary,
      maximumIterations,
      topologyPairCapacity,
      topologyIterationCount: COVERAGE_TOPOLOGY_ROUNDS
    });
  }

  private get inputViews() {
    return {...getNamedViews('input', this.input), parameters: this.parameters};
  }

  private get outputViews() {
    return getNamedViews('output', this.output);
  }
}

type MaskPolygonViews = Pick<
  GPURasterMaskPolygonsOutput,
  (typeof GEOMETRY_COLUMNS)[number] | 'sourceFeatureRows'
>;

function validateMaskPolygonViews<StatusName extends string>(
  id: string,
  path: 'input' | 'output',
  port: MaskPolygonViews & {status: Record<StatusName, GraphDataView<'uint32'>>},
  area: GraphDataView<'float32'>,
  areaName: 'polygonArea' | 'sourcePolygonArea',
  statusNames: readonly StatusName[]
): void {
  validateSinglePackedView(port.positions, ['float32x2'], `${id} ${path}.positions`, id);
  validateMaximumCount(
    id,
    `${path}.positions length`,
    port.positions.length,
    MAXIMUM_VERTEX_CAPACITY
  );
  for (const name of ['ringOffsets', 'polygonOffsets'] as const) {
    const property = `${path}.${name}`;
    validateSinglePackedView(port[name], ['uint32'], `${id} ${property}`, id);
    validateCapacity(
      id,
      `${property} length`,
      port[name].length,
      1,
      GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT + 1
    );
  }
  const polygonCapacity = port.polygonOffsets.length - 1;
  for (const [name, view, format] of [
    ['polygonClassValue', port.polygonClassValue, 'uint32'],
    ['sourceFeatureRows', port.sourceFeatureRows, 'uint32'],
    [areaName, area, 'float32']
  ] as const) {
    validateSinglePackedView(view, [format], `${id} ${path}.${name}`, id);
    validateRequirement(
      id,
      view.length >= polygonCapacity,
      `${path}.${name} must have at least ${polygonCapacity} rows (polygon capacity)`
    );
  }
  for (const name of statusNames) {
    const property = `${path}.status.${name}`;
    validateSinglePackedView(port.status[name], ['uint32'], `${id} ${property}`, id);
    validateViewLength(id, property, port.status[name], 1);
  }
}

function getNamedViews(
  path: string,
  {status, ...columns}: GPURasterMaskPolygonsOutput | GPURasterMaskPolygonSimplificationOutput
): Record<string, GraphDataView> {
  return Object.fromEntries([
    ...Object.entries(columns).map(([name, view]) => [`${path}.${name}`, view]),
    ...Object.entries(status).map(([name, view]) => [`${path}.status.${name}`, view])
  ]);
}
