// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getAnalysisTransformSupport} from '../../analysis-core/kernels/analysis-spectral-limits';
import {makeGPUFFT2DStats} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCandidateStatusPort,
  GPUGeneratedGeometryStatusPort,
  GPUIterationStatusPort,
  GPULonLatPolygonStatusPort,
  GPUUncertaintyStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getNextPowerOfTwo,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validatePowerOfTwo,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {snapshotRasterGrid} from '../../raster-analysis/raster-band-utils';
import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';
import {
  FLOW_CARTOGRAM_ID,
  GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH,
  validateFlowCartogramGrid
} from './flow-cartogram-parameters';
import {createFlowCartogramNodes} from './flow-cartogram-nodes';

// Bound the static GPU command plan and cumulative integration work.
const MAXIMUM_FLOW_CARTOGRAM_ITERATIONS = 512;
// At most six serial density solves, keeping the worst-case unrolled plan under the node cap.
const MAXIMUM_FLOW_CARTOGRAM_CORRECTIONS = 5;
// One proposal, up to four max-reduction dispatches, one commit and one controller.
const FLOW_ATTEMPT_NODE_ALLOWANCE = 7;
// Bound the geometry work and the combined vertex/displacement scratch.
export const MAXIMUM_FLOW_CARTOGRAM_VERTEX_COUNT = 2 ** 20;
// Cap the rasterizer's graph-owned crossing and radix-sort planes.
const MAXIMUM_FLOW_CARTOGRAM_CROSSING_CAPACITY = 2 ** 20;
// Two full radix sorts, two scans, and the rasterizer's other passes at the maximum capacity.
const POLYGON_RASTERIZATION_NODE_ALLOWANCE = 512;
// Packed reductions have at most three hierarchy levels at these sizes, plus finalization.
const FLOW_CARTOGRAM_OTHER_NODE_ALLOWANCE = 160;
// Morton sort, BVH build, crossing probe and reduction.
const FLOW_CARTOGRAM_TOPOLOGY_NODE_ALLOWANCE = 512;
export const DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT = 4;

export type GPUFlowCartogramStatus = Required<
  GPUIterationStatusPort & GPUCandidateStatusPort & GPUApproximationStatusPort
> & {
  /** One when inputs define a usable flow, including a partial integration at budget exit. */
  validity: GPUStatusScalar;
  /** Count of positive-weight features that could not be resolved by the latest density raster. */
  unresolvedCount: Required<GPUUncertaintyStatusPort>['unresolvedCount'];
  /** One when two published edges cross in both interiors. */
  crossingDetected: GPUStatusScalar;
  /** Attempted adaptive trials across all flows, including rejected trials. */
  iterationCount: GPUStatusScalar;
};

export type GPUFlowCartogramOutput = {
  /** Moved positions in world coordinates, with edgeSubdivisionCount rows per input edge. */
  positions: GraphDataView<'float32x2'>;
  /** Ring-to-vertex offsets for positions. Reuse the input feature and polygon offsets. */
  ringOffsets: GraphDataView<'uint32'>;
  /** Row-major displacement (world units) of each input raster cell center. */
  displacement: GraphDataView<'float32x2'>;
  /** One original feature row per feature. The feature order is unchanged. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** Largest absolute relative error against the target feature areas, or NaN on invalid input. */
  maxAreaError: GraphDataView<'float32'>;
  /** One uint32 row per field. */
  status: GPUFlowCartogramStatus;
};

export type GPUFlowCartogramProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  /** Padded, axis-aligned planar raster. Each power-of-two dimension is in [2, 1024]. */
  grid: GPURasterMetadata;
  /** Pack placement and flow controls with getGPUFlowCartogramParameterValues. */
  parameters: GraphDataView<'float32'>;
  positions: GraphDataView<'float32x2'>;
  /** GeoArrow feature-to-polygon offsets, including the terminal offset. */
  featureOffsets: GraphDataView<'uint32'>;
  /** GeoArrow polygon-to-ring offsets, including the terminal offset. Shells precede holes. */
  polygonOffsets: GraphDataView<'uint32'>;
  /** GeoArrow ring-to-vertex offsets, including the terminal offset. Rings close implicitly. */
  ringOffsets: GraphDataView<'uint32'>;
  /** One positive target weight per feature, in [1e-12, 1e12], even with densityRaster. */
  values: GraphDataView<'float32'>;
  /** Optional packed float32 density. Missing samples use the mean of usable samples. */
  densityRaster?: GPURasterBufferBand<'float32'>;
  /**
   * Explicit scan crossing budget, which selects center sampling for this route. Otherwise
   * eligible small grids use fractional coverage. The default scanline budget is
   * min(subdivided vertices * height, 2^20).
   */
  crossingCapacity?: number;
  /** Maximum adaptive step attempts per flow, 0 through 512. Default 96. */
  maximumIterations?: number;
  /** Additional polygon flows, 0 through 5. Defaults to 5 for polygons and 0 with densityRaster. */
  maximumCorrections?: number;
  /** Dyadic samples per input edge, 1, 2 or 4, including its start. Default 4. */
  edgeSubdivisionCount?: number;
  output: GPUFlowCartogramOutput;
};

const FLOW_STATUS_FIELDS = [
  'validity',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'candidateOverflow',
  'approximation',
  'unresolvedCount',
  'crossingDetected'
] as const satisfies readonly (keyof GPUFlowCartogramStatus)[];

const UNSUPPORTED_STANDARD_FLOW_STATUS = {
  count: true,
  requiredCount: true,
  overflow: true,
  complete: true,
  uncertainCount: true,
  invalidCount: true,
  vertexCount: true,
  requiredVertexCount: true,
  ringCount: true,
  requiredRingCount: true,
  antimeridianUncertainCount: true,
  poleUncertainCount: true
} satisfies Record<
  Exclude<
    keyof (GPUGeneratedGeometryStatusPort & GPULonLatPolygonStatusPort),
    keyof GPUFlowCartogramStatus
  >,
  true
>;

export function captureFlowCartogramStatus<Scalar>(
  id: string,
  status: {[Field in keyof GPUFlowCartogramStatus]: Scalar}
) {
  for (const name of Object.getOwnPropertyNames(status)) {
    validateRequirement(
      id,
      FLOW_STATUS_FIELDS.some(field => field === name),
      `output.status.${name} must be a supported flow status field`
    );
  }
  for (const name of Object.keys(UNSUPPORTED_STANDARD_FLOW_STATUS)) {
    validateRequirement(
      id,
      !(name in status),
      `output.status.${name} must be a supported flow status field`
    );
  }
  return captureConstructionFields(status, FLOW_STATUS_FIELDS);
}

export function resolveFlowCartogramEdgeSubdivisionCount(id: string, count?: number): number {
  const subdivisionCount = count ?? DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT;
  validatePowerOfTwo(
    id,
    'edgeSubdivisionCount',
    subdivisionCount,
    1,
    DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT
  );
  return subdivisionCount;
}

function snapshotFlowCartogramProps(input: GPUFlowCartogramProps) {
  const captured = captureConstructionFields(input, [
    'id',
    'spatialContext',
    'grid',
    'parameters',
    'positions',
    'featureOffsets',
    'polygonOffsets',
    'ringOffsets',
    'values',
    'densityRaster',
    'crossingCapacity',
    'maximumIterations',
    'maximumCorrections',
    'edgeSubdivisionCount',
    'output'
  ]);
  const output = captureConstructionFields(captured.output, [
    'positions',
    'ringOffsets',
    'displacement',
    'sourceFeatureRows',
    'maxAreaError',
    'status'
  ]);
  const band = captured.densityRaster
    ? captureConstructionFields(captured.densityRaster, [
        'id',
        'format',
        'validity',
        'scale',
        'offset',
        'noDataValue',
        'storage'
      ])
    : undefined;
  const id = captured.id ?? FLOW_CARTOGRAM_ID;
  if (band) {
    validateRequirement(
      id,
      band.format === 'float32' && band.storage.kind === 'buffer',
      'densityRaster must be a float32 buffer band'
    );
  }
  return Object.freeze({
    ...captured,
    grid: snapshotRasterGrid(captured.grid),
    spatialContext: captured.spatialContext
      ? snapshotConstructionSpatialContext(captured.spatialContext)
      : undefined,
    output: Object.freeze({
      ...output,
      status: captureFlowCartogramStatus(id, output.status)
    }),
    densityRaster: band
      ? Object.freeze({
          ...band,
          storage: captureConstructionFields(band.storage, ['kind', 'values'])
        })
      : undefined
  });
}

function getInputViews(props: ReturnType<typeof snapshotFlowCartogramProps>) {
  return {
    positions: props.positions,
    featureOffsets: props.featureOffsets,
    polygonOffsets: props.polygonOffsets,
    ringOffsets: props.ringOffsets,
    values: props.values,
    parameters: props.parameters,
    'densityRaster.storage.values': props.densityRaster?.storage.values,
    'densityRaster.validity': props.densityRaster?.validity
  };
}

function getOutputViews(output: GPUFlowCartogramOutput) {
  return {
    'output.positions': output.positions,
    'output.ringOffsets': output.ringOffsets,
    'output.displacement': output.displacement,
    'output.sourceFeatureRows': output.sourceFeatureRows,
    'output.maxAreaError': output.maxAreaError,
    ...Object.fromEntries(
      FLOW_STATUS_FIELDS.map(field => [`output.status.${field}`, output.status[field]])
    )
  };
}

/**
 * Gastner, Seguy and More's unit-time linear density flow, discretized using a reflected FFT
 * and staggered finite-volume flux. A global adaptive midpoint step transports all vertices
 * and cell centers together. Polygons must form a non-overlapping planar coverage (gaps are
 * allowed), already projected into the grid's coordinate system. Supply matching segments
 * on shared boundaries. Dyadic subdivision samples coincident edges identically in either
 * direction. Convergence requires a completed final flow, area error within tolerance and a
 * certified absence of proper crossings in the published straight edges.
 *
 * Each polygon correction rerasterizes the current shape, using target value divided by
 * current area and filling gaps at the mean. The first flow uses the requested smoothing
 * and each correction halves the blend. Small grids can use exact polygon-cell fractions.
 * Unresolved raster support stops corrections and publishes the current geometry and its error.
 * The diagnostic compares moved-area shares of the original total with normalized weights.
 *
 * Compile-time: grid dimensions, spatial context, maximumIterations, maximumCorrections,
 * crossingCapacity, edgeSubdivisionCount, view layouts, presence of densityRaster/validity,
 * and band metadata.
 * Per-frame: contents of all input views, including grid placement and controls in parameters.
 */
export class GPUFlowCartogram implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly props: ReturnType<typeof snapshotFlowCartogramProps>;
  readonly maximumIterations: number;
  readonly crossingCapacity: number;
  readonly maximumCorrections: number;
  readonly edgeSubdivisionCount: number;
  readonly estimatedCommandNodeCount: number;

  constructor(inputProps: GPUFlowCartogramProps) {
    const props = snapshotFlowCartogramProps(inputProps);
    this.props = props;
    this.id = props.id ?? FLOW_CARTOGRAM_ID;
    const {id} = this;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext,
      GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT
    );
    validateFlowCartogramGrid(id, props.grid);
    const {width, height} = props.grid;
    const vertexCount = props.positions.length;
    this.edgeSubdivisionCount = resolveFlowCartogramEdgeSubdivisionCount(
      id,
      props.edgeSubdivisionCount
    );
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    validateCapacity(id, 'positions rows', vertexCount, 3, MAXIMUM_FLOW_CARTOGRAM_VERTEX_COUNT);
    for (const [name, view, upperBound] of [
      ['ringOffsets', props.ringOffsets, Math.floor(vertexCount / 3) + 1],
      ['polygonOffsets', props.polygonOffsets, props.ringOffsets.length],
      ['featureOffsets', props.featureOffsets, props.polygonOffsets.length]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateCapacity(id, `${name} rows`, view.length, 2, upperBound);
    }
    this.maximumIterations = props.maximumIterations ?? 96;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      MAXIMUM_FLOW_CARTOGRAM_ITERATIONS
    );
    validateRequirement(
      id,
      !props.densityRaster || props.crossingCapacity === undefined,
      'crossingCapacity must be omitted when densityRaster is supplied'
    );
    validateRequirement(
      id,
      !props.densityRaster ||
        props.maximumCorrections === undefined ||
        props.maximumCorrections === 0,
      'maximumCorrections must be 0 or omitted when densityRaster is supplied'
    );
    this.maximumCorrections = props.densityRaster
      ? 0
      : (props.maximumCorrections ?? MAXIMUM_FLOW_CARTOGRAM_CORRECTIONS);
    validateCapacity(
      id,
      'maximumCorrections',
      this.maximumCorrections,
      0,
      MAXIMUM_FLOW_CARTOGRAM_CORRECTIONS
    );
    this.crossingCapacity = props.densityRaster
      ? 0
      : (props.crossingCapacity ??
        Math.min(
          vertexCount * this.edgeSubdivisionCount * height,
          MAXIMUM_FLOW_CARTOGRAM_CROSSING_CAPACITY
        ));
    if (!props.densityRaster) {
      validateCapacity(
        id,
        'crossingCapacity',
        this.crossingCapacity,
        2,
        MAXIMUM_FLOW_CARTOGRAM_CROSSING_CAPACITY
      );
    }

    const featureCount = props.featureOffsets.length - 1;
    const cellCount = width * height;
    for (const [name, view, format, expectedLength] of [
      ['values', props.values, 'float32', featureCount],
      ['parameters', props.parameters, 'float32', GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH],
      [
        'output.positions',
        props.output.positions,
        'float32x2',
        vertexCount * this.edgeSubdivisionCount
      ],
      ['output.ringOffsets', props.output.ringOffsets, 'uint32', props.ringOffsets.length],
      ['output.displacement', props.output.displacement, 'float32x2', cellCount],
      ['output.sourceFeatureRows', props.output.sourceFeatureRows, 'uint32', featureCount],
      ['output.maxAreaError', props.output.maxAreaError, 'float32', 1]
    ] as const) {
      validateRequirement(id, Boolean(view), `${name} must supply a packed ${format} view`);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, expectedLength);
    }
    for (const name of FLOW_STATUS_FIELDS) {
      const view = props.output.status[name];
      validateRequirement(
        id,
        view?.length === 1,
        `output.status.${name} must contain one uint32 row`
      );
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
    }
    const band = props.densityRaster;
    if (band) {
      validateRequirement(id, Boolean(band.id), 'densityRaster.id must be a nonempty band name');
      for (const [name, view, format] of [
        ['storage.values', band.storage.values, 'float32'],
        ['validity', band.validity, 'uint32']
      ] as const) {
        if (view || name === 'storage.values') {
          validateRequirement(
            id,
            view?.length === cellCount,
            `densityRaster.${name} must contain exactly ${cellCount} rows`
          );
          validateSinglePackedView(view, [format], `${id} densityRaster.${name}`);
        }
      }
      for (const [name, value] of [
        ['scale', band.scale],
        ['offset', band.offset]
      ] as const) {
        if (value !== undefined) {
          validateFiniteNumber(id, `densityRaster.${name}`, value, -(2 ** 127), 2 ** 127);
        }
      }
      const noData = band.noDataValue;
      validateRequirement(
        id,
        noData === undefined ||
          (typeof noData === 'number' &&
            (Number.isNaN(noData) || Number.isFinite(Math.fround(noData)))),
        'densityRaster.noDataValue must round to a finite float32 value or be NaN'
      );
    }
    const outputs = getOutputViews(props.output);
    validateGraphOutputsDisjointFromInputs(id, outputs, getInputViews(props));
    const {status, maxAreaError} = props.output;
    validateSpatialOutputViews(id, outputs, [
      [props.output.positions, props.output.displacement],
      [maxAreaError, status.validity, status.converged],
      [
        status.approximation,
        status.candidateOverflow,
        status.unresolvedCount,
        status.iterationCount,
        status.iterationLimitReached
      ]
    ]);
    this.estimatedCommandNodeCount =
      FLOW_CARTOGRAM_OTHER_NODE_ALLOWANCE +
      FLOW_CARTOGRAM_TOPOLOGY_NODE_ALLOWANCE +
      (this.maximumCorrections + 1) *
        (2 * makeGPUFFT2DStats(width * 2, height * 2).dispatchCountPerEncode +
          FLOW_CARTOGRAM_OTHER_NODE_ALLOWANCE +
          (props.densityRaster ? 0 : POLYGON_RASTERIZATION_NODE_ALLOWANCE) +
          FLOW_ATTEMPT_NODE_ALLOWANCE * this.maximumIterations);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, crossingCapacity} = this;
    const {width, height} = props.grid;
    const views = {...getInputViews(props), ...getOutputViews(props.output)};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, views);
    const support = getAnalysisTransformSupport(graph.device, {
      width: width * 2,
      height: height * 2
    });
    validateRequirement(
      id,
      support.supported,
      `grid.width and grid.height must fit reflected GPUFFT2D device limits: ${support.reason}`
    );
    const movedVertexCount = props.output.positions.length;
    for (const [name, byteLength] of [
      ['reflected FFT plane', width * height * 4 * 8],
      ['vertex and displacement scratch', (movedVertexCount + width * height) * 8],
      ['topology BVH bounds', (2 * getNextPowerOfTwo(movedVertexCount) - 1) * 8],
      ['raster crossing plane', crossingCapacity * 4]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce the grid, geometry or crossingCapacity'
      );
    }
    return createFlowCartogramNodes(graph, this);
  }
}
