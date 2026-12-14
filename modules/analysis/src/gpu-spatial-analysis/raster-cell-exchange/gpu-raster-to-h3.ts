// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUApproximationStatusPort,
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUOverflowStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getPolygonTriangulationIndexCount,
  validatePolygonTriangulationScratch
} from '../../analysis-core/polygon-triangulation/gpu-polygon-triangulation';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPURasterFractionalCoverage} from '../../raster-analysis/gpu-raster-fractional-coverage';
import {
  GPURasterFractionalZonalDistribution,
  GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_MAXIMUM_TUPLES,
  GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS
} from '../../raster-analysis/gpu-raster-fractional-zonal-distribution';
import {RASTER_FRACTIONAL_CANDIDATE_TILE_SIZE} from '../../raster-analysis/fractional-coverage/raster-fractional-coverage-index';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  snapshotRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {validateRasterWritableBuffers} from '../../raster-analysis/raster-algebra/raster-algebra-utils';
import {validateRasterExpansionBand} from '../../raster-analysis/raster-expansion-utils';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {
  EXCHANGE_GEOMETRY_NODE_ALLOWANCE,
  getExchangePolygonNodes
} from './raster-cell-exchange-geometry';
import {
  EXCHANGE_CELL_ROW_MODE,
  EXCHANGE_CENTER_COORDINATES_WGSL
} from './raster-cell-exchange-kernels';
import {
  createExchangeScratchFactory,
  getExchangeInputViews,
  getExchangePixelGrid,
  snapshotExchangeCells,
  snapshotExchangeGrid,
  validateExchangeCells,
  validateExchangeGrid,
  validateExchangeStatus,
  validateExchangeView,
  type GPUH3RasterExchangeCells
} from './raster-cell-exchange-layout';

const OPERATION = 'GPURasterToH3';
/** Bound the number of indexed clipping tiles independently of raster and cell table size. */
const MAXIMUM_CANDIDATE_CAPACITY = 4194304;
/** Indexed fractional coverage allows 4096 setup nodes and 32 per candidate tile. */
const COVERAGE_BASE_NODE_ALLOWANCE = 4096;
const COVERAGE_TILE_NODE_ALLOWANCE = 32;
/** Covers the zonal distribution's sorts, publication and sampling of a canonical source band. */
const DISTRIBUTION_AND_PUBLICATION_NODE_ALLOWANCE = 512;

export type GPURasterToH3Output = {
  /** Calibrated area-weighted mean or containing-pixel center sample, NaN on missing support. */
  mean: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  /** Full projected polygon area for fractional rows, including outside the raster. */
  cellArea: GraphDataView<'float32'>;
  /** Overlap with the raster extent, including no-data pixels. */
  coveredArea: GraphDataView<'float32'>;
  /** Overlap with valid raster values. All areas use squared projected coordinate units. */
  validArea: GraphDataView<'float32'>;
  /**
   * Either intermediate capacity can set candidateOverflow. unresolvedCount counts fractional rows
   * withheld by pixel geometry or zonal numerical failure after a usable affine and coverage pass.
   */
  status: Required<
    GPUCompletenessStatusPort &
      GPUCandidateStatusPort &
      GPUApproximationStatusPort &
      Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
  >;
  /** Optional raw fractional-coverage stage flags, to distinguish the two capacity limits. */
  coverage?: {status: Required<GPUCandidateStatusPort & GPUOverflowStatusPort>};
};

export type GPURasterToH3Props = {
  id?: string;
  grid: GPURasterMetadata;
  /** Projected planar native frame whose CRS matches grid.coordinateReferenceSystem.authority. */
  spatialContext: GPUSpatialContext;
  input: GPURasterBand;
  geometry: GPUH3RasterExchangeCells;
  /** Float32 affine packet from getGPURasterCellExchangeParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** A nonzero mask chooses a containing-pixel sample at the supplied projected H3 center. */
  centerSampling?: {positions: GraphDataView<'float32x2'>; mask: GraphDataView<'uint32'>};
  /** Maximum positive (original H3 row, pixel) coverage tuples, 1 to 65536. */
  tupleCapacity: number;
  /** Maximum indexed candidate pixels visited. Defaults to min(rows × pixels, 4194304). */
  candidateCapacity?: number;
  output: GPURasterToH3Output;
};

const STATUS_FIELDS = [
  'complete',
  'candidateOverflow',
  'approximation',
  'unresolvedCount'
] as const;
const ZONAL_UNRESOLVED_MASK =
  GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS.INCOMPLETE_COVERAGE |
  GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS.INVALID_TUPLE |
  GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS.NON_FINITE_RESULT;
const COVERAGE_STATUS_FIELDS = ['candidateOverflow', 'overflow'] as const;

/**
 * Exchanges one raster band for statistics on the supplied original H3 cells, in input order.
 *
 * Fractional rows use exact polygon/pixel clipping in float32 followed by the fractional
 * zonal distribution mean. The denominator is valid overlapping area. Positive covered area
 * with zero valid area gives a missing mean. A polygon outside the raster has zero covered
 * and valid area; the full cell area is computed from the supplied projected ring. Center
 * sampling uses the unsnapped inverse and half-open pixel footprints, including point pixels. Sampled
 * rows have NaN areas; approximation is 1 when any eligible H3 row requests this route.
 *
 * complete certifies evaluation without affine, capacity or unresolved fractional-row loss.
 * Either coverage overflow withholds the fractional results that depend on coverage. Unresolved
 * rows withhold affected results, retaining usable areas. The inherited distribution also
 * withholds means when its float32 dispersion diagnostics are unrepresentable. Ordinary
 * no-data, invalid keys and invalid supplied rings are missing row data.
 *
 * Reference tier: the inherited zonal distribution can visit up to tupleCapacity tuples in
 * one zone invocation, including its quantile stage.
 *
 * Per-frame: the contents of all input views, including the affine and method mask.
 * Compile-time: grid shape and pixel convention, spatial frame, band metadata, word order,
 * boundary stride, view lengths, budgets and presence of optional ports.
 */
export class GPURasterToH3 implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPURasterToH3Props;
  readonly estimatedCommandNodeCount: number;
  private readonly boundaryStride: number;
  private readonly pixelCount: number;
  private readonly candidateCapacity: number;

  constructor(inputProps: GPURasterToH3Props) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'spatialContext',
      'input',
      'geometry',
      'parameters',
      'centerSampling',
      'tupleCapacity',
      'candidateCapacity',
      'output'
    ]);
    this.id = captured.id ?? 'raster-to-h3';
    const label = this.id;
    validateRequirement(
      label,
      Boolean(captured.spatialContext),
      'spatialContext must declare a projected planar frame'
    );
    validateRequirement(
      label,
      Boolean(captured.geometry),
      'geometry must supply H3 cells and projected boundaries'
    );
    validateRequirement(label, Boolean(captured.output), 'output must supply caller-owned views');
    const capturedOutput = captureConstructionFields(captured.output, [
      'mean',
      'validity',
      'cellArea',
      'coveredArea',
      'validArea',
      'status',
      'coverage'
    ]);
    validateExchangeStatus(label, 'output.status', capturedOutput.status, STATUS_FIELDS);
    const {coverage: capturedCoverage} = capturedOutput;
    let coverageOutput: GPURasterToH3Output['coverage'];
    if (capturedCoverage !== undefined) {
      validateRequirement(
        label,
        capturedCoverage !== null && typeof capturedCoverage === 'object',
        'output.coverage must be a map'
      );
      const {status} = captureConstructionFields(capturedCoverage, ['status']);
      validateExchangeStatus(label, 'output.coverage.status', status, COVERAGE_STATUS_FIELDS);
      coverageOutput = Object.freeze({
        status: captureConstructionFields(status, COVERAGE_STATUS_FIELDS)
      });
    }
    validateRequirement(
      label,
      captured.input !== null && typeof captured.input === 'object',
      'input must supply a raster band buffer or texture'
    );
    // Guard the shared snapshot's single storage read so accessor-backed bands retain their shape.
    const input = Object.freeze(
      snapshotRasterBand(
        new Proxy(captured.input, {
          get(band, key) {
            const value: unknown = Reflect.get(band, key);
            if (key === 'storage') {
              validateRequirement(
                label,
                value !== null && typeof value === 'object',
                'input.storage must be a raster band buffer or texture'
              );
            }
            return value;
          }
        })
      )
    );
    validateOption(label, 'input.storage.kind', input.storage.kind, ['buffer', 'texture']);
    const props = Object.freeze({
      ...captured,
      grid: snapshotExchangeGrid(label, captured.grid),
      spatialContext: snapshotConstructionSpatialContext(captured.spatialContext),
      geometry: snapshotExchangeCells(captured.geometry),
      input,
      centerSampling:
        captured.centerSampling &&
        captureConstructionFields(captured.centerSampling, ['positions', 'mask']),
      output: Object.freeze({
        ...capturedOutput,
        status: captureConstructionFields(capturedOutput.status, STATUS_FIELDS),
        coverage: coverageOutput
      })
    });
    this.props = props;
    this.pixelCount = validateExchangeGrid(
      label,
      props.grid,
      props.spatialContext,
      props.parameters
    );
    this.boundaryStride = validateExchangeCells(label, props.geometry);
    validateRasterExpansionBand(label, 'input', props.input);
    validateRasterTextureBand(label, props.input, props.grid);
    validateFiniteNumber(label, 'input.scale', props.input.scale ?? 1);
    validateFiniteNumber(label, 'input.offset', props.input.offset ?? 0);
    if (props.input.storage.kind === 'buffer') {
      new GPURaster({id: `${label} input`, metadata: props.grid, bands: [props.input]});
    }

    const rowCount = props.geometry.cells.length;
    const {centerSampling, output} = props;
    if (centerSampling) {
      validateExchangeView(
        label,
        'centerSampling.positions',
        centerSampling.positions,
        'float32x2',
        rowCount
      );
      validateExchangeView(label, 'centerSampling.mask', centerSampling.mask, 'uint32', rowCount);
    }
    validateCapacity(
      label,
      'tupleCapacity',
      props.tupleCapacity,
      1,
      GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_MAXIMUM_TUPLES
    );
    this.candidateCapacity =
      props.candidateCapacity ?? Math.min(rowCount * this.pixelCount, MAXIMUM_CANDIDATE_CAPACITY);
    validateCapacity(
      label,
      'candidateCapacity',
      this.candidateCapacity,
      0,
      MAXIMUM_CANDIDATE_CAPACITY
    );
    const [columnX, rowX, , columnY, rowY] = props.grid.affine;
    validateRequirement(
      label,
      Number.isFinite(Math.fround(Math.abs(columnX * rowY - rowX * columnY) * props.tupleCapacity)),
      'grid.affine pixel area times tupleCapacity must fit finite float32'
    );

    for (const field of ['mean', 'cellArea', 'coveredArea', 'validArea'] as const) {
      validateExchangeView(label, `output.${field}`, output[field], 'float32', rowCount);
    }
    validateExchangeView(label, 'output.validity', output.validity, 'uint32', rowCount);
    for (const field of STATUS_FIELDS) {
      validateExchangeView(label, `output.status.${field}`, output.status[field], 'uint32', 1);
    }
    const {status, coverage, ...columns} = output;
    const stageStatus = coverage?.status;
    if (stageStatus) {
      for (const field of COVERAGE_STATUS_FIELDS) {
        validateExchangeView(
          label,
          `output.coverage.status.${field}`,
          stageStatus[field],
          'uint32',
          1
        );
      }
    }
    const writable = {
      ...columns,
      ...status,
      'output.coverage.status.overflow': stageStatus?.overflow,
      'output.coverage.status.candidateOverflow': stageStatus?.candidateOverflow
    };
    validateRasterWritableBuffers(label, writable);
    validateGraphOutputsDisjointFromInputs(label, writable, {
      ...getExchangeInputViews(props.geometry),
      parameters: props.parameters,
      'centerSampling.positions': centerSampling?.positions,
      'centerSampling.mask': centerSampling?.mask,
      'input.storage.values':
        props.input.storage.kind === 'buffer' ? props.input.storage.values : undefined,
      'input.validity': props.input.validity
    });
    this.estimatedCommandNodeCount =
      EXCHANGE_GEOMETRY_NODE_ALLOWANCE +
      COVERAGE_BASE_NODE_ALLOWANCE +
      COVERAGE_TILE_NODE_ALLOWANCE *
        Math.ceil(this.candidateCapacity / RASTER_FRACTIONAL_CANDIDATE_TILE_SIZE) +
      DISTRIBUTION_AND_PUBLICATION_NODE_ALLOWANCE;
    validateCommandNodeBudget(label, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output, centerSampling, tupleCapacity} = props;
    const rowCount = props.geometry.cells.length;
    const vertexCapacity = props.geometry.boundaries.length;
    const {status, coverage: coverageOutput, ...columns} = output;
    const coverageStatus = coverageOutput?.status;
    const views = [
      ...Object.values(getExchangeInputViews(props.geometry)),
      props.parameters,
      centerSampling?.positions,
      centerSampling?.mask,
      ...getRasterBandViews(props.input),
      ...Object.values(columns),
      ...Object.values(status),
      coverageStatus?.overflow,
      coverageStatus?.candidateOverflow
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterBandBelongsToGraph(id, graph, props.input, []);
    validatePolygonTriangulationScratch(graph.device, id, vertexCapacity, rowCount, rowCount);
    validateRasterStorageBindings(graph, id, views, {
      'projected ring planes': vertexCapacity * 8,
      'triangle indices': getPolygonTriangulationIndexCount(vertexCapacity, rowCount, rowCount) * 4,
      'indexed candidate tile': RASTER_FRACTIONAL_CANDIDATE_TILE_SIZE * 8,
      'polygon offset planes': (rowCount + 1) * 4,
      'canonical raster planes': this.pixelCount * 4,
      'zonal tuple records': tupleCapacity * 28,
      'zonal summary': rowCount * 48
    });

    const layout = getExchangePolygonNodes(graph, {
      id,
      operation: OPERATION,
      direction: 'aggregate',
      geometry: props.geometry,
      boundaryStride: this.boundaryStride,
      parameters: props.parameters,
      grid: props.grid,
      centerSampleMask: centerSampling?.mask,
      approximation: status.approximation,
      cellArea: output.cellArea
    });
    const scratch = createExchangeScratchFactory(graph, id);
    const coverage = {
      zoneIds: scratch('coverage-zone-rows', 'uint32', tupleCapacity),
      cellIds: scratch('coverage-pixel-rows', 'uint32', tupleCapacity),
      fractions: scratch('coverage-fractions', 'float32', tupleCapacity),
      status: {
        count: scratch('coverage-count', 'uint32', 1),
        requiredCount: scratch('coverage-required-count', 'uint32', 1),
        overflow: coverageStatus?.overflow ?? scratch('coverage-overflow', 'uint32', 1),
        candidateOverflow:
          coverageStatus?.candidateOverflow ?? scratch('coverage-candidate-overflow', 'uint32', 1)
      },
      zoneValidity: scratch('coverage-zone-validity', 'uint32', rowCount)
    };
    const zonalMean = scratch('zonal-mean', 'float32', rowCount);
    const zonalCoveredArea = scratch('zonal-covered-area', 'float32', rowCount);
    const zonalValidArea = scratch('zonal-valid-area', 'float32', rowCount);
    const zonalStatus = scratch('zonal-status', 'uint32', rowCount);
    const coverageComplete = scratch('coverage-complete', 'uint32', 1);
    const {polygon, outside, unresolved, sampleCenter} = EXCHANGE_CELL_ROW_MODE;
    const nodes = [
      ...layout.nodes,
      ...new GPURasterFractionalCoverage({
        id: `${id}-internal-coverage`,
        grid: getExchangePixelGrid(props.grid),
        zones: {
          positions: layout.positions,
          featureOffsets: layout.featureOffsets,
          polygonOffsets: layout.polygonOffsets,
          ringOffsets: layout.ringOffsets
        },
        parameters: layout.identityParameters,
        candidateCapacity: this.candidateCapacity,
        output: coverage
      }).getCommandNodes(graph),
      ...new GPURasterFractionalZonalDistribution({
        id: `${id}-internal-distribution`,
        input: props.input,
        grid: props.grid,
        zoneCount: rowCount,
        coverage,
        parameters: props.parameters,
        probabilities: layout.probability!,
        output: {
          mean: zonalMean,
          coveredArea: zonalCoveredArea,
          validArea: zonalValidArea,
          populationVariance: scratch('zonal-population-variance', 'float32', rowCount),
          sampleVariance: scratch('zonal-sample-variance', 'float32', rowCount),
          effectiveSampleSizes: scratch('zonal-effective-sample-sizes', 'float32', rowCount),
          weightSum: scratch('zonal-weight-sum', 'float32', rowCount),
          squaredWeightSum: scratch('zonal-squared-weight-sum', 'float32', rowCount),
          quantiles: scratch('zonal-quantiles', 'float32', rowCount),
          quantileValidity: scratch('zonal-quantile-validity', 'uint32', rowCount),
          validity: scratch('zonal-validity', 'uint32', rowCount),
          status: zonalStatus
        }
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-coverage-status`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'affineValid', view: layout.affineValid, type: 'u32', access: 'read'},
          {name: 'tupleOverflow', view: coverage.status.overflow, type: 'u32', access: 'read'},
          {
            name: 'indexedOverflow',
            view: coverage.status.candidateOverflow,
            type: 'u32',
            access: 'read'
          },
          {
            name: 'candidateOverflow',
            view: status.candidateOverflow,
            type: 'u32',
            access: 'read_write'
          },
          {name: 'coverageComplete', view: coverageComplete, type: 'u32', access: 'read_write'},
          {name: 'unresolvedCount', view: status.unresolvedCount, type: 'u32', access: 'read_write'}
        ],
        body: /* wgsl */ `
unresolvedCount[unresolvedCountOffset] = 0u;
let lostCoverage = tupleOverflow[tupleOverflowOffset] != 0u || indexedOverflow[indexedOverflowOffset] != 0u;
candidateOverflow[candidateOverflowOffset] = u32(lostCoverage);
coverageComplete[coverageCompleteOffset] = u32(affineValid[affineValidOffset] != 0u && !lostCoverage);
`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-areas`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          {name: 'modes', view: layout.rowModes, type: 'u32', access: 'read'},
          {name: 'coverageComplete', view: coverageComplete, type: 'u32', access: 'read'},
          {name: 'zonalStatus', view: zonalStatus, type: 'u32', access: 'read'},
          {
            name: 'unresolvedCount',
            view: status.unresolvedCount,
            type: 'atomic<u32>',
            access: 'read_write'
          },
          {name: 'covered', view: zonalCoveredArea, type: 'f32', access: 'read'},
          {name: 'observed', view: zonalValidArea, type: 'f32', access: 'read'},
          {name: 'coveredOut', view: output.coveredArea, type: 'f32', access: 'read_write'},
          {name: 'observedOut', view: output.validArea, type: 'f32', access: 'read_write'}
        ],
        declarations: `${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}`,
        body: /* wgsl */ `
coveredOut[coveredOutOffset + index] = getNaN();
observedOut[observedOutOffset + index] = getNaN();
let mode = modes[modesOffset + index];
if (mode == ${outside}u) {
  coveredOut[coveredOutOffset + index] = 0.0;
  observedOut[observedOutOffset + index] = 0.0;
  return;
}
if (coverageComplete[coverageCompleteOffset] == 0u) { return; }
if (mode == ${unresolved}u) { atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u); }
if (mode == ${polygon}u) {
  let coveredArea = covered[coveredOffset + index];
  let validArea = observed[observedOffset + index];
  let usableAreas = isFiniteValue(coveredArea) && isFiniteValue(validArea);
  if (!usableAreas || (zonalStatus[zonalStatusOffset + index] & ${ZONAL_UNRESOLVED_MASK}u) != 0u) {
    atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u);
  }
  coveredOut[coveredOutOffset + index] = select(getNaN(), coveredArea, usableAreas);
  observedOut[observedOutOffset + index] = select(getNaN(), validArea, usableAreas);
}
`
      })
    ];

    const sampledValues = centerSampling
      ? scratch('center-samples', 'float32', rowCount)
      : undefined;
    if (centerSampling && sampledValues) {
      const source = getRasterBufferBandNodes(
        graph,
        `${id}-internal-center-band`,
        props.input,
        props.grid,
        true
      );
      const {width, height, pixelInterpretation} = props.grid;
      const pointPixels = pixelInterpretation === 'point';
      const edgeOffset = pointPixels ? '0.5' : '0.0';
      nodes.push(
        ...source.nodes,
        createWGSLKernelNode(graph, {
          id: `${id}-sample-centers`,
          operation: OPERATION,
          invocationCount: rowCount,
          bindings: [
            {name: 'modes', view: layout.rowModes, type: 'u32', access: 'read'},
            {name: 'positions', view: centerSampling.positions, type: 'f32', access: 'read'},
            {name: 'settings', view: props.parameters, type: 'f32', access: 'read'},
            {name: 'bandValues', view: source.band.storage.values, type: 'f32', access: 'read'},
            {name: 'bandValidity', view: source.band.validity!, type: 'u32', access: 'read'},
            {name: 'samples', view: sampledValues, type: 'f32', access: 'read_write'}
          ],
          declarations: `${GET_NAN_WGSL}\n${EXCHANGE_CENTER_COORDINATES_WGSL}`,
          body: /* wgsl */ `
samples[samplesOffset + index] = getNaN();
if (modes[modesOffset + index] != ${sampleCenter}u) { return; }
let pixel = centerPixelCoordinates(index);
if (!finitePoint(pixel) || any(pixel < vec2f(-${edgeOffset})) ||
    any(pixel >= vec2f(${width}.0, ${height}.0) - vec2f(${edgeOffset}))) { return; }
let lower = floor(pixel);
${
  pointPixels
    ? `
// Comparing with the half-integer edge avoids rounding a neighbor across it in pixel + 0.5.
let coordinate = vec2u(lower + select(vec2f(0.0), vec2f(1.0), pixel >= lower + vec2f(0.5)));`
    : 'let coordinate = vec2u(lower);'
}
let pixelRow = coordinate.x + coordinate.y * ${width}u;
if (bandValidity[bandValidityOffset + pixelRow] != 0u) {
  samples[samplesOffset + index] = bandValues[bandValuesOffset + pixelRow];
}
`
        })
      );
    }

    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-mean`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          {name: 'modes', view: layout.rowModes, type: 'u32', access: 'read'},
          {name: 'coverageComplete', view: coverageComplete, type: 'u32', access: 'read'},
          {name: 'zonalMean', view: zonalMean, type: 'f32', access: 'read'},
          {name: 'validArea', view: output.validArea, type: 'f32', access: 'read'},
          {name: 'meanOut', view: output.mean, type: 'f32', access: 'read_write'},
          {name: 'validityOut', view: output.validity, type: 'u32', access: 'read_write'},
          ...(sampledValues
            ? [
                {
                  name: 'samples',
                  view: sampledValues,
                  type: 'f32' as const,
                  access: 'read' as const
                }
              ]
            : [])
        ],
        declarations: `${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}`,
        body: /* wgsl */ `
let mode = modes[modesOffset + index];
var value = getNaN();
if (mode == ${polygon}u && coverageComplete[coverageCompleteOffset] != 0u && validArea[validAreaOffset + index] > 0.0) {
  value = zonalMean[zonalMeanOffset + index];
}
${sampledValues ? `if (mode == ${sampleCenter}u) { value = samples[samplesOffset + index]; }` : ''}
let usable = isFiniteValue(value);
meanOut[meanOutOffset + index] = select(getNaN(), value, usable);
validityOut[validityOutOffset + index] = u32(usable);
`
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-complete`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'coverageComplete', view: coverageComplete, type: 'u32', access: 'read'},
          {name: 'unresolvedCount', view: status.unresolvedCount, type: 'u32', access: 'read'},
          {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'}
        ],
        body: /* wgsl */ `
complete[completeOffset] = u32(coverageComplete[coverageCompleteOffset] != 0u &&
  unresolvedCount[unresolvedCountOffset] == 0u);
`
      })
    );
    return nodes;
  }
}
