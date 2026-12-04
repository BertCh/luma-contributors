// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../analysis-core/kernels/construction-snapshot';
import {
  FRACTIONAL_DISTRIBUTION_ZONE_STATUS_MASKS,
  getRasterFractionalDistributionZoneStatusEntries,
  snapshotRasterFractionalDistributionOutput,
  snapshotRasterFractionalDistributionCoverage,
  type RasterFractionalZonalDistributionZoneStatus
} from './raster-zonal-statistics/raster-fractional-distribution-options';
import {RASTER_WEIGHT_PAIRS_WGSL} from './raster-zonal-statistics/raster-zonal-weight-denominators';
import {RASTER_FRACTIONAL_FIRST_MOMENT_WGSL} from './raster-zonal-statistics/raster-fractional-first-moment-wgsl';
import {snapshotRasterGrid} from './raster-grid/raster-construction-snapshot';
import {
  createTransientView,
  getViewBindingRange,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  getGraphOutputViews,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateSinglePackedView,
  validateRequirement,
  validateViewLength
} from '../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../analysis-core/kernels/wgsl-common';
import {createStableLexicographicIndexSortNodes} from '../analysis-core/kernels/stable-lexicographic-index-sort';
import {createSortedSegmentOffsetsNode} from '../analysis-core/kernels/sorted-segment-offsets';
import {validateGraphChunkBindingRanges} from '../analysis-core/kernels/graph-chunk-dispatch';
import {
  getRasterBandViews,
  snapshotRasterBand,
  validateRasterTextureBand,
  validateRasterBandBelongsToGraph,
  getRasterBufferBandNodes,
  validateRasterGridAxisAligned,
  validateRasterParameters
} from './raster-band-utils';
import {
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../analysis-core/contracts/raster-grid';
import {
  getRasterRowAreaScaleWGSL,
  getRasterEffectiveAxisAlignmentWGSL
} from './raster-grid/raster-cell-area-scale';
import {validateRasterExpansionGraph} from './raster-expansion-utils';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterFractionalCoverageProps} from './gpu-raster-fractional-coverage';
import {
  validateRasterFractionalBindingByteLength,
  validateRasterFractionalWritableViews
} from './fractional-coverage/raster-fractional-tile-kernel';

/**
 * Slot of the affine determinant in the georeference view of `GPURasterFractionalCoverage`
 * (`[originX, originY, a, b, d, e, determinant, padding]`). Word 7 is ignored; the version-2
 * extension appends [2, absolute Y offset] in words 8/9. Ground modes additionally read row placement
 * and both cross-axis terms to reject unsupported per-frame ground-area calculations.
 */
const GEOREFERENCE_DETERMINANT_SLOT = 6;

/** Exact bounded tuple processing; larger domains require explicit partition preparation. */
export const GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_MAXIMUM_TUPLES = 65536;
/** Maximum dynamic quantile probabilities in one invocation. */
export const GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_MAXIMUM_QUANTILES = 32;

/** Per-zone status bits; singleton zones can have valid population results and bit 8 set. */
export const GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_STATUS = {
  /** Missing coverage evidence or an unsupported effective ground-area frame. */
  INCOMPLETE_COVERAGE: FRACTIONAL_DISTRIBUTION_ZONE_STATUS_MASKS.incompleteCoverage,
  INVALID_TUPLE: FRACTIONAL_DISTRIBUTION_ZONE_STATUS_MASKS.invalidInput,
  NO_VALID_SUPPORT: FRACTIONAL_DISTRIBUTION_ZONE_STATUS_MASKS.noValidSupport,
  INSUFFICIENT_SAMPLE_SUPPORT: FRACTIONAL_DISTRIBUTION_ZONE_STATUS_MASKS.insufficientSampleSupport,
  /** Nonfinite arithmetic or a variance residual lost at the float32 precision limit. */
  NON_FINITE_RESULT: FRACTIONAL_DISTRIBUTION_ZONE_STATUS_MASKS.nonFiniteResult
} as const;

export type GPURasterFractionalZonalDistributionOutput = {
  mean: GraphDataView<'float32'>;
  /** Weighted population variance, M2 / W, where W is the sum of valid weights. */
  populationVariance: GraphDataView<'float32'>;
  /** Reliability-weighted sample variance, M2 / (W - W2 / W). */
  sampleVariance: GraphDataView<'float32'>;
  /** Kish support W * W / W2; each distinct source cell is one observation. */
  effectiveSampleSizes: GraphDataView<'float32'>;
  weightSum: GraphDataView<'float32'>;
  squaredWeightSum: GraphDataView<'float32'>;
  coveredArea: GraphDataView<'float32'>;
  validArea: GraphDataView<'float32'>;
  /** Zone-major rows: zone * probabilities.length + probability index. */
  quantiles: GraphDataView<'float32'>;
  /** Same shape as quantiles; invalid probabilities produce NaN and 0 here. */
  quantileValidity: GraphDataView<'uint32'>;
  /** Valid mean/population variance/quantiles; sample variance also requires status bit 8 clear. */
  validity: GraphDataView<'uint32'>;
  /** Per-zone bit mask, rewritten on every encoding. */
  status: GraphDataView<'uint32'>;
  /** Optional unpacked diagnostics, each with exactly zoneCount rows, rewritten on every encoding. */
  zoneStatus?: RasterFractionalZonalDistributionZoneStatus;
};

export type GPURasterFractionalZonalDistributionProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: GPURasterBand;
  zoneCount: number;
  /** Independent nonnegative per-cell reliability weights; default one. */
  observationWeights?: GraphDataView<'float32'>;
  /** Positive per-cell areas in caller-declared units (area outputs retain those units); default planar affine determinant. */
  cellAreas?: GraphDataView<'float32'>;
  /**
   * The per-frame georeference view given to `GPURasterFractionalCoverage` (layout of
   * `getGPURasterFractionalCoverageParameterValues`). Without `cellAreas`, the cell area is read
   * from it on every encoding as `abs(determinant)`. Legacy word 7 is ignored padding. The
   * ten-word version-2 packet (word 8 = 2, word 9 = absolute Y offset) restores absolute row
   * latitude after rebasing; reuse the same packet for clipping and area. The area outputs follow a repacked
   * georeference. When both are omitted the cell area is `abs(det(grid.affine))` fixed at compile
   * time: pass one of them whenever the coverage `parameters` are rewritten for another cell size.
   */
  parameters?: GraphDataView<'float32'>;
  /**
   * What the affine's units are, for the default cell area. Default `'uniform'`: planar coordinate
   * units squared, as before. `'geographic'` (degrees) and `'web-mercator'` (EPSG:3857 meters)
   * multiply the cell area by the grid-derived WGS84 midpoint ground-area scale (the product of local ground scales
   * at the row midpoint, rather than integrated geodesic cell area), so areas are ground square meters. They need
   * an axis-aligned grid and cannot be combined with `cellAreas`, which already declares areas.
   * Compile-time mode. The row edges come from `parameters` (origin y and row step y, slots 1 and
   * 5, plus word 9 when word 8 is 2, with `grid.height` and `pixelInterpretation` compile-time) on every encoding when it is
   * given, so the ground scale follows a repacked georeference together with the cell area. Without
   * `parameters` they are baked from `grid.affine`, like the planar cell area.
   */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Exact distinct-value interpolation (default), or the left-continuous inverse weighted CDF. */
  quantileMethod?: 'exactextract' | 'inverse-cdf';
  /** Unique (zone, cell) tuples, as produced by GPURasterFractionalCoverage. */
  coverage: GPURasterFractionalCoverageProps['output'];
  /** Per-frame probabilities in [0, 1], including endpoints; 1 to 32 rows. */
  probabilities: GraphDataView<'float32'>;
  output: GPURasterFractionalZonalDistributionOutput;
};

/** Largest zone count; bounds the per-zone serial scans and the zone-major quantile result. */
const MAXIMUM_ZONES = 65536;

const OPERATION = 'GPURasterFractionalZonalDistribution';
const RECORD_WORDS = 7;
const SUMMARY_WORDS = 12;
const MOMENT_STRIPE_COUNT = 256;
/** Ten base kernels, including the segment offsets and three legacy publication kernels. */
const BASE_COMMAND_NODE_COUNT = 10;
/** Published texture gather or radius-zero buffer canonicalization. */
const BAND_COMMAND_NODE_ALLOWANCE = 1;
/** Each of the three full-width keys uses a gather and a published packed sort, including its scans. */
const SORT_COMMAND_NODE_ALLOWANCE = 3 * (1 + 128);
/** The published automatic sort uses local bitonic sorting through 256 rows, radix above it. */
const LOCAL_SORT_MAXIMUM_TUPLES = 256;
const NUMBER_SOURCE = `${IS_FINITE_VALUE_WGSL}
fn missingValue(seed: u32) -> f32 { return bitcast<f32>(0x7fc00000u | (seed & 0u)); }`;

/**
 * Coverage times observation-weight distribution of calibrated finite raster values. Quantiles follow the
 * exactextract 0.3.0 distinct-value histogram interpolation convention. Coverage times observation weights are
 * reliability weights for sample variance, and are never frequency-replicated observations.
 * All tuples are sorted on the GPU; no CPU fallback, readback, or implicit tile merge occurs.
 * Duplicate source cells in a zone are rejected rather than double-counting effective support.
 */
export class GPURasterFractionalZonalDistribution implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPURasterFractionalZonalDistributionProps;
  /** Upper bound including the published primitives and each requested diagnostic. */
  readonly estimatedCommandNodeCount: number;

  constructor(inputProps: GPURasterFractionalZonalDistributionProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'input',
      'zoneCount',
      'observationWeights',
      'cellAreas',
      'parameters',
      'cellSizeMode',
      'quantileMethod',
      'coverage',
      'probabilities',
      'output'
    ]);
    this.id = captured.id ?? 'raster-fractional-zonal-distribution';
    const props = Object.freeze({
      ...captured,
      grid: snapshotRasterGrid(captured.grid),
      input: snapshotRasterBand(captured.input),
      output: snapshotRasterFractionalDistributionOutput(this.id, captured.output),
      coverage: snapshotRasterFractionalDistributionCoverage(captured.coverage)
    });
    this.props = props;
    validateRasterTextureBand(this.id, props.input, props.grid);
    validateFiniteNumber(this.id, 'input.scale', props.input.scale ?? 1);
    validateFiniteNumber(this.id, 'input.offset', props.input.offset ?? 0);
    new GPURaster({id: `${this.id} input`, metadata: props.grid, bands: [props.input]});
    if (props.input.storage.kind === 'buffer') {
      validateSinglePackedView(
        props.input.storage.values,
        [props.input.format],
        `${this.id} input.storage.values`
      );
    }
    if (props.input.validity) {
      validateSinglePackedView(props.input.validity, ['uint32'], `${this.id} input.validity`);
    }
    for (const [name, view] of Object.entries({
      observationWeights: props.observationWeights,
      cellAreas: props.cellAreas
    })) {
      if (view) validateSinglePackedView(view, ['float32'], `${this.id} ${name}`);
    }
    const {zoneStatus, ...packedOutput} = props.output;
    const statusEntries = getRasterFractionalDistributionZoneStatusEntries(zoneStatus);
    this.estimatedCommandNodeCount =
      BASE_COMMAND_NODE_COUNT +
      BAND_COMMAND_NODE_ALLOWANCE +
      SORT_COMMAND_NODE_ALLOWANCE +
      Number(Boolean(props.observationWeights || props.cellAreas)) +
      statusEntries.length;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
    for (const [field, view] of statusEntries) {
      const path = `output.zoneStatus.${field}`;
      validateSinglePackedView(view, ['uint32'], `${this.id} ${path}`);
      validateViewLength(this.id, path, view, props.zoneCount);
    }
    const writable = {
      ...packedOutput,
      ...Object.fromEntries(statusEntries.map(([field, view]) => [`zoneStatus.${field}`, view]))
    };
    validateRasterFractionalWritableViews(this.id, writable, getInputViews(props), [
      [props.output.quantiles, props.output.quantileValidity, props.probabilities],
      [
        props.output.mean,
        props.output.populationVariance,
        props.output.sampleVariance,
        props.output.effectiveSampleSizes
      ],
      [
        props.output.weightSum,
        props.output.squaredWeightSum,
        props.output.coveredArea,
        props.output.validArea
      ],
      [props.output.validity, props.output.status]
    ]);
    for (const [name, view] of Object.entries(packedOutput)) {
      validateSinglePackedView(
        view,
        name === 'status' || name === 'validity' || name === 'quantileValidity'
          ? ['uint32']
          : ['float32'],
        `${this.id} output.${name}`
      );
    }
    for (const [name, view] of Object.entries(props.coverage)) {
      if (name !== 'status') {
        validateSinglePackedView(
          view as GraphDataView,
          name === 'fractions' ? ['float32'] : ['uint32'],
          `${this.id} coverage.${name}`
        );
      }
    }
    for (const [name, view] of Object.entries(props.coverage.status)) {
      if (name === 'candidateOverflow' && view === undefined) continue;
      validateSinglePackedView(view!, ['uint32'], `${this.id} coverage.status.${name}`);
    }
    validateSinglePackedView(props.probabilities, ['float32'], `${this.id} probabilities`);
    for (const [name, view] of Object.entries({
      observationWeights: props.observationWeights,
      cellAreas: props.cellAreas
    })) {
      validateRequirement(
        this.id,
        !view ||
          (view.format === 'float32' && view.length === props.grid.width * props.grid.height),
        `${name} must be a float32 view with one entry per grid cell`
      );
    }
    validateRequirement(
      this.id,
      props.quantileMethod === undefined ||
        ['exactextract', 'inverse-cdf'].includes(props.quantileMethod),
      "quantileMethod must be 'exactextract' or 'inverse-cdf'"
    );
    const capacity = props.coverage.zoneIds.length;
    validateCapacity(this.id, 'zoneCount', props.zoneCount, 0, MAXIMUM_ZONES);
    validateCapacity(
      this.id,
      'coverage.zoneIds length',
      capacity,
      1,
      GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_MAXIMUM_TUPLES
    );
    validateCapacity(
      this.id,
      'probabilities length',
      props.probabilities.length,
      1,
      GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_MAXIMUM_QUANTILES
    );
    validateRequirement(
      this.id,
      props.coverage.cellIds.length === capacity && props.coverage.fractions.length === capacity,
      'coverage.cellIds and coverage.fractions must match the length of coverage.zoneIds'
    );
    validateRequirement(
      this.id,
      props.coverage.zoneValidity.length === props.zoneCount,
      'coverage.zoneValidity must hold zoneCount entries'
    );
    for (const [name, view] of Object.entries(props.coverage.status)) {
      if (!view) continue;
      validateRequirement(
        this.id,
        view.length >= 1,
        `coverage.status.${name} must hold at least one entry`
      );
    }
    for (const [name, view] of Object.entries(packedOutput)) {
      const expectedLength =
        name === 'quantiles' || name === 'quantileValidity'
          ? props.zoneCount * props.probabilities.length
          : props.zoneCount;
      validateRequirement(
        this.id,
        view.length === expectedLength,
        `output.${name} must hold ${expectedLength} entries`
      );
    }
    if (props.parameters) {
      validateRasterParameters(this.id, props.parameters, GEOREFERENCE_DETERMINANT_SLOT + 1);
    }
    validateRasterCellSizeMode(this.id, props.cellSizeMode);
    validateRasterGridAxisAligned(this.id, props.grid, props.cellSizeMode);
    validateRequirement(
      this.id,
      !props.cellAreas || (props.cellSizeMode ?? 'uniform') === 'uniform',
      'cellSizeMode must be uniform when cellAreas is given (cellAreas already declares the areas)'
    );
    const determinant =
      props.grid.affine[0] * props.grid.affine[4] - props.grid.affine[1] * props.grid.affine[3];
    // Area support requires an invertible finite planar affine transform.
    validateRequirement(
      this.id,
      Number.isFinite(Math.fround(Math.abs(determinant) * capacity)) &&
        Math.fround(Math.abs(determinant)) > 0,
      'grid.affine must have a finite nonzero determinant whose total area fits float32'
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateRasterBandBelongsToGraph(id, graph, props.input, []);
    const {coverage, output, zoneCount, probabilities} = props;
    const {zoneStatus, ...packedOutput} = output;
    const statusEntries = getRasterFractionalDistributionZoneStatusEntries(zoneStatus);
    const boundViews = [
      ...getInputViews(props),
      ...Object.values(packedOutput),
      ...statusEntries.map(([, view]) => view)
    ];
    const capacity = coverage.zoneIds.length;
    const cellCount = props.grid.width * props.grid.height;
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(boundViews.map((view, index) => [`view.${index}`, view]))
    );
    // Slot 6 of the coverage georeference is the affine determinant; read per frame when supplied.
    const cellArea = props.parameters
      ? `abs(georeference[georeferenceOffset + ${GEOREFERENCE_DETERMINANT_SLOT}u])`
      : String(
          Math.abs(
            props.grid.affine[0] * props.grid.affine[4] -
              props.grid.affine[1] * props.grid.affine[3]
          )
        );
    const cellSizeMode = props.cellSizeMode ?? 'uniform';
    const areaScaleWGSL =
      cellSizeMode === 'uniform'
        ? ''
        : getRasterRowAreaScaleWGSL(
            props.grid,
            cellSizeMode,
            props.parameters ? 'georeference' : undefined
          );
    const recordArea =
      cellSizeMode === 'uniform'
        ? `f32(${cellArea})`
        : `f32(${cellArea}) * select(1.0, getRowAreaScale(cell / ${props.grid.width}u), cell < ${cellCount}u)`;
    validateRasterExpansionGraph(id, graph, boundViews);
    // Include the alignment prefix of caller subviews and every derived allocation before
    // canonicalizing the band or declaring sort scratch, so failure leaves the graph unchanged.
    for (const view of boundViews) {
      validateRasterFractionalBindingByteLength(
        graph.device,
        id,
        view.buffer.id,
        getViewBindingRange(view).size,
        'reduce the packed input or output size',
        view.buffer.byteLength
      );
    }
    for (const [name, bytes] of [
      ['canonical raster band', cellCount * 4],
      ['records', capacity * RECORD_WORDS * 4],
      ['tuple columns', capacity * 4],
      [
        'sort scratch',
        (capacity <= LOCAL_SORT_MAXIMUM_TUPLES ? 2 ** Math.ceil(Math.log2(capacity)) : capacity) * 4
      ],
      ['segment offsets', (zoneCount + 1) * 4],
      ['summary', zoneCount * SUMMARY_WORDS * 4],
      ['control', 3 * 4]
    ] as const) {
      validateRasterFractionalBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce tuple capacity, zoneCount or grid dimensions'
      );
    }
    const band = getRasterBufferBandNodes(graph, id, props.input, props.grid, true);
    const records = createTransientView(graph, `${id}-records`, 'uint32', capacity * RECORD_WORDS);
    const control = createTransientView(graph, `${id}-control`, 'uint32', 3);
    const centeredValues = createTransientView(graph, `${id}-centered-values`, 'float32', capacity);
    const indices = createTransientView(graph, `${id}-indices`, 'uint32', capacity);
    const zoneKeys = createTransientView(graph, `${id}-zone-keys`, 'uint32', capacity);
    const valueKeys = createTransientView(graph, `${id}-value-keys`, 'uint32', capacity);
    const cellKeys = createTransientView(graph, `${id}-cell-keys`, 'uint32', capacity);
    const offsets = createTransientView(graph, `${id}-offsets`, 'uint32', zoneCount + 1);
    const summary = createTransientView(
      graph,
      `${id}-summary`,
      'float32',
      zoneCount * SUMMARY_WORDS
    );
    const sorted = createStableLexicographicIndexSortNodes(graph, {
      id: `${id}-sort`,
      operation: OPERATION,
      indices,
      keys: [{view: zoneKeys}, {view: valueKeys}, {view: cellKeys}]
    });
    const nodes: GPUCommandNode<Parameters>[] = [
      ...band.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-reset`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'count', view: coverage.status.count, type: 'u32', access: 'read'},
          {name: 'required', view: coverage.status.requiredCount, type: 'u32', access: 'read'},
          {name: 'overflow', view: coverage.status.overflow, type: 'u32', access: 'read'},
          ...(coverage.status.candidateOverflow
            ? [
                {
                  name: 'candidateOverflow',
                  view: coverage.status.candidateOverflow,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          ...(cellSizeMode !== 'uniform' && props.parameters
            ? [
                {
                  name: 'georeference',
                  view: props.parameters,
                  type: 'f32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          {name: 'control', view: control, type: 'u32', access: 'read_write'}
        ],
        body: `let countValue = count[countOffset];
  control[controlOffset] = min(countValue, ${capacity}u);
  control[controlOffset + 1u] = u32(countValue <= ${capacity}u && required[requiredOffset] == countValue && overflow[overflowOffset] == 0u ${coverage.status.candidateOverflow ? '&&candidateOverflow[candidateOverflowOffset]==0u' : ''} && (${getRasterEffectiveAxisAlignmentWGSL(props.grid, cellSizeMode, props.parameters ? 'georeference' : undefined)}));
  control[controlOffset + 2u] = 0u;`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-gather`,
        operation: OPERATION,
        invocationCount: capacity,
        bindings: [
          {name: 'values', view: band.band.storage.values, type: 'f32', access: 'read'},
          {name: 'validity', view: band.band.validity!, type: 'u32', access: 'read'},
          {name: 'zoneIds', view: coverage.zoneIds, type: 'u32', access: 'read'},
          {name: 'cellIds', view: coverage.cellIds, type: 'u32', access: 'read'},
          {name: 'fractions', view: coverage.fractions, type: 'f32', access: 'read'},
          {name: 'control', view: control, type: 'atomic<u32>', access: 'read_write'},
          {name: 'records', view: records, type: 'u32', access: 'read_write'},
          ...(props.parameters
            ? [
                {
                  name: 'georeference',
                  view: props.parameters,
                  type: 'f32' as const,
                  access: 'read' as const
                }
              ]
            : [])
        ],
        declarations: `${NUMBER_SOURCE}${areaScaleWGSL}`,
        body: `let base = recordsOffset + index * ${RECORD_WORDS}u;
  var zone = ${zoneCount}u; var cell = 0xffffffffu; var value = missingValue(index); var fraction = 0.0; var flags = 0u;
  if (index < atomicLoad(&control[controlOffset])) {
    zone = zoneIds[zoneIdsOffset + index]; cell = cellIds[cellIdsOffset + index]; fraction = fractions[fractionsOffset + index];
    if (zone >= ${zoneCount}u) { atomicStore(&control[controlOffset + 2u], 1u); zone = ${zoneCount}u; }
    if (cell < ${cellCount}u && validity[validityOffset + cell] != 0u) { value = values[valuesOffset + cell]; }
    if (cell >= ${cellCount}u || !isFiniteValue(fraction) || fraction < 0.0 || fraction > 1.0) { flags = 2u; }
    else if (isFiniteValue(value) && fraction > 0.0) { flags = 1u; }
  }
  records[base] = zone; records[base + 1u] = cell;
  records[base + 2u] = select(bitcast<u32>(value), 0u, value == 0.0);
  records[base + 3u] = bitcast<u32>(fraction); records[base + 4u] = flags;
  records[base + 5u] = bitcast<u32>(fraction); records[base + 6u] = bitcast<u32>(${recordArea});`
      }),
      ...(props.observationWeights || props.cellAreas
        ? [
            createWGSLKernelNode<Parameters>(graph, {
              id: `${id}-observation-support`,
              operation: OPERATION,
              invocationCount: capacity,
              bindings: [
                {name: 'records', view: records, type: 'u32', access: 'read_write'},
                ...(props.observationWeights
                  ? [
                      {
                        name: 'observationWeights',
                        view: props.observationWeights,
                        type: 'f32' as const,
                        access: 'read' as const
                      }
                    ]
                  : []),
                ...(props.cellAreas
                  ? [
                      {
                        name: 'cellAreas',
                        view: props.cellAreas,
                        type: 'f32' as const,
                        access: 'read' as const
                      }
                    ]
                  : [])
              ],
              declarations: NUMBER_SOURCE,
              body: `let base = recordsOffset + index * ${RECORD_WORDS}u; let cell = records[base + 1u];
if (cell >= ${cellCount}u) { return; }
let observationWeight = ${props.observationWeights ? 'observationWeights[observationWeightsOffset + cell]' : '1.0'};
let area: f32 = ${props.cellAreas ? 'cellAreas[cellAreasOffset + cell]' : props.parameters || cellSizeMode !== 'uniform' ? 'bitcast<f32>(records[base + 6u])' : cellArea};
let weight = bitcast<f32>(records[base + 3u]) * observationWeight;
if (!isFiniteValue(observationWeight) || observationWeight < 0.0 || !isFiniteValue(weight) || !isFiniteValue(area) || area <= 0.0) { records[base + 4u] = 2u; }
records[base + 5u] = bitcast<u32>(weight); records[base + 6u] = bitcast<u32>(area);`
            })
          ]
        : []),
      createWGSLKernelNode(graph, {
        id: `${id}-keys`,
        operation: OPERATION,
        invocationCount: capacity,
        bindings: [
          {name: 'records', view: records, type: 'u32', access: 'read'},
          {name: 'indices', view: indices, type: 'u32', access: 'read_write'},
          {name: 'zoneKeys', view: zoneKeys, type: 'u32', access: 'read_write'},
          {name: 'valueKeys', view: valueKeys, type: 'u32', access: 'read_write'},
          {name: 'cellKeys', view: cellKeys, type: 'u32', access: 'read_write'}
        ],
        body: `let base = recordsOffset + index * ${RECORD_WORDS}u; let bits = records[base + 2u];
  indices[indicesOffset + index] = index; zoneKeys[zoneKeysOffset + index] = records[base];
  valueKeys[valueKeysOffset + index] = select(0xffffffffu, select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u), (bits & 0x7f800000u) != 0x7f800000u);
  cellKeys[cellKeysOffset + index] = records[base + 1u];`
      }),
      ...sorted.nodes,
      createSortedSegmentOffsetsNode(graph, {
        id: `${id}-offsets`,
        operation: OPERATION,
        segmentCount: zoneCount,
        sortedKeys: sorted.sortedPrimaryKeys,
        segmentOffsets: offsets
      }),
      // Materialize centered values across a dispatch boundary. A backend may reassociate
      // (value - anchor) - centeredMean into value - (anchor + centeredMean) inside one
      // kernel, losing the small mean offset when the common baseline is large.
      createWGSLKernelNode(graph, {
        id: `${id}-center`,
        operation: OPERATION,
        invocationCount: zoneCount,
        bindings: [
          {name: 'records', view: records, type: 'u32', access: 'read'},
          {name: 'indices', view: sorted.sortedIndices, type: 'u32', access: 'read'},
          {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
          {name: 'centeredValues', view: centeredValues, type: 'f32', access: 'read_write'}
        ],
        body: `let start = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u];
  var anchor = 0.0; var hasAnchor = false;
  for (var cursor = start; cursor < end; cursor++) {
    let originalIndex = indices[indicesOffset + cursor];
    let base = recordsOffset + originalIndex * ${RECORD_WORDS}u;
    var centered = 0.0;
    if (records[base + 4u] == 1u && bitcast<f32>(records[base + 5u]) > 0.0) {
      let value = bitcast<f32>(records[base + 2u]);
      if (!hasAnchor) { anchor = value; hasAnchor = true; }
      centered = value - anchor;
    }
    centeredValues[centeredValuesOffset + originalIndex] = centered;
  }`
      }),
      // Stripe long zones across 256 partials, then reduce a fixed tree. This limits
      // float32 drift without relying on compensation expressions a backend may reassociate.
      createWGSLKernelNode(graph, {
        id: `${id}-moments`,
        operation: OPERATION,
        invocationCount: zoneCount,
        bindings: [
          {name: 'records', view: records, type: 'u32', access: 'read'},
          {name: 'indices', view: sorted.sortedIndices, type: 'u32', access: 'read'},
          {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
          {name: 'control', view: control, type: 'u32', access: 'read'},
          {name: 'zoneValidity', view: coverage.zoneValidity, type: 'u32', access: 'read'},
          {name: 'centeredValues', view: centeredValues, type: 'f32', access: 'read'},
          {name: 'summary', view: summary, type: 'u32', access: 'read_write'}
        ],
        declarations: `${NUMBER_SOURCE}${RASTER_WEIGHT_PAIRS_WGSL}${RASTER_FRACTIONAL_FIRST_MOMENT_WGSL}
struct MomentScale {
  fraction: f32,
  exponent: i32,
}
fn getMomentScale(value: f32) -> MomentScale {
  let bits = bitcast<u32>(value) & 0x7fffffffu;
  let biasedExponent = bits >> 23u;
  let significand = bits & 0x007fffffu;
  if (biasedExponent != 0u) {
    return MomentScale(bitcast<f32>(significand | 0x3f800000u), i32(biasedExponent) - 127i);
  }
  if (significand == 0u) { return MomentScale(0.0, -512i); }
  let shift = countLeadingZeros(significand) - 8u;
  let normalized = (significand << shift) & 0x007fffffu;
  return MomentScale(bitcast<f32>(normalized | 0x3f800000u), -126i - i32(shift));
}
fn getWeightedSquare(weight: f32, difference: f32) -> MomentScale {
  if (!isFiniteValue(difference)) { return MomentScale(abs(difference), 0i); }
  let differenceParts = getMomentScale(difference);
  if (differenceParts.fraction == 0.0) { return differenceParts; }
  let weightParts = getMomentScale(weight);
  let fraction = weightParts.fraction * differenceParts.fraction * differenceParts.fraction;
  let exponent = weightParts.exponent + differenceParts.exponent + differenceParts.exponent;
  return MomentScale(fraction, exponent);
}
struct FractionalFirstMoment {
  meanWord: u32,
  centeredMean: f32,
}
fn reduceExactFirstMoment(start: u32, end: u32, anchor: f32) -> FractionalFirstMoment {
  var positive: FractionalMomentWords;
  var negative: FractionalMomentWords;
  var denominator: FractionalMomentWords;
  // Same sorted zone segment and accepted records as the ordinary moments walk, bounded
  // by GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_MAXIMUM_TUPLES.
  for (var cursor = start; cursor < end; cursor++) {
    let originalIndex = indices[indicesOffset + cursor];
    let record = recordsOffset + originalIndex * ${RECORD_WORDS}u;
    let weightBits = records[record + 5u];
    if (records[record + 4u] != 1u || bitcast<f32>(weightBits) <= 0.0) { continue; }
    let weightExponent = weightBits >> 23u;
    let weightSignificand = fractionalMomentSignificand(weightBits, weightExponent);
    let weightShift = max(1u, weightExponent) - 1u;
    addFractionalMomentWords(&denominator, vec2<u32>(0u, weightSignificand), weightShift);
    let valueBits = records[record + 2u];
    let valueExponent = (valueBits & 0x7fffffffu) >> 23u;
    let valueSignificand = fractionalMomentSignificand(valueBits, valueExponent);
    if (valueSignificand == 0u) { continue; }
    let product = multiplyUint32Wide(valueSignificand, weightSignificand);
    let shift = (max(1u, valueExponent) - 1u) + weightShift;
    if ((valueBits & 0x80000000u) == 0u) {
      addFractionalMomentWords(&positive, product, shift);
    } else {
      addFractionalMomentWords(&negative, product, shift);
    }
  }
  let meanWord = roundSignedFractionalFirstMoment(&positive, &negative, &denominator);
  let anchorBits = bitcast<u32>(anchor);
  if ((anchorBits & 0x7fffffffu) == 0u) { return FractionalFirstMoment(meanWord, bitcast<f32>(meanWord)); }
  // Recover mean - anchor before rounding. In a common-baseline zone this keeps a
  // fractional mean offset even when the mean itself rounds to one observed value.
  if ((anchorBits & 0x80000000u) == 0u) {
    addFractionalMomentAnchor(&negative, &denominator, anchorBits);
  } else {
    addFractionalMomentAnchor(&positive, &denominator, anchorBits);
  }
  let centeredMeanWord = roundSignedFractionalFirstMoment(&positive, &negative, &denominator);
  return FractionalFirstMoment(meanWord, bitcast<f32>(centeredMeanWord));
}
fn reduceScaledMoment(start: u32, end: u32, centeredMean: f32, mean: f32, useRecoveredMean: bool) -> MomentScale {
  var exponent = -512i; // Below the exponent of any three nonzero float32 factors.
  var partials: array<f32, ${MOMENT_STRIPE_COUNT}>;
  // Find a shared scale, then sum in the same stripes and tree as the ordinary reduction.
  for (var reductionPass = 0u; reductionPass < 2u; reductionPass++) {
    for (var cursor = start; cursor < end; cursor++) {
      let originalIndex = indices[indicesOffset + cursor];
      let record = recordsOffset + originalIndex * ${RECORD_WORDS}u;
      let observationWeight = bitcast<f32>(records[record + 5u]);
      if (records[record + 4u] != 1u || observationWeight <= 0.0) { continue; }
      var difference = centeredValues[centeredValuesOffset + originalIndex] - centeredMean;
      if (useRecoveredMean) { difference = bitcast<f32>(records[record + 2u]) - mean; }
      let term = getWeightedSquare(observationWeight, difference);
      if (!isFiniteValue(term.fraction)) { return term; }
      if (term.fraction == 0.0) { continue; }
      if (reductionPass == 0u) {
        exponent = max(exponent, term.exponent);
      } else {
        let exponentGap = term.exponent - exponent;
        // Even combined, terms this far below the largest cannot affect the reduced float32.
        if (exponentGap < -126i) { continue; }
        let scale = bitcast<f32>(u32(exponentGap + 127i) << 23u);
        partials[(cursor - start) % ${MOMENT_STRIPE_COUNT}u] += term.fraction * scale;
      }
    }
  }
  for (var stride = ${MOMENT_STRIPE_COUNT / 2}u; stride > 0u; stride /= 2u) {
    for (var partial = 0u; partial < stride; partial++) {
      partials[partial] += partials[partial + stride];
    }
  }
  return MomentScale(partials[0], exponent);
}
fn divideScaledMoment(moment: MomentScale, divisor: f32) -> f32 {
  if (moment.fraction == 0.0 || !isFiniteValue(moment.fraction)) { return moment.fraction; }
  let signBits = bitcast<u32>(moment.fraction) & 0x80000000u;
  let numerator = getMomentScale(moment.fraction);
  let denominator = getMomentScale(divisor);
  let exponent = moment.exponent + numerator.exponent - denominator.exponent;
  if (exponent < -150i) { return bitcast<f32>(signBits); }
  if (exponent < -126i || (exponent == -126i && numerator.fraction < denominator.fraction)) {
    // Divide in units of 2^-149. An integer remainder rounds ties to even without double
    // rounding the quotient or asking the device to perform subnormal arithmetic.
    let unitsExponent = exponent + 149i;
    let dividend = (bitcast<u32>(numerator.fraction) & 0x007fffffu) | 0x00800000u;
    let divisorBits = (bitcast<u32>(denominator.fraction) & 0x007fffffu) | 0x00800000u;
    let scaledDivisor = divisorBits << u32(max(0i, -unitsExponent));
    var quotient = dividend / scaledDivisor;
    var remainder = dividend % scaledDivisor;
    for (var bit = 0i; bit < unitsExponent; bit++) {
      quotient <<= 1u;
      remainder <<= 1u;
      if (remainder >= scaledDivisor) {
        quotient += 1u;
        remainder -= scaledDivisor;
      }
    }
    let twiceRemainder = 2u * remainder;
    let roundUp = twiceRemainder > scaledDivisor || (twiceRemainder == scaledDivisor && (quotient & 1u) != 0u);
    return bitcast<f32>(signBits | (quotient + select(0u, 1u, roundUp)));
  }
  let ratio = getMomentScale(numerator.fraction / denominator.fraction);
  let resultExponent = exponent + ratio.exponent;
  if (resultExponent > 127i) {
    var infinityBits = 0x7f800000u;
    return bitcast<f32>(signBits | infinityBits);
  }
  let significand = bitcast<u32>(ratio.fraction) & 0x007fffffu;
  return bitcast<f32>(signBits | significand | (u32(resultExponent + 127i) << 23u));
}`,
        body: `let start = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u];
  var status = select(1u, 0u, control[controlOffset + 1u] != 0u && zoneValidity[zoneValidityOffset + index] != 0u);
  if (control[controlOffset + 2u] != 0u) { status |= 2u; }
  var covered = 0.0; var validArea = 0.0; var weight = 0.0; var squaredWeight = 0.0; var centeredSum = 0.0; var centeredPartials: array<f32, ${MOMENT_STRIPE_COUNT}>; var supportPartials: array<vec4<f32>, ${MOMENT_STRIPE_COUNT}>; var anchor = 0.0;
  var firstMomentUnderflow = false;
  var centeringLostPrecision = false;
  var validCellCount = 0u; var uniqueCount = 0u; var previousValue = 0.0; var previousCell = 0xffffffffu;
  for (var cursor = start; cursor < end; cursor++) {
    let base = recordsOffset + indices[indicesOffset + cursor] * ${RECORD_WORDS}u;
    let cell = records[base + 1u]; let flags = records[base + 4u];
    if (flags == 2u || (cursor > start && cell == previousCell)) { status |= 2u; }
    previousCell = cell;
    if (flags == 2u) { continue; }
    let partial = (cursor - start) % ${MOMENT_STRIPE_COUNT}u;
    let fraction = bitcast<f32>(records[base + 3u]); let area = bitcast<f32>(records[base + 6u]); supportPartials[partial].x += fraction * area;
    if (flags != 1u) { continue; }
    supportPartials[partial].y += fraction * area;
    let observationWeight = bitcast<f32>(records[base + 5u]);
    if (observationWeight <= 0.0) { continue; }
    let value = bitcast<f32>(records[base + 2u]);
    if (uniqueCount == 0u) { anchor = value; }
    if (uniqueCount == 0u || value != previousValue) { uniqueCount++; }
    previousValue = value; validCellCount++; supportPartials[partial].z += observationWeight; supportPartials[partial].w += observationWeight * observationWeight;
    let centered = centeredValues[centeredValuesOffset + indices[indicesOffset + cursor]];
    centeredPartials[partial] += observationWeight * centered;
    if (centered + anchor != value) { centeringLostPrecision = true; }
    if ((bitcast<u32>(centered) & 0x7fffffffu) != 0u &&
        (bitcast<u32>(observationWeight * centered) & 0x7fffffffu) < 0x00800000u) {
      firstMomentUnderflow = true;
    }
  }
  for (var stride = ${MOMENT_STRIPE_COUNT / 2}u; stride > 0u; stride /= 2u) { for (var partial = 0u; partial < stride; partial++) { centeredPartials[partial] += centeredPartials[partial + stride]; supportPartials[partial] += supportPartials[partial + stride]; } }
  centeredSum = centeredPartials[0]; covered = supportPartials[0].x; validArea = supportPartials[0].y; weight = supportPartials[0].z; squaredWeight = supportPartials[0].w;
  var centeredMean = 0.0; var mean = missingValue(index); var populationVariance = missingValue(index); var sampleVariance = missingValue(index); var effectiveSupport = 0.0;
  if (weight > 0.0) { centeredMean = centeredSum / weight; mean = anchor + centeredMean; }
  var meanWord = bitcast<u32>(mean);
  var useRecoveredMean = false;
  var recoveredCenteredMean = false;
  // Nonnegative sums avoid cancellation within each stripe. Bound their rounding by the
  // longest stripe plus the tree depth, with four extra steps for centering, the product
  // and division. Four unit roundoffs per step cover both sums and their ratio near zero.
  let stripeLength = (end - start + ${MOMENT_STRIPE_COUNT - 1}u) / ${MOMENT_STRIPE_COUNT}u;
  let cancellationBound = f32(stripeLength + ${Math.log2(MOMENT_STRIPE_COUNT) + 4}u) * ${2 ** -22};
  let anchorCancellation = anchor != 0.0 && abs(mean) <= abs(anchor) * cancellationBound;
  if ((status & 3u) == 0u && isFiniteValue(weight) && weight > 0.0 && isFiniteValue(mean) &&
      (firstMomentUnderflow || anchorCancellation)) {
    let recoverCentered = firstMomentUnderflow && !anchorCancellation && anchor != 0.0;
    let recovered = reduceExactFirstMoment(start, end, select(0.0, anchor, recoverCentered));
    let exactMean = bitcast<f32>(recovered.meanWord);
    // A flushed weighted product can hide anchor cancellation in the ordinary estimate.
    // In that case subtract the recovered mean in the original coordinates so a rounded
    // centered mean cannot erase the dominant observation's residual.
    recoveredCenteredMean = recoverCentered && abs(exactMean) > abs(anchor) * cancellationBound;
    if (recoveredCenteredMean) {
      centeredMean = recovered.centeredMean;
    } else {
      useRecoveredMean = firstMomentUnderflow || centeringLostPrecision || recovered.meanWord != meanWord;
    }
    meanWord = recovered.meanWord;
    mean = exactMean;
  }
  var denominator = 0.0;
  if (weight > 0.0) { denominator = weight - squaredWeight / weight; }
  let usePairs = validCellCount >= 2u && needsWeightPairs(weight, squaredWeight, denominator);
  let weightSquare = weight * weight;
  let scaleEffectiveSupport = weight > 0.0 && isFiniteValue(weight) &&
    (!isFiniteValue(weightSquare) || bitcast<u32>(squaredWeight) < 0x00800000u);
  var momentPartials: array<f32, ${MOMENT_STRIPE_COUNT}>;
  var momentUnderflow = false;
  // Reuse the support scratch for pair weight/denominator and normalized squared weights.
  if (usePairs || scaleEffectiveSupport) {
    for (var partial = 0u; partial < ${MOMENT_STRIPE_COUNT}u; partial++) { supportPartials[partial] = vec4<f32>(0.0); }
  }
  for (var cursor = start; cursor < end; cursor++) {
    let base = recordsOffset + indices[indicesOffset + cursor] * ${RECORD_WORDS}u;
    let observationWeight = bitcast<f32>(records[base + 5u]);
    if (records[base + 4u] != 1u || observationWeight <= 0.0) { continue; }
    let value = bitcast<f32>(records[base + 2u]);
    var difference = centeredValues[centeredValuesOffset + indices[indicesOffset + cursor]] - centeredMean;
    if (useRecoveredMean) { difference = value - mean; }
    // An observation distinct from the rounded mean cannot have a zero exact residual.
    // Refuse this precision-limit case when the underflow path had to use anchored offsets.
    if (recoveredCenteredMean && difference == 0.0 && value != mean) { status |= 16u; }
    let partial = (cursor - start) % ${MOMENT_STRIPE_COUNT}u;
    momentPartials[partial] += observationWeight * difference * difference;
    let weightedDifference = observationWeight * difference;
    let moment = weightedDifference * difference;
    if ((bitcast<u32>(difference) & 0x7fffffffu) != 0u &&
        ((bitcast<u32>(weightedDifference) & 0x7fffffffu) < 0x00800000u || bitcast<u32>(moment) < 0x00800000u)) {
      momentUnderflow = true;
    }
    if (usePairs) {
      let previous = WeightPairs(supportPartials[partial].x, supportPartials[partial].y);
      let merged = mergeWeightPairs(previous, WeightPairs(observationWeight, 0.0), weight);
      supportPartials[partial].x = merged.weight;
      supportPartials[partial].y = merged.denominator;
    }
    if (scaleEffectiveSupport) {
      let relativeWeight = observationWeight / weight;
      supportPartials[partial].z += relativeWeight * relativeWeight;
    }
  }
  for (var stride = ${MOMENT_STRIPE_COUNT / 2}u; stride > 0u; stride /= 2u) {
    for (var partial = 0u; partial < stride; partial++) {
      momentPartials[partial] += momentPartials[partial + stride];
      if (usePairs) {
        let first = supportPartials[partial];
        let second = supportPartials[partial + stride];
        let merged = mergeWeightPairs(WeightPairs(first.x, first.y), WeightPairs(second.x, second.y), weight);
        supportPartials[partial].x = merged.weight;
        supportPartials[partial].y = merged.denominator;
      }
      if (scaleEffectiveSupport) {
        supportPartials[partial].z += supportPartials[partial + stride].z;
      }
    }
  }
  let secondMoment = momentPartials[0];
  if (weight > 0.0) {
    populationVariance = secondMoment / weight;
    if (scaleEffectiveSupport) { effectiveSupport = 1.0 / supportPartials[0].z; }
    else { effectiveSupport = weightSquare / squaredWeight; }
    if (usePairs) { denominator = supportPartials[0].y; }
    let hasSampleSupport = validCellCount >= 2u && denominator > 0.0;
    if (hasSampleSupport) { sampleVariance = secondMoment / denominator; }
    if (momentUnderflow && isFiniteValue(weight)) {
      let scaledMoment = reduceScaledMoment(start, end, centeredMean, mean, useRecoveredMean);
      populationVariance = divideScaledMoment(scaledMoment, weight);
      if (hasSampleSupport && isFiniteValue(denominator)) {
        sampleVariance = divideScaledMoment(scaledMoment, denominator);
      }
    }
    if (!isFiniteValue(mean) || !isFiniteValue(populationVariance) || !isFiniteValue(effectiveSupport) || !isFiniteValue(weight) || !isFiniteValue(squaredWeight) || (validCellCount >= 2u && denominator > 0.0 && !isFiniteValue(sampleVariance))) { status |= 16u; }
  } else { status |= 4u; }
  if (validCellCount < 2u || denominator <= 0.0) { status |= 8u; }
  if (!isFiniteValue(covered) || !isFiniteValue(validArea)) { status |= 16u; }
  let complete = (status & 3u) == 0u;
  let valid = (status & 23u) == 0u;
  let base = summaryOffset + index * ${SUMMARY_WORDS}u;
  let missing = bitcast<u32>(missingValue(index));
  // Publish the float32 words verbatim, including any subnormal variances.
  summary[base] = select(missing, meanWord, valid);
  summary[base + 1u] = select(missing, bitcast<u32>(populationVariance), valid);
  summary[base + 2u] = select(missing, bitcast<u32>(sampleVariance), valid);
  summary[base + 3u] = select(missing, bitcast<u32>(effectiveSupport), complete && (status & 16u) == 0u);
  summary[base + 4u] = select(missing, bitcast<u32>(weight), complete);
  summary[base + 5u] = select(missing, bitcast<u32>(squaredWeight), complete);
  summary[base + 6u] = select(missing, bitcast<u32>(covered), complete);
  summary[base + 7u] = select(missing, bitcast<u32>(validArea), complete);
  summary[base + 8u] = bitcast<u32>(f32(valid)); summary[base + 9u] = bitcast<u32>(f32(status));
  summary[base + 10u] = bitcast<u32>(f32(uniqueCount)); summary[base + 11u] = bitcast<u32>(previousValue);`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-quantiles`,
        operation: OPERATION,
        invocationCount: zoneCount * probabilities.length,
        bindings: [
          {name: 'records', view: records, type: 'u32', access: 'read'},
          {name: 'indices', view: sorted.sortedIndices, type: 'u32', access: 'read'},
          {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
          {name: 'summary', view: summary, type: 'f32', access: 'read'},
          {name: 'probabilities', view: probabilities, type: 'f32', access: 'read'},
          {name: 'quantiles', view: output.quantiles, type: 'f32', access: 'read_write'},
          {name: 'validity', view: output.quantileValidity, type: 'u32', access: 'read_write'}
        ],
        declarations: NUMBER_SOURCE,
        body: `let zone = index / ${probabilities.length}u; let probability = probabilities[probabilitiesOffset + index % ${probabilities.length}u];
  let base = summaryOffset + zone * ${SUMMARY_WORDS}u;
  let valid = summary[base + 8u] != 0.0 && isFiniteValue(probability) && probability >= 0.0 && probability <= 1.0;
  var result = missingValue(index);
  if (valid && probability == 1.0) { result = summary[base + 11u]; } else if (valid) {
    let distinctCount = summary[base + 10u]; let totalWeight = summary[base + 4u];
    let quantilePosition = probability * (distinctCount - 1.0) * totalWeight;
    var cursor = offsets[offsetsOffset + zone]; let end = offsets[offsetsOffset + zone + 1u];
    var cumulativeWeight = 0.0; var distinctIndex = 0u; var previousPosition = 0.0; var previousValue = 0.0;
    while (cursor < end) {
      var record = recordsOffset + indices[indicesOffset + cursor] * ${RECORD_WORDS}u;
      if (records[record + 4u] != 1u || bitcast<f32>(records[record + 5u]) <= 0.0) { cursor++; continue; }
      let value = bitcast<f32>(records[record + 2u]); var groupWeight = 0.0;
      while (cursor < end) {
        record = recordsOffset + indices[indicesOffset + cursor] * ${RECORD_WORDS}u;
        if (bitcast<f32>(records[record + 2u]) != value) { break; }
        if (records[record + 4u] == 1u) { groupWeight += bitcast<f32>(records[record + 5u]); }
        cursor++;
      }
      ${props.quantileMethod === 'inverse-cdf' ? 'if (cumulativeWeight + groupWeight >= probability * totalWeight) { result = value; break; }' : ''}
      let position = f32(distinctIndex) * groupWeight + (distinctCount - 1.0) * cumulativeWeight;
      if (${props.quantileMethod === 'inverse-cdf' ? 'false' : 'true'} && distinctIndex > 0u && quantilePosition <= position) {
        result = previousValue + (value - previousValue) * ((quantilePosition - previousPosition) / (position - previousPosition)); break;
      }
      result = value; previousValue = value; previousPosition = position;
      cumulativeWeight += groupWeight; distinctIndex++;
    }
  }
  quantiles[quantilesOffset + index] = result; validity[validityOffset + index] = u32(valid && isFiniteValue(result));`
      })
    ];
    const columns = [
      output.mean,
      output.populationVariance,
      output.sampleVariance,
      output.effectiveSampleSizes,
      output.weightSum,
      output.squaredWeightSum,
      output.coveredArea,
      output.validArea
    ];
    for (let firstColumn = 0; firstColumn < columns.length; firstColumn += 4) {
      const selected = columns.slice(firstColumn, firstColumn + 4);
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-${firstColumn}`,
          operation: OPERATION,
          invocationCount: zoneCount,
          bindings: [
            {name: 'summary', view: summary, type: 'u32', access: 'read'},
            ...selected.map((view, column) => ({
              name: `column${column}`,
              view,
              type: 'u32' as const,
              access: 'read_write' as const
            }))
          ],
          body: selected
            .map(
              (_, column) =>
                `column${column}[column${column}Offset + index] = summary[summaryOffset + index * ${SUMMARY_WORDS}u + ${firstColumn + column}u];`
            )
            .join('\n')
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-status`,
        operation: OPERATION,
        invocationCount: zoneCount,
        bindings: [
          {name: 'summary', view: summary, type: 'f32', access: 'read'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
          {name: 'status', view: output.status, type: 'u32', access: 'read_write'}
        ],
        body: `validity[validityOffset + index] = u32(summary[summaryOffset + index * ${SUMMARY_WORDS}u + 8u]);
  status[statusOffset + index] = u32(summary[summaryOffset + index * ${SUMMARY_WORDS}u + 9u]);`
      })
    );
    // Separate dispatches allow adjacent caller subviews with the same storage alignment prefix.
    for (const [field, view] of statusEntries) {
      const mask = FRACTIONAL_DISTRIBUTION_ZONE_STATUS_MASKS[field];
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-${field}`,
          operation: OPERATION,
          invocationCount: zoneCount,
          bindings: [
            {name: 'summary', view: summary, type: 'f32', access: 'read'},
            {name: 'zoneFlag', view, type: 'u32', access: 'read_write'}
          ],
          body: `let packedStatus = u32(summary[summaryOffset + index * ${SUMMARY_WORDS}u + 9u]);
  zoneFlag[zoneFlagOffset + index] = u32((packedStatus & ${mask}u) != 0u);`
        })
      );
    }
    return nodes;
  }
}

function getInputViews(props: GPURasterFractionalZonalDistributionProps): GraphDataView[] {
  return [
    ...getRasterBandViews(props.input),
    ...getGraphOutputViews(props.coverage),
    props.probabilities,
    props.observationWeights,
    props.cellAreas,
    props.parameters
  ].filter((view): view is GraphDataView => Boolean(view));
}
