// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterGridAxisAligned
} from '../../raster-analysis/raster-band-utils';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphPorts,
  validateFiniteNumber,
  validateMaximumCount,
  validateGPUStorageBindingByteLength,
  validateOption,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createSegmentSumNode} from '../../analysis-core/kernels/sorted-segment-sums';
import {getTerrainFlowTracingWGSL} from '../hydrology/terrain-flow-tracing';
import {
  checkTerrainViews,
  checkTerrainGraph,
  createTerrainValidityMask,
  getTerrainGroundMeasureWGSL,
  terrainBinding,
  validateTerrainStatusPorts,
  validateTerrainValidityView,
  TERRAIN_FINITE_WGSL
} from './terrain-processing-utils';
import {MEDIAN_MIDPOINT_WGSL} from './dem-registration/dem-registration-kernels';
import {
  appendDEMRegistration,
  appendDEMRegistrationOutput,
  getDEMRegistrationAffine,
  getDEMRegistrationCommandNodeCount,
  preflightDEMRegistration
} from './dem-registration/dem-registration-nodes';
import {
  DEM_REGISTRATION_DEFAULT_ITERATIONS,
  DEM_REGISTRATION_HORIZONTAL_RADIUS_STEPS,
  DEM_REGISTRATION_HORIZONTAL_SPACING,
  DEM_REGISTRATION_MAXIMUM_CELL_COUNT,
  DEM_REGISTRATION_MAXIMUM_ITERATIONS,
  DEM_REGISTRATION_STATUS_FIELDS,
  validateNuthKaabGridCRS,
  type GPUTerrainDEMRegistrationOptions,
  type GPUTerrainDEMRegistrationStatus
} from './dem-registration/dem-registration-parameters';

/** Maximum covariance terms summed by one invocation, independent of raster size. */
export const TERRAIN_COREGISTRATION_COVARIANCE_TILE_SIZE = 256;
/**
 * Largest correlated grid whose 4 * cells * ceil(cells / 256) byte partial plane fits a core
 * 128 MiB storage binding: 92,672 cells use 362 tiles; the next cell needs 363. This also keeps
 * partial indices below uint32. Enforced at construction even on devices with larger bindings.
 * @internal
 */
const TERRAIN_COREGISTRATION_MAXIMUM_CORRELATED_CELL_COUNT = 92672;

export type GPUTerrainDEMCoregistrationProps = {
  id?: string;
  /**
   * Grid. Without `cellSizeMode` the horizontal units are the affine's own (geographic degrees
   * are not ground meters): `correlationLength` is in those units and `output.volume` is in
   * vertical units times squared affine units. With nonzero `correlationLength`, at most
   * 92,672 cells (`width * height`) are accepted at construction.
   */
  grid: GPURasterMetadata;
  /**
   * Ground model for `correlationLength` distances and the volume. Default `'uniform'` (affine
   * units). `'web-mercator'` and `'geographic'` give ground meters (volume in vertical units
   * times square meters) and need an axis-aligned grid; their volume uncertainty scales the
   * correlated term by the mean valid cell area, an approximation of the per-cell weights.
   * Compile-time.
   */
  cellSizeMode?: GPURasterCellSizeMode;
  reference: GraphDataView<'float32'>;
  moving: GraphDataView<'float32'>;
  /** Optional per-cell validity of both DEMs (uint32, nonzero valid); a zero word counts as NaN. */
  validity?: GraphDataView<'uint32'>;
  stableMask: GraphDataView<'uint32'>;
  /** Known variance of the difference per destination cell, in squared vertical units. */
  differenceVariance: GraphDataView<'float32'>;
  /**
   * E-folding length `L` of the exponential error correlation `exp(-d / L)`, in the horizontal
   * units above; zero means independent measurement errors. The correlation is 0.37 at `L` and
   * 0.05 at `3 L`. It is not the practical (effective) range of an exponential variogram, the
   * distance where the variogram reaches 95 % of its sill, which is `3 L`: when a tool reports that
   * range (scikit-gstat, which xDEM builds on, documents its exponential model by the effective
   * range; check the convention of yours), pass a third of it. Passing the practical range itself
   * gives correlation 0.72 instead of 0.37 at a third of the range and overstates the volume
   * uncertainty.
   */
  correlationLength?: number;
  /** Optional compile-time registration model. Omission selects the legacy vertical shift. */
  registration?: GPUTerrainDEMRegistrationOptions;
  output: GPUTerrainDEMCoregistrationOutput;
};

export type GPUTerrainDEMCoregistrationOutput = {
  /**
   * [stable median, residual NMAD, stable count, bias standard error]. Nuth–Kääb reports the
   * median after the final horizontal warp as a diagnostic. With a positive iteration budget
   * the applied vertical correction comes from the last update and is reported in transform.
   * Tilt reports the post-plane median and leaves its bias standard error NaN.
   */
  fit: GraphDataView<'float32'>;
  /** Two floats per cell: corrected moving-minus-reference difference and its standard deviation. */
  differences: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  /** [integrated change, estimated standard deviation, valid area], in the declared ground units. */
  volume: GraphDataView<'float32'>;
  /**
   * Required with registration. [shift X, shift Y, vertical correction, tilt X, tilt Y].
   * Shift is the world translation applied to the moving DEM. Vertical correction is additive,
   * and tilt is additive per affine unit, relative to the center of the raster.
   */
  transform?: GraphDataView<'float32'>;
  /** Optional one-row registration status destinations. */
  status?: GPUTerrainDEMRegistrationStatus;
};

/**
 * Coregister congruent DEMs on a shared raster grid. The default is xDEM's median VerticalShift
 * objective. The optional registration stages use a bounded DhMinimize dispersion search,
 * unbinned Nuth–Kääb refinement, or a planar restriction of Deramp (intercept and two slopes).
 *
 * Grid, registration model, iteration budget, covariance length and view shapes are compile-time.
 * Elevations, masks, destination-domain variance and the contents of the optional registration
 * parameters view are per-frame. Horizontal and Nuth–Kääb use bilinear pull resampling. Their
 * uncertainty is conditional on the estimated horizontal shift and includes the shared median-bias
 * term. Tilt uncertainty is conditional on the fitted plane and uses the supplied measurement
 * variance and covariance only. In latitude-dependent modes, mean-area uncertainty sets
 * approximation. Float32 covariance overflow withholds volume uncertainty and clears complete.
 *
 * The stable count, covariance sum, volume sums and counts are `GPUReduction` sums and the median
 * comes from a `GPUSort`. The bias and absolute-deviation medians average their middle values
 * without overflowing on large finite same-sign endpoints.
 * With `correlationLength > 0`, every covariance row is split into
 * 256-cell tiles and joined with a fixed-order segmented reduction. The full dense model retains
 * quadratic arithmetic; no invocation walks an entire raster row of covariance terms. Scratch
 * uses two float32 planes of cellCount * ceil(cellCount / 256) entries, checked against the device
 * binding limit before graph nodes are created. Nonzero correlation is capped at 92,672 grid
 * cells at construction so both planes fit the core 128 MiB binding limit and uint32 indices.
 * Independent errors keep the linear path and are not subject to this correlated-grid cap.
 */
export class GPUTerrainDEMCoregistration implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUTerrainDEMCoregistrationProps;
  /** Upper bound for the opt-in registration graph, including the existing output stages. */
  readonly estimatedCommandNodeCount?: number;

  constructor(inputProps: GPUTerrainDEMCoregistrationProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'cellSizeMode',
      'reference',
      'moving',
      'validity',
      'stableMask',
      'differenceVariance',
      'correlationLength',
      'registration',
      'output'
    ]);
    this.id = captured.id ?? 'terrain-dem-coregistration';
    const registration = captured.registration;
    validateRequirement(
      this.id,
      registration === undefined || (registration !== null && typeof registration === 'object'),
      'registration must be an options object or omitted'
    );
    const output =
      captured.output &&
      captureConstructionFields(captured.output, [
        'fit',
        'differences',
        'validity',
        'volume',
        'transform',
        'status'
      ]);
    const status = output?.status;
    validateRequirement(
      this.id,
      status === undefined || (status !== null && typeof status === 'object'),
      'output.status must be a registration status object or omitted'
    );
    const props = Object.freeze({
      ...captured,
      grid: snapshotRasterGrid(captured.grid),
      ...(registration
        ? {
            registration: captureConstructionFields(registration, [
              'model',
              'parameters',
              'maximumIterations'
            ])
          }
        : {}),
      output: status
        ? Object.freeze({
            ...output,
            status: captureWritableStatusFields(this.id, status, DEM_REGISTRATION_STATUS_FIELDS)
          })
        : output
    });
    validateGraphPorts(this.id, props, {
      reference: {required: true, viewType: 'data', formats: ['float32']},
      moving: {required: true, viewType: 'data', formats: ['float32']},
      validity: {required: false, viewType: 'data', formats: ['uint32']},
      stableMask: {required: true, viewType: 'data', formats: ['uint32']},
      differenceVariance: {required: true, viewType: 'data', formats: ['float32']},
      'output.fit': {required: true, viewType: 'data', formats: ['float32']},
      'output.differences': {required: true, viewType: 'data', formats: ['float32']},
      'output.validity': {required: true, viewType: 'data', formats: ['uint32']},
      'output.volume': {required: true, viewType: 'data', formats: ['float32']}
    });
    const count = validateRasterGrid(this.id, props.grid);
    validateRasterCellSizeMode(this.id, props.cellSizeMode);
    validateRasterGridAxisAligned(this.id, props.grid, props.cellSizeMode);
    validateViewLength(this.id, 'reference', props.reference, count);
    validateViewLength(this.id, 'moving', props.moving, count);
    validateViewLength(this.id, 'stableMask', props.stableMask, count);
    validateViewLength(this.id, 'differenceVariance', props.differenceVariance, count);
    validateViewLength(this.id, 'output.validity', props.output.validity, count);
    validateTerrainValidityView(this.id, props.validity, count);
    validateViewLength(this.id, 'output.fit', props.output.fit, 4);
    validateViewLength(this.id, 'output.differences', props.output.differences, count * 2);
    validateViewLength(this.id, 'output.volume', props.output.volume, 3);
    validateFiniteNumber(this.id, 'correlationLength', props.correlationLength ?? 0, 0);
    if ((props.correlationLength ?? 0) > 0) {
      validateMaximumCount(
        this.id,
        'grid cell count with correlationLength > 0',
        count,
        TERRAIN_COREGISTRATION_MAXIMUM_CORRELATED_CELL_COUNT
      );
    }
    const [columnX, rowX, , columnY, rowY] = props.grid.affine;
    const cellArea = Math.abs(columnX * rowY - rowX * columnY);
    validateRequirement(this.id, cellArea > 0, 'grid affine must have a nonzero determinant');
    const registrationPlan = props.registration;
    const {
      fit,
      differences,
      validity,
      volume,
      transform,
      status: registrationStatus
    } = props.output;
    const statusViews = Object.values(registrationStatus ?? {}).filter(view => view != null);
    if (registrationPlan) {
      validateOption(this.id, 'registration.model', registrationPlan.model, [
        'horizontal',
        'nuth-kaab',
        'tilt'
      ]);
      validateCapacity(this.id, 'grid.width with registration', props.grid.width, 2);
      validateCapacity(this.id, 'grid.height with registration', props.grid.height, 2);
      validateMaximumCount(
        this.id,
        'grid cell count with registration',
        count,
        DEM_REGISTRATION_MAXIMUM_CELL_COUNT
      );
      validateRequirement(
        this.id,
        registrationPlan.model === 'nuth-kaab' || registrationPlan.maximumIterations === undefined,
        'registration.maximumIterations is supported only for nuth-kaab'
      );
      validateRequirement(
        this.id,
        registrationPlan.model !== 'tilt' || registrationPlan.parameters === undefined,
        'registration.parameters is supported only for horizontal or nuth-kaab'
      );
      validateRequirement(
        this.id,
        registrationPlan.model !== 'nuth-kaab' || props.cellSizeMode !== 'geographic',
        'cellSizeMode with nuth-kaab must use a projected planar grid'
      );
      if (registrationPlan.model === 'nuth-kaab') {
        validateNuthKaabGridCRS(this.id, props.grid.coordinateReferenceSystem);
      }
      validateCapacity(
        this.id,
        'registration.maximumIterations',
        registrationPlan.maximumIterations ?? DEM_REGISTRATION_DEFAULT_ITERATIONS,
        0,
        DEM_REGISTRATION_MAXIMUM_ITERATIONS
      );
      validateGraphPorts(this.id, props, {
        'output.transform': {required: true, viewType: 'data', formats: ['float32']},
        'registration.parameters': {required: false, viewType: 'data', formats: ['float32']},
        ...Object.fromEntries(
          DEM_REGISTRATION_STATUS_FIELDS.map(name => [
            `output.status.${name}`,
            {required: false, viewType: 'data', formats: ['uint32']}
          ])
        )
      });
      validateViewLength(this.id, 'output.transform', transform!, 5);
      if (registrationPlan.parameters) {
        validateViewLength(this.id, 'registration.parameters', registrationPlan.parameters, 1);
      }
      if (registrationStatus) validateTerrainStatusPorts(this.id, registrationStatus);
      const affine = getDEMRegistrationAffine(props.grid, registrationPlan.model === 'tilt');
      validateRequirement(
        this.id,
        affine.every(value => Number.isFinite(Math.fround(value))) &&
          Math.fround(affine[0]) * Math.fround(affine[3]) !==
            Math.fround(affine[1]) * Math.fround(affine[2]),
        'grid.affine registration coefficients must be finite, nonsingular float32 values'
      );
      if (registrationPlan.model !== 'tilt') {
        const maximumSearchOffset =
          DEM_REGISTRATION_HORIZONTAL_RADIUS_STEPS * DEM_REGISTRATION_HORIZONTAL_SPACING.maximum;
        validateRequirement(
          this.id,
          [0, 2].every(row =>
            Number.isFinite(
              Math.fround(
                Math.abs(Math.fround(affine[row])) *
                  Math.max(maximumSearchOffset, props.grid.width) +
                  Math.abs(Math.fround(affine[row + 1])) *
                    Math.max(maximumSearchOffset, props.grid.height)
              )
            )
          ),
          'grid.affine must map registration offsets to finite float32 coordinates'
        );
      }
      validateRequirement(
        this.id,
        Math.fround(cellArea) > 0 && Number.isFinite(Math.fround(cellArea)),
        'grid.affine cell area with registration must be positive and finite in float32'
      );
      this.estimatedCommandNodeCount = getDEMRegistrationCommandNodeCount(count, registrationPlan);
      validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
    } else {
      validateRequirement(
        this.id,
        transform === undefined,
        'output.transform requires registration'
      );
      validateRequirement(
        this.id,
        registrationStatus === undefined,
        'output.status requires registration'
      );
    }
    checkTerrainViews(
      this.id,
      [
        props.reference,
        props.moving,
        props.stableMask,
        props.differenceVariance,
        ...(props.validity ? [props.validity] : []),
        ...(registrationPlan?.parameters ? [registrationPlan.parameters] : [])
      ],
      [fit, differences, validity, volume, ...(transform ? [transform] : []), ...statusViews],
      [
        {
          reads: [...(!props.validity ? [props.reference, props.moving] : []), props.stableMask],
          writes: [props.output.fit]
        },
        {
          reads: [
            ...(!props.validity ? [props.reference, props.moving] : []),
            props.stableMask,
            props.differenceVariance,
            props.output.fit
          ],
          writes: [props.output.differences, props.output.validity]
        },
        {reads: [props.output.fit], writes: [props.output.volume]},
        ...(transform ? [{reads: [fit, volume], writes: [transform]}] : []),
        ...(statusViews.length ? [{writes: statusViews}] : [])
      ]
    );
    this.props = props;
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const count = props.reference.length;
    const {registration} = props;
    const tilt = registration?.model === 'tilt';
    const {fit, differences, validity, volume, transform, status} = props.output;
    checkTerrainGraph(id, graph, [
      props.reference,
      props.moving,
      props.stableMask,
      props.differenceVariance,
      ...(props.validity ? [props.validity] : []),
      ...(registration?.parameters ? [registration.parameters] : []),
      fit,
      differences,
      validity,
      volume,
      ...(transform ? [transform] : []),
      ...Object.values(status ?? {}).filter(view => view != null)
    ]);
    const correlation = props.correlationLength ?? 0;
    const covarianceTileCount =
      correlation === 0 ? 1 : Math.ceil(count / TERRAIN_COREGISTRATION_COVARIANCE_TILE_SIZE);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'covariance partial plane',
      count * covarianceTileCount * 4,
      'reduce grid size or use independent errors (correlationLength = 0)'
    );
    if (registration) preflightDEMRegistration(graph, id, count, registration.model);
    const operation = 'GPUTerrainDEMCoregistration';
    const maskedReference = createTerrainValidityMask(graph, {
      id: `${id}-reference`,
      operation,
      values: props.reference,
      validity: props.validity
    });
    const maskedMoving = createTerrainValidityMask(graph, {
      id: `${id}-moving`,
      operation,
      values: props.moving,
      validity: props.validity
    });
    const nodes: GPUCommandNode<Parameters>[] = [...maskedReference.nodes, ...maskedMoving.nodes];
    const aligned =
      registration &&
      appendDEMRegistration(
        graph,
        `${id}-registration`,
        nodes,
        props.grid,
        registration,
        maskedReference.values,
        maskedMoving.values,
        props.stableMask
      );
    const iterationMedian = aligned?.iterationMedian;
    const covarianceOverflow =
      aligned && correlation > 0
        ? createTransientView(graph, `${id}-covariance-overflow`, 'uint32', 1)
        : undefined;
    if (covarianceOverflow) {
      nodes.push(
        createFillNode(graph, {
          id: `${id}-clear-covariance-overflow`,
          operation,
          view: covarianceOverflow,
          type: 'u32',
          value: '0u'
        })
      );
    }
    const isUniform = (props.cellSizeMode ?? 'uniform') === 'uniform';
    const keys = createTransientView(graph, `${id}-keys`, 'uint32', count);
    const cells = createTransientView(graph, `${id}-cells`, 'uint32', count);
    const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', count);
    const sortedCells = createTransientView(graph, `${id}-sorted-cells`, 'uint32', count);
    const usableFlags = createTransientView(graph, `${id}-usable`, 'uint32', count);
    const stableCovarianceRows = createTransientView(
      graph,
      `${id}-stable-covariance`,
      'float32',
      count
    );
    const measurementCovarianceRows = createTransientView(
      graph,
      `${id}-measurement-covariance`,
      'float32',
      count
    );
    const stableCovariancePartials =
      covarianceTileCount === 1
        ? stableCovarianceRows
        : createTransientView(
            graph,
            `${id}-stable-covariance-partials`,
            'float32',
            count * covarianceTileCount
          );
    const measurementCovariancePartials =
      covarianceTileCount === 1
        ? measurementCovarianceRows
        : createTransientView(
            graph,
            `${id}-measurement-covariance-partials`,
            'float32',
            count * covarianceTileCount
          );
    const covarianceOffsets =
      covarianceTileCount === 1
        ? undefined
        : createTransientView(graph, `${id}-covariance-offsets`, 'uint32', count + 1);
    const usableCount = createTransientView(graph, `${id}-usable-count`, 'uint32', 1);
    const stableCovarianceTotal = createTransientView(graph, `${id}-stable-total`, 'float32', 1);
    const changeValues = createTransientView(graph, `${id}-change-values`, 'float32', count);
    const areaValues = createTransientView(graph, `${id}-area-values`, 'float32', count);
    const validCount = createTransientView(graph, `${id}-valid-count`, 'uint32', 1);
    const changeTotal = createTransientView(graph, `${id}-change-total`, 'float32', 1);
    const areaTotal = createTransientView(graph, `${id}-area-total`, 'float32', 1);
    const measurementCovarianceTotal = createTransientView(
      graph,
      `${id}-measurement-total`,
      'float32',
      1
    );
    const standardDeviations = createTransientView(
      graph,
      `${id}-standard-deviations`,
      'float32',
      count
    );
    const inputs = [
      ...(aligned
        ? [terrainBinding('alignedResiduals', aligned.residuals)]
        : [
            terrainBinding('reference', maskedReference.values),
            terrainBinding('moving', maskedMoving.values)
          ]),
      terrainBinding('stable', props.stableMask)
    ];
    const measureDeclarations = `${getTerrainFlowTracingWGSL(props.grid.width, props.grid.height)}
${TERRAIN_FINITE_WGSL}
${getTerrainGroundMeasureWGSL(props.grid, props.cellSizeMode)}`;
    const declarations = `${measureDeclarations}
fn residual(cell: u32) -> f32 { return ${
      aligned
        ? 'alignedResiduals[alignedResidualsOffset + cell]'
        : 'moving[movingOffset + cell] - reference[referenceOffset + cell]'
    }; }
fn usable(cell: u32) -> bool { return stable[stableOffset + cell] != 0u && isFiniteValue(residual(cell)); }
fn correlation(first: u32, second: u32) -> f32 {
 ${
   correlation === 0
     ? 'return select(0.0, 1.0, first == second);'
     : `return exp(-getGroundEdgeLength(first, second) / ${getWGSLFloatLiteral(correlation)});`
 }
}`;
    nodes.push(
      // Materialize square roots across a dispatch boundary: fast-math can otherwise rewrite
      // sqrt(a) * sqrt(b) as sqrt(a * b), overflowing/underflowing finite covariance inputs.
      createWGSLKernelNode(graph, {
        id: `${id}-standard-deviations`,
        operation,
        invocationCount: count,
        bindings: [
          terrainBinding('variance', props.differenceVariance),
          terrainBinding('deviations', standardDeviations, 'read_write')
        ],
        body: 'deviations[deviationsOffset + index] = sqrt(variance[varianceOffset + index]);'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-usable`,
        operation,
        invocationCount: count,
        declarations,
        bindings: [...inputs, terrainBinding('usableFlags', usableFlags, 'read_write')],
        body: 'usableFlags[usableFlagsOffset + index] = u32(usable(index));'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-covariance-tiles`,
        operation,
        invocationCount: count * covarianceTileCount,
        declarations,
        bindings: [
          ...inputs,
          terrainBinding('variance', props.differenceVariance),
          terrainBinding('deviations', standardDeviations),
          terrainBinding('stableRows', stableCovariancePartials, 'read_write'),
          terrainBinding('measurementRows', measurementCovariancePartials, 'read_write')
        ],
        body: `let first = index / ${covarianceTileCount}u;
var stableCovariance = 0.0; var measurementCovariance = 0.0;
let firstVariance = variance[varianceOffset + first];
let valid = isFiniteValue(residual(first)) && isFiniteValue(firstVariance) && firstVariance >= 0.0;
${
  correlation === 0
    ? `stableCovariance = f32(usable(first));
measurementCovariance = select(0.0, firstVariance, valid);`
    : `let begin = (index % ${covarianceTileCount}u) * ${TERRAIN_COREGISTRATION_COVARIANCE_TILE_SIZE}u;
for (var local = 0u; local < ${TERRAIN_COREGISTRATION_COVARIANCE_TILE_SIZE}u; local++) {
 let second = begin + local; if (second >= ${count}u) { break; }
 let secondVariance = variance[varianceOffset + second];
 let weight = correlation(first, second);
 if (usable(first) && usable(second)) { stableCovariance += weight; }
 if (valid && isFiniteValue(residual(second)) && isFiniteValue(secondVariance) && secondVariance >= 0.0) { measurementCovariance += deviations[deviationsOffset + first] * deviations[deviationsOffset + second] * weight; }
}`
}
stableRows[stableRowsOffset + index] = stableCovariance;
measurementRows[measurementRowsOffset + index] = measurementCovariance;`
      }),
      ...(covarianceOffsets
        ? [
            createWGSLKernelNode(graph, {
              id: `${id}-covariance-offsets`,
              operation,
              invocationCount: count + 1,
              bindings: [terrainBinding('offsets', covarianceOffsets, 'read_write')],
              body: `offsets[offsetsOffset + index] = index * ${covarianceTileCount}u;`
            }),
            createSegmentSumNode(graph, {
              id: `${id}-stable-covariance-rows`,
              operation,
              segmentCount: count,
              input: stableCovariancePartials,
              segmentOffsets: covarianceOffsets,
              output: stableCovarianceRows
            }),
            createSegmentSumNode(graph, {
              id: `${id}-measurement-covariance-rows`,
              operation,
              segmentCount: count,
              input: measurementCovariancePartials,
              segmentOffsets: covarianceOffsets,
              output: measurementCovarianceRows
            })
          ]
        : []),
      ...new GPUReduction({
        id: `${id}-usable-sum`,
        input: usableFlags,
        output: usableCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-stable-sum`,
        input: stableCovarianceRows,
        output: stableCovarianceTotal,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    for (const absoluteDeviation of [false, true]) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-${absoluteDeviation ? 'deviation' : 'bias'}-rank`,
          operation,
          invocationCount: count,
          declarations,
          bindings: [
            ...inputs,
            ...(absoluteDeviation ? [terrainBinding('fit', props.output.fit)] : []),
            terrainBinding('keys', keys, 'read_write'),
            terrainBinding('cells', cells, 'read_write')
          ],
          body: `let value = ${absoluteDeviation ? 'abs(residual(index) - fit[fitOffset])' : 'residual(index)'};
let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
keys[keysOffset + index] = select(0xffffffffu, select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u), usable(index));
cells[cellsOffset + index] = index;`
        }),
        ...new GPUSort({
          id: `${id}-${absoluteDeviation ? 'deviation' : 'bias'}-sort`,
          keys,
          values: cells,
          outputKeys: sortedKeys,
          outputValues: sortedCells
        }).getCommandNodes(graph),
        createWGSLKernelNode(graph, {
          id: `${id}-${absoluteDeviation ? 'deviation' : 'bias'}-median`,
          operation,
          invocationCount: 1,
          declarations: `${declarations}\n${MEDIAN_MIDPOINT_WGSL}`,
          bindings: [
            ...inputs,
            terrainBinding('order', sortedCells),
            terrainBinding('usableCount', usableCount),
            terrainBinding('stableTotal', stableCovarianceTotal),
            terrainBinding('fit', props.output.fit, 'read_write')
          ],
          body: `let sampleCount = usableCount[usableCountOffset]; let covariance = stableTotal[stableTotalOffset];
let samples = f32(sampleCount);
var median = getNaN();
if (sampleCount > 0u) {
 let lower = residual(order[orderOffset + (sampleCount - 1u) / 2u]);
 let upper = residual(order[orderOffset + sampleCount / 2u]);
 median = ${absoluteDeviation ? 'getMedianMidpoint(abs(lower - fit[fitOffset]), abs(upper - fit[fitOffset]))' : 'getMedianMidpoint(lower, upper)'};
}
${
  absoluteDeviation
    ? `let deviation = median * 1.4826022;
fit[fitOffset + 1u] = deviation;
fit[fitOffset + 3u] = ${
        tilt
          ? 'getNaN()'
          : 'select(getNaN(), 1.2533141 * deviation * sqrt(covariance) / max(samples, 1.0), samples >= 2.0)'
      };`
    : 'fit[fitOffset] = median; fit[fitOffset + 1u] = getNaN(); fit[fitOffset + 2u] = samples; fit[fitOffset + 3u] = getNaN();'
}`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-apply`,
        operation,
        invocationCount: count,
        declarations,
        bindings: [
          ...inputs,
          terrainBinding('variance', props.differenceVariance),
          terrainBinding('fit', props.output.fit),
          ...(iterationMedian ? [terrainBinding('iterationMedian', iterationMedian)] : []),
          terrainBinding('differences', props.output.differences, 'read_write'),
          terrainBinding('validity', props.output.validity, 'read_write')
        ],
        body: `let difference = residual(index)${
          tilt
            ? ''
            : iterationMedian
              ? ' - iterationMedian[iterationMedianOffset]'
              : ' - fit[fitOffset]'
        };
let cellVariance = variance[varianceOffset + index];
let biasError = ${tilt ? '0.0' : 'fit[fitOffset + 3u]'};
let valid = isFiniteValue(difference) && isFiniteValue(cellVariance) && cellVariance >= 0.0 && isFiniteValue(biasError);
validity[validityOffset + index] = u32(valid);
differences[differencesOffset + index * 2u] = select(getNaN(), difference, valid);
differences[differencesOffset + index * 2u + 1u] = select(getNaN(), sqrt(max(cellVariance, 0.0) + biasError * biasError), valid);`
      }),
      ...(covarianceOverflow
        ? [
            createWGSLKernelNode(graph, {
              id: `${id}-check-covariance-overflow`,
              operation,
              invocationCount: count,
              declarations: TERRAIN_FINITE_WGSL,
              bindings: [
                terrainBinding('measurementRows', measurementCovarianceRows),
                terrainBinding('validity', props.output.validity),
                {
                  name: 'covarianceOverflow',
                  view: covarianceOverflow,
                  type: 'atomic<u32>',
                  access: 'read_write'
                }
              ],
              // The masked sum treats nonfinite input rows as zero. A row's nonnegative tile
              // contributions reach this check even if they overflowed before the segment sum.
              body: `if (validity[validityOffset + index] != 0u &&
    !isFiniteValue(measurementRows[measurementRowsOffset + index])) {
  atomicOr(&covarianceOverflow[covarianceOverflowOffset], 1u);
}`
            })
          ]
        : []),
      // Per-cell planes for the volume sums: GPUReduction needs packed scalar inputs.
      createWGSLKernelNode(graph, {
        id: `${id}-volume-planes`,
        operation,
        invocationCount: count,
        declarations: measureDeclarations,
        bindings: [
          terrainBinding('differences', props.output.differences),
          terrainBinding('validity', props.output.validity),
          terrainBinding('changeValues', changeValues, 'read_write'),
          terrainBinding('areaValues', areaValues, 'read_write')
        ],
        body: `let valid = validity[validityOffset + index] != 0u;
let cellArea = ${isUniform ? '1.0' : 'getGroundCellArea(index)'};
changeValues[changeValuesOffset + index] = select(0.0, differences[differencesOffset + index * 2u] * cellArea, valid);
areaValues[areaValuesOffset + index] = select(0.0, cellArea, valid);`
      }),
      ...new GPUReduction({
        id: `${id}-change-sum`,
        input: changeValues,
        output: changeTotal,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-valid-sum`,
        input: props.output.validity,
        output: validCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-measurement-sum`,
        input: measurementCovarianceRows,
        mask: props.output.validity,
        output: measurementCovarianceTotal,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    if (!isUniform) {
      nodes.push(
        ...new GPUReduction({
          id: `${id}-area-sum`,
          input: areaValues,
          output: areaTotal,
          operation: 'sum'
        }).getCommandNodes(graph)
      );
    }
    const area = getWGSLFloatLiteral(
      Math.abs(
        props.grid.affine[0] * props.grid.affine[4] - props.grid.affine[1] * props.grid.affine[3]
      )
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-volume`,
        operation,
        invocationCount: 1,
        declarations: TERRAIN_FINITE_WGSL,
        bindings: [
          terrainBinding('fit', props.output.fit),
          terrainBinding('validCount', validCount),
          terrainBinding('changeTotal', changeTotal),
          ...(isUniform ? [] : [terrainBinding('areaTotal', areaTotal)]),
          terrainBinding('measurementTotal', measurementCovarianceTotal),
          ...(covarianceOverflow ? [terrainBinding('covarianceOverflow', covarianceOverflow)] : []),
          terrainBinding('volume', props.output.volume, 'read_write')
        ],
        body: `let samples = validCount[validCountOffset];
let biasError = ${tilt ? '0.0' : 'fit[fitOffset + 3u]'};
let covariance = measurementTotal[measurementTotalOffset];
${
  isUniform
    ? `let validArea = f32(samples) * ${area}; let change = changeTotal[changeTotalOffset] * ${area};
let deviation = sqrt(covariance + f32(samples) * f32(samples) * biasError * biasError) * ${area};`
    : `let validArea = areaTotal[areaTotalOffset]; let meanArea = validArea / f32(max(samples, 1u)); let change = changeTotal[changeTotalOffset];
let deviation = sqrt(covariance * meanArea * meanArea + validArea * validArea * biasError * biasError);`
}
volume[volumeOffset] = select(getNaN(), change, samples > 0u);
volume[volumeOffset + 1u] = select(getNaN(), deviation, samples > 0u${
          aligned ? ' && isFiniteValue(covariance) && isFiniteValue(deviation)' : ''
        }${covarianceOverflow ? ' && covarianceOverflow[covarianceOverflowOffset] == 0u' : ''});
volume[volumeOffset + 2u] = validArea;`
      })
    );
    if (registration && aligned && transform) {
      appendDEMRegistrationOutput(
        graph,
        `${id}-registration`,
        nodes,
        registration,
        aligned.state,
        fit,
        volume,
        validCount,
        transform,
        status,
        Boolean(iterationMedian),
        !isUniform
      );
    }
    return nodes;
  }
}
