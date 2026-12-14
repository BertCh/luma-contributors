// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {SCENARIO_BATCH_WORD_COUNT} from '../../analysis-core/scenario-ensemble/scenario-ensemble-parameters';
import {
  RASTER_GRID_MAXIMUM_CELL_COUNT,
  snapshotRasterGrid,
  validateRasterGrid
} from '../../raster-analysis/raster-band-utils';
import type {GPUTerrainSlopeUnits} from '../terrain-analysis/gpu-terrain-derivatives';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {createTerrainSlopeStabilityNode} from './terrain-slope-stability-kernels';
import {
  GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH,
  TERRAIN_SLOPE_STABILITY_ID
} from './terrain-slope-stability-parameters';

/** Scenario-axis inputs from GPUScenarioEnsemble's model context. */
export type GPUTerrainSlopeStabilityScenarioBatch = {
  /** Cell count supplied by the ensemble model context. Must match the slope grid. */
  cellCount: number;
  scenariosPerBatch: number;
  /** Two packed uint32 words containing first scenario and active scenario count. */
  batch: GraphDataView<'uint32'>;
};

export type GPUTerrainSlopeStabilityOutput = {
  /** Dimensionless resisting-to-driving shear stress ratio. Invalid cells receive NaN. */
  factorOfSafety: GraphDataView<'float32'>;
  /** One for a usable ratio, zero for missing, flat, out-of-domain or numerically invalid cells. */
  validity: GraphDataView<'uint32'>;
  /**
   * Standalone only. `complete` is one when the grid was screened with a usable soil record.
   * Cells without a usable ratio remain identified by `validity`.
   */
  status?: Pick<GPUCompletenessStatusPort, 'complete'>;
};

export type GPUTerrainSlopeStabilityProps = {
  id?: string;
  /** The grid on which the slope band was computed. Outputs follow its row order. */
  grid: GPURasterMetadata;
  /**
   * Packed float32 slope band with optional raw nodata, scale, offset and validity.
   * Calibration rounds the multiply and then the add to nearest-even in float32.
   */
  slope: GPURasterBufferBand<'float32'>;
  /**
   * Slope units after calibration. Defaults to degrees. Percent rise above
   * GPU_TERRAIN_SLOPE_STABILITY_MAXIMUM_PERCENT_RISE invalidates the cell.
   */
  slopeUnits?: GPUTerrainSlopeUnits;
  /** One packed soil record per lane, from getGPUTerrainSlopeStabilityParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** With a batch, both output columns are indexed by lane * cellCount + cell. */
  scenarioBatch?: GPUTerrainSlopeStabilityScenarioBatch;
  output: GPUTerrainSlopeStabilityOutput;
};

/**
 * Screens shallow sliding along a plane parallel to the slope. Uses the infinite-slope force
 * balance with effective Mohr–Coulomb strength and steady slope-parallel seepage (FHWA NHI-06-088,
 * §6.3, equations 6-5 and 6-9 through 6-11). A ratio of one is limit equilibrium.
 *
 * Compile-time: id, grid, slope units, band metadata, view layouts, optional ports and lane
 * capacity. Per-frame: slope and validity samples, soil parameter records and batch words.
 * All live rows are rewritten on each encoding, including invalid cells; inactive lanes and
 * spare output capacity are untouched. There is no halo, terrain-distance calculation or scratch.
 */
export class GPUTerrainSlopeStability implements GPUCommandNodeProducer {
  readonly id: string;
  readonly factorOfSafetyUnits = 'dimensionless';
  private readonly props: Readonly<GPUTerrainSlopeStabilityProps>;
  private readonly cellCount: number;
  private readonly outputRowCount: number;

  constructor(props: GPUTerrainSlopeStabilityProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'slope',
      'slopeUnits',
      'parameters',
      'scenarioBatch',
      'output'
    ]);
    const id = captured.id ?? TERRAIN_SLOPE_STABILITY_ID;
    this.id = id;
    validateRequirement(
      id,
      captured.grid !== null && typeof captured.grid === 'object',
      'grid must provide raster metadata'
    );
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'coordinateReferenceSystem',
      'pixelInterpretation',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine),
      'grid.affine must be six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateRasterGrid(id, grid);
    const slopeUnits = captured.slopeUnits === undefined ? 'degrees' : captured.slopeUnits;
    validateRequirement(
      id,
      slopeUnits === 'degrees' || slopeUnits === 'percent',
      'slopeUnits must be degrees or percent'
    );

    validateRequirement(
      id,
      captured.slope !== null && typeof captured.slope === 'object',
      'slope must provide a float32 raster buffer band'
    );
    const band = captureConstructionFields(captured.slope, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    validateRequirement(
      id,
      typeof band.id === 'string' && band.id.length > 0,
      'slope.id must be a nonempty band identifier'
    );
    validateRequirement(id, band.format === 'float32', 'slope.format must be float32');
    validateRequirement(
      id,
      band.storage !== null && typeof band.storage === 'object',
      'slope.storage must provide a buffer view'
    );
    const storage = captureConstructionFields(band.storage, ['kind', 'values']);
    validateRequirement(id, storage.kind === 'buffer', 'slope.storage.kind must be buffer');
    const slope = Object.freeze({...band, storage});
    if (slope.scale !== undefined) validateFiniteNumber(id, 'slope.scale', slope.scale);
    if (slope.offset !== undefined) validateFiniteNumber(id, 'slope.offset', slope.offset);
    if (slope.noDataValue !== undefined && !Number.isNaN(slope.noDataValue)) {
      validateFiniteNumber(id, 'slope.noDataValue', slope.noDataValue);
    }
    validateSinglePackedView(slope.storage.values, ['float32'], `${id} slope.storage.values`);
    validateRequirement(
      id,
      slope.storage.values.length >= cellCount,
      `slope.storage.values must hold at least ${cellCount} rows`
    );
    if (slope.validity !== undefined) {
      validateSinglePackedView(slope.validity, ['uint32'], `${id} slope.validity`);
      validateRequirement(
        id,
        slope.validity.length >= cellCount,
        `slope.validity must hold at least ${cellCount} rows`
      );
    }

    let scenarioBatch: GPUTerrainSlopeStabilityScenarioBatch | undefined;
    if (captured.scenarioBatch !== undefined) {
      validateRequirement(
        id,
        captured.scenarioBatch !== null && typeof captured.scenarioBatch === 'object',
        'scenarioBatch must provide cellCount, scenariosPerBatch and batch'
      );
      scenarioBatch = captureConstructionFields(captured.scenarioBatch, [
        'cellCount',
        'scenariosPerBatch',
        'batch'
      ]);
      validateRequirement(
        id,
        scenarioBatch.cellCount === cellCount,
        `scenarioBatch.cellCount must equal grid.width * grid.height (${cellCount})`
      );
      // Both row addresses and lane-local parameter addresses are uint32 in WGSL.
      validateCapacity(
        id,
        'scenarioBatch.scenariosPerBatch',
        scenarioBatch.scenariosPerBatch,
        1,
        Math.floor(
          RASTER_GRID_MAXIMUM_CELL_COUNT /
            Math.max(cellCount, GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH)
        )
      );
      validateSinglePackedView(scenarioBatch.batch, ['uint32'], `${id} scenarioBatch.batch`);
      validateViewLength(id, 'scenarioBatch.batch', scenarioBatch.batch, SCENARIO_BATCH_WORD_COUNT);
    }
    const scenarioCount = scenarioBatch?.scenariosPerBatch ?? 1;
    const outputRowCount = cellCount * scenarioCount;
    const parameterWordCount = scenarioCount * GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH;
    const {parameters} = captured;
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      parameters.length >= parameterWordCount,
      `parameters must hold at least ${parameterWordCount} rows`
    );

    validateRequirement(
      id,
      captured.output !== null && typeof captured.output === 'object',
      'output must provide factorOfSafety and validity'
    );
    const destinations = captureConstructionFields(captured.output, [
      'factorOfSafety',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      destinations.status === undefined ||
        (destinations.status !== null && typeof destinations.status === 'object'),
      'output.status must be a record of named scalar views'
    );
    const status =
      destinations.status === undefined
        ? undefined
        : captureWritableStatusFields(id, destinations.status, ['complete']);
    const output = Object.freeze({...destinations, status});
    validateSinglePackedView(output.factorOfSafety, ['float32'], `${id} output.factorOfSafety`);
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateRequirement(
      id,
      output.factorOfSafety.length >= outputRowCount,
      `output.factorOfSafety must hold at least ${outputRowCount} rows`
    );
    validateRequirement(
      id,
      output.validity.length >= outputRowCount,
      `output.validity must hold at least ${outputRowCount} rows`
    );
    const complete = status?.complete;
    if (complete !== undefined) {
      validateRequirement(
        id,
        scenarioBatch === undefined,
        'output.status.complete requires a standalone soil record'
      );
      validateSinglePackedView(complete, ['uint32'], `${id} output.status.complete`);
      validateViewLength(id, 'output.status.complete', complete, 1);
    }
    const outputViews = {
      'output.factorOfSafety': output.factorOfSafety,
      'output.validity': output.validity,
      'output.status.complete': complete
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      'slope.storage.values': slope.storage.values,
      'slope.validity': slope.validity,
      parameters,
      'scenarioBatch.batch': scenarioBatch?.batch
    });
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});

    this.props = Object.freeze({id, grid, slope, slopeUnits, parameters, scenarioBatch, output});
    this.cellCount = cellCount;
    this.outputRowCount = outputRowCount;
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {slope, parameters, scenarioBatch, output} = this.props;
    validateGraphViewsBelongToGraph(this.id, graph, [
      slope.storage.values,
      slope.validity,
      parameters,
      scenarioBatch?.batch,
      output.factorOfSafety,
      output.validity,
      output.status?.complete
    ]);
    validateTerrainBindings(graph, this.id, {slope, parameters, scenarioBatch, output});
    return [
      createTerrainSlopeStabilityNode(
        graph,
        this.id,
        this.cellCount,
        this.outputRowCount,
        this.props
      )
    ];
  }
}
