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
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {
  getInfiltrationCommandNodes,
  getInfiltrationReductionNodeCount
} from './raster-infiltration-nodes';
import {
  GPU_RASTER_INFILTRATION_DEFAULT_MAXIMUM_ITERATIONS,
  GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT,
  GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS,
  GPU_RASTER_INFILTRATION_PARAMETER_LENGTH,
  INFILTRATION_ID
} from './raster-infiltration-parameters';

export type GPURasterInfiltrationModel =
  | {
      method: 'green-ampt';
      hydraulicConductivity?: GPURasterBand;
      wettingFrontSuctionHead?: GPURasterBand;
      moistureDeficit?: GPURasterBand;
    }
  | {
      method: 'scs-curve-number';
      curveNumber?: GPURasterBand;
    };

export type GPURasterInfiltrationState = {
  /**
   * One float32x4 row per cell in affine raster order. Lanes in meters are
   * [event rainfall, rainfall remainder, cumulative infiltration, infiltration remainder].
   * Use a persistent graph buffer. Initialize all four lanes to zero for a new event and
   * keep the signed remainders across runs.
   */
  eventDepths: GraphDataView<'float32x4'>;
};

/** One uint32 row per field. Status describes the Green-Ampt solve in this encoding. */
export type GPURasterInfiltrationStatus = Required<GPUIterationStatusPort> & {
  /** Largest number of bisection steps over valid cells, or zero when no cell needed a solve. */
  iterationCount: GraphDataView<'uint32'>;
  /** One when no valid cell exhausted its budget. Check output.validity for missing cells. */
  converged: GraphDataView<'uint32'>;
  /** One when at least one valid cell used its bracket midpoint at the iteration limit. */
  iterationLimitReached: GraphDataView<'uint32'>;
};

export type GPURasterInfiltrationOutput = {
  /** Step-average physical infiltration (Green-Ampt) or retained rainfall (SCS), in m/s. */
  infiltrationRate: GraphDataView<'float32'>;
  /** Rainfall infiltrated or retained through this step, in meters. */
  cumulativeInfiltration: GraphDataView<'float32'>;
  /** Step-average rainfall excess in m/s, suitable as a surface runoff source band. */
  rainfallExcessRate: GraphDataView<'float32'>;
  /** Nonzero for usable cells. Invalid cells write NaN to all three numeric bands. */
  validity: GraphDataView<'uint32'>;
  status: GPURasterInfiltrationStatus;
};

export type GPURasterInfiltrationProps = {
  id?: string;
  /** Shared affine grid for all input, state and output cells. */
  grid: GPURasterMetadata;
  /** Aligned rainfall band, in m/s after calibration, held constant during the step. */
  rainfall: GPURasterBand;
  /** Each supplied soil band replaces its scalar for every cell, including masked cells. */
  model: GPURasterInfiltrationModel;
  /** Packed float32 values from getGPURasterInfiltrationParameterValues. */
  parameters: GraphDataView<'float32'>;
  state: GPURasterInfiltrationState;
  /** Per-cell Green-Ampt bisection budget. Defaults to 32. SCS uses zero iterations. */
  maximumIterations?: number;
  output: GPURasterInfiltrationOutput;
};

const STATUS_FIELDS = ['iterationCount', 'converged', 'iterationLimitReached'] as const;
const OUTPUT_FIELDS = ['infiltrationRate', 'cumulativeInfiltration', 'rainfallExcessRate'] as const;
type Port = readonly [
  name: string,
  view: GraphDataView,
  format: GraphDataView['format'],
  length: number
];

/**
 * Advances one independent rainfall interval per cell. Green-Ampt uses Mein-Larson within-step
 * ponding and solves the implicit ponded equation. SCS reports the increment of event runoff.
 * Its infiltration output includes all abstractions, including initial abstraction.
 *
 * Compile-time: ID, grid metadata, model selection, band presence and metadata, iteration cap,
 * and all view bindings. Per-frame: parameters, rainfall and soil band contents and validity,
 * and persistent event state. Keep soil properties fixed during an event for standard model
 * semantics. The caller resets event state and handles surface storage and routing.
 *
 * Depths and rates are SI. Only the step duration is consumed, so there is no timestamp axis or
 * epoch. The affine is preserved on the returned raster; this pointwise model uses no cell distances.
 */
export class GPURasterInfiltration implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  /** Borrowed output bands, with the original grid and a shared validity view. */
  readonly raster: GPURaster;
  private readonly props: GPURasterInfiltrationProps;
  private readonly cellCount: number;
  private readonly inputPorts: readonly Port[];
  private readonly writablePorts: readonly Port[];
  private readonly inputBands: readonly (readonly [name: string, band: GPURasterBand])[];

  constructor(props: GPURasterInfiltrationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'rainfall',
      'model',
      'parameters',
      'state',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? INFILTRATION_ID;
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
    validateRequirement(
      id,
      Array.isArray(captured.grid.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(
      id,
      'grid cell count',
      cellCount,
      GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT
    );
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );

    const maximumIterations =
      captured.maximumIterations ?? GPU_RASTER_INFILTRATION_DEFAULT_MAXIMUM_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS
    );
    const inputPorts: Port[] = [
      ['parameters', captured.parameters, 'float32', GPU_RASTER_INFILTRATION_PARAMETER_LENGTH]
    ];
    const inputBands: [string, GPURasterBand][] = [];
    const captureBand = (name: string, band: GPURasterBand): GPURasterBand => {
      validateRequirement(id, band != null, `${name} must supply a raster band`);
      const {storage} = band;
      validateRequirement(
        id,
        storage?.kind === 'buffer' || storage?.kind === 'texture',
        `${name}.storage must supply buffer or texture storage`
      );
      const capturedBand = snapshotRasterBand(band);
      validateRequirement(
        id,
        typeof capturedBand.id === 'string' && capturedBand.id.length > 0,
        `${name}.id must be nonempty`
      );
      validateRequirement(
        id,
        capturedBand.format === 'float32' ||
          capturedBand.format === 'sint32' ||
          capturedBand.format === 'uint32',
        `${name}.format must be float32, sint32 or uint32`
      );
      if (capturedBand.scale !== undefined) {
        validateFiniteNumber(id, `${name}.scale`, capturedBand.scale);
      }
      if (capturedBand.offset !== undefined) {
        validateFiniteNumber(id, `${name}.offset`, capturedBand.offset);
      }
      if (capturedBand.storage.kind === 'buffer') {
        inputPorts.push([
          `${name}.storage.values`,
          capturedBand.storage.values,
          capturedBand.format,
          cellCount
        ]);
      }
      if (capturedBand.validity !== undefined) {
        inputPorts.push([`${name}.validity`, capturedBand.validity, 'uint32', cellCount]);
      }
      inputBands.push([name, capturedBand]);
      return capturedBand;
    };
    const captureOptionalBand = (name: string, band: GPURasterBand | undefined) =>
      band === undefined ? undefined : captureBand(`model.${name}`, band);
    const rainfall = captureBand('rainfall', captured.rainfall);
    const sourceModel = captured.model;
    validateRequirement(id, sourceModel != null, 'model must supply a rainfall loss method');
    const method = sourceModel.method;
    validateRequirement(
      id,
      method === 'green-ampt' || method === 'scs-curve-number',
      'model.method must be green-ampt or scs-curve-number'
    );
    let model: GPURasterInfiltrationModel;
    if (method === 'green-ampt') {
      const bands = captureConstructionFields(sourceModel, [
        'hydraulicConductivity',
        'wettingFrontSuctionHead',
        'moistureDeficit'
      ]);
      model = {
        method,
        hydraulicConductivity: captureOptionalBand(
          'hydraulicConductivity',
          bands.hydraulicConductivity
        ),
        wettingFrontSuctionHead: captureOptionalBand(
          'wettingFrontSuctionHead',
          bands.wettingFrontSuctionHead
        ),
        moistureDeficit: captureOptionalBand('moistureDeficit', bands.moistureDeficit)
      };
    } else {
      model = {method, curveNumber: captureOptionalBand('curveNumber', sourceModel.curveNumber)};
    }

    validateRequirement(id, captured.state != null, 'state must supply an eventDepths view');
    const state = captureConstructionFields(captured.state, ['eventDepths']);
    validateRequirement(
      id,
      captured.output != null,
      'output must supply three raster views, validity and status'
    );
    const destinations = captureConstructionFields(captured.output, [
      ...OUTPUT_FIELDS,
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      destinations.status != null,
      'output.status must supply iteration status views'
    );
    validateStatusFields(
      id,
      destinations.status,
      STATUS_FIELDS,
      field => `output.status.${String(field)} is unsupported`
    );
    const status = captureConstructionFields(destinations.status, STATUS_FIELDS);
    const output = {...destinations, status};
    const writablePorts: Port[] = [
      ['state.eventDepths', state.eventDepths, 'float32x4', cellCount],
      ...OUTPUT_FIELDS.map(name => [`output.${name}`, output[name], 'float32', cellCount] as const),
      ['output.validity', output.validity, 'uint32', cellCount],
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, status[name], 'uint32', 1] as const)
    ];

    const owners = new Map<unknown, string>();
    for (const [name, view, format, length] of inputPorts) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      owners.set(getGraphViewBufferIdentity(view), name);
    }
    for (const [name, band] of inputBands) {
      if (band.storage.kind === 'texture') {
        validateRequirement(
          id,
          band.storage.view != null,
          `${name}.storage.view must be a texture view`
        );
        validateRasterTextureBand(`${id} ${name}`, band, grid);
      } else {
        // The public raster contract validates the raw nodata range and shared graph ownership.
        new GPURaster({id: `${id} ${name}`, metadata: grid, bands: [band]});
      }
    }
    for (const [name, view, format, length] of writablePorts) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      if (name === 'state.eventDepths') {
        validateRequirement(
          id,
          !view.buffer.transient,
          `${name} must use a persistent (non-transient) graph buffer`
        );
      }
      const identity = getGraphViewBufferIdentity(view);
      const owner = owners.get(identity);
      validateRequirement(
        id,
        owner === undefined,
        `${name} must use a distinct physical buffer; conflicts with ${owner}`
      );
      owners.set(identity, name);
    }

    this.estimatedCommandNodeCount =
      4 + inputBands.length + getInfiltrationReductionNodeCount(cellCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.cellCount = cellCount;
    this.inputPorts = inputPorts;
    this.inputBands = inputBands;
    this.writablePorts = writablePorts;
    this.props = {...captured, grid, rainfall, model, state, output, maximumIterations};
    this.raster = new GPURaster({
      id: `${id}-output`,
      metadata: grid,
      bands: OUTPUT_FIELDS.map(name => ({
        id: name,
        format: 'float32',
        storage: {kind: 'buffer', values: output[name]},
        validity: output.validity
      }))
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const ports = [...this.inputPorts, ...this.writablePorts];
    const views = ports.map(([, view]) => view);
    validateGraphViewsBelongToGraph(id, graph, views);
    for (const [, band] of this.inputBands) validateRasterBandBelongsToGraph(id, graph, band, []);
    return getInfiltrationCommandNodes(
      graph,
      id,
      props,
      cellCount,
      Object.fromEntries(ports.map(([name, view]) => [name, view]))
    );
  }
}
