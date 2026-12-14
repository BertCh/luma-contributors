// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUDatumKey,
  type GPUApproximationStatusPort,
  type GPUCompletenessStatusPort,
  type GPURasterCellSizeMode,
  type GPUSpatialContext,
  resolveGPUSpatialContext,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView,
  GPUGraphTextureView as GraphTextureView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  getRasterBandViews,
  snapshotRasterBand,
  validateRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterBuffersDistinct,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  createTerrainRadioNodes,
  TERRAIN_RADIO_REQUIRED_STORAGE_BINDINGS
} from './terrain-radio-kernels';
import {
  GPU_TERRAIN_RADIO_MAXIMUM_PAIR_COUNT,
  GPU_TERRAIN_RADIO_MAXIMUM_PROFILE_SAMPLES,
  GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT,
  GPU_TERRAIN_RADIO_PARAMETER_LENGTH,
  resolveTerrainRadioGrid,
  validateTerrainRadioCRS
} from './terrain-radio-parameters';

const STATUS_FIELDS = ['complete', 'approximation'] as const;
// One conversion, five radio kernels, up to three segmented reductions, and the global
// completeness reduction (at most three levels plus finalization for the named pair cap).
const MAXIMUM_RADIO_COMMAND_NODES = 13;
const RASTER_CONVERSION_TILE_SIZE = 8;
const REDUCTION_WORKGROUP_SIZE = 256;
const DEFAULT_PROFILE_SAMPLES = 128;

export type GPUTerrainRadioCoverageOutput = {
  /** Per-cell dBm. NaN when no usable link reached the cell. */
  receivedPower: GraphDataView<'float32'>;
  /** Zero-based row of the strongest usable transmitter. Ties prefer the lowest row. Missing: 0xffffffff. */
  bestServerIndex: GraphDataView<'uint32'>;
  /** One when the best server has no terrain above its sight line beyond roundoff. Zero if blocked or invalid. */
  lineOfSight: GraphDataView<'uint32'>;
  /** One when the cell has a usable link, including results based on capped profiles or a subset of links. */
  validity: GraphDataView<'uint32'>;
  status: Required<GPUCompletenessStatusPort & GPUApproximationStatusPort>;
};

export type GPUTerrainRadioCoverageProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Calibrated elevation must be in metres. Its validity and no-data sentinel participate in sampling. */
  elevation: GPURasterBand;
  /** Pixel-center coordinates in the grid's frame: uniform and Web Mercator are planar, geographic is WGS84. */
  spatialContext?: GPUSpatialContext;
  /** Defaults to uniform for metre grids. Declared angular grids require geographic mode. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Packed [column, row, antenna height above terrain in metres]. Fractional positions are supported. */
  transmitterPositions: GraphDataView<'float32x3'>;
  /** One packed [EIRP in dBm, carrier frequency in Hz] row per position. */
  transmitterSignals: GraphDataView<'float32x2'>;
  /** Packed by getGPUTerrainRadioCoverageParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Interior samples per profile, 0–256. Defaults to 128. A capped profile is sampled more coarsely. */
  maximumProfileSamples?: number;
  /** Dominant knife edge alone or Deygout with up to three edges. Defaults to 'deygout'. */
  diffractionMethod?: 'single-knife-edge' | 'deygout';
  /** Strongest link or sum of incoherent received powers. Defaults to 'max'. */
  aggregation?: 'max' | 'energetic-sum';
  output: GPUTerrainRadioCoverageOutput;
};

/**
 * Samples bounded terrain profiles in parallel over receiver cells and transmitters.
 * The raster affine defines the ground metric and row order. Distances in geographic and Web
 * Mercator modes use the WGS84 scale at the ray midpoint. Free-space loss uses slant distance.
 * Diffraction uses signed angles and slant edge distances after adding the effective-Earth bulge.
 * When the primary edge contributes loss, Deygout can add one terrain crest per subpath.
 * Subsidiary crests are identified where the sampled ground slope decreases.
 *
 * Compile-time: grid shape, band encoding and layout, cell-size mode, spatial context, profile
 * budget, diffraction method, aggregation and all view shapes. Per-frame: DEM, transmitter and
 * parameter view contents. Outputs are caller-owned and contain exactly width × height rows.
 *
 * status.approximation is always 1 for the sampled knife-edge model. status.complete is 1 only
 * when all requested links were evaluable at the nominal sample density, before the profile cap.
 * An invalid or range-excluded link lowers complete and is omitted from aggregation. A capped
 * profile lowers complete and still contributes when its sampled elevations are usable.
 */
export class GPUTerrainRadioCoverage implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = MAXIMUM_RADIO_COMMAND_NODES;
  private readonly props: Required<Omit<GPUTerrainRadioCoverageProps, 'id' | 'spatialContext'>>;

  constructor(props: GPUTerrainRadioCoverageProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'elevation',
      'spatialContext',
      'cellSizeMode',
      'transmitterPositions',
      'transmitterSignals',
      'parameters',
      'maximumProfileSamples',
      'diffractionMethod',
      'aggregation',
      'output'
    ]);
    const id = captured.id ?? 'terrain-radio-coverage';
    const identity = {id, contributor: 'GPUTerrainRadioCoverage'};
    this.id = id;
    const {grid, cellCount, cellSizeMode} = resolveTerrainRadioGrid(
      id,
      captured.grid,
      captured.cellSizeMode
    );
    const geographic = cellSizeMode === 'geographic';
    const context = resolveGPUSpatialContext(
      id,
      captured.spatialContext ??
        (geographic ? {coordinateSpace: 'longitude-latitude', metric: 'none'} : undefined),
      geographic
        ? {
            coordinateSpaces: ['longitude-latitude'],
            metrics: ['none'],
            edgeModels: ['linear'],
            units: ['meters']
          }
        : {
            coordinateSpaces: ['planar'],
            metrics: ['native'],
            units: ['native', 'meters'],
            measure: 'distance'
          }
    );
    validateRequirement(
      id,
      !geographic || context.datum === undefined || getGPUDatumKey(context.datum) === 'EPSG:4326',
      'spatialContext.datum must be WGS84 for geographic cell sizes'
    );
    const metersPerUnit = context.frame?.unit?.metersPerUnit;
    validateRequirement(
      id,
      metersPerUnit === undefined || metersPerUnit === 1,
      'spatialContext.frame.unit.metersPerUnit must be 1 for a metric raster grid'
    );
    if (cellSizeMode === 'web-mercator' && context.frame) {
      const {frame} = context;
      validateRequirement(
        id,
        frame.kind === 'crs',
        'spatialContext.frame.kind must be crs for web-mercator cell sizes'
      );
      if (frame.crs !== undefined) {
        validateTerrainRadioCRS(id, 'spatialContext.frame.crs', frame.crs, cellSizeMode);
      }
    }

    const maximumProfileSamples = captured.maximumProfileSamples ?? DEFAULT_PROFILE_SAMPLES;
    const diffractionMethod = captured.diffractionMethod ?? 'deygout';
    const aggregation = captured.aggregation ?? 'max';
    validateCapacity(
      id,
      'maximumProfileSamples',
      maximumProfileSamples,
      0,
      GPU_TERRAIN_RADIO_MAXIMUM_PROFILE_SAMPLES
    );
    validateRequirement(
      id,
      diffractionMethod === 'single-knife-edge' || diffractionMethod === 'deygout',
      'diffractionMethod must be single-knife-edge or deygout'
    );
    validateRequirement(
      id,
      aggregation === 'max' || aggregation === 'energetic-sum',
      'aggregation must be max or energetic-sum'
    );

    validateRequirement(
      id,
      captured.elevation != null && typeof captured.elevation === 'object',
      'elevation must supply a raster band'
    );
    // Guard the shared snapshot's single read of the storage descriptor. Validate its captured
    // view before passing it to raster helpers that dereference the view.
    const elevation = snapshotRasterBand(
      new Proxy(captured.elevation, {
        get(target, field, receiver) {
          const value: unknown = Reflect.get(target, field, receiver);
          if (field === 'storage') {
            validateRequirement(
              id,
              value !== null && typeof value === 'object',
              'elevation.storage must be a buffer or texture'
            );
          }
          return value;
        }
      })
    );
    const {storage} = elevation;
    validateRequirement(
      id,
      storage.kind === 'buffer' || storage.kind === 'texture',
      'elevation.storage must be a buffer or texture'
    );
    if (storage.kind === 'buffer') {
      validateViewLength(id, 'elevation.storage.values', storage.values, cellCount);
      validateSinglePackedView(
        storage.values,
        [elevation.format],
        identity,
        'elevation.storage.values'
      );
    } else {
      validateRequirement(
        id,
        storage.view instanceof GraphTextureView,
        'elevation.storage.view must be a graph texture view'
      );
    }
    const elevationLabel = `${id} elevation`;
    validateRasterBand(elevation, grid, elevationLabel);
    if (elevation.validity) {
      validateViewLength(id, 'elevation.validity', elevation.validity, cellCount);
      validateSinglePackedView(elevation.validity, ['uint32'], identity, 'elevation.validity');
    }
    if (elevation.scale !== undefined) validateFiniteNumber(id, 'elevation.scale', elevation.scale);
    if (elevation.offset !== undefined)
      validateFiniteNumber(id, 'elevation.offset', elevation.offset);
    if (storage.kind === 'buffer') {
      new GPURaster({id: elevationLabel, metadata: grid, bands: [elevation]});
    } else {
      validateRasterTextureBand(elevationLabel, elevation, grid);
    }

    validateSinglePackedView(
      captured.transmitterPositions,
      ['float32x3'],
      identity,
      'transmitterPositions'
    );
    const transmitterCount = captured.transmitterPositions.length;
    validateCapacity(
      id,
      'transmitterPositions.length',
      transmitterCount,
      1,
      GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT
    );
    validateCapacity(
      id,
      'grid receiver count × transmitterPositions.length',
      cellCount * transmitterCount,
      1,
      GPU_TERRAIN_RADIO_MAXIMUM_PAIR_COUNT
    );

    validateRequirement(
      id,
      captured.output != null,
      'output must supply coverage views and status'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'receivedPower',
      'bestServerIndex',
      'lineOfSight',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null &&
        Reflect.ownKeys(outputFields.status).every(key =>
          STATUS_FIELDS.some(field => field === key)
        ),
      'output.status must contain only complete and approximation views'
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureConstructionFields(outputFields.status, STATUS_FIELDS)
    });
    for (const [name, view, format, length] of [
      ['transmitterSignals', captured.transmitterSignals, 'float32x2', transmitterCount],
      ['parameters', captured.parameters, 'float32', GPU_TERRAIN_RADIO_PARAMETER_LENGTH],
      ['output.receivedPower', output.receivedPower, 'float32', cellCount],
      ['output.bestServerIndex', output.bestServerIndex, 'uint32', cellCount],
      ['output.lineOfSight', output.lineOfSight, 'uint32', cellCount],
      ['output.validity', output.validity, 'uint32', cellCount],
      ['output.status.complete', output.status.complete, 'uint32', 1],
      ['output.status.approximation', output.status.approximation, 'uint32', 1]
    ] as const) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], identity, name);
    }
    validateRasterBuffersDistinct(
      id,
      [
        output.receivedPower,
        output.bestServerIndex,
        output.lineOfSight,
        output.validity,
        output.status.complete,
        output.status.approximation
      ],
      [
        ...getRasterBandViews(elevation),
        captured.transmitterPositions,
        captured.transmitterSignals,
        captured.parameters
      ]
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = Object.freeze({
      grid,
      elevation,
      cellSizeMode,
      transmitterPositions: captured.transmitterPositions,
      transmitterSignals: captured.transmitterSignals,
      parameters: captured.parameters,
      maximumProfileSamples,
      diffractionMethod,
      aggregation,
      output
    });
  }

  /** Declares terrain conversion, link profiles, transmitter reductions and coverage publication. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {width, height} = props.grid;
    const cellCount = width * height;
    const {limits} = graph.device;
    validateRequirement(
      id,
      limits.maxStorageBuffersPerShaderStage >= TERRAIN_RADIO_REQUIRED_STORAGE_BINDINGS,
      `maxStorageBuffersPerShaderStage must be at least ${TERRAIN_RADIO_REQUIRED_STORAGE_BINDINGS} for radio coverage (received ${limits.maxStorageBuffersPerShaderStage})`
    );
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= REDUCTION_WORKGROUP_SIZE &&
        limits.maxComputeWorkgroupSizeY >= RASTER_CONVERSION_TILE_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= REDUCTION_WORKGROUP_SIZE,
      `grid raster conversion and transmitter reductions require ${REDUCTION_WORKGROUP_SIZE} x invocations and ${RASTER_CONVERSION_TILE_SIZE} y invocations per workgroup dimension`
    );
    for (const [name, size] of [
      ['width', width],
      ['height', height]
    ] as const) {
      validateCapacity(
        id,
        `grid.${name} raster conversion workgroups`,
        Math.ceil(size / RASTER_CONVERSION_TILE_SIZE),
        1,
        limits.maxComputeWorkgroupsPerDimension
      );
    }
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    validateGraphViewsBelongToGraph(id, graph, [
      props.transmitterPositions,
      props.transmitterSignals,
      props.parameters,
      props.output.receivedPower,
      props.output.bestServerIndex,
      props.output.lineOfSight,
      props.output.validity,
      props.output.status.complete,
      props.output.status.approximation
    ]);
    validateTerrainBindings(graph, id, props, {
      'canonical raster': 4 * cellCount,
      'receiver segment offsets': 4 * (cellCount + 1),
      'receiver/transmitter pairs': 4 * cellCount * props.transmitterPositions.length
    });
    return createTerrainRadioNodes(graph, id, props);
  }
}
