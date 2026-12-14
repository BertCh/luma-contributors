// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUDatumKey,
  isGraphDataView,
  resolveGPUSpatialContext,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type GPUApproximationStatusPort,
  type GPUCompletenessStatusPort,
  type GPURasterCellSizeMode,
  type GPUSpatialContext,
  type GPUUncertaintyStatusPort
} from '@luma-contributors/analysis/analysis-core';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateStatusFields} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBandViews,
  snapshotRasterBand,
  validateRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {validateRasterWritableDispatches} from '../../raster-analysis/raster-grid/raster-view-validation';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {createTerrainNoiseNodes, type TerrainNoiseKernelProps} from './terrain-noise-kernels';
import {
  GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT,
  GPU_TERRAIN_NOISE_MAXIMUM_PROFILE_SAMPLES,
  GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT,
  GPU_TERRAIN_NOISE_OCTAVE_BANDS,
  GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
  resolveTerrainNoiseGrid,
  validateTerrainNoiseCRS
} from './terrain-noise-parameters';

const STATUS_FIELDS = ['complete', 'approximation'] as const;
const AREA_STATUS_FIELDS = [...STATUS_FIELDS, 'unresolvedCount'] as const;
/** Six acoustic passes, two possible raster conversions and allowance for the final reduction. */
const MAXIMUM_TERRAIN_NOISE_COMMAND_NODES = 16;
/** One barrier raster conversion and one pass to pack optional profile inputs. */
const TERRAIN_NOISE_BARRIER_COMMAND_NODES = 2;
/** One weighting pass plus up to three uint32 reduction levels and one publication pass. */
const TERRAIN_NOISE_AREA_COMMAND_NODES = 5;
/** Two DEM bindings, a packed raster, positions, spectra, settings and pair levels. */
const TERRAIN_NOISE_BARRIER_PROFILE_BINDINGS = 7;
/** Both upstream band canonicalization routes dispatch fixed 8×8 workgroups. */
const ACOUSTIC_RASTER_CONVERSION_TILE_SIZE = 8;

function snapshotNoiseBand(id: string, name: string, band: GPURasterBand): GPURasterBand {
  validateRequirement(
    id,
    band !== null && typeof band === 'object',
    `${name} must supply a raster band`
  );
  // Guard storage at the shared snapshot's single read, preserving getter receivers
  // and the raster band's discriminated relationship between format and storage.
  return Object.freeze(
    snapshotRasterBand(
      new Proxy(band, {
        get(target, field) {
          const value: unknown = Reflect.get(target, field);
          if (field === 'storage') {
            validateRequirement(
              id,
              value !== null && typeof value === 'object',
              `${name}.storage must supply buffer or texture storage`
            );
          }
          return value;
        }
      })
    )
  );
}

/** Caller-owned receiver outputs, indexed in raster row-major order. */
export type GPUTerrainNoisePropagationOutput = {
  /** A-weighted sound pressure level, in dB(A). NaN for unresolved cells, -Infinity for silence. */
  soundPressureLevel: GraphDataView<'float32'>;
  /** 1 when all requested paths for the cell resolved, 0 otherwise. */
  validity: GraphDataView<'uint32'>;
  /**
   * Optional uint32 per receiver. Set to 1 for a resolved level with any non-silent path longer
   * than 1,000 metres in 3D. Unresolved receivers and silence have flag 0.
   */
  outOfRange?: GraphDataView<'uint32'>;
  /**
   * One uint32 word per field. Complete certifies coverage of the requested approximate model.
   * Area mode also requires unresolvedCount, the number of unresolved receiver/element pairs.
   */
  status: Required<GPUCompletenessStatusPort & GPUApproximationStatusPort> &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>;
};

export type GPUTerrainNoisePropagationProps = {
  /** Prefix for graph resources. Defaults to terrain-noise-propagation. */
  id?: string;
  grid: GPURasterMetadata;
  /**
   * Uniform (default) uses an orthogonal metric grid in metres. Geographic and web-mercator
   * apply the WGS84 ground scale at the middle row of each ray and require axis-aligned pixels.
   * Explicit angular CRS declarations require geographic mode. Explicit CRS declarations
   * must match the selected latitude-dependent mode.
   */
  cellSizeMode?: GPURasterCellSizeMode;
  /** World grid context. Sources use pixel-center coordinates in every mode. */
  spatialContext?: GPUSpatialContext;
  /** DEM, with calibrated ordinates in metres. */
  elevation: GPURasterBand;
  /**
   * Optional calibrated barrier height in metres above the DEM, on the same grid. Zero represents
   * bare terrain. Bilinear interior screening samples require each contributing corner to have a
   * finite height in [0, 2^116] metres. Values outside that range leave the path unresolved.
   * Source and receiver altitudes use elevation alone.
   */
  barrierHeight?: GPURasterBand;
  /** Optional calibrated ground factor G in [0, 1], on the same grid as elevation. */
  groundFactor?: GPURasterBand;
  /**
   * One packed float32x3 row per point source or area element: [column, row, height above DEM in metres].
   * Integer column/row coordinates refer to pixel centers. Fractional positions within the
   * range of pixel centers are allowed.
   */
  sourcePositions: GraphDataView<'float32x3'>;
  /**
   * Source-major packed float32 spectra, eight bands per position. Point mode uses dB re 1 pW.
   * Area mode uses dB re 1 pW/m² at each quadrature point. -Infinity is silent.
   */
  sourceSoundPowerLevels: GraphDataView<'float32'>;
  /**
   * Optional area-source mode. Supply one packed float32 area in m² per quadrature point.
   * Weights are integrated as supplied. Each weight must be positive, finite and at least 2^-126.
   * An invalid weight leaves its path unresolved at every receiver. Requires
   * output.status.unresolvedCount, one uint32 counting all unresolved receiver/element pairs.
   */
  sourceAreaWeights?: GraphDataView<'float32'>;
  /** Packed float32 settings with cellSizeMode matching this contributor, as returned by the packer. */
  parameters: GraphDataView<'float32'>;
  /**
   * Maximum distinct interior sample positions per ray, 0–256. Defaults to 128.
   * Screened rays with a barrier band revisit those positions once. Zero disables interior sampling.
   */
  maximumProfileSamples?: number;
  output: GPUTerrainNoisePropagationOutput;
};

/**
 * Estimated outdoor point- and area-source levels using simplified ISO 9613-2:1996 ground and
 * single-edge diffraction terms. Uses one path-averaged G for the three ground regions and a
 * single vertical diffraction path. Terrain-only screening walks the profile once, comparing
 * clearance with the running maximum and keeping the greatest path excess among ties as it goes.
 * With a barrier band, screened rays revisit their profile to resolve ties against the final
 * maximum. The model uses Kmet = 1, isotropic sources, straight rays and no reflection paths.
 * A coarse profile budget can miss narrow obstructions. Area mode applies the same attenuation
 * to caller-supplied quadrature points, weighting their received energies by area. One unresolved
 * path invalidates its receiver. These are screening estimates, without ISO conformance claims.
 *
 * Compile-time: grid dimensions, pixel interpretation, cellSizeMode, spatialContext, profile
 * budget, view layouts, area mode and presence of optional barrier and ground-factor rasters. Per-frame:
 * affine-derived cell sizes and row edges, receiver height, scalar G, absorption, source
 * positions/heights, spectra, area weights, and raster values and validity.
 */
export class GPUTerrainNoisePropagation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: TerrainNoiseKernelProps;

  constructor(props: GPUTerrainNoisePropagationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'spatialContext',
      'elevation',
      'barrierHeight',
      'groundFactor',
      'sourcePositions',
      'sourceSoundPowerLevels',
      'sourceAreaWeights',
      'parameters',
      'maximumProfileSamples',
      'output'
    ]);
    const id = captured.id ?? 'terrain-noise-propagation';
    this.id = id;
    validateRequirement(
      id,
      captured.output != null,
      'output must supply soundPressureLevel, validity and status'
    );
    const {grid, cellCount, cellSizeMode} = resolveTerrainNoiseGrid(
      id,
      captured.grid,
      captured.cellSizeMode
    );
    const elevation = snapshotNoiseBand(id, 'elevation', captured.elevation);
    const barrierHeight =
      captured.barrierHeight === undefined
        ? undefined
        : snapshotNoiseBand(id, 'barrierHeight', captured.barrierHeight);
    const groundFactor =
      captured.groundFactor === undefined
        ? undefined
        : snapshotNoiseBand(id, 'groundFactor', captured.groundFactor);
    const outputFields = captureConstructionFields(captured.output, [
      'soundPressureLevel',
      'validity',
      'outOfRange',
      'status'
    ]);
    const areaMode = captured.sourceAreaWeights !== undefined;
    const statusFieldNames = areaMode
      ? 'complete, approximation and unresolvedCount'
      : 'complete and approximation';
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      `output.status must provide ${statusFieldNames} views`
    );
    validateStatusFields(
      id,
      outputFields.status,
      areaMode ? AREA_STATUS_FIELDS : STATUS_FIELDS,
      key =>
        `output.status must contain only ${statusFieldNames} views (${String(key)} is unsupported)`
    );
    const status = Object.freeze({
      ...captureConstructionFields(outputFields.status, STATUS_FIELDS),
      ...(areaMode ? captureConstructionFields(outputFields.status, ['unresolvedCount']) : {})
    });
    const output = Object.freeze({...outputFields, status});

    const maximumProfileSamples = captured.maximumProfileSamples ?? 128;

    const geographic = cellSizeMode === 'geographic';
    const spatialContext = resolveGPUSpatialContext(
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
      !geographic ||
        spatialContext.datum === undefined ||
        getGPUDatumKey(spatialContext.datum) === 'EPSG:4326',
      'spatialContext.datum must be WGS84 for geographic raster scaling'
    );
    if (cellSizeMode === 'web-mercator' && spatialContext.frame) {
      const {frame} = spatialContext;
      validateRequirement(
        id,
        frame.kind === 'crs',
        'spatialContext.frame.kind must be crs for EPSG:3857 cell sizes'
      );
      if (frame.crs !== undefined) {
        validateTerrainNoiseCRS(id, 'spatialContext.frame.crs', cellSizeMode, frame.crs);
      }
    }
    const metersPerUnit = spatialContext.frame?.unit?.metersPerUnit;
    validateRequirement(
      id,
      metersPerUnit === undefined || metersPerUnit === 1,
      'spatialContext.frame.unit.metersPerUnit must be 1 for a metric raster grid'
    );
    validateCapacity(
      id,
      'maximumProfileSamples',
      maximumProfileSamples,
      0,
      GPU_TERRAIN_NOISE_MAXIMUM_PROFILE_SAMPLES
    );

    validateSinglePackedView(captured.sourcePositions, ['float32x3'], `${id} sourcePositions`);
    const sourceCount = captured.sourcePositions.length;
    validateCapacity(
      id,
      'sourcePositions.length',
      sourceCount,
      1,
      GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT
    );
    validateCapacity(
      id,
      'grid receiver count × sourcePositions.length',
      cellCount * sourceCount,
      1,
      GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT
    );
    if (areaMode) {
      const {sourceAreaWeights} = captured;
      const {unresolvedCount} = status;
      validateRequirement(
        id,
        isGraphDataView(sourceAreaWeights),
        'sourceAreaWeights must be a packed float32 view with one row per source position'
      );
      validateViewLength(id, 'sourceAreaWeights', sourceAreaWeights, sourceCount);
      validateSinglePackedView(sourceAreaWeights, ['float32'], `${id} sourceAreaWeights`);
      validateRequirement(
        id,
        isGraphDataView(unresolvedCount),
        'output.status.unresolvedCount must be a packed uint32 view with 1 row in area mode'
      );
      validateViewLength(id, 'output.status.unresolvedCount', unresolvedCount, 1);
      validateSinglePackedView(unresolvedCount, ['uint32'], `${id} output.status.unresolvedCount`);
    }
    for (const [name, view, format, length] of [
      [
        'sourceSoundPowerLevels',
        captured.sourceSoundPowerLevels,
        'float32',
        sourceCount * GPU_TERRAIN_NOISE_OCTAVE_BANDS.length
      ],
      ['parameters', captured.parameters, 'float32', GPU_TERRAIN_NOISE_PARAMETER_LENGTH],
      ['output.soundPressureLevel', output.soundPressureLevel, 'float32', cellCount],
      ['output.validity', output.validity, 'uint32', cellCount],
      ['output.status.complete', status.complete, 'uint32', 1],
      ['output.status.approximation', status.approximation, 'uint32', 1]
    ] as const) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
    }
    if (output.outOfRange !== undefined) {
      validateViewLength(id, 'output.outOfRange', output.outOfRange, cellCount);
      validateSinglePackedView(output.outOfRange, ['uint32'], `${id} output.outOfRange`);
    }

    for (const [name, band] of Object.entries({elevation, groundFactor, barrierHeight})) {
      if (!band) continue;
      const label = `${id} ${name}`;
      if (name === 'barrierHeight') {
        const {storage} = band;
        if (storage.kind === 'buffer') {
          validateRequirement(
            id,
            isGraphDataView(storage.values),
            'barrierHeight.storage.values must supply a graph data view'
          );
        } else if (storage.kind === 'texture') {
          validateRequirement(
            id,
            storage.view?.texture != null,
            'barrierHeight.storage.view must supply a graph texture view'
          );
        }
      }
      validateRasterBand(band, grid, label);
      validateRasterTextureBand(label, band, grid);
      if (band.storage.kind === 'buffer') {
        validateViewLength(id, `${name}.storage.values`, band.storage.values, cellCount);
        validateSinglePackedView(band.storage.values, [band.format], `${label}.storage.values`);
        // The public raster validates buffer layout and the encoding of its no-data sentinel.
        new GPURaster({id: label, metadata: grid, bands: [band]});
      }
      if (band.validity) {
        validateViewLength(id, `${name}.validity`, band.validity, cellCount);
        validateSinglePackedView(band.validity, ['uint32'], `${label}.validity`);
      }
      if (band.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, band.scale);
      if (band.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, band.offset);
    }
    const receiverOutputs = [
      output.soundPressureLevel,
      output.validity,
      status.approximation,
      ...(output.outOfRange ? [output.outOfRange] : [])
    ];
    const countOutputs = status.unresolvedCount ? [status.unresolvedCount] : [];
    validateRasterWritableDispatches(
      id,
      [
        captured.sourcePositions,
        captured.sourceSoundPowerLevels,
        ...(captured.sourceAreaWeights ? [captured.sourceAreaWeights] : []),
        captured.parameters,
        ...getRasterBandViews(elevation),
        ...(groundFactor ? getRasterBandViews(groundFactor) : []),
        ...(barrierHeight ? getRasterBandViews(barrierHeight) : [])
      ],
      [...receiverOutputs, status.complete, ...countOutputs],
      [
        {inputs: [], outputs: receiverOutputs},
        // The public reduction requires distinct input and output buffers across its passes.
        {inputs: [output.validity], outputs: [status.complete]},
        // Count publication reads transient reduction partials. Weights are read in a separate pass.
        {inputs: [], outputs: countOutputs}
      ]
    );
    this.estimatedCommandNodeCount =
      MAXIMUM_TERRAIN_NOISE_COMMAND_NODES +
      (barrierHeight ? TERRAIN_NOISE_BARRIER_COMMAND_NODES : 0) +
      (areaMode ? TERRAIN_NOISE_AREA_COMMAND_NODES : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = Object.freeze({
      ...captured,
      grid,
      elevation,
      barrierHeight,
      groundFactor,
      output,
      cellSizeMode,
      maximumProfileSamples,
      spatialContext
    });
  }

  /** Declare the profile, energetic reduction and receiver publication passes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {width, height} = props.grid;
    const cellCount = width * height;
    const limits = graph.device.limits;
    const tileSize = ACOUSTIC_RASTER_CONVERSION_TILE_SIZE;
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= tileSize &&
        limits.maxComputeWorkgroupSizeY >= tileSize &&
        limits.maxComputeInvocationsPerWorkgroup >= tileSize * tileSize,
      `grid raster conversion requires ${tileSize}×${tileSize} workgroups with ${tileSize * tileSize} invocations`
    );
    validateCapacity(
      id,
      'grid.width raster conversion workgroups',
      Math.ceil(width / tileSize),
      1,
      limits.maxComputeWorkgroupsPerDimension
    );
    validateCapacity(
      id,
      'grid.height raster conversion workgroups',
      Math.ceil(height / tileSize),
      1,
      limits.maxComputeWorkgroupsPerDimension
    );
    validateTerrainBindings(graph, id, props, {
      'canonical raster': 4 * cellCount,
      'barrierHeight profile raster': props.barrierHeight
        ? (props.groundFactor ? 8 : 4) * cellCount
        : 0,
      'receiver segment offsets': 4 * (cellCount + 1),
      'receiver/source pairs':
        (props.output.outOfRange ? 8 : 4) * cellCount * props.sourcePositions.length,
      'unresolved receiver/element flags': props.sourceAreaWeights
        ? 4 * cellCount * props.sourcePositions.length
        : 0
    });
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    if (props.groundFactor) validateRasterBandBelongsToGraph(id, graph, props.groundFactor, []);
    if (props.barrierHeight) {
      validateRasterBandBelongsToGraph(`${id} barrierHeight`, graph, props.barrierHeight, []);
      validateRequirement(
        id,
        limits.maxStorageBuffersPerShaderStage >= TERRAIN_NOISE_BARRIER_PROFILE_BINDINGS,
        `barrierHeight profiles require maxStorageBuffersPerShaderStage of at least ${TERRAIN_NOISE_BARRIER_PROFILE_BINDINGS}`
      );
    }
    validateGraphViewsBelongToGraph(id, graph, [
      props.sourcePositions,
      props.sourceSoundPowerLevels,
      ...(props.sourceAreaWeights ? [props.sourceAreaWeights] : []),
      props.parameters,
      props.output.soundPressureLevel,
      props.output.validity,
      props.output.status.complete,
      props.output.status.approximation,
      ...(props.output.status.unresolvedCount ? [props.output.status.unresolvedCount] : []),
      ...(props.output.outOfRange ? [props.output.outOfRange] : [])
    ]);
    return createTerrainNoiseNodes(graph, id, props);
  }
}
