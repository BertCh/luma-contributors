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
import {
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  getGPUDatumKey,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  GPU_ELLIPSOIDAL_VERTICAL_DATUM,
  type GPUVerticalDatumMetadata
} from '../../analysis-core/contracts/vertical-datum';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  captureGridTuple,
  GPUDatumGridTransform,
  validateDatumGridCoordinates,
  validateDatumGridTileExtent,
  type GPUDatumGrid
} from '../../geospatial-analysis/datum-grid-transform/gpu-datum-grid-transform';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterBuffersDistinct,
  validateRasterTextureBand
} from '../raster-band-utils';
import {validateRasterExpansionBand} from '../raster-expansion-utils';
import {
  validateRasterBandConversionDispatch,
  validateRasterStorageBindings
} from '../raster-grid/raster-storage-preflight';
import {MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH} from '../raster-reprojection/raster-reprojection-filters';
import {
  getGeoidGroundKernel,
  getOrthorectificationKernel,
  type OrthorectificationMethod
} from './orthorectification-kernels';
import {
  GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH,
  ORTHORECTIFICATION_ID,
  validateOrthorectificationGroundCRS,
  validateOrthorectificationGroundGrid
} from './orthorectification-parameters';

const OPERATION = 'GPURasterOrthorectification';
// A packed datum position or datum-grid shift takes 12 bytes; reserve 256 for alignment.
export const GPU_RASTER_ORTHORECTIFICATION_MAXIMUM_CELL_COUNT = Math.floor(
  (GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE - 256) / 12
);
// Single-band planes need four bytes per cell and can start at an aligned binding prefix.
const MAXIMUM_BAND_CELL_COUNT = Math.floor((GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE - 256) / 4);

/** One static geoid lattice in the camera's geographic coordinates. */
export type GPURasterOrthorectificationGeoid = {
  /** The datum of the orthometric DEM, for example EPSG:5773. */
  sourceVerticalDatum: string;
  grid: Pick<GPUDatumGrid, 'width' | 'height' | 'origin' | 'spacing'>;
  /** Row-major [0, 0, N] triples, with N = ellipsoidal minus orthometric meters. */
  samples: GraphDataView<'float32x3'>;
  /** Zero excludes a sample. The datum transform requires all four corners to be valid. */
  validity: GraphDataView<'uint32'>;
};

export type GPURasterOrthorectificationOutput = {
  /** Calibrated image samples, with NaN on invalid cells. */
  values: GraphDataView<'float32'>;
  /** One when the DEM, datum, RPC and required image taps all returned a usable result. */
  validity: GraphDataView<'uint32'>;
};

export type GPURasterOrthorectificationProps = {
  id?: string;
  /** One source image band; the RPC parameter block supplies its pixel geometry. */
  input: GPURasterBand;
  imageWidth: number;
  imageHeight: number;
  /** DEM values after scale and offset must be in meters. */
  elevation: GPURasterBand & GPUVerticalDatumMetadata;
  elevationGrid: GPURasterMetadata;
  /** Explicitly 'ellipsoidal', or a named orthometric datum matched by geoid.sourceVerticalDatum. */
  elevationVerticalDatum: string;
  geoid?: GPURasterOrthorectificationGeoid;
  /** A grid in WGS84 longitude/latitude degrees, on the same CRS and branch as the DEM. */
  destinationGrid: GPURasterMetadata;
  spatialContext?: GPUSpatialContext;
  method?: OrthorectificationMethod;
  /** One complete payload from getGPURasterOrthorectificationParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterOrthorectificationOutput;
};

function snapshotGeoid(id: string, input: GPURasterOrthorectificationGeoid, datum: string) {
  const {sourceVerticalDatum, grid, samples, validity} = captureConstructionFields(input, [
    'sourceVerticalDatum',
    'grid',
    'samples',
    'validity'
  ]);
  validateRequirement(
    id,
    typeof sourceVerticalDatum === 'string' && sourceVerticalDatum.trim().toUpperCase() === datum,
    'geoid.sourceVerticalDatum must match elevationVerticalDatum'
  );
  validateRequirement(
    id,
    grid !== undefined && grid !== null,
    'geoid.grid must be a geoid lattice'
  );
  const {width, height, origin, spacing} = captureConstructionFields(grid, [
    'width',
    'height',
    'origin',
    'spacing'
  ]);
  validateCapacity(id, 'geoid.grid.width', width, 2, MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH);
  validateCapacity(id, 'geoid.grid.height', height, 2, MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH);
  const sampleCount = width * height;
  validateMaximumCount(
    id,
    'geoid.grid cell count',
    sampleCount,
    GPU_RASTER_ORTHORECTIFICATION_MAXIMUM_CELL_COUNT
  );
  const lattice = {
    width,
    height,
    origin: captureGridTuple(id, 'geoid.grid.origin', origin),
    spacing: captureGridTuple(id, 'geoid.grid.spacing', spacing),
    sampleOffset: 0,
    resident: true
  } as const;
  validateDatumGridCoordinates(id, 'geoid.grid', lattice);
  validateDatumGridTileExtent(id, 'geoid.grid', lattice);
  validateSinglePackedView(samples, ['float32x3'], {id, contributor: OPERATION}, 'geoid.samples');
  validateSinglePackedView(validity, ['uint32'], {id, contributor: OPERATION}, 'geoid.validity');
  validateViewLength(id, 'geoid.samples', samples, sampleCount);
  validateViewLength(id, 'geoid.validity', validity, sampleCount);
  return {sourceVerticalDatum, grid: lattice, samples, validity};
}

function validateBand(id: string, name: string, band: GPURasterBand, grid: GPURasterMetadata) {
  validateRasterBand(band, grid, `${id} ${name}`);
  validateRasterExpansionBand(id, name, band);
  const count = grid.width * grid.height;
  if (band.validity) validateViewLength(id, `${name}.validity`, band.validity, count);
  if (band.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, band.scale);
  if (band.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, band.offset);
  if (band.storage.kind === 'buffer') {
    validateViewLength(id, `${name}.storage.values`, band.storage.values, count);
    // Match the published canonicalization pass's format, nodata and graph-owner requirements.
    new GPURaster({id: `${id} ${name}`, metadata: grid, bands: [band]});
  } else {
    validateRasterTextureBand(`${id} ${name}`, band, grid);
  }
}

function needsBandConversion(band: GPURasterBand): boolean {
  return (
    band.storage.kind !== 'buffer' ||
    band.format !== 'float32' ||
    !band.validity ||
    band.scale !== undefined ||
    band.offset !== undefined ||
    band.noDataValue !== undefined
  );
}

function snapshotProps(inputProps: GPURasterOrthorectificationProps) {
  const props = captureConstructionFields(inputProps, [
    'id',
    'input',
    'imageWidth',
    'imageHeight',
    'elevation',
    'elevationGrid',
    'elevationVerticalDatum',
    'geoid',
    'destinationGrid',
    'spatialContext',
    'method',
    'parameters',
    'output'
  ]);
  return {
    ...props,
    input: snapshotRasterBand(props.input),
    elevation: snapshotRasterBand(props.elevation),
    elevationGrid: snapshotRasterGrid(props.elevationGrid),
    destinationGrid: snapshotRasterGrid(props.destinationGrid),
    output: {values: props.output?.values, validity: props.output?.validity}
  };
}

/**
 * Destination-driven RPC00B orthorectification with a bilinearly sampled DEM. Both ground grids
 * are in WGS84 geographic degrees. Area grids are addressed at cell centers; point grids need
 * no half-pixel shift. Image RPC coordinates are pixel-center indices relative to the input tile.
 * Strict validity requires all nonzero-weight DEM and image taps to be valid. Cubic uses the
 * same signed Keys weights and sample magnitude limit (2^122) as raster reprojection.
 *
 * Compile-time: grid shapes and pixel conventions, band descriptors, datum lattice, spatial
 * context, method and view layout. Per-frame: band contents, geoid samples/validity and parameters
 * (camera, tile origin and composed affines). The caller supplies all persistent buffers.
 * Output validity certifies each spatial sample; invalid coverage is part of the dense result.
 */
export class GPURasterOrthorectification implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  private readonly props: ReturnType<typeof snapshotProps>;
  private readonly geoid?: ReturnType<typeof snapshotGeoid>;
  private readonly imageGrid: GPURasterMetadata;
  private readonly cellCount: number;
  private readonly method: OrthorectificationMethod;

  constructor(inputProps: GPURasterOrthorectificationProps) {
    const props = snapshotProps(inputProps);
    const id = props.id ?? ORTHORECTIFICATION_ID;
    this.id = id;
    const identity = {id, contributor: OPERATION};
    const method = props.method ?? 'bilinear';
    validateRequirement(
      id,
      method === 'nearest' || method === 'bilinear' || method === 'cubic',
      'method must be nearest, bilinear or cubic'
    );
    this.method = method;
    this.spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      props.spatialContext ?? GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
      GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT
    );
    validateRequirement(
      id,
      this.spatialContext.datum === undefined ||
        getGPUDatumKey(this.spatialContext.datum) === 'EPSG:4326',
      'spatialContext.datum must be WGS84 when supplied'
    );
    validateCapacity(
      id,
      'imageWidth',
      props.imageWidth,
      1,
      MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH
    );
    validateCapacity(
      id,
      'imageHeight',
      props.imageHeight,
      1,
      MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH
    );
    validateMaximumCount(
      id,
      'imageWidth * imageHeight',
      props.imageWidth * props.imageHeight,
      MAXIMUM_BAND_CELL_COUNT
    );
    this.imageGrid = {
      width: props.imageWidth,
      height: props.imageHeight,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'point'
    };
    const elevationCount = validateOrthorectificationGroundGrid(
      `${id} elevationGrid`,
      props.elevationGrid
    );
    this.cellCount = validateOrthorectificationGroundGrid(
      `${id} destinationGrid`,
      props.destinationGrid
    );
    validateMaximumCount(
      id,
      'elevationGrid.width',
      props.elevationGrid.width,
      MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH
    );
    validateMaximumCount(
      id,
      'elevationGrid.height',
      props.elevationGrid.height,
      MAXIMUM_REPROJECTION_SOURCE_AXIS_LENGTH
    );
    validateMaximumCount(id, 'elevationGrid cell count', elevationCount, MAXIMUM_BAND_CELL_COUNT);
    validateMaximumCount(
      id,
      'destinationGrid cell count',
      this.cellCount,
      GPU_RASTER_ORTHORECTIFICATION_MAXIMUM_CELL_COUNT
    );
    validateOrthorectificationGroundCRS(id, props.elevationGrid, props.destinationGrid);
    validateBand(id, 'input', props.input, this.imageGrid);
    validateBand(id, 'elevation', props.elevation, props.elevationGrid);
    validateRequirement(
      id,
      typeof props.elevationVerticalDatum === 'string' &&
        props.elevationVerticalDatum.trim().length > 0,
      'elevationVerticalDatum must be ellipsoidal or a named orthometric datum'
    );
    const datum = props.elevationVerticalDatum.trim().toUpperCase();
    const bandDatum = props.elevation.verticalDatum;
    validateRequirement(
      id,
      bandDatum === undefined ||
        (typeof bandDatum === 'string' && bandDatum.trim().toUpperCase() === datum),
      'elevation.verticalDatum must match elevationVerticalDatum when given'
    );
    const ellipsoidal = datum === GPU_ELLIPSOIDAL_VERTICAL_DATUM.toUpperCase();
    validateRequirement(
      id,
      ellipsoidal ? props.geoid === undefined : Boolean(props.geoid),
      'geoid must be supplied for an orthometric elevationVerticalDatum and omitted for ellipsoidal'
    );
    this.geoid = props.geoid ? snapshotGeoid(id, props.geoid, datum) : undefined;
    validateSinglePackedView(props.parameters, ['float32'], identity, 'parameters');
    validateViewLength(
      id,
      'parameters',
      props.parameters,
      GPU_RASTER_ORTHORECTIFICATION_PARAMETER_LENGTH
    );
    validateSinglePackedView(props.output.values, ['float32'], identity, 'output.values');
    validateSinglePackedView(props.output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.values', props.output.values, this.cellCount);
    validateViewLength(id, 'output.validity', props.output.validity, this.cellCount);
    validateRasterBuffersDistinct(id, Object.values(props.output), this.getInputViews(props));
    this.props = props;
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, props, imageGrid, cellCount, geoid} = this;
    const {limits} = graph.device;
    const convertImage = needsBandConversion(props.input);
    const convertElevation = needsBandConversion(props.elevation);
    // Preflight both conversion paths before either can register its transient raster planes.
    validateMaximumCount(
      id,
      'sample storage binding count',
      geoid ? 8 : 7,
      limits.maxStorageBuffersPerShaderStage
    );
    if (convertImage)
      validateRasterBandConversionDispatch(id, 'input', limits, props.input, imageGrid);
    if (convertElevation) {
      validateRasterBandConversionDispatch(
        id,
        'elevation',
        limits,
        props.elevation,
        props.elevationGrid
      );
    }
    validateRasterStorageBindings(
      graph,
      id,
      [...this.getInputViews(props), props.output.values, props.output.validity],
      {
        image: imageGrid.width * imageGrid.height * 4,
        elevation: props.elevationGrid.width * props.elevationGrid.height * 4,
        'datum positions': geoid ? 12 * cellCount : 0
      }
    );
    validateRasterBandBelongsToGraph(id, graph, props.input, []);
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    const image = getRasterBufferBandNodes(
      graph,
      `${id}-internal-image`,
      props.input,
      imageGrid,
      convertImage
    );
    const elevation = getRasterBufferBandNodes(
      graph,
      `${id}-internal-dem`,
      props.elevation,
      props.elevationGrid,
      convertElevation
    );
    const nodes = [...image.nodes, ...elevation.nodes];
    const parametersBinding = {
      name: 'parameters',
      view: props.parameters,
      type: 'f32',
      access: 'read'
    } as const;
    let geoidLow: GraphDataView<'float32x3'> | undefined;
    if (geoid) {
      const createPosition = (name: string) => {
        const storage = createContributorTransientView(
          graph,
          `${id}-internal-${name}`,
          'float32',
          3 * cellCount
        );
        return graph.createDataView(storage.buffer, {format: 'float32x3', length: cellCount});
      };
      const groundHigh = createPosition('ground-high');
      const groundLow = createPosition('ground-low');
      const shiftedHigh = createPosition('shifted-high');
      geoidLow = createPosition('shifted-low');
      const status = createContributorTransientView(
        graph,
        `${id}-internal-datum-status`,
        'uint32',
        cellCount
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-ground`,
          operation: OPERATION,
          invocationCount: cellCount,
          bindings: [
            parametersBinding,
            {name: 'groundHigh', view: groundHigh, type: 'f32', access: 'read_write'},
            {name: 'groundLow', view: groundLow, type: 'f32', access: 'read_write'}
          ],
          ...getGeoidGroundKernel(props.destinationGrid.width)
        })
      );
      // Starting from zero height isolates N. Failed datum rows write NaN to the low z word,
      // carrying coverage and grid validity through the 8-binding sampling kernel.
      const transform = new GPUDatumGridTransform({
        id: `${id}-internal-geoid`,
        positions: groundHigh,
        positionsLow: groundLow,
        samples: geoid.samples,
        mask: geoid.validity,
        grids: [geoid.grid],
        operation: 'vertical',
        direction: 'forward',
        heightUnitMeters: 1,
        sourceVerticalReference: geoid.sourceVerticalDatum,
        targetVerticalReference: GPU_ELLIPSOIDAL_VERTICAL_DATUM,
        output: {positions: shiftedHigh, positionsLow: geoidLow, status}
      });
      nodes.push(...transform.getCommandNodes(graph));
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-sample`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          parametersBinding,
          {name: 'source', view: image.band.storage.values, type: 'f32', access: 'read'},
          {name: 'sourceValidity', view: image.band.validity!, type: 'u32', access: 'read'},
          {name: 'elevation', view: elevation.band.storage.values, type: 'f32', access: 'read'},
          {name: 'elevationValidity', view: elevation.band.validity!, type: 'u32', access: 'read'},
          ...(geoidLow
            ? [{name: 'geoidLow', view: geoidLow, type: 'f32', access: 'read'} as const]
            : []),
          {name: 'valuesOut', view: props.output.values, type: 'f32', access: 'read_write'},
          {name: 'validityOut', view: props.output.validity, type: 'u32', access: 'read_write'}
        ],
        ...getOrthorectificationKernel(
          props.destinationGrid.width,
          props.elevationGrid.width,
          props.elevationGrid.height,
          imageGrid.width,
          imageGrid.height,
          this.method,
          Boolean(geoidLow)
        )
      })
    );
    return nodes;
  }

  private getInputViews(props: ReturnType<typeof snapshotProps>): (GraphDataView | undefined)[] {
    return [
      ...getRasterBandViews(props.input),
      ...getRasterBandViews(props.elevation),
      props.parameters,
      this.geoid?.samples,
      this.geoid?.validity
    ];
  }
}
