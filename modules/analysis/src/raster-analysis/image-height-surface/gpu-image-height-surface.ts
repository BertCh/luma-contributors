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
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  RASTER_GRID_MAXIMUM_CELL_COUNT,
  snapshotRasterGrid,
  validateRasterBuffersDistinct
} from '../raster-band-utils';
import {validateReactionDiffusionGridUnits} from '../reaction-diffusion/reaction-diffusion-grid';
import {makeGPURasterMetadata} from '../raster-grid/gpu-raster-grid';
import {estimateHeightControlNodeCount} from './image-height-control-nodes';
import {
  resolveHeightControlProps,
  type GPUImageHeightSurfaceGroundControlProps
} from './image-height-control-parameters';
import {createImageHeightSurfaceNodes} from './image-height-surface-nodes';
import {
  GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT,
  GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH,
  GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH,
  IMAGE_HEIGHT_SURFACE_ID,
  resolveHeightSurfaceGrid,
  validateHeightSurfaceImageAxis
} from './image-height-surface-parameters';

export type GPUImageHeightSurfaceOutput = {
  /** Nonnegative heights in metres. Invalid cells are NaN. */
  heights: GraphDataView<'float32'>;
  /** One uint32 per output cell. One marks a usable height, including zero. */
  validity: GraphDataView<'uint32'>;
  /**
   * One uint32 per field. complete is one when the input certificate (if supplied) passed and
   * the selected route could publish its result with no unresolved control visibility.
   * Validity describes coverage separately.
   * approximation is one on oblique frames with a usable calibration, which assign rays to
   * containing cells. Unresolved ground-control visibility clears complete independently.
   */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'> & GPUApproximationStatusPort>;
};

type HeightBand = Omit<GPURasterBufferBand<'float32'>, 'scale' | 'offset' | 'noDataValue'> & {
  scale?: never;
  offset?: never;
  noDataValue?: never;
  /** Optional float32 scale, offset, and raw nodata from getGPUImageHeightSurfaceBandParameterValues. */
  calibration?: GraphDataView<'float32'>;
};

export type GPUImageHeightSurfaceProps = {
  id?: string;
  /** Output raster metadata. The DEM or nadir head uses this same lattice. */
  grid: GPURasterMetadata;
  /** Optional upstream completeness certificate. Exactly one permits use of the source band. */
  inputComplete?: GPUStatusScalar;
  /** Caller-owned packed destinations, each in a distinct buffer. */
  output: GPUImageHeightSurfaceOutput;
} & (
  | {
      mode: 'nadir';
      /** Georeferenced single-channel regression output already on grid, in metres after calibration. */
      prediction: HeightBand;
      groundControls?: never;
    }
  | ({
      mode: 'oblique';
      /** Undistorted camera image shape; pixel (column, row) is sampled at (+0.5, +0.5). */
      imageGrid: Pick<GPURasterMetadata, 'width' | 'height'>;
      /** DEM elevations in metres after calibration, on grid and in the camera's vertical datum. */
      terrain: HeightBand;
      /** Camera-space z or relative inverse z, depending on depthKind. */
      depth: HeightBand;
      /** Packed with getGPUImageHeightSurfaceParameterValues for grid. */
      parameters: GraphDataView<'float32'>;
      /** Planar native metric in metres. Defaults to a local planar metre frame without a CRS ID. */
      spatialContext?: GPUSpatialContext;
    } & (
      | ({depthKind: 'relative-inverse-z'} & (
          | {
              /**
               * Two to 32 uint32x2 rows of [imagePixel, terrainCell] in row-major indexing. Each
               * correspondence names a visible bare-ground pixel and the DEM cell it observes.
               * The pair is ignored if masked, outside its respective grid, or incompatible with
               * the ray, DEM elevation, or camera depth interval.
               */
              anchors: GraphDataView<'uint32x2'>;
              groundControls?: never;
            }
          | {
              anchors?: never;
              /** Discover visible, spatially stratified controls and fit a positive scale. */
              groundControls: GPUImageHeightSurfaceGroundControlProps;
            }
        ))
      | {
          /** Positive camera-axis depth in metres, for example from an external terrain anchor. */
          depthKind: 'metric-z';
          anchors?: never;
          groundControls?: never;
        }
    ))
);

type HeightSurfaceBasePlan = {
  id: string;
  grid: GPURasterMetadata;
  cellCount: number;
  inputComplete?: GPUStatusScalar;
  output: GPUImageHeightSurfaceOutput;
};

/** Validated host plan used by the graph node builder. @internal */
export type ImageHeightSurfacePlan = HeightSurfaceBasePlan &
  (
    | {mode: 'nadir'; prediction: HeightBand}
    | {
        mode: 'oblique';
        imageGrid: GPURasterMetadata;
        terrain: HeightBand;
        depth: HeightBand;
        parameters: GraphDataView<'float32'>;
        anchors?: GraphDataView<'uint32x2'>;
        groundControls?: Required<GPUImageHeightSurfaceGroundControlProps>;
      }
  );

/**
 * Converts a nadir regression band or an oblique depth image into a height-above-ground raster.
 * The oblique route optionally fits a positive affine mapping in inverse camera z from ground
 * correspondences, projects the depth rays and keeps the tallest observed height in each DEM
 * cell. Cells without accepted observations keep nodata. Negative heights are clamped to zero.
 * Ground control discovery is opt-in for relative depth. It traces the first visible DEM top per
 * eligible ray, then retains at most one control per ground tile. A positive affine fit must
 * retain three or more controls and a strict majority of populated tiles within the tolerance.
 *
 * Compile-time: route, image and output grid shapes, band metadata and view topology.
 * Discovery also fixes the tile lattice and per-ray step budget at construction.
 * Per-frame: band, validity and calibration contents, oblique camera/affine parameter words, ground
 * correspondence contents, discovery mask, confidence and thresholds, and the optional input
 * completeness word.
 */
export class GPUImageHeightSurface implements GPUCommandNodeProducer {
  readonly id: string;
  /** Construction-time upper bound including normalization and published reduction passes. */
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ImageHeightSurfacePlan;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUImageHeightSurfaceProps) {
    this.plan = resolveHeightSurfaceProps(props);
    this.id = this.plan.id;
    const plan = this.plan;
    // A band either reuses its canonical view or needs one calibration or neighborhood pass.
    const normalizationNodes = (band: HeightBand) =>
      Number(Boolean(band.calibration || !band.validity));
    this.estimatedCommandNodeCount =
      plan.mode === 'nadir'
        ? 1 + normalizationNodes(plan.prediction)
        : 3 +
          normalizationNodes(plan.depth) +
          normalizationNodes(plan.terrain) +
          (plan.groundControls
            ? estimateHeightControlNodeCount(
                plan.groundControls,
                plan.imageGrid.width * plan.imageGrid.height
              )
            : 1);
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = createImageHeightSurfaceNodes(graph, this.plan);
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

function resolveHeightSurfaceProps(props: GPUImageHeightSurfaceProps): ImageHeightSurfacePlan {
  const fields = captureConstructionFields(props, [
    'id',
    'mode',
    'grid',
    'inputComplete',
    'output'
  ]);
  const id = fields.id ?? IMAGE_HEIGHT_SURFACE_ID;
  validateRequirement(
    id,
    fields.mode === 'nadir' || fields.mode === 'oblique',
    "mode must be 'nadir' or 'oblique'"
  );
  validateRequirement(id, fields.grid != null, 'grid must supply dimensions and an affine');
  const gridFields = captureConstructionFields(fields.grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(
    id,
    Array.isArray(gridFields.affine),
    'grid.affine must contain six finite values'
  );
  const grid = snapshotRasterGrid(gridFields);
  const {cellCount} = resolveHeightSurfaceGrid(id, grid);
  validateRequirement(id, fields.output != null, 'output must supply heights, validity and status');
  const outputFields = captureConstructionFields(fields.output, ['heights', 'validity', 'status']);
  validateRequirement(
    id,
    outputFields.status != null,
    'output.status must supply complete and approximation'
  );
  const status = captureWritableStatusFields(id, outputFields.status, [
    'complete',
    'approximation'
  ]);
  validateSinglePackedView(outputFields.heights, ['float32'], `${id} output.heights`);
  validateSinglePackedView(outputFields.validity, ['uint32'], `${id} output.validity`);
  validateViewLength(id, 'output.heights', outputFields.heights, cellCount);
  validateViewLength(id, 'output.validity', outputFields.validity, cellCount);
  validateScalar(id, 'output.status.complete', status.complete);
  validateScalar(id, 'output.status.approximation', status.approximation);
  if (fields.inputComplete !== undefined) validateScalar(id, 'inputComplete', fields.inputComplete);
  const output = {...outputFields, status};
  const outputViews: GraphDataView[] = [
    output.heights,
    output.validity,
    status.complete,
    status.approximation
  ];
  const base = {id, grid, cellCount, output, inputComplete: fields.inputComplete};

  if (fields.mode === 'nadir') {
    const {prediction: suppliedPrediction, groundControls} = captureConstructionFields(
      props as Extract<GPUImageHeightSurfaceProps, {mode: 'nadir'}>,
      ['prediction', 'groundControls']
    );
    validateRequirement(
      id,
      groundControls === undefined,
      "groundControls is supported only for mode 'oblique' and depthKind 'relative-inverse-z'"
    );
    const prediction = snapshotHeightBand(id, 'prediction', suppliedPrediction, cellCount);
    validateRasterBuffersDistinct(id, outputViews, [
      prediction.storage.values,
      prediction.validity,
      prediction.calibration,
      base.inputComplete
    ]);
    return {...base, mode: 'nadir', prediction};
  }

  const oblique = captureConstructionFields(
    props as Extract<GPUImageHeightSurfaceProps, {mode: 'oblique'}>,
    [
      'imageGrid',
      'terrain',
      'depth',
      'parameters',
      'spatialContext',
      'depthKind',
      'anchors',
      'groundControls'
    ]
  );
  validateRequirement(
    id,
    oblique.depthKind === 'relative-inverse-z' || oblique.depthKind === 'metric-z',
    "depthKind must be 'relative-inverse-z' or 'metric-z'"
  );
  const spatialContext = resolveGPUSpatialContext(
    `${id} spatialContext`,
    oblique.spatialContext === undefined
      ? {coordinateSpace: 'planar', metric: 'native', units: 'meters'}
      : oblique.spatialContext,
    {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters'], measure: 'distance'}
  );
  validateRequirement(
    id,
    spatialContext.units === 'meters',
    "spatialContext.units must be 'meters'"
  );
  validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, spatialContext);
  validateRequirement(id, oblique.imageGrid != null, 'imageGrid must supply width and height');
  const imageShape = captureConstructionFields(oblique.imageGrid, ['width', 'height']);
  validateHeightSurfaceImageAxis(id, 'imageGrid.width', imageShape.width);
  validateHeightSurfaceImageAxis(id, 'imageGrid.height', imageShape.height);
  const pixelCount = imageShape.width * imageShape.height;
  validateMaximumCount(id, 'imageGrid pixel count', pixelCount, RASTER_GRID_MAXIMUM_CELL_COUNT);
  // Only used for band normalization. Camera intrinsics, not an image affine, define the rays.
  const imageGrid = makeGPURasterMetadata(imageShape);
  const terrain = snapshotHeightBand(id, 'terrain', oblique.terrain, cellCount);
  const depth = snapshotHeightBand(id, 'depth', oblique.depth, pixelCount);
  const {parameters, anchors} = oblique;
  validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
  validateViewLength(id, 'parameters', parameters, GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH);
  let groundControls: Required<GPUImageHeightSurfaceGroundControlProps> | undefined;
  if (oblique.depthKind === 'relative-inverse-z' && oblique.groundControls !== undefined) {
    validateRequirement(
      id,
      anchors === undefined,
      'groundControls and anchors are mutually exclusive'
    );
    groundControls = resolveHeightControlProps(id, oblique.groundControls, grid, pixelCount);
    outputViews.push(groundControls.output.anchors, groundControls.output.status.unresolvedCount);
  } else if (oblique.depthKind === 'relative-inverse-z') {
    validateRequirement(
      id,
      anchors != null,
      'anchors must supply 2 to 32 packed uint32x2 rows or groundControls must be provided'
    );
    validateSinglePackedView(anchors, ['uint32x2'], `${id} anchors`);
    validateCapacity(
      id,
      'anchors.length',
      anchors.length,
      2,
      GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT,
      'GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT'
    );
  } else {
    validateRequirement(
      id,
      anchors === undefined,
      "anchors are supported only for depthKind 'relative-inverse-z'"
    );
    validateRequirement(
      id,
      oblique.groundControls === undefined,
      "groundControls is supported only for depthKind 'relative-inverse-z'"
    );
  }
  validateRasterBuffersDistinct(id, outputViews, [
    terrain.storage.values,
    terrain.validity,
    terrain.calibration,
    depth.storage.values,
    depth.validity,
    depth.calibration,
    parameters,
    anchors,
    groundControls?.mask,
    groundControls?.confidence,
    groundControls?.parameters,
    base.inputComplete
  ]);
  return {...base, mode: 'oblique', imageGrid, terrain, depth, parameters, anchors, groundControls};
}

function validateScalar(id: string, name: string, view: GPUStatusScalar): void {
  validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
  validateViewLength(id, name, view, 1);
}

function snapshotHeightBand(
  id: string,
  name: string,
  input: HeightBand,
  count: number
): HeightBand {
  validateRequirement(id, input != null, `${name} must be a packed float32 buffer raster band`);
  const band = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'calibration',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    band.format === 'float32' && band.storage?.kind === 'buffer',
    `${name} must be a packed float32 buffer raster band`
  );
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    `${name}.id must be nonempty`
  );
  const {values} = captureConstructionFields(band.storage, ['values']);
  validateSinglePackedView(values, ['float32'], `${id} ${name}.storage.values`);
  validateViewLength(id, `${name}.storage.values`, values, count);
  if (band.validity !== undefined) {
    validateSinglePackedView(band.validity, ['uint32'], `${id} ${name}.validity`);
    validateViewLength(id, `${name}.validity`, band.validity, count);
  }
  for (const nameOfField of ['scale', 'offset', 'noDataValue'] as const) {
    validateRequirement(
      id,
      band[nameOfField] === undefined,
      `${name}.${nameOfField} must be supplied through ${name}.calibration`
    );
  }
  if (band.calibration !== undefined) {
    validateSinglePackedView(band.calibration, ['float32'], `${id} ${name}.calibration`);
    validateViewLength(
      id,
      `${name}.calibration`,
      band.calibration,
      GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH
    );
  }
  return {
    id: band.id,
    format: band.format,
    validity: band.validity,
    calibration: band.calibration,
    storage: {kind: 'buffer', values}
  };
}
