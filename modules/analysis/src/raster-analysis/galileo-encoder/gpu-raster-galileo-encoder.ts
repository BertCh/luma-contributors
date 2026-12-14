// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  makeRasterOverviewMetadata,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createGalileoNodes, getGalileoCommandNodeBudget} from './galileo-nodes';
import {
  captureGalileoGroupShapes,
  GALILEO_ID,
  GALILEO_MAXIMUM_GRID_SIZE,
  GALILEO_MAXIMUM_TIME_COUNT,
  resolveGalileoModel,
  validateGalileoPatchSize,
  type GalileoEncoderGroup,
  type GalileoEncoderModel
} from './galileo-parameters';
import {planGalileoWeights} from './galileo-weights';

export type GalileoEncoderEmbeddingRaster = {
  /** Row-major vectors, with all embedding components contiguous at each cell. */
  vectors: GraphDataView<'float32'>;
  /** One word per cell. Zero means every component in the vector is NaN. */
  validity: GraphDataView<'uint32'>;
};

export type GPURasterGalileoEncoderOutput = {
  patches: GalileoEncoderEmbeddingRaster;
  /** Optional nearest-patch broadcast on the original input grid. */
  pixels?: GalileoEncoderEmbeddingRaster;
  /** One means every patch is valid and every visible query completed in every attention block. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPURasterGalileoEncoderProps = {
  id?: string;
  model: GalileoEncoderModel;
  grid: GPURasterMetadata;
  /** Patch edge in input pixels, from 1 through 8. Must divide both grid axes. */
  patchSize: number;
  /** Number of ordered, common acquisition slots across temporal groups, from 1 through 24. */
  timeCount: number;
  /** Zero-based calendar month of each acquisition, required when a temporal group is supplied. */
  months?: GraphDataView<'uint32'>;
  /**
   * Model-normalized bands in the order returned by getGalileoEncoderGroupBands.
   * A space-time band's values and validity use [row, column, time], time contiguous.
   * A space band's values use [row, column], a time band's values use [time], and
   * a static band's values have one entry. Omit unavailable groups.
   */
  groups: Partial<Readonly<Record<GalileoEncoderGroup, readonly GPURasterBufferBand<'float32'>[]>>>;
  /** One float32 ground-resolution word from getGPURasterGalileoEncoderParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Packed float32 upload returned by loadGalileoEncoderSafetensors for this model and patchSize. */
  weights: GraphDataView<'float32'>;
  output: GPURasterGalileoEncoderOutput;
};

type GalileoShapeFields = Pick<
  GPURasterGalileoEncoderProps,
  'id' | 'model' | 'grid' | 'patchSize' | 'timeCount'
>;

/**
 * Full-depth inference for a co-registered Galileo Nano or Tiny tile. Attention spans every
 * visible group, acquisition and patch. Patch results average the final normalized tokens
 * from that patch and the visible tile-wide temporal and static groups.
 *
 * A group token is missing when any of its input samples has zero validity, a float32 no-data
 * marker or a nonfinite value, or when its acquisition month is outside 0–11.
 * A patch requires a finite float32 sum in each channel before dividing by its token count.
 * If a sum overflows, the patch is invalid even when its mean would fit in float32.
 * The encoder reads no world coordinates. The patch and optional pixel metadata preserve the
 * input affine orientation; patch centres are at the centres of their input footprints.
 *
 * Compile-time: ID, model, grid, patchSize, timeCount, group/band topology and no-data markers.
 * Per-frame: input bands and validity, months, parameters and weight view contents.
 */
export class GPURasterGalileoEncoder implements GPUCommandNodeProducer {
  readonly id: string;
  readonly dimensions: number;
  readonly patchGrid: Readonly<GPURasterMetadata>;
  readonly pixelGrid: Readonly<GPURasterMetadata>;
  readonly estimatedCommandNodeCount: number;
  private readonly configuration: GalileoConfiguration;

  constructor(props: GPURasterGalileoEncoderProps) {
    const configuration = captureGalileoConfiguration(props);
    this.configuration = configuration;
    this.id = configuration.id;
    this.dimensions = configuration.embeddingWidth;
    this.patchGrid = configuration.patchGrid;
    this.pixelGrid = configuration.grid;
    this.estimatedCommandNodeCount = getGalileoCommandNodeBudget(configuration);
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.configuration.views);
    return createGalileoNodes(graph, this.configuration);
  }
}

export function resolveGalileoShape(props: GalileoShapeFields) {
  const {
    id = GALILEO_ID,
    model,
    grid,
    patchSize,
    timeCount
  } = captureConstructionFields(props, ['id', 'model', 'grid', 'patchSize', 'timeCount']);
  const shape = resolveGalileoModel(id, model);
  validateGalileoPatchSize(id, patchSize);
  validateCapacity(id, 'timeCount', timeCount, 1, GALILEO_MAXIMUM_TIME_COUNT);
  validateRequirement(
    id,
    grid !== null && typeof grid === 'object',
    'grid must supply raster metadata'
  );
  const metadata = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  const {width, height, affine, pixelInterpretation, coordinateReferenceSystem, levelZeroOrigin} =
    metadata;
  validateCapacity(id, 'grid.width', width, patchSize, GALILEO_MAXIMUM_GRID_SIZE);
  validateRequirement(
    id,
    height === width,
    'grid.height must equal grid.width for Galileo square tiles'
  );
  validateRequirement(id, width % patchSize === 0, 'grid.width must be divisible by patchSize');
  validateRequirement(
    id,
    Array.isArray(affine) && affine.length === 6 && affine.every(Number.isFinite),
    'grid.affine must contain six finite numbers'
  );
  validateRequirement(
    id,
    pixelInterpretation === 'area' || pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const capturedGrid: GPURasterMetadata = Object.freeze({
    ...metadata,
    affine: Object.freeze([
      affine[0],
      affine[1],
      affine[2],
      affine[3],
      affine[4],
      affine[5]
    ] as const),
    coordinateReferenceSystem: snapshotGalileoCRS(id, coordinateReferenceSystem),
    levelZeroOrigin: levelZeroOrigin && Object.freeze([...levelZeroOrigin] as const)
  });
  const patchGrid = makeGalileoPatchGrid(id, capturedGrid, patchSize);
  return {
    id,
    model,
    grid: capturedGrid,
    patchGrid,
    patchSize,
    timeCount,
    ...shape,
    patchCount: patchGrid.width * patchGrid.height,
    pixelCount: width * height
  };
}

function snapshotGalileoCRS(
  id: string,
  metadata: GPURasterMetadata['coordinateReferenceSystem']
): GPURasterMetadata['coordinateReferenceSystem'] {
  if (metadata === undefined) return undefined;
  validateRequirement(
    id,
    metadata !== null && typeof metadata === 'object',
    'grid.coordinateReferenceSystem must be a coordinate system descriptor'
  );
  const captured = captureConstructionFields(metadata, [
    'authority',
    'wellKnownText',
    'projectionJson'
  ]);
  try {
    return Object.freeze({...captured, projectionJson: structuredClone(captured.projectionJson)});
  } catch (error) {
    validateRequirement(
      id,
      false,
      `grid.coordinateReferenceSystem.projectionJson must be cloneable (${String(error)})`
    );
  }
}

function makeGalileoPatchGrid(
  id: string,
  grid: GPURasterMetadata,
  patchSize: number
): GPURasterMetadata {
  try {
    // Patches are relative to the tile's own origin; retain the supplied level-zero origin.
    const patchGrid = makeRasterOverviewMetadata(grid, patchSize, {sourcePixelOrigin: [0, 0]});
    return patchSize === 1 ? grid : patchGrid;
  } catch (error) {
    validateRequirement(id, false, `grid must supply valid raster metadata (${String(error)})`);
  }
}

function captureGalileoBand(
  id: string,
  name: string,
  band: GPURasterBufferBand<'float32'>,
  length: number
) {
  validateRequirement(
    id,
    band !== null && typeof band === 'object',
    `${name} must supply a normalized float32 buffer band`
  );
  const {format, storage, validity, noDataValue, scale, offset} = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    format === 'float32' && storage?.kind === 'buffer',
    `${name} must supply a normalized float32 buffer band`
  );
  validateRequirement(
    id,
    scale === undefined || scale === 1,
    `${name}.scale must equal 1 for normalized bands`
  );
  validateRequirement(
    id,
    offset === undefined || offset === 0,
    `${name}.offset must equal 0 for normalized bands`
  );
  validateRequirement(
    id,
    noDataValue === undefined ||
      (typeof noDataValue === 'number' &&
        (Number.isNaN(noDataValue) || Number.isFinite(Math.fround(noDataValue)))),
    `${name}.noDataValue must be finite in float32 or NaN`
  );
  const {values} = captureConstructionFields(storage, ['values']);
  validateGalileoView(id, `${name}.storage.values`, values, 'float32', length);
  if (validity !== undefined)
    validateGalileoView(id, `${name}.validity`, validity, 'uint32', length);
  return {
    values,
    validity,
    noDataValue: noDataValue === undefined ? undefined : Math.fround(noDataValue)
  };
}

function captureGalileoConfiguration(props: GPURasterGalileoEncoderProps) {
  const shape = resolveGalileoShape(props);
  const {id, model, patchSize, timeCount, patchCount, pixelCount, embeddingWidth} = shape;
  const {groups, weights, parameters, months, output} = captureConstructionFields(props, [
    'groups',
    'weights',
    'parameters',
    'months',
    'output'
  ]);
  const {groupShapes, hasTemporal, tokenCount} = captureGalileoGroupShapes(
    id,
    groups,
    patchCount,
    patchSize,
    timeCount
  );
  const inputs: Record<string, GraphDataView | undefined> = {weights, parameters, months};
  const groupPlans = groupShapes.map(group => {
    const bandLength = (group.spatial ? pixelCount : 1) * group.acquisitions;
    const bands = group.bands.map((band, index) => {
      const path = `groups.${group.name}[${index}]`;
      const capturedBand = captureGalileoBand(id, path, band, bandLength);
      inputs[`${path}.storage.values`] = capturedBand.values;
      inputs[`${path}.validity`] = capturedBand.validity;
      return capturedBand;
    });
    return {...group, bands};
  });
  validateRequirement(
    id,
    !hasTemporal || months !== undefined,
    'months must contain one calendar month per timeCount for temporal groups'
  );
  if (months !== undefined) validateGalileoView(id, 'months', months, 'uint32', timeCount);
  validateGalileoView(id, 'parameters', parameters, 'float32', 1);
  const layout = planGalileoWeights(id, model, patchSize);
  validateGalileoView(id, 'weights', weights, 'float32', layout.length);

  validateRequirement(
    id,
    output !== null && typeof output === 'object',
    'output must supply patches and status.complete'
  );
  const {patches, pixels, status} = captureConstructionFields(output, [
    'patches',
    'pixels',
    'status'
  ]);
  const patchOutput = captureGalileoEmbedding(
    id,
    'output.patches',
    patches,
    patchCount,
    embeddingWidth
  );
  const pixelOutput =
    pixels === undefined
      ? undefined
      : captureGalileoEmbedding(id, 'output.pixels', pixels, pixelCount, embeddingWidth);
  const complete = captureGalileoComplete(id, status);
  validateGalileoView(id, 'output.status.complete', complete, 'uint32', 1);
  const outputs = {
    'output.patches.vectors': patchOutput.vectors,
    'output.patches.validity': patchOutput.validity,
    'output.pixels.vectors': pixelOutput?.vectors,
    'output.pixels.validity': pixelOutput?.validity,
    'output.status.complete': complete
  };
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  const patchValidity = {'output.patches.validity': patchOutput.validity};
  const patchVectors = {'output.patches.vectors': patchOutput.vectors};
  // These write bindings coexist during patch validity publication.
  validateDisjointWritableViews(
    id,
    {...patchValidity, 'output.status.complete': complete},
    {
      strictAlignedBindings: true
    }
  );
  validateWritableBuffersDisjointFromReadOnly(id, patchVectors, patchValidity);
  if (pixelOutput) {
    const pixelWrites = {
      'output.pixels.vectors': pixelOutput.vectors,
      'output.pixels.validity': pixelOutput.validity
    };
    validateDisjointWritableViews(id, pixelWrites, {strictAlignedBindings: true});
    validateWritableBuffersDisjointFromReadOnly(id, pixelWrites, {
      ...patchVectors,
      ...patchValidity
    });
  }
  return {
    ...shape,
    groupPlans,
    tokenCount,
    weights,
    layout,
    parameters,
    months,
    outputs: {patches: patchOutput, pixels: pixelOutput, complete},
    views: {...inputs, ...outputs}
  };
}

export function captureGalileoComplete<Destination>(
  id: string,
  status: {complete: Destination},
  destinations: 'views' | 'resource-names' = 'views'
): Destination {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must supply complete'
  );
  return captureWritableStatusFields(id, status, ['complete'], 'output.status', destinations)
    .complete;
}

function captureGalileoEmbedding(
  id: string,
  name: string,
  output: GalileoEncoderEmbeddingRaster,
  count: number,
  dimensions: number
) {
  validateRequirement(
    id,
    output !== null && typeof output === 'object',
    `${name} must supply vectors and validity`
  );
  const captured = captureConstructionFields(output, ['vectors', 'validity']);
  validateGalileoView(id, `${name}.vectors`, captured.vectors, 'float32', count * dimensions);
  validateGalileoView(id, `${name}.validity`, captured.validity, 'uint32', count);
  return captured;
}

function validateGalileoView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}

export type GalileoConfiguration = ReturnType<typeof captureGalileoConfiguration>;
