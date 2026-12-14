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
  getGPUDatumKey,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  type WritableStatusDestinations
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {buildPrithviEncoderNodes, getPrithviEncoderNodeCount} from './prithvi-encoder-nodes';
import {
  capturePrithviFrames,
  planPrithviEncoderWeights,
  PRITHVI_ENCODER_ID,
  PRITHVI_HLS_BANDS,
  resolvePrithviGrid,
  type PrithviEncoderShape,
  type PrithviEncoderWeightLayout
} from './prithvi-encoder-parameters';

export type PrithviHLSBand = (typeof PRITHVI_HLS_BANDS)[number];

/** One co-registered acquisition, with published scalar buffer bands in native grid order. */
export type PrithviRasterFrame = Readonly<Record<PrithviHLSBand, GPURasterBufferBand<'float32'>>>;

export type GPURasterPrithviEncoderOutput = {
  /** [patch row, patch column, acquisition, channel], packed into a scalar view. */
  vectors: GraphDataView<'float32'>;
  /** One uint32 per spatial patch. All flags are zero if the tile is unusable. */
  validity: GraphDataView<'uint32'>;
  /** complete = 1 certifies every patch vector and validity flag for this submission. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPURasterPrithviEncoderProps = {
  id?: string;
  /** Common affine grid of all acquisitions. Each axis is 16–224 cells, divisible by 16. */
  grid: GPURasterMetadata;
  /** One to four acquisitions, in the order used in each output vector. */
  frames: readonly PrithviRasterFrame[];
  /** Defaults to true for HLS DN. Set false for bands already standardized to Tiny-TL inputs. */
  standardize?: boolean;
  /** Optional float32 [year, dayOfYear] pairs. Years are 1–9999, with Gregorian ordinals 1–365 or 366. */
  temporalCoordinates?: GraphDataView<'float32'>;
  /** Optional float32 [latitude, longitude] of the tile centre, in WGS84 degrees. */
  locationCoordinates?: GraphDataView<'float32'>;
  /** Context of locationCoordinates, independent of the input raster grid's CRS. */
  spatialContext?: GPUSpatialContext;
  /** Float32 shards from getPrithviEncoderWeightLayout or packPrithviEncoderWeights. */
  weights: readonly GraphDataView<'float32'>[];
  /** Same shard limit used by the packer. Defaults to 32 MiB. */
  maximumWeightBufferBytes?: number;
  output: GPURasterPrithviEncoderOutput;
};

type PrithviBandView = {
  values: GraphDataView<'float32'>;
  validity?: GraphDataView<'uint32'>;
};

export type PrithviEncoderPlan = {
  id: string;
  shape: PrithviEncoderShape;
  frames: readonly (readonly PrithviBandView[])[];
  standardize: boolean;
  temporalCoordinates?: GraphDataView<'float32'>;
  locationCoordinates?: GraphDataView<'float32'>;
  weights: readonly GraphDataView<'float32'>[];
  weightLayout: PrithviEncoderWeightLayout;
  output: GPURasterPrithviEncoderOutput;
  views: Readonly<Record<string, GraphDataView | undefined>>;
};

/**
 * Runs Prithvi-EO-2.0 Tiny-TL as an unmasked ViT on one co-registered HLS tile sequence.
 * The 192 features per acquisition are concatenated per patch, matching raster-embeddings.
 * A masked or nonfinite band value, malformed supplied metadata or numerical failure clears the
 * whole tile because every token attends to every other token. Invalid vectors contain NaNs.
 * Final hidden components must have magnitude at most half the largest finite float32, so the
 * shared final LayerNorm can subtract its anchor without overflow. Exceeding this limit clears
 * the tile's completeness certificate.
 * Compile-time: grid geometry, acquisition count, standardize, shard layout and view layouts,
 * optional validity/metadata presence and spatial context. Per-frame: all GPU view contents.
 * Scratch belongs to the graph. Input and output views remain caller-owned.
 */
export class GPURasterPrithviEncoder implements GPUCommandNodeProducer {
  readonly id: string;
  readonly dimensions: number;
  readonly pixelCount: number;
  readonly embeddingGrid: GPURasterMetadata;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: PrithviEncoderPlan;
  // A graph key fixes the parameter type of its declared nodes.
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPURasterPrithviEncoderProps) {
    const {
      id = PRITHVI_ENCODER_ID,
      grid,
      frames,
      standardize = true,
      temporalCoordinates,
      locationCoordinates,
      spatialContext,
      weights,
      maximumWeightBufferBytes,
      output
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'frames',
      'standardize',
      'temporalCoordinates',
      'locationCoordinates',
      'spatialContext',
      'weights',
      'maximumWeightBufferBytes',
      'output'
    ]);
    const frameReferences = capturePrithviFrames(id, frames);
    const shape = resolvePrithviGrid(id, grid, frameReferences.length);
    validateRequirement(id, typeof standardize === 'boolean', 'standardize must be boolean');
    validatePrithviLocationContext(id, locationCoordinates !== undefined, spatialContext);
    const hasMetadata = temporalCoordinates !== undefined || locationCoordinates !== undefined;
    const estimatedCommandNodeCount = getPrithviEncoderNodeCount(shape.frameCount, hasMetadata);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);

    const inputViews: Record<string, GraphDataView | undefined> = {
      temporalCoordinates,
      locationCoordinates
    };
    const pixelCount = shape.width * shape.height;
    const capturedFrames = frameReferences.map((frame, frameIndex) =>
      PRITHVI_HLS_BANDS.map(bandName => {
        const band = frame?.[bandName];
        const path = `frames[${frameIndex}].${bandName}`;
        validateRequirement(id, Boolean(band), `${path} must supply a float32 buffer band`);
        const {format, storage, validity, noDataValue, scale, offset} = captureConstructionFields(
          band,
          ['format', 'storage', 'validity', 'noDataValue', 'scale', 'offset']
        );
        validateRequirement(
          id,
          format === 'float32' && storage?.kind === 'buffer',
          `${path} must be a float32 buffer band`
        );
        validateRequirement(
          id,
          (scale ?? 1) === 1 && (offset ?? 0) === 0,
          `${path} scale/offset must be identity (1/0)`
        );
        validateRequirement(
          id,
          noDataValue === undefined || Number.isNaN(noDataValue),
          `${path}.noDataValue must be omitted or NaN; supply validity for a finite sentinel`
        );
        const {values} = captureConstructionFields(storage, ['values']);
        validatePrithviView(id, `${path}.storage.values`, values, 'float32', pixelCount);
        if (validity !== undefined)
          validatePrithviView(id, `${path}.validity`, validity, 'uint32', pixelCount);
        inputViews[`${path}.storage.values`] = values;
        inputViews[`${path}.validity`] = validity;
        return {values, validity};
      })
    );
    if (temporalCoordinates !== undefined)
      validatePrithviView(
        id,
        'temporalCoordinates',
        temporalCoordinates,
        'float32',
        shape.frameCount * 2
      );
    if (locationCoordinates !== undefined)
      validatePrithviView(id, 'locationCoordinates', locationCoordinates, 'float32', 2);
    const weightLayout = planPrithviEncoderWeights(id, maximumWeightBufferBytes);
    validateRequirement(
      id,
      Array.isArray(weights),
      'weights must be an array of packed float32 shards'
    );
    validateViewLength(id, 'weights', weights, weightLayout.bufferLengths.length);
    const capturedWeights = weightLayout.bufferLengths.map((length, index) => {
      const path = `weights[${index}]`;
      const view = weights[index];
      validatePrithviView(id, path, view, 'float32', length);
      inputViews[path] = view;
      return view;
    });

    validateRequirement(
      id,
      Boolean(output),
      'output must supply vectors, validity and status.complete'
    );
    const {vectors, validity, status} = captureConstructionFields(output, [
      'vectors',
      'validity',
      'status'
    ]);
    const complete = requirePrithviComplete(id, status);
    validatePrithviView(
      id,
      'output.vectors',
      vectors,
      'float32',
      shape.patchCount * shape.dimensions
    );
    validatePrithviView(id, 'output.validity', validity, 'uint32', shape.patchCount);
    validatePrithviView(id, 'output.status.complete', complete, 'uint32', 1);
    const outputViews = {
      'output.vectors': vectors,
      'output.validity': validity,
      'output.status.complete': complete
    };
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {'output.vectors': vectors, 'output.validity': validity},
      {strictAlignedBindings: true}
    );
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    this.id = id;
    this.dimensions = shape.dimensions;
    this.pixelCount = shape.patchCount;
    this.embeddingGrid = shape.embeddingGrid;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.plan = {
      id,
      shape,
      frames: capturedFrames,
      standardize,
      temporalCoordinates,
      locationCoordinates,
      weights: capturedWeights,
      weightLayout,
      output: {vectors, validity, status: {complete}},
      views: {...inputViews, ...outputViews}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = Object.freeze(buildPrithviEncoderNodes(graph, this.plan));
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

export function requirePrithviComplete<Value>(
  id: string,
  status: {complete: Value},
  destinations: WritableStatusDestinations = 'views'
): Value {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must supply complete'
  );
  const {complete} = captureWritableStatusFields(
    id,
    status,
    ['complete'],
    'output.status',
    destinations
  );
  validateRequirement(
    id,
    complete !== undefined && complete !== null,
    'output.status must supply complete'
  );
  return complete;
}

export function validatePrithviLocationContext(
  id: string,
  hasLocation: boolean,
  spatialContext: GPUSpatialContext | undefined
): GPUSpatialContext | undefined {
  validateRequirement(
    id,
    hasLocation === (spatialContext !== undefined),
    'spatialContext must accompany locationCoordinates and vice versa'
  );
  if (!hasLocation) return;
  const context = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
    coordinateSpaces: ['longitude-latitude']
  });
  validateRequirement(
    id,
    context.datum !== undefined && getGPUDatumKey(context.datum) === 'EPSG:4326',
    'spatialContext.datum must be WGS84 for locationCoordinates'
  );
  return context;
}

function validatePrithviView(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}
