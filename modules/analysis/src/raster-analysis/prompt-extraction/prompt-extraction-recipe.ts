// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterBand} from '../../analysis-core/contracts/raster-band';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFieldSubset,
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  GPURasterMaskPolygons,
  getGPURasterMaskPolygonsParameterValues,
  type GPURasterMaskPolygonsOutput
} from '../mask-polygons/index';
import {MASK_POLYGON_STATUS_FIELDS} from '../mask-polygons/mask-polygons-kernels';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  GPUImageSegmentAnything,
  type GPUImageSegmentAnythingEncodeOutput,
  type MobileSAMConfiguration,
  type MobileSAMImageBands,
  type MobileSAMWeights
} from '../segment-anything/index';
import {planMobileSAMDecoder} from '../segment-anything/mobile-sam-decoder';
import {
  captureMobileSAMConfiguration,
  getMobileSAMOutputSizesForModel,
  resolveMobileSAMGrid
} from '../segment-anything/mobile-sam-parameters';
import {
  createPromptExtractionApproximationNode,
  createPromptExtractionMaskNode,
  createPromptExtractionPolygonStatusNode
} from './prompt-extraction-kernels';
import {
  capturePromptExtractionGrid,
  getPromptExtractionParameterLayout,
  PROMPT_EXTRACTION_ID,
  validatePromptExtractionShape
} from './prompt-extraction-parameters';

// One parameter copy, at most three adapter kernels and a published single-column reduction.
const DECODE_GLUE_NODE_ALLOWANCE = 16;

type CompleteStatus = GPUImageSegmentAnythingEncodeOutput['status'];
type MaskStatus = CompleteStatus & {
  /** One when the prompt is clamped to the decoder domain or a box needs an envelope. */
  approximation?: GraphDataView<'uint32'>;
};

export type GPUPromptExtractionImageCache = Readonly<{
  grid: Readonly<GPURasterMetadata>;
  configuration: Readonly<MobileSAMConfiguration>;
  embedding: GraphDataView<'float32'>;
  status: Readonly<CompleteStatus>;
}>;

export type GPUPromptExtractionImageRecipeProps = {
  id?: string;
  grid: GPURasterMetadata;
  configuration?: MobileSAMConfiguration;
  /** Three planar float32 RGB buffer bands in [0, 255] on grid. */
  image: MobileSAMImageBands;
  weights: MobileSAMWeights;
  /** Persist these two destinations across encode and decode submissions. */
  output: GPUImageSegmentAnythingEncodeOutput;
};

export type GPUPromptExtractionOutput = {
  mask: {
    /** Row-major 1 for foreground and 0 for background or invalid cells. */
    values: GraphDataView<'uint32'>;
    validity: GraphDataView<'uint32'>;
    /** Each field is one uint32 row. Complete means every raster cell has a valid classification. */
    status: MaskStatus;
  };
  /** Foreground components only. Complete also requires the mask stage to be complete. */
  polygons: GPURasterMaskPolygonsOutput;
};

export type GPUPromptExtractionRecipeProps = {
  id?: string;
  cache: GPUPromptExtractionImageCache;
  /** Planar spatial context of the cached grid and the world prompts. */
  spatialContext?: GPUSpatialContext;
  /** Decoder weights from the checkpoint used to produce the cache. */
  weights: MobileSAMWeights;
  pointCount?: number;
  hasBox?: boolean;
  /** Select the highest predicted IoU among three masks. Defaults to the single mask token. */
  multimask?: boolean;
  /** uint32 words from getGPUPromptExtractionParameterValues, packed for the cached grid. */
  parameters: GraphDataView<'uint32'>;
  /** Origin subtracted from polygon positions. Defaults to the affine translation. */
  polygonLocalOrigin?: readonly [number, number];
  output: GPUPromptExtractionOutput;
};

export type GPUPromptExtractionRecipeResult = GPURecipeResult<
  {
    mask: {
      grid: Readonly<GPURasterMetadata>;
      band: GPURasterBufferBand<'uint32'>;
      status: Required<MaskStatus>;
    };
    polygons: GPURasterMaskPolygonsOutput;
    /** Add this origin in float64 to recover world-space XY. */
    polygonLocalOrigin: readonly [number, number];
  },
  {maskLogits: GraphDataView<'float32'>; iou: GraphDataView<'float32'>}
> & {estimatedCommandNodeCount: number};

/**
 * Declares one MobileSAM image encode. Keep the caller-owned embedding and certificate from this
 * submission across prompt edits. Reencode when the image, its validity or encoder weights change.
 */
export function addPromptExtractionImageRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPromptExtractionImageRecipeProps
): GPURecipeResult<{cache: GPUPromptExtractionImageCache}, Record<string, never>> {
  return addPreparedRecipe(graph, props, declarePromptExtractionImage);
}

function declarePromptExtractionImage<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPromptExtractionImageRecipeProps
) {
  const {
    id = `${PROMPT_EXTRACTION_ID}-image`,
    grid: inputGrid,
    configuration: inputConfiguration,
    image,
    weights,
    output
  } = captureConstructionFields(props, [
    'id',
    'grid',
    'configuration',
    'image',
    'weights',
    'output'
  ]);
  const {grid} = capturePromptExtractionGrid(id, inputGrid);
  const configuration = captureMobileSAMConfiguration(id, inputConfiguration);
  for (const stage of configuration.stages) Object.freeze(stage);
  Object.freeze(configuration.stages);
  Object.freeze(configuration);
  validateRequirement(id, Boolean(output), 'output must supply embedding and status.complete');
  const {embedding, status} = captureConstructionFields(output, ['embedding', 'status']);
  const complete = captureComplete(id, 'output.status', status);
  validateRequirement(
    id,
    embedding && !embedding.buffer?.transient && !complete.buffer.transient,
    'output.embedding and output.status.complete must be imported persistent views'
  );
  const builder = new RecipeBuilder(graph);
  builder.add(
    new GPUImageSegmentAnything({
      id,
      device: graph.device,
      stage: 'encode',
      grid,
      configuration,
      image,
      weights,
      output: {embedding, status: {complete}}
    })
  );
  return {
    contributors: builder.contributors,
    outputs: {
      cache: Object.freeze({grid, configuration, embedding, status: Object.freeze({complete})})
    },
    intermediates: {},
    status: {stages: [{stage: 'encode', status: {complete}}]}
  };
}

/**
 * Declares one MobileSAM decode, a thresholded source-grid mask and foreground polygons. Use the
 * encoding graph's cache directly in that graph, or import the same persistent buffers into a
 * decoder graph and replace the cache's two views with the decoder graph's views.
 *
 * Compile-time: cache grid/configuration, spatialContext, view layouts, pointCount, hasBox,
 * multimask and polygon origin. Per-frame: embedding, its completeness certificate, decoder
 * weight and prompt contents.
 */
export function addPromptExtractionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPromptExtractionRecipeProps
): GPUPromptExtractionRecipeResult {
  return addPreparedRecipe(graph, props, declarePromptExtraction);
}

function declarePromptExtraction<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPromptExtractionRecipeProps
): GPUPromptExtractionRecipeResult {
  const {
    id = PROMPT_EXTRACTION_ID,
    cache,
    spatialContext,
    weights,
    pointCount = 0,
    hasBox = false,
    multimask = false,
    parameters,
    polygonLocalOrigin,
    output
  } = captureConstructionFields(props, [
    'id',
    'cache',
    'spatialContext',
    'weights',
    'pointCount',
    'hasBox',
    'multimask',
    'parameters',
    'polygonLocalOrigin',
    'output'
  ]);
  validatePromptExtractionShape(id, pointCount, hasBox);
  resolveGPUSpatialContext(id, spatialContext);
  validateRequirement(id, typeof multimask === 'boolean', 'multimask must be a boolean');
  validateRequirement(
    id,
    Boolean(cache),
    'cache must supply grid, configuration, embedding and status.complete'
  );
  const {grid, configuration, embedding, status} = captureConstructionFields(cache, [
    'grid',
    'configuration',
    'embedding',
    'status'
  ]);
  const {grid: sourceGrid, cellCount} = capturePromptExtractionGrid(id, grid);
  const inputComplete = captureComplete(id, 'cache.status', status);
  validateRequirement(
    id,
    Boolean(configuration),
    'cache.configuration must specify the encoder configuration'
  );
  const model = captureMobileSAMConfiguration(id, configuration);
  const modelGrid = resolveMobileSAMGrid(id, sourceGrid.width, sourceGrid.height, model.imageSize);
  const sizes = getMobileSAMOutputSizesForModel(modelGrid, pointCount, hasBox, multimask, model);
  const layout = getPromptExtractionParameterLayout(pointCount, hasBox);
  validateSinglePackedView(parameters, ['uint32'], `${id} parameters`, id);
  validateViewLength(id, 'parameters', parameters, layout.length);
  validateSinglePackedView(embedding, ['float32'], `${id} cache.embedding`, id);
  validateViewLength(id, 'cache.embedding', embedding, sizes.embedding);
  const {mask, polygons} = captureOutput(id, output, cellCount);
  const {values, validity} = mask;
  const maskComplete = mask.status.complete;

  const origin =
    polygonLocalOrigin === undefined
      ? ([sourceGrid.affine[2], sourceGrid.affine[5]] as const)
      : polygonLocalOrigin;
  validateRequirement(
    id,
    Array.isArray(origin) &&
      origin.length === 2 &&
      Number.isFinite(origin[0]) &&
      Number.isFinite(origin[1]),
    'polygonLocalOrigin must contain two finite world coordinates'
  );
  const localOrigin = Object.freeze([origin[0], origin[1]] as const);
  validateRequirement(id, Boolean(weights), 'weights must supply the packed decoder groups');
  const groupNames = [
    ...planMobileSAMDecoder(model, modelGrid, {
      pointCount,
      box: hasBox,
      multimask,
      inputComplete: true,
      promptEmbedding: false
    }).weightGroups.keys()
  ];
  const weightFields = captureConstructionFieldSubset(weights, groupNames);
  const decoderWeights = Object.fromEntries(
    groupNames.map(name => {
      const view = weightFields[name];
      validateRequirement(
        id,
        view !== undefined,
        `weights.${name} must supply a packed float32 view`
      );
      validateSinglePackedView(view, ['float32'], `${id} weights.${name}`, id);
      return [name, view] as const;
    })
  );
  const callerInputs = {
    parameters,
    'cache.embedding': embedding,
    'cache.status.complete': inputComplete,
    ...Object.fromEntries(
      Object.entries(decoderWeights).map(([name, view]) => [`weights.${name}`, view] as const)
    )
  };
  const polygonViews = {
    'output.polygons.positions': polygons.positions,
    'output.polygons.ringOffsets': polygons.ringOffsets,
    'output.polygons.polygonOffsets': polygons.polygonOffsets,
    'output.polygons.polygonClassValue': polygons.polygonClassValue,
    'output.polygons.polygonArea': polygons.polygonArea,
    'output.polygons.sourceFeatureRows': polygons.sourceFeatureRows,
    ...Object.fromEntries(
      MASK_POLYGON_STATUS_FIELDS.map(
        name => [`output.polygons.status.${name}`, polygons.status[name]] as const
      )
    )
  };
  const maskViews = {'output.mask.values': values, 'output.mask.validity': validity};
  const maskStatus = {
    'output.mask.status.complete': maskComplete,
    'output.mask.status.approximation': mask.status.approximation
  };
  const callerOutputs = {...maskViews, ...maskStatus, ...polygonViews};
  validateGraphViewsBelongToGraph(id, graph, [
    ...Object.values(callerInputs),
    ...Object.values(callerOutputs)
  ]);
  validateGraphOutputsDisjointFromInputs(id, callerOutputs, callerInputs);
  validateGraphOutputsDisjointFromInputs(id, polygonViews, {...maskViews, ...maskStatus});
  validateGraphOutputsDisjointFromInputs(
    id,
    {'output.mask.status.complete': maskComplete},
    {'output.mask.validity': validity}
  );
  validateDisjointWritableViews(id, maskViews, {strictAlignedBindings: true});
  validateDisjointWritableViews(id, callerOutputs, {separateDispatches: true});
  validateRasterStorageBindings(
    graph,
    id,
    [
      parameters,
      values,
      validity,
      maskComplete,
      mask.status.approximation,
      polygons.status.complete
    ],
    {
      'source-grid logits': sizes.maskLogits * 4,
      'native logits': sizes.lowResolutionLogits * 4
    }
  );

  const readParameters = <Format extends 'float32' | 'uint32'>(
    format: Format,
    wordOffset: number,
    length: number
  ) =>
    graph.createDataView(parameters.buffer, {
      format,
      byteOffset: parameters.byteOffset + wordOffset * 4,
      length
    });
  const promptPoints =
    pointCount > 0
      ? {
          count: pointCount,
          coordinates: readParameters('float32', layout.coordinateOffset, 2 * pointCount),
          labels: readParameters('uint32', layout.labelOffset, pointCount)
        }
      : undefined;
  const logits = createTransientView(graph, `${id}-grid-logits`, 'float32', sizes.maskLogits);
  const iou = createTransientView(graph, `${id}-iou`, 'float32', sizes.iou);
  const decodeComplete = createTransientView(graph, `${id}-decode-complete`, 'uint32', 1);
  const decoder = new GPUImageSegmentAnything({
    id,
    device: graph.device,
    stage: 'decode',
    grid: sourceGrid,
    configuration: model,
    weights: decoderWeights,
    embedding,
    inputStatus: {complete: inputComplete},
    points: promptPoints,
    box: hasBox ? readParameters('float32', layout.boxOffset, 4) : undefined,
    multimask,
    output: {
      lowResolutionLogits: createTransientView(
        graph,
        `${id}-native-logits`,
        'float32',
        sizes.lowResolutionLogits
      ),
      maskLogits: logits,
      iou,
      status: {complete: decodeComplete}
    }
  });
  const band = makeGPURasterBand(values, sourceGrid, {id: `${id}-mask`, validity});
  const placement = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-polygon-placement`,
    getGPURasterMaskPolygonsParameterValues({noDataValue: 0, localOrigin}, sourceGrid)
  );
  const geometryComplete = createTransientView(graph, `${id}-geometry-complete`, 'uint32', 1);
  const polygonizer = new GPURasterMaskPolygons({
    id: `${id}-polygons`,
    grid: sourceGrid,
    input: band,
    parameters: placement.parameters,
    output: {...polygons, status: {...polygons.status, complete: geometryComplete}}
  });
  const estimatedCommandNodeCount =
    decoder.estimatedCommandNodeCount +
    polygonizer.estimatedCommandNodeCount +
    DECODE_GLUE_NODE_ALLOWANCE;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);

  const builder = new RecipeBuilder(graph);
  const approximation =
    mask.status.approximation ??
    createTransientView(graph, `${id}-prompt-approximation`, 'uint32', 1);
  const [columnX, rowX, , columnY, rowY] = sourceGrid.affine;
  // These are the two mixed rows of the forward linear transform. Either one makes a
  // world-axis-aligned box oblique in raster coordinates.
  const usesEnvelope = hasBox && ((columnX !== 0 && rowX !== 0) || (columnY !== 0 && rowY !== 0));
  builder.addGlue(
    'prompt-approximation',
    createPromptExtractionApproximationNode(
      graph,
      id,
      parameters,
      layout.approximationOffset,
      usesEnvelope,
      approximation
    )
  );
  builder.add(decoder);
  builder.addGlue(
    'threshold',
    createPromptExtractionMaskNode(graph, id, {
      parameters,
      maskLogits: logits,
      iou,
      decodeComplete,
      values,
      validity
    })
  );
  builder.add(
    new GPUReduction({
      id: `${id}-mask-complete`,
      input: validity,
      output: maskComplete,
      operation: 'min'
    })
  );
  builder.addGlue('polygon-placement', placement.nodes);
  builder.add(polygonizer);
  builder.addGlue(
    'polygons-complete',
    createPromptExtractionPolygonStatusNode(
      graph,
      id,
      maskComplete,
      geometryComplete,
      polygons.status.complete
    )
  );

  return {
    contributors: builder.contributors,
    outputs: {
      mask: {grid: sourceGrid, band, status: {complete: maskComplete, approximation}},
      polygons,
      polygonLocalOrigin: localOrigin
    },
    intermediates: {maskLogits: logits, iou},
    status: {
      stages: [
        {stage: 'image-cache', status: {complete: inputComplete}},
        {stage: 'prompt', status: {approximation}},
        {stage: 'decode', status: {complete: decodeComplete}},
        {stage: 'mask', status: {complete: maskComplete}},
        {stage: 'polygons', status: polygons.status}
      ]
    },
    estimatedCommandNodeCount
  };
}

function captureComplete(id: string, path: string, status: CompleteStatus) {
  validateRequirement(id, Boolean(status), `${path} must supply a complete scalar`);
  const {complete} = captureWritableStatusFields(id, status, ['complete'], path);
  validateStatusWord(id, `${path}.complete`, complete);
  return complete;
}

function validateStatusWord(id: string, path: string, view: GraphDataView<'uint32'>) {
  validateSinglePackedView(view, ['uint32'], `${id} ${path}`, id);
  validateViewLength(id, path, view, 1);
}

function captureOutput(id: string, output: GPUPromptExtractionOutput, cellCount: number) {
  validateRequirement(id, Boolean(output), 'output must supply mask and polygons');
  const {mask, polygons: polygonOutput} = captureConstructionFields(output, ['mask', 'polygons']);
  validateRequirement(
    id,
    Boolean(mask),
    'output.mask must provide values, validity and status.complete'
  );
  validateRequirement(
    id,
    Boolean(polygonOutput),
    'output.polygons must provide caller-owned geometry views'
  );
  const {values, validity, status} = captureConstructionFields(mask, [
    'values',
    'validity',
    'status'
  ]);
  validateRequirement(id, Boolean(status), 'output.mask.status must supply a complete scalar');
  const {complete, approximation} = captureWritableStatusFields(
    id,
    status,
    ['complete', 'approximation'],
    'output.mask.status'
  );
  validateStatusWord(id, 'output.mask.status.complete', complete);
  if (approximation !== undefined)
    validateStatusWord(id, 'output.mask.status.approximation', approximation);
  validateSinglePackedView(values, ['uint32'], `${id} output.mask.values`, id);
  validateSinglePackedView(validity, ['uint32'], `${id} output.mask.validity`, id);
  validateViewLength(id, 'output.mask.values', values, cellCount);
  validateViewLength(id, 'output.mask.validity', validity, cellCount);
  const polygons = captureConstructionFields(polygonOutput, [
    'positions',
    'ringOffsets',
    'polygonOffsets',
    'polygonClassValue',
    'polygonArea',
    'sourceFeatureRows',
    'status'
  ]);
  validateRequirement(
    id,
    Boolean(polygons.status),
    'output.polygons.status must provide the eight named uint32 scalars'
  );
  const polygonStatus = captureWritableStatusFields(
    id,
    polygons.status,
    MASK_POLYGON_STATUS_FIELDS,
    'output.polygons.status'
  );
  validateStatusWord(id, 'output.polygons.status.complete', polygonStatus.complete);
  return {
    mask: {values, validity, status: {complete, approximation}},
    polygons: {...polygons, status: polygonStatus}
  };
}
