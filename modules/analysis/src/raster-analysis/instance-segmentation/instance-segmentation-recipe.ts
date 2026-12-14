// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPUParameterBuffer,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  addPreparedRecipe,
  writeRecipeParameters
} from '../../analysis-core/graph-support/prepared-recipe';
import {
  getRecipeDestinationKeys,
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  DEDUPLICATION_BACKGROUND,
  GPUInstanceDeduplication,
  MAXIMUM_DEDUPLICATION_ITERATIONS,
  type GPUInstanceDeduplicationMaskOutput
} from '../instance-deduplication/index';
import {INSTANCE_DEDUPLICATION_PARAMETER_LENGTH} from '../instance-deduplication/instance-deduplication-parameters';
import {
  GPURasterMaskPolygons,
  GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  getGPURasterMaskPolygonsParameterValues,
  type GPURasterMaskPolygonsOutput
} from '../mask-polygons/index';
import {MASK_POLYGON_STATUS_FIELDS} from '../mask-polygons/mask-polygons-kernels';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  GPUImageSegmentAnything,
  MOBILE_SAM_MAXIMUM_IMAGE_SIZE,
  MOBILE_SAM_MAXIMUM_POINTS,
  type GPUImageSegmentAnythingDecodeProps,
  type MobileSAMConfiguration,
  type MobileSAMImageBands,
  type MobileSAMWeights
} from '../segment-anything/index';
import {planMobileSAMDecoder} from '../segment-anything/mobile-sam-decoder';
import {planMobileSAMEncoder} from '../segment-anything/mobile-sam-encoder';
import {
  captureMobileSAMConfiguration,
  getMobileSAMOutputSizesForModel,
  resolveMobileSAMGrid
} from '../segment-anything/mobile-sam-parameters';
import {
  addInstanceComponentScores,
  addInstanceDetectorBox,
  addInstanceLabelingStatus,
  addInstanceLineage,
  addInstanceMosaicTile,
  addInstancePolygonPublication,
  addInstancePromptMask,
  addInstancePromptOverlap,
  addInstanceTileInputCertificate,
  fillInstanceSegmentationView
} from './instance-segmentation-kernels';
import {
  INSTANCE_SEGMENTATION_ID,
  INSTANCE_SEGMENTATION_PARAMETER_LENGTH,
  MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT,
  MAXIMUM_INSTANCE_SEGMENTATION_TILE_COUNT
} from './instance-segmentation-parameters';

const LABELING_STATUS_FIELDS = ['complete', 'invalidCount'] as const;
const DEDUPLICATION_STATUS_FIELDS = [
  'candidateOverflow',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'invalidCount'
] as const;
const DETECTOR_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'complete',
  'overflow',
  'candidateOverflow'
] as const;
const DETECTOR_STATUS_FIELD_NAMES = new Set<string>(DETECTOR_STATUS_FIELDS);

type UintView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;

/** One instance request consisting of a point set, a box, or both. */
export type GPUInstanceSegmentationPrompt = Pick<
  GPUImageSegmentAnythingDecodeProps,
  'points' | 'box'
>;

export type GPUInstanceSegmentationDetections = {
  /** Packed tile-local [left, top, right, bottom] boxes in original image pixels. */
  boxes: GraphDataView<'float32x4'>;
  /**
   * Only the prefix below count is live (default: all boxes). Capacity loss or an incomplete
   * detector certificate clears labeling completeness. The available prefix still participates.
   * Additional status fields with defined values are refused.
   */
  status?: Partial<Record<(typeof DETECTOR_STATUS_FIELDS)[number], UintView>>;
};

export type GPUInstanceSegmentationTile = {
  /** Integer placement in grid column and row order. */
  columnOffset: number;
  rowOffset: number;
  width: number;
  height: number;
  /** Planar calibrated RGB inputs on this tile. */
  image: MobileSAMImageBands;
  /** Explicit slots come before detector rows in this tile's lineage. */
  prompts?: readonly GPUInstanceSegmentationPrompt[];
  detections?: GPUInstanceSegmentationDetections;
};

export type GPUInstanceSegmentationOutput = {
  /** Common-grid packed root IDs in row-major affine order. Background is 0xffffffff. */
  labels: UintView;
  /** polygonClassValue contains the root ID. A root can have several disconnected polygons. */
  polygons: GPURasterMaskPolygonsOutput & {
    /** Maximum MobileSAM IoU head score in the component, repeated for each retained polygon. */
    scores: FloatView;
  };
  lineage: {
    /** Owner root, or most-overlapping mosaic root for a fully suppressed mask. Missing is 0xffffffff. */
    instanceIds: UintView;
    /** Original MobileSAM IoU prediction for every successful decode. NaN for inactive or failed slots. */
    scores: FloatView;
    /** 1 when instanceIds names an associated instance. */
    validity: UintView;
    /** 1 when the prompt owns tile cells before the mosaic resolves conflicts. */
    ownership: UintView;
  };
  status: {
    /** Certifies labeling, deduplication, and polygonization, including output capacity. */
    complete: UintView;
    labeling: {
      /** Certifies encodes, active decodes, detector status and a zero or finite normal logit threshold. */
      complete: UintView;
      /** Active prompts whose decoder could not supply a usable mask and score. */
      invalidCount: UintView;
    };
    deduplication: GPUInstanceDeduplicationMaskOutput['status'];
  };
};

export type GPUInstanceSegmentationRecipeProps = {
  id?: string;
  /** Shared area-pixel grid. Polygon coordinates and area use the affine's native CRS. */
  grid: GPURasterMetadata;
  tiles: readonly GPUInstanceSegmentationTile[];
  weights: MobileSAMWeights;
  configuration?: MobileSAMConfiguration;
  /** Packed by getGPUInstanceSegmentationParameterValues. Contents may change between submissions. */
  parameters: FloatView;
  /** Recipe writes the static affine here. Reserve this caller-owned buffer for this recipe. */
  polygonParameters: GPUParameterBuffer<'float32'>;
  /** Optional native XY origin subtracted from polygon positions before float32 storage. */
  localOrigin?: readonly [number, number];
  /** Retained deduplication edges; defaults to capacity for every unordered prompt pair. */
  pairCapacity?: number;
  /** Budget of GPU-gated deduplication rounds, defaults to 16. */
  maximumIterations?: number;
  output: GPUInstanceSegmentationOutput;
};

export type GPUInstanceSegmentationRecipeResult = GPURecipeResult<
  GPUInstanceSegmentationOutput,
  {
    tileLabels: readonly GPURasterBufferBand<'uint32'>[];
    /** Deduplication evidence before mosaic conflicts; mergedArea counts the component's union. */
    deduplication: GPUInstanceDeduplicationMaskOutput;
  }
> & {
  grid: Readonly<GPURasterMetadata>;
  /** Add this native XY origin to the stored polygon coordinates. */
  localOrigin: readonly [number, number];
  /** Start of each tile's flat prompt range, followed by the terminal row count. */
  promptTileOffsets: readonly number[];
  /** Subtract this per-tile count from a detector prompt's local row to get its source row. */
  callerPromptCounts: readonly number[];
  estimatedCommandNodeCount: number;
};

type TilePlan = Omit<GPUInstanceSegmentationTile, 'prompts'> & {
  prompts: readonly GPUInstanceSegmentationPrompt[];
  firstPrompt: number;
  promptCount: number;
};

/**
 * Encode each RGB tile once, decode the single-mask token per prompt, and resolve foreground
 * overlap by descending IoU head score, then ascending prompt row. Cross-tile mask IoU deduplicates
 * tile-local labels. Mosaic conflicts use the maximum member score, then the smaller root ID.
 * Polygonize the resulting common raster with edge connectivity so seam-spanning cells join.
 *
 * Compile-time: tile placements and view shapes, image/model shape, prompt and detector capacity,
 * common affine and local origin, polygon capacities, and deduplication budget.
 * Per-frame: all image, prompt, detector, model weight, and threshold view contents.
 */
export function addInstanceSegmentationRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUInstanceSegmentationRecipeProps
): GPUInstanceSegmentationRecipeResult {
  validateRequirement(
    INSTANCE_SEGMENTATION_ID,
    props && typeof props === 'object',
    'props must provide the recipe inputs and outputs'
  );
  return addPreparedRecipe(graph, props, declareInstanceSegmentationRecipe);
}

function validateView<Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length?: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: 'GPUInstanceSegmentation'}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

function planTiles(
  id: string,
  grid: GPURasterMetadata,
  sourceTiles: readonly GPUInstanceSegmentationTile[],
  inputs: Record<string, GraphDataView | undefined>
): TilePlan[] {
  validateRequirement(id, Array.isArray(sourceTiles), 'tiles must be an array of placed RGB tiles');
  validateCapacity(
    id,
    'tiles.length',
    sourceTiles.length,
    1,
    MAXIMUM_INSTANCE_SEGMENTATION_TILE_COUNT
  );
  let firstPrompt = 0;
  return Array.from(sourceTiles, (sourceTile: GPUInstanceSegmentationTile, tileIndex) => {
    const path = `tiles[${tileIndex}]`;
    validateRequirement(
      id,
      sourceTile && typeof sourceTile === 'object',
      `${path} must be a placed RGB tile`
    );
    const {width, height, columnOffset, rowOffset, image, prompts, detections} =
      captureConstructionFields(sourceTile, [
        'width',
        'height',
        'columnOffset',
        'rowOffset',
        'image',
        'prompts',
        'detections'
      ]);
    validateCapacity(id, `${path}.columnOffset`, columnOffset, 0, grid.width - 1);
    validateCapacity(id, `${path}.rowOffset`, rowOffset, 0, grid.height - 1);
    validateCapacity(
      id,
      `${path}.width`,
      width,
      1,
      Math.min(grid.width - columnOffset, MOBILE_SAM_MAXIMUM_IMAGE_SIZE)
    );
    validateCapacity(
      id,
      `${path}.height`,
      height,
      1,
      Math.min(grid.height - rowOffset, MOBILE_SAM_MAXIMUM_IMAGE_SIZE)
    );
    validateRequirement(
      id,
      Array.isArray(image) && image.length === 3,
      `${path}.image must contain three planar RGB bands`
    );
    for (const [channel, band] of image.entries()) {
      const bandPath = `${path}.image[${channel}]`;
      validateRequirement(
        id,
        band?.storage?.kind === 'buffer',
        `${bandPath} must be a float32 buffer band`
      );
      validateView(
        id,
        `${bandPath}.storage.values`,
        band.storage.values,
        'float32',
        width * height
      );
      if (band.validity !== undefined)
        validateView(id, `${bandPath}.validity`, band.validity, 'uint32', width * height);
      inputs[`${bandPath}.storage.values`] = band.storage.values;
      inputs[`${bandPath}.validity`] = band.validity;
    }
    validateRequirement(
      id,
      prompts === undefined || Array.isArray(prompts),
      `${path}.prompts must be an array`
    );
    validateCapacity(
      id,
      `${path}.prompts.length`,
      prompts?.length ?? 0,
      0,
      MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT
    );
    const callerPrompts = Array.from(
      prompts ?? [],
      (prompt: GPUInstanceSegmentationPrompt, promptIndex) => {
        const promptPath = `${path}.prompts[${promptIndex}]`;
        validateRequirement(
          id,
          prompt && typeof prompt === 'object',
          `${promptPath} must specify points or a box`
        );
        const {points, box} = captureConstructionFields(prompt, ['points', 'box']);
        validateRequirement(
          id,
          points !== undefined || box !== undefined,
          `${promptPath} must specify points or a box`
        );
        if (box !== undefined) validateView(id, `${promptPath}.box`, box, 'float32', 4);
        inputs[`${promptPath}.box`] = box;
        if (points === undefined) return {box};
        validateRequirement(
          id,
          points && typeof points === 'object',
          `${promptPath}.points must specify count, coordinates and labels`
        );
        const pointFields = captureConstructionFields(points, ['count', 'coordinates', 'labels']);
        validateCapacity(
          id,
          `${promptPath}.points.count`,
          pointFields.count,
          1,
          MOBILE_SAM_MAXIMUM_POINTS
        );
        validateView(
          id,
          `${promptPath}.points.coordinates`,
          pointFields.coordinates,
          'float32',
          pointFields.count * 2
        );
        validateView(
          id,
          `${promptPath}.points.labels`,
          pointFields.labels,
          'uint32',
          pointFields.count
        );
        inputs[`${promptPath}.points.coordinates`] = pointFields.coordinates;
        inputs[`${promptPath}.points.labels`] = pointFields.labels;
        return {points: pointFields, box};
      }
    );
    let detector: GPUInstanceSegmentationDetections | undefined;
    if (detections !== undefined) {
      validateRequirement(
        id,
        detections && typeof detections === 'object',
        `${path}.detections must provide packed boxes`
      );
      const {boxes, status} = captureConstructionFields(detections, ['boxes', 'status']);
      validateView(id, `${path}.detections.boxes`, boxes, 'float32x4');
      validateCapacity(
        id,
        `${path}.detections.boxes.length`,
        boxes.length,
        0,
        MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT
      );
      validateRequirement(
        id,
        status === undefined || (status && typeof status === 'object'),
        `${path}.detections.status must provide scalar views`
      );
      if (status !== undefined) {
        for (const name of getRecipeDestinationKeys(status)) {
          validateRequirement(
            id,
            DETECTOR_STATUS_FIELD_NAMES.has(name) ||
              (status as Record<string, unknown>)[name] === undefined,
            `${path}.detections.status.${name} is unsupported. Accepted fields are ${DETECTOR_STATUS_FIELDS.join(', ')}`
          );
        }
      }
      const statusFields = status && captureConstructionFields(status, DETECTOR_STATUS_FIELDS);
      for (const field of DETECTOR_STATUS_FIELDS) {
        const view = statusFields?.[field];
        if (view === undefined) continue;
        const fieldPath = `${path}.detections.status.${field}`;
        validateView(id, fieldPath, view, 'uint32', 1);
        inputs[fieldPath] = view;
      }
      inputs[`${path}.detections.boxes`] = boxes;
      detector = {boxes, status: statusFields};
    }
    const promptCount = callerPrompts.length + (detector?.boxes.length ?? 0);
    validateCapacity(
      id,
      `${path} prompt slots`,
      promptCount,
      1,
      MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT
    );
    const tile = {
      width,
      height,
      columnOffset,
      rowOffset,
      image,
      prompts: callerPrompts,
      detections: detector,
      firstPrompt,
      promptCount
    };
    firstPrompt += promptCount;
    validateCapacity(
      id,
      'total prompt slots',
      firstPrompt,
      1,
      MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT
    );
    return tile;
  });
}

function snapshotOutput(
  id: string,
  source: GPUInstanceSegmentationOutput,
  cellCount: number,
  promptCount: number
): {
  output: GPUInstanceSegmentationOutput;
  views: Record<string, GraphDataView>;
} {
  validateRequirement(
    id,
    source && typeof source === 'object',
    'output must provide caller-owned destinations'
  );
  const {labels, lineage, polygons, status} = captureConstructionFields(source, [
    'labels',
    'lineage',
    'polygons',
    'status'
  ]);
  validateRequirement(
    id,
    lineage && typeof lineage === 'object',
    'output.lineage must provide instanceIds, scores, validity and ownership'
  );
  validateRequirement(
    id,
    polygons && typeof polygons === 'object',
    'output.polygons must provide polygon geometry and scores'
  );
  validateRequirement(
    id,
    status && typeof status === 'object',
    'output.status must provide complete, labeling and deduplication'
  );
  // Nested groups are metadata to the scalar-destination validator.
  const recipeStatus = captureWritableStatusFields(id, status, ['complete']);
  const {labeling, deduplication} = captureConstructionFields(status, [
    'labeling',
    'deduplication'
  ]);
  validateRequirement(
    id,
    labeling && typeof labeling === 'object',
    'output.status.labeling must provide named scalar views'
  );
  validateRequirement(
    id,
    deduplication && typeof deduplication === 'object',
    'output.status.deduplication must provide named scalar views'
  );
  const lineageOutput = captureConstructionFields(lineage, [
    'instanceIds',
    'scores',
    'validity',
    'ownership'
  ]);
  const polygonFields = captureConstructionFields(polygons, [
    'positions',
    'ringOffsets',
    'polygonOffsets',
    'polygonClassValue',
    'polygonArea',
    'sourceFeatureRows',
    'status',
    'scores'
  ]);
  validateRequirement(
    id,
    polygonFields.status && typeof polygonFields.status === 'object',
    'output.polygons.status must provide named scalar views'
  );
  const polygonStatus = captureWritableStatusFields(
    id,
    polygonFields.status,
    MASK_POLYGON_STATUS_FIELDS,
    'output.polygons.status'
  );
  const polygonOutput = {...polygonFields, status: polygonStatus};
  const statusOutput = {
    complete: recipeStatus.complete,
    labeling: captureWritableStatusFields(
      id,
      labeling,
      LABELING_STATUS_FIELDS,
      'output.status.labeling'
    ),
    deduplication: captureWritableStatusFields(
      id,
      deduplication,
      DEDUPLICATION_STATUS_FIELDS,
      'output.status.deduplication'
    )
  };
  validateView(id, 'output.labels', labels, 'uint32', cellCount);
  validateView(id, 'output.lineage.instanceIds', lineageOutput.instanceIds, 'uint32', promptCount);
  validateView(id, 'output.lineage.scores', lineageOutput.scores, 'float32', promptCount);
  validateView(id, 'output.lineage.validity', lineageOutput.validity, 'uint32', promptCount);
  validateView(id, 'output.lineage.ownership', lineageOutput.ownership, 'uint32', promptCount);
  validateView(id, 'output.polygons.polygonOffsets', polygonOutput.polygonOffsets, 'uint32');
  validateCapacity(
    id,
    'output.polygons.polygonOffsets.length',
    polygonOutput.polygonOffsets.length,
    1,
    cellCount + 1
  );
  validateView(
    id,
    'output.polygons.scores',
    polygonOutput.scores,
    'float32',
    polygonOutput.polygonOffsets.length - 1
  );
  validateView(id, 'output.polygons.positions', polygonOutput.positions, 'float32x2');
  validateView(id, 'output.polygons.ringOffsets', polygonOutput.ringOffsets, 'uint32');
  validateView(id, 'output.polygons.polygonClassValue', polygonOutput.polygonClassValue, 'uint32');
  validateView(id, 'output.polygons.polygonArea', polygonOutput.polygonArea, 'float32');
  validateView(id, 'output.polygons.sourceFeatureRows', polygonOutput.sourceFeatureRows, 'uint32');
  validateView(id, 'output.status.complete', statusOutput.complete, 'uint32', 1);
  const views: Record<string, GraphDataView> = {
    'output.labels': labels,
    'output.lineage.instanceIds': lineageOutput.instanceIds,
    'output.lineage.scores': lineageOutput.scores,
    'output.lineage.validity': lineageOutput.validity,
    'output.lineage.ownership': lineageOutput.ownership,
    'output.polygons.positions': polygonOutput.positions,
    'output.polygons.ringOffsets': polygonOutput.ringOffsets,
    'output.polygons.polygonOffsets': polygonOutput.polygonOffsets,
    'output.polygons.polygonClassValue': polygonOutput.polygonClassValue,
    'output.polygons.polygonArea': polygonOutput.polygonArea,
    'output.polygons.sourceFeatureRows': polygonOutput.sourceFeatureRows,
    'output.polygons.scores': polygonOutput.scores,
    'output.status.complete': statusOutput.complete
  };
  function validateStatus<Fields extends string>(
    path: string,
    fields: Record<Fields, UintView>,
    names: readonly Fields[]
  ): void {
    for (const name of names) {
      const view = fields[name];
      validateView(id, `${path}.${name}`, view, 'uint32', 1);
      views[`${path}.${name}`] = view;
    }
  }
  validateStatus('output.polygons.status', polygonStatus, MASK_POLYGON_STATUS_FIELDS);
  validateStatus('output.status.labeling', statusOutput.labeling, LABELING_STATUS_FIELDS);
  validateStatus(
    'output.status.deduplication',
    statusOutput.deduplication,
    DEDUPLICATION_STATUS_FIELDS
  );

  validateDisjointWritableViews(id, views, {separateDispatches: true});
  validateDisjointWritableViews(
    id,
    {
      'output.lineage.instanceIds': lineageOutput.instanceIds,
      'output.lineage.scores': lineageOutput.scores,
      'output.lineage.validity': lineageOutput.validity,
      'output.lineage.ownership': lineageOutput.ownership
    },
    {strictAlignedBindings: true}
  );
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.status.labeling.complete': statusOutput.labeling.complete},
    {'output.status.labeling.invalidCount': statusOutput.labeling.invalidCount}
  );
  if (polygonOutput.scores.length > 0) {
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.polygons.scores': polygonOutput.scores},
      {
        'output.polygons.polygonClassValue': polygonOutput.polygonClassValue,
        'output.polygons.status.count': polygonStatus.count
      }
    );
  }
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.status.complete': statusOutput.complete},
    {
      'output.status.labeling.complete': statusOutput.labeling.complete,
      'output.status.deduplication.complete': statusOutput.deduplication.complete,
      'output.polygons.status.complete': polygonStatus.complete
    }
  );
  return {
    output: {labels, polygons: polygonOutput, lineage: lineageOutput, status: statusOutput},
    views
  };
}

function snapshotWeights(
  id: string,
  weights: MobileSAMWeights,
  model: MobileSAMConfiguration
): MobileSAMWeights {
  // As in the checkpoint packer, these plans enumerate the groups. Model configuration
  // determines their shapes, independent of original tile dimensions, prompt kind or validity.
  const grid = resolveMobileSAMGrid(id, model.imageSize, model.imageSize, model.imageSize);
  const encoder = planMobileSAMEncoder(model, grid, [false, false, false]);
  const decoder = planMobileSAMDecoder(model, grid, {
    pointCount: 1,
    box: false,
    multimask: false,
    inputComplete: true,
    promptEmbedding: false
  });
  const groups = new Map([...encoder.weightGroups, ...decoder.weightGroups]);
  return Object.freeze(
    Object.fromEntries(
      Array.from(groups, ([name, group]) => {
        const view = weights[name];
        validateView(id, `weights.${name}`, view, 'float32', group.length);
        return [name, view] as const;
      })
    )
  );
}

function declareInstanceSegmentationRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUInstanceSegmentationRecipeProps
): GPUInstanceSegmentationRecipeResult {
  const id = props.id ?? INSTANCE_SEGMENTATION_ID;
  validateRequirement(
    id,
    props.grid && Array.isArray(props.grid.affine) && props.grid.affine.length === 6,
    'grid.affine must contain six finite values'
  );
  const grid = snapshotRasterGrid(props.grid);
  const cellCount = validateRasterGrid(id, grid);
  validateCapacity(
    id,
    'grid cell count',
    cellCount,
    1,
    GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area',
    "grid.pixelInterpretation must be 'area'"
  );
  const {
    parameters,
    polygonParameters,
    localOrigin,
    weights: sourceWeights,
    configuration,
    maximumIterations = 16
  } = props;
  const model = captureMobileSAMConfiguration(id, configuration);
  validateView(id, 'parameters', parameters, 'float32', INSTANCE_SEGMENTATION_PARAMETER_LENGTH);
  validateRequirement(
    id,
    polygonParameters instanceof GPUParameterBuffer &&
      polygonParameters.format === 'float32' &&
      polygonParameters.length === GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH &&
      polygonParameters.buffer.device === graph.device,
    `polygonParameters must be a graph-device GPUParameterBuffer with ${GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH} float32 rows`
  );
  validateRequirement(
    id,
    localOrigin === undefined ||
      (Array.isArray(localOrigin) &&
        localOrigin.length === 2 &&
        Number.isFinite(localOrigin[0]) &&
        Number.isFinite(localOrigin[1])),
    'localOrigin must contain two finite native coordinates'
  );
  const polygonValues = packPolygonPlacement(id, grid, localOrigin);
  validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_DEDUPLICATION_ITERATIONS);
  validateRequirement(
    id,
    sourceWeights && typeof sourceWeights === 'object',
    'weights must supply the packed MobileSAM groups'
  );
  const polygonParameterView = polygonParameters.importToGraph(graph, `${id}-polygon-parameters`);
  const inputs: Record<string, GraphDataView | undefined> = {
    parameters,
    polygonParameters: polygonParameterView
  };
  const tiles = planTiles(id, grid, props.tiles, inputs);
  const promptCount = tiles.reduce((count, tile) => count + tile.promptCount, 0);
  const promptTileOffsets = [...tiles.map(tile => tile.firstPrompt), promptCount];
  const maximumPairs = (promptCount * (promptCount - 1)) / 2;
  const pairCapacity = props.pairCapacity ?? maximumPairs;
  validateCapacity(id, 'pairCapacity', pairCapacity, 0, maximumPairs);
  const {output, views} = snapshotOutput(id, props.output, cellCount, promptCount);
  const weights = snapshotWeights(id, sourceWeights, model);
  for (const [name, view] of Object.entries(weights)) inputs[`weights.${name}`] = view;
  validateGraphOutputsDisjointFromInputs(id, views, inputs);
  // This buffer is uploaded by the recipe at declaration and must not overwrite another input.
  const {polygonParameters: placement, ...otherInputs} = inputs;
  validateGraphOutputsDisjointFromInputs(id, {polygonParameters: placement}, otherInputs);
  validateGraphViewsBelongToGraph(id, graph, [...Object.values(inputs), ...Object.values(views)]);
  validateRasterStorageBindings(graph, id, [...Object.values(inputs), ...Object.values(views)], {
    'largest tile scratch plane': Math.max(...tiles.map(tile => tile.width * tile.height)) * 4,
    'prompt overlap counters': promptCount ** 2 * 4
  });

  const builder = new RecipeBuilder(graph);
  const promptScores = createTransientView(graph, `${id}-prompt-scores`, 'float32', promptCount);
  const inputComplete = createTransientView(graph, `${id}-input-complete`, 'uint32', 1);
  fillInstanceSegmentationView(builder, `${id}-initialize-input-status`, inputComplete, '1u');
  fillInstanceSegmentationView(
    builder,
    `${id}-clear-invalid-count`,
    output.status.labeling.invalidCount,
    '0u'
  );

  let modelNodeCount = 0;
  const tileCoverage: UintView[] = [];
  const tileLabels = tiles.map((tile, tileIndex) => {
    const tileId = `${id}-tile-${tileIndex}`;
    const labels = createTransientView(
      graph,
      `${tileId}-labels`,
      'uint32',
      tile.width * tile.height
    );
    const coverage = createTransientView(graph, `${tileId}-coverage`, 'uint32', labels.length);
    tileCoverage.push(coverage);
    fillInstanceSegmentationView(
      builder,
      `${tileId}-initialize-labels`,
      labels,
      `${DEDUPLICATION_BACKGROUND}u`
    );
    fillInstanceSegmentationView(builder, `${tileId}-initialize-coverage`, coverage, '0u');
    modelNodeCount += addTileMasks(builder, tileId, tile, {
      weights,
      configuration: model,
      parameters,
      inputComplete,
      labels,
      coverage,
      promptScores,
      invalidCount: output.status.labeling.invalidCount
    });
    return toLabelBand(`${tileId}-labels`, labels);
  });
  addInstanceLabelingStatus(
    builder,
    `${id}-labeling-status`,
    parameters,
    inputComplete,
    output.status.labeling
  );

  const deduplication = {
    globalIds: createTransientView(graph, `${id}-root-ids`, 'uint32', promptCount),
    mergedArea: createTransientView(graph, `${id}-merged-area`, 'uint32', promptCount),
    status: output.status.deduplication
  };
  const merge = builder.add(
    new GPUInstanceDeduplication({
      id: `${id}-deduplication`,
      mode: 'masks',
      grid,
      tiles: tiles.map(
        ({columnOffset, rowOffset, width, height, promptCount: instanceCount}, index) => ({
          columnOffset,
          rowOffset,
          width,
          height,
          instanceCount,
          labels: tileLabels[index]
        })
      ),
      maximumInstances: promptCount,
      maximumIterations,
      pairCapacity,
      parameters: graph.createDataView(parameters.buffer, {
        format: 'float32',
        length: INSTANCE_DEDUPLICATION_PARAMETER_LENGTH,
        byteOffset: parameters.byteOffset
      }),
      output: deduplication
    })
  );

  const componentKeys = createTransientView(
    graph,
    `${id}-component-score-keys`,
    'uint32',
    promptCount
  );
  const componentScores = createTransientView(
    graph,
    `${id}-component-scores`,
    'float32',
    promptCount
  );
  addInstanceComponentScores(
    builder,
    `${id}-component-keys`,
    deduplication.globalIds,
    deduplication.mergedArea,
    promptScores,
    componentKeys,
    componentScores
  );
  fillInstanceSegmentationView(
    builder,
    `${id}-initialize-mosaic`,
    output.labels,
    `${DEDUPLICATION_BACKGROUND}u`
  );
  for (const [index, tile] of tiles.entries()) {
    addInstanceMosaicTile(
      builder,
      `${id}-mosaic-${index}`,
      tile,
      grid.width,
      tileLabels[index].storage.values,
      deduplication.globalIds,
      componentScores,
      output.labels
    );
  }
  const promptOverlaps = createTransientView(
    graph,
    `${id}-prompt-overlaps`,
    'uint32',
    promptCount ** 2
  );
  fillInstanceSegmentationView(builder, `${id}-clear-prompt-overlaps`, promptOverlaps, '0u');
  for (const [index, tile] of tiles.entries()) {
    addInstancePromptOverlap(
      builder,
      `${id}-prompt-overlap-${index}`,
      tile,
      grid.width,
      tileCoverage[index],
      deduplication.mergedArea,
      output.labels,
      promptOverlaps
    );
  }
  addInstanceLineage(
    builder,
    `${id}-prompt-lineage`,
    deduplication.globalIds,
    deduplication.mergedArea,
    promptScores,
    promptOverlaps,
    output.lineage
  );
  const polygonizer = builder.add(
    new GPURasterMaskPolygons({
      id: `${id}-polygonization`,
      grid,
      input: toLabelBand(`${id}-mosaic`, output.labels),
      parameters: polygonParameterView,
      output: output.polygons
    })
  );
  addInstancePolygonPublication(builder, `${id}-publication`, componentScores, output);
  const estimatedCommandNodeCount =
    modelNodeCount +
    merge.estimatedCommandNodeCount +
    polygonizer.estimatedCommandNodeCount +
    builder.glueStages.reduce((count, stage) => count + stage.nodes.length, 0);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  writeRecipeParameters(graph, polygonParameters, polygonValues);
  return {
    contributors: builder.contributors,
    outputs: output,
    intermediates: {tileLabels, deduplication},
    status: {
      stages: [
        {stage: 'labeling', status: output.status.labeling},
        {stage: 'deduplication', status: deduplication.status},
        {stage: 'polygonization', status: output.polygons.status},
        {stage: 'instance-segmentation', status: {complete: output.status.complete}}
      ]
    },
    grid,
    localOrigin: Object.freeze([localOrigin?.[0] ?? 0, localOrigin?.[1] ?? 0] as const),
    promptTileOffsets: Object.freeze(promptTileOffsets),
    callerPromptCounts: Object.freeze(tiles.map(tile => tile.prompts.length)),
    estimatedCommandNodeCount
  };
}

function toLabelBand(id: string, values: UintView): GPURasterBufferBand<'uint32'> {
  return {id, format: 'uint32', storage: {kind: 'buffer', values}};
}

function packPolygonPlacement(
  id: string,
  grid: GPURasterMetadata,
  localOrigin: readonly [number, number] | undefined
): Float32Array {
  try {
    return getGPURasterMaskPolygonsParameterValues({localOrigin}, grid);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    validateRequirement(id, false, detail.replace(/^getGPURasterMaskPolygonsParameterValues /, ''));
    throw error;
  }
}

function addTileMasks<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  tile: TilePlan,
  props: {
    weights: MobileSAMWeights;
    configuration: MobileSAMConfiguration;
    parameters: FloatView;
    inputComplete: UintView;
    labels: UintView;
    coverage: UintView;
    promptScores: FloatView;
    invalidCount: UintView;
  }
): number {
  const {graph} = builder;
  const {
    weights,
    configuration,
    parameters,
    inputComplete,
    labels,
    coverage,
    promptScores,
    invalidCount
  } = props;
  const {image, prompts, detections, firstPrompt, promptCount, width, height} = tile;
  const grid = {width, height};
  const sizes = getMobileSAMOutputSizesForModel(grid, 0, false, false, configuration);
  const embedding = createTransientView(graph, `${id}-embedding`, 'float32', sizes.embedding);
  const encoded = createTransientView(graph, `${id}-encoded`, 'uint32', 1);
  const encoder = builder.add(
    new GPUImageSegmentAnything({
      id: `${id}-encode`,
      stage: 'encode',
      device: graph.device,
      grid,
      configuration,
      weights,
      image,
      output: {embedding, status: {complete: encoded}}
    })
  );
  addInstanceTileInputCertificate(
    builder,
    `${id}-input-status`,
    encoded,
    inputComplete,
    detections?.boxes.length ?? 0,
    detections?.status
  );

  // Each decode is followed by its paint pass before the next overwrites these output views.
  const maskLogits = createTransientView(graph, `${id}-mask-logits`, 'float32', sizes.maskLogits);
  const lowResolutionLogits = createTransientView(
    graph,
    `${id}-native-logits`,
    'float32',
    sizes.lowResolutionLogits
  );
  const iou = createTransientView(graph, `${id}-iou`, 'float32', 1);
  const decoded = createTransientView(graph, `${id}-decoded`, 'uint32', 1);
  const stagedBox = detections?.boxes.length
    ? createTransientView(graph, `${id}-box`, 'float32', 4)
    : undefined;
  let estimatedCommandNodeCount = encoder.estimatedCommandNodeCount;
  for (let localPrompt = 0; localPrompt < promptCount; localPrompt++) {
    const promptId = `${id}-prompt-${localPrompt}`;
    const caller = prompts[localPrompt];
    const detectorRow = caller ? undefined : localPrompt - prompts.length;
    const detectorCount = detectorRow === undefined ? undefined : detections?.status?.count;
    let box = caller?.box;
    if (detectorRow !== undefined && detections && stagedBox) {
      addInstanceDetectorBox(
        builder,
        `${promptId}-load-box`,
        detections.boxes,
        detectorRow,
        detectorCount,
        stagedBox
      );
      box = stagedBox;
    }
    const decoder = builder.add(
      new GPUImageSegmentAnything({
        id: promptId,
        stage: 'decode',
        device: graph.device,
        grid,
        configuration,
        weights,
        embedding,
        inputStatus: {complete: encoded},
        points: caller?.points,
        box,
        output: {maskLogits, lowResolutionLogits, iou, status: {complete: decoded}}
      })
    );
    estimatedCommandNodeCount += decoder.estimatedCommandNodeCount;
    addInstancePromptMask(builder, `${promptId}-mask`, {
      firstPrompt,
      localPrompt,
      detectorRow,
      detectorCount,
      decoded,
      logits: maskLogits,
      score: iou,
      promptScores,
      labels,
      coverage,
      parameters,
      invalidCount
    });
  }
  return estimatedCommandNodeCount;
}
