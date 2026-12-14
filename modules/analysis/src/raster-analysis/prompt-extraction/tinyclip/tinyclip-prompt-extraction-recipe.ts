// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {addPreparedRecipe} from '../../../analysis-core/graph-support/prepared-recipe';
import {RecipeBuilder} from '../../../analysis-core/graph-support/recipe-builder';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  isGraphDataView,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  addInstanceSegmentationRecipe,
  type GPUInstanceSegmentationRecipeProps,
  type GPUInstanceSegmentationRecipeResult,
  type GPUInstanceSegmentationTile
} from '../../instance-segmentation/index';
import {
  GPUTinyCLIPDetectionSelection,
  TINYCLIP_DETECTOR_STATUS_FIELDS,
  type GPUTinyCLIPDetections,
  type GPUTinyCLIPDetectionSelectionOutput,
  type GPUTinyCLIPDetectionSelectionProps
} from './gpu-tinyclip-detection-selection';

const RECIPE_ID = 'tinyclip-prompt-extraction';
const INSTANCE_DETECTOR_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete'
] as const;
type TileGrounding = Omit<GPUTinyCLIPDetectionSelectionProps, 'id' | 'detections'>;
type ViewBindings = Record<string, GraphDataView | undefined>;

export type GPUTinyCLIPPromptExtractionRecipeProps = Omit<
  GPUInstanceSegmentationRecipeProps,
  'tiles'
> & {
  /** Grounded detector outputs can supply compact pixel boxes alongside their world envelopes. */
  tiles: readonly (Omit<GPUInstanceSegmentationTile, 'detections'> & {
    detections?: GPUTinyCLIPDetections;
  })[];
  /** One slot per tile. An undefined slot preserves the tile's explicit prompts and detections. */
  grounding: readonly (TileGrounding | undefined)[];
};

export type GPUTinyCLIPPromptExtractionRecipeResult = Omit<
  GPUInstanceSegmentationRecipeResult,
  'outputs'
> & {
  outputs: GPUInstanceSegmentationRecipeResult['outputs'] & {
    /** Per-tile mappings back to source object IDs. Indices are the compact detector slots. */
    selections: readonly (GPUTinyCLIPDetectionSelectionOutput | undefined)[];
  };
};

/**
 * Selects detector boxes by text similarity before calling the existing MobileSAM instance recipe.
 * For tile t, add callerPromptCounts[t] and promptTileOffsets[t] to a selected row to address
 * the instance recipe's lineage. Explicit prompts on grounded tiles still occupy their old slots.
 */
export function addTinyCLIPPromptExtractionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUTinyCLIPPromptExtractionRecipeProps
): GPUTinyCLIPPromptExtractionRecipeResult {
  return addPreparedRecipe(graph, props, declareTinyCLIPPromptExtractionRecipe);
}

function declareTinyCLIPPromptExtractionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUTinyCLIPPromptExtractionRecipeProps
): GPUTinyCLIPPromptExtractionRecipeResult {
  const {grounding, tiles, ...instanceProps} = captureConstructionFields(props, [
    'grounding',
    'id',
    'grid',
    'tiles',
    'weights',
    'configuration',
    'parameters',
    'polygonParameters',
    'localOrigin',
    'pairCapacity',
    'maximumIterations',
    'output'
  ]);
  const id = instanceProps.id ?? RECIPE_ID;
  validateRequirement(
    id,
    Array.isArray(tiles) && Array.isArray(grounding) && grounding.length === tiles.length,
    'grounding must have one slot per tile'
  );
  const sourceTiles: GPUTinyCLIPPromptExtractionRecipeProps['tiles'] = tiles;
  const builder = new RecipeBuilder(graph);
  const selections: (GPUTinyCLIPDetectionSelectionOutput | undefined)[] = [];
  const selectionReads: ViewBindings = {};
  const selectionWrites: ViewBindings = {};
  let selectionNodeCount = 0;
  const selectedTiles = sourceTiles.map<GPUInstanceSegmentationTile>((tile, index) => {
    const source: TileGrounding | undefined = grounding[index];
    if (source === undefined) {
      selections.push(undefined);
      if (!tile || typeof tile !== 'object') return tile;
      const capturedTile = captureConstructionFields(tile, [
        'width',
        'height',
        'columnOffset',
        'rowOffset',
        'image',
        'prompts',
        'detections'
      ]);
      const detections = capturedTile.detections;
      if (!detections || typeof detections !== 'object') return capturedTile;
      const {pixelBoxes, queryIds} = captureConstructionFields(detections, [
        'pixelBoxes',
        'queryIds'
      ]);
      if (pixelBoxes === undefined && queryIds === undefined) return capturedTile;
      const path = `tiles[${index}].detections`;
      const {boxes, status} = captureConstructionFields(detections, ['boxes', 'status']);
      validateRequirement(
        id,
        isGraphDataView(pixelBoxes) && isGraphDataView(boxes) && pixelBoxes.length === boxes.length,
        `${path}.pixelBoxes must supply original tile pixels with one row per detector box`
      );
      validateRequirement(
        id,
        status === undefined || (status && typeof status === 'object'),
        `${path}.status must supply scalar views`
      );
      return {
        ...capturedTile,
        detections: {
          boxes: pixelBoxes,
          status: status && captureConstructionFields(status, INSTANCE_DETECTOR_STATUS_FIELDS)
        }
      };
    }
    validateRequirement(
      id,
      Boolean(source && typeof source === 'object'),
      `grounding[${index}] must supply a selection configuration or be undefined`
    );
    validateRequirement(
      id,
      Boolean(tile && typeof tile === 'object'),
      `tiles[${index}] must supply a detector tile for grounding`
    );
    const {embeddingWidth, text, imageEmbeddings, imageComplete, objectIds, parameters, output} =
      captureConstructionFields(source, [
        'embeddingWidth',
        'text',
        'imageEmbeddings',
        'imageComplete',
        'objectIds',
        'parameters',
        'output'
      ]);
    const capturedTile = captureConstructionFields(tile, [
      'width',
      'height',
      'columnOffset',
      'rowOffset',
      'image',
      'prompts',
      'detections'
    ]);
    validateRequirement(
      id,
      Boolean(capturedTile.detections),
      `tiles[${index}].detections must supply boxes for grounding`
    );
    const detections = capturedTile.detections!;
    const producer = new GPUTinyCLIPDetectionSelection({
      id: `${id}-grounding-${index}`,
      embeddingWidth,
      text,
      imageEmbeddings,
      imageComplete,
      objectIds,
      parameters,
      output,
      detections
    });
    const selected = producer.output;
    const path = `grounding[${index}]`;
    const query = captureConstructionFields(text, ['embedding', 'status']);
    recordViews(selectionReads, path, {
      'text.embedding': query.embedding,
      'text.status.complete': query.status.complete,
      imageEmbeddings,
      imageComplete,
      objectIds,
      parameters
    });
    recordDetectorViews(selectionReads, `${path}.detections`, detections);
    const currentWrites: ViewBindings = {};
    const {status, ...views} = selected;
    recordViews(currentWrites, `${path}.output`, views);
    recordViews(currentWrites, `${path}.output.status`, status);
    validateGraphOutputsDisjointFromInputs(id, currentWrites, selectionWrites);
    Object.assign(selectionWrites, currentWrites);
    selections.push(selected);
    selectionNodeCount += builder.add(producer).estimatedCommandNodeCount;
    return {...capturedTile, detections: {boxes: selected.boxes, status: selected.status}};
  });

  const instanceReads: ViewBindings = {};
  const sourceWeights = instanceProps.weights;
  // Observe the exact named weight reads performed by the instance recipe's planner. This
  // also covers lazy records whose named values do not appear in their property descriptors.
  const weights =
    selectionNodeCount > 0 && sourceWeights && typeof sourceWeights === 'object'
      ? new Proxy(sourceWeights, {
          get(target, key) {
            const value: unknown = Reflect.get(target, key);
            if (typeof key === 'string' && isGraphDataView(value)) {
              instanceReads[`instance.inputs.weights.${key}`] = value;
            }
            return value;
          }
        })
      : sourceWeights;
  const result = addInstanceSegmentationRecipe(graph, {
    ...instanceProps,
    weights,
    tiles: selectedTiles
  });
  if (selectionNodeCount > 0) {
    const instanceWrites: ViewBindings = {};
    instanceReads['instance.inputs.parameters'] = instanceProps.parameters;
    for (const [index, tile] of selectedTiles.entries()) {
      const {image, prompts, detections} = captureConstructionFields(tile, [
        'image',
        'prompts',
        'detections'
      ]);
      const path = `instance.inputs.tiles[${index}]`;
      for (const [bandIndex, band] of image.entries()) {
        recordViews(instanceReads, `${path}.image[${bandIndex}]`, {
          'storage.values': band.storage.values,
          validity: band.validity
        });
      }
      for (const [promptIndex, prompt] of (prompts ?? []).entries()) {
        const {points, box} = captureConstructionFields(prompt, ['points', 'box']);
        recordViews(instanceReads, `${path}.prompts[${promptIndex}]`, {
          box,
          'points.coordinates': points?.coordinates,
          'points.labels': points?.labels
        });
      }
      // Grounded detector inputs are already recorded under selectionReads.
      if (detections && !selections[index]) {
        const {boxes, status} = captureConstructionFields(detections, ['boxes', 'status']);
        instanceReads[`${path}.detections.boxes`] = boxes;
        if (status)
          recordViews(
            instanceReads,
            `${path}.detections.status`,
            captureConstructionFields(status, INSTANCE_DETECTOR_STATUS_FIELDS)
          );
      }
    }
    const {labels, lineage, polygons, status} = result.outputs;
    const {status: polygonStatus, ...polygonViews} = polygons;
    instanceWrites['instance.output.labels'] = labels;
    instanceWrites['instance.output.status.complete'] = status.complete;
    recordViews(instanceWrites, 'instance.output.lineage', lineage);
    recordViews(instanceWrites, 'instance.output.polygons', polygonViews);
    recordViews(instanceWrites, 'instance.output.polygons.status', polygonStatus);
    recordViews(instanceWrites, 'instance.output.status.labeling', status.labeling);
    recordViews(instanceWrites, 'instance.output.status.deduplication', status.deduplication);
    validateGraphOutputsDisjointFromInputs(id, selectionWrites, {
      ...selectionReads,
      ...instanceReads,
      ...instanceWrites
    });
    validateGraphOutputsDisjointFromInputs(id, instanceWrites, selectionReads);
    for (const [path, view] of Object.entries({...selectionReads, ...selectionWrites})) {
      validateRequirement(
        id,
        !view || getGraphViewBufferIdentity(view) !== instanceProps.polygonParameters.buffer,
        `${path} must use a buffer distinct from polygonParameters`
      );
    }
  }
  const estimatedCommandNodeCount = selectionNodeCount + result.estimatedCommandNodeCount;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    ...result,
    contributors: [...builder.contributors, ...result.contributors],
    outputs: {...result.outputs, selections},
    status: {
      stages: [
        ...selections.flatMap((selection, index) =>
          selection ? [{stage: `text-selection-${index}`, status: selection.status}] : []
        ),
        ...result.status.stages
      ]
    },
    estimatedCommandNodeCount
  };
}

function recordDetectorViews(
  views: ViewBindings,
  path: string,
  detections: GPUTinyCLIPDetections
): void {
  const {boxes, pixelBoxes, status} = captureConstructionFields(detections, [
    'boxes',
    'pixelBoxes',
    'status'
  ]);
  views[`${path}.boxes`] = boxes;
  views[`${path}.pixelBoxes`] = pixelBoxes;
  if (status)
    recordViews(
      views,
      `${path}.status`,
      captureConstructionFields(status, TINYCLIP_DETECTOR_STATUS_FIELDS)
    );
}

function recordViews(views: ViewBindings, path: string, fields: ViewBindings): void {
  for (const [name, view] of Object.entries(fields)) views[`${path}.${name}`] = view;
}
