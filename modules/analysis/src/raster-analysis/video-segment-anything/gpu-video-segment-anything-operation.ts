// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {AnalysisCommandOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {
  type GPUCommandGraph,
  type GPUCommandContext as GPUCommandOperationContext,
  type GPUCommandProps as GPUCommandOperationProps,
  type GPUGraphOperationValueUse
} from '@luma.gl/graph/api';
import {
  createFillNode,
  resolveGPUSpatialContext,
  validateCapacity,
  validateOperationGraphNames,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {
  captureConstructionFields,
  captureConstructionFieldSubset,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {planEfficientTAMFrame} from './efficienttam-frame';
import {
  captureEfficientTAMConfiguration,
  EFFICIENT_TAM_MAXIMUM_POINTS,
  getEfficientTAMGrid,
  getEfficientTAMMemoryStateLength,
  getEfficientTAMOutputSizesForModel,
  validateEfficientTAMDirection,
  VIDEO_SEGMENT_ANYTHING_ID,
  type EfficientTAMDirection
} from './efficienttam-parameters';
import {
  GPUVideoSegmentAnything,
  type GPUVideoSegmentAnythingProps
} from './gpu-video-segment-anything';

type BandNames = {values: string; validity?: string};

const nextFrameScope = new WeakMap<GPUCommandGraph, number>();

type FrameOperationProps = Pick<
  GPUVideoSegmentAnythingProps,
  'id' | 'stage' | 'direction' | 'grid' | 'configuration' | 'spatialContext'
> & {
  /** Name of a packed one-row uint32 input. Required only in reverse. */
  frameIndex?: string;
  /** Declare both state values with GPUGraph.addState and bind the same storage across frames. */
  memory: string;
  memoryState: string;
  /** Names of calibrated float32 red, green and blue values and optional uint32 validity. */
  image: readonly [BandNames, BandNames, BandNames];
  weights: Readonly<Record<string, string>>;
  points?: {count: number; coordinates: string; labels: string};
  box?: string;
  maskPrompt?: string;
  output: {
    maskLogits: string;
    lowResolutionLogits: string;
    iou: string;
    objectScoreLogit: string;
    status: {complete: string};
  };
};

export type GPUVideoSegmentAnythingOperationProps =
  | FrameOperationProps
  | {
      id?: string;
      stage: 'reset';
      /** Selects the state shape to reset. Defaults to 'forward'. */
      direction?: EfficientTAMDirection;
      frameIndex?: never;
      /** Name of the borrowed uint32 graph state to clear. */
      memoryState: string;
    };

/**
 * An EfficientTAM initialize, track or reset stage in a GPU-only GPUGraph. Initialize and track
 * use the same caller-owned state vectors in submission order. A successful initialize replaces
 * the anchor and logically discards old history. Reset zeros all memoryState words, so
 * tracking requires a new successful initialize. Reset has no frame outputs.
 *
 * Compile-time: stage, direction, logical port names, grid dimensions, configuration, prompt kind
 * and point count. Per-frame: image, prompt, frame index, weight and state contents. Frame output
 * targets may be supplied by the caller. Each writable named value requires a separate physical
 * buffer, disjoint from all other named bindings. Bind state by name when sharing vectors across
 * separately compiled stages.
 */
export class GPUVideoSegmentAnythingOperation extends AnalysisCommandOperation {
  constructor(props: GPUVideoSegmentAnythingOperationProps) {
    super(resolveEfficientTAMOperation(props));
  }
}

function resolveEfficientTAMOperation(
  props: GPUVideoSegmentAnythingOperationProps
): GPUCommandOperationProps {
  const {
    id: requestedId,
    stage,
    direction = 'forward',
    frameIndex,
    memoryState
  } = captureConstructionFields(props, ['id', 'stage', 'direction', 'frameIndex', 'memoryState']);
  const id = requestedId ?? `${VIDEO_SEGMENT_ANYTHING_ID}-${stage}`;
  validateRequirement(
    id,
    stage === 'initialize' || stage === 'track' || stage === 'reset',
    "stage must be 'initialize', 'track' or 'reset'"
  );
  validateEfficientTAMDirection(id, direction);
  const reverse = direction === 'reverse';
  const stateLength = getEfficientTAMMemoryStateLength(reverse);
  const stateUse = getStateUse(memoryState, stateLength);
  if (stage === 'reset') {
    validateRequirement(
      id,
      frameIndex === undefined,
      'stage reset requires frameIndex to be omitted'
    );
    validateOperationGraphNames(id, {memoryState}, {});
    return {
      id,
      ports: {memoryState},
      contract: Object.freeze({values: Object.freeze([stateUse])}),
      createNodes: ({graph, resolveVector}) => {
        const view = getOperationView(id, resolveVector, 'memoryState', 'uint32');
        validateViewLength(id, 'memoryState', view, stateLength);
        validateRequirement(
          id,
          (view.buffer.usage & Buffer.STORAGE) !== 0,
          'memoryState buffer must have STORAGE usage'
        );
        return createFillNode(graph, {
          id: `${id}-state`,
          operation: `${VIDEO_SEGMENT_ANYTHING_ID}-reset`,
          view,
          type: 'u32',
          value: '0u'
        });
      }
    };
  }
  validateRequirement(
    id,
    reverse ? typeof frameIndex === 'string' && frameIndex.length > 0 : frameIndex === undefined,
    reverse
      ? 'frameIndex must name a one-row uint32 graph input for direction reverse'
      : 'frameIndex must be omitted for direction forward'
  );

  const {
    grid: sourceGrid,
    configuration,
    spatialContext,
    image,
    weights,
    memory,
    points,
    box,
    maskPrompt,
    output
  } = captureConstructionFields(props as FrameOperationProps, [
    'grid',
    'configuration',
    'spatialContext',
    'image',
    'weights',
    'memory',
    'points',
    'box',
    'maskPrompt',
    'output'
  ]);
  validateRequirement(
    id,
    sourceGrid !== null && typeof sourceGrid === 'object',
    'grid must specify width and height'
  );
  const {width, height} = captureConstructionFields(sourceGrid, ['width', 'height']);
  const grid = getEfficientTAMGrid(id, width, height);
  validateRequirement(
    id,
    configuration === undefined || (configuration !== null && typeof configuration === 'object'),
    'configuration must supply the model dimensions'
  );
  const model = captureEfficientTAMConfiguration(id, configuration);
  const context = resolveGPUSpatialContext(id, spatialContext);

  const initialize = stage === 'initialize';
  validateRequirement(
    id,
    points === undefined || (points !== null && typeof points === 'object'),
    'points must supply count, coordinates and labels'
  );
  const hasBox = box !== undefined;
  const hasMask = maskPrompt !== undefined;
  const hasPrompt = points !== undefined || hasBox || hasMask;
  validateRequirement(
    id,
    initialize || !hasPrompt,
    'stage track requires points, box and maskPrompt to be omitted'
  );
  validateRequirement(
    id,
    !hasMask || (points === undefined && !hasBox),
    'maskPrompt must be supplied without points or box'
  );
  validateRequirement(
    id,
    !initialize || hasPrompt,
    'stage initialize requires points, box or maskPrompt'
  );
  const pointFields =
    points && captureConstructionFields(points, ['count', 'coordinates', 'labels']);
  const pointCount = pointFields?.count ?? 0;
  if (pointFields)
    validateCapacity(id, 'points.count', pointCount, 1, EFFICIENT_TAM_MAXIMUM_POINTS);

  validateRequirement(
    id,
    Array.isArray(image) && image.length === 3,
    'image must contain exactly three planar RGB bands'
  );
  const inputs: Record<string, string> = {};
  if (frameIndex !== undefined) inputs['frameIndex'] = frameIndex;
  const colors = ['red', 'green', 'blue'] as const;
  const imageValidity = colors.map((color, index) => {
    const band = image[index];
    validateRequirement(
      id,
      band !== null && typeof band === 'object',
      `image[${index}] must name a values port`
    );
    const {values, validity} = captureConstructionFields(band, ['values', 'validity']);
    inputs[color] = values;
    if (validity !== undefined) inputs[`${color}Validity`] = validity;
    return validity !== undefined;
  });
  if (pointFields) {
    inputs['points.coordinates'] = pointFields.coordinates;
    inputs['points.labels'] = pointFields.labels;
  }
  if (hasBox) inputs['box'] = box;
  if (hasMask) inputs['maskPrompt'] = maskPrompt;

  validateRequirement(
    id,
    weights !== null && typeof weights === 'object',
    'weights must supply logical names for the required groups'
  );
  const plan = planEfficientTAMFrame(model, grid, {
    initialize,
    reverse,
    pointCount,
    hasBox,
    hasMask,
    imageValidity
  });
  const groups = [...plan.weightGroups.keys()];
  const weightNames = captureConstructionFieldSubset(weights, groups);
  for (const group of groups) {
    const name = weightNames[group];
    validateRequirement(
      id,
      typeof name === 'string' && name.length > 0,
      `weights.${group} must be a non-empty graph value name`
    );
    inputs[`weights.${group}`] = name;
  }

  validateRequirement(
    id,
    output !== null && typeof output === 'object',
    'output must supply maskLogits, lowResolutionLogits, iou, objectScoreLogit and status.complete'
  );
  const {maskLogits, lowResolutionLogits, iou, objectScoreLogit, status} =
    captureConstructionFields(output, [
      'maskLogits',
      'lowResolutionLogits',
      'iou',
      'objectScoreLogit',
      'status'
    ]);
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
    'resource-names'
  );
  const outputNames = {maskLogits, lowResolutionLogits, iou, objectScoreLogit, complete};
  validateOperationGraphNames(id, inputs, {memory, memoryState, ...outputNames});

  const sizes = getEfficientTAMOutputSizesForModel(grid, model, reverse);
  const values: GPUGraphOperationValueUse[] = [
    ...Array.from(new Set(Object.values(inputs)), value =>
      Object.freeze({value, access: 'read' as const})
    ),
    getStateUse(memory, sizes.memory),
    stateUse
  ];
  const outputs = Object.fromEntries(
    Object.entries(outputNames).map(([port, value]) => {
      const length = sizes[port as keyof typeof outputNames];
      const shape = Object.freeze({length});
      values.push(Object.freeze({value, access: 'write' as const, shape}));
      return [
        value,
        Object.freeze({
          type: 'vector',
          format: port === 'complete' ? 'uint32' : 'float32',
          ...shape
        } as const)
      ] as const;
    })
  );
  const ports = {...inputs, memory, memoryState, ...outputNames};
  return {
    id,
    ports,
    contract: Object.freeze({outputs: Object.freeze(outputs), values: Object.freeze(values)}),
    createNodes: ({graph, resolveVector}) => {
      const getView = <Format extends 'float32' | 'uint32'>(port: string, format: Format) =>
        getOperationView(id, resolveVector, port, format);
      const bindBand = (index: number) => {
        const color = colors[index];
        return {
          id: color,
          format: 'float32' as const,
          storage: {kind: 'buffer' as const, values: getView(color, 'float32')},
          validity: imageValidity[index] ? getView(`${color}Validity`, 'uint32') : undefined
        };
      };
      return lowerEfficientTAMFrame(graph, {
        id,
        device: graph.device,
        stage,
        direction,
        frameIndex: reverse ? getView('frameIndex', 'uint32') : undefined,
        grid,
        configuration: model,
        spatialContext: context,
        image: [bindBand(0), bindBand(1), bindBand(2)],
        weights: Object.fromEntries(
          groups.map(group => [group, getView(`weights.${group}`, 'float32')])
        ),
        memory: getView('memory', 'float32'),
        memoryState: getView('memoryState', 'uint32'),
        points: pointFields
          ? {
              count: pointCount,
              coordinates: getView('points.coordinates', 'float32'),
              labels: getView('points.labels', 'uint32')
            }
          : undefined,
        box: hasBox ? getView('box', 'float32') : undefined,
        maskPrompt: hasMask ? getView('maskPrompt', 'uint32') : undefined,
        output: {
          maskLogits: getView('maskLogits', 'float32'),
          lowResolutionLogits: getView('lowResolutionLogits', 'float32'),
          iou: getView('iou', 'float32'),
          objectScoreLogit: getView('objectScoreLogit', 'float32'),
          status: {complete: getView('complete', 'uint32')}
        }
      });
    }
  };
}

function lowerEfficientTAMFrame(
  graph: GPUCommandGraph,
  props: GPUVideoSegmentAnythingProps & {id: string}
) {
  // A frame can lower more than once under the same operation ID, including in a graph loop.
  const sequence = nextFrameScope.get(graph) ?? 0;
  nextFrameScope.set(graph, sequence + 1);
  const scope = `${VIDEO_SEGMENT_ANYTHING_ID}-frame-${sequence}:${props.id}`;
  return new GPUVideoSegmentAnything({...props, id: scope}).getCommandNodes(graph);
}

function getStateUse(value: string, length: number): GPUGraphOperationValueUse {
  // Initialization and rejection can leave parts of the bound state intact. It must exist even
  // when this submission will write it, and must never be allocated as an ordinary graph result.
  return Object.freeze({value, access: 'read-write' as const, shape: Object.freeze({length})});
}

function getOperationView<Format extends 'float32' | 'uint32'>(
  id: string,
  resolveVector: GPUCommandOperationContext['resolveVector'],
  port: string,
  format: Format
) {
  const chunks = resolveVector<Format>(port).data;
  validateRequirement(id, chunks.length === 1, `${port} must be exactly one packed chunk`);
  const view = chunks[0];
  validateRequirement(id, view.format === format, `${port} must have format ${format}`);
  return view;
}
