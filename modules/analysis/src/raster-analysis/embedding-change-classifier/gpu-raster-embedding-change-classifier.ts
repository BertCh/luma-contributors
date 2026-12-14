// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPUDenseNetworkLayout} from '../../analysis-core/dense-network/index';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  type WritableStatusDestinations
} from '../../analysis-core/kernels/construction-snapshot';
import {validateFittingView} from '../../analysis-core/kernels/fitting-utils';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  EMBEDDING_CHANGE_CLASSIFIER_ID,
  EMBEDDING_CHANGE_HISTOGRAM_BIN_COUNT,
  EMBEDDING_CHANGE_ZONE_SCRATCH_BYTES,
  MAXIMUM_COSINE_OTSU_PIXEL_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_CLASS_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_PIXEL_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_TRAINING_ROW_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_ZONE_COUNT,
  planEmbeddingChangeModel,
  planEmbeddingChangeScratch
} from './embedding-change-classifier-parameters';
import {
  getEmbeddingChangeBaselineNodes,
  getEmbeddingChangeLearnedNodes,
  getEmbeddingChangeZoneNodes
} from './embedding-change-classifier-kernels';

type FloatView = GraphDataView<'float32'>;
type UintView = GraphDataView<'uint32'>;
type ClassifierStatus<UintPort> = Record<
  keyof (GPUCompletenessStatusPort & GPUApproximationStatusPort),
  UintPort
>;

export type GPURasterEmbeddingChangeClassifierModel<FloatPort = FloatView, UintPort = UintView> =
  | {
      kind: 'weights';
      /** Class names by logit index. Index 0 denotes unchanged. */
      classNames: readonly string[];
      /** Dense-network input-major weights, then biases for each layer. */
      parameters: FloatPort;
      /** Omit for a linear head. A supplied width specifies one ReLU layer before the logits. */
      hiddenWidth?: number;
    }
  | {
      kind: 'fit';
      /** Class names by logit index. Index 0 denotes unchanged. */
      classNames: readonly string[];
      /** Pixel row of each labelled example. Repeated pixels contribute once per example. */
      pixelRows: UintPort;
      /** Class index per example. Out-of-range labels or pixel rows are ignored. */
      labels: UintPort;
    }
  | {
      kind: 'cosine-otsu';
    };

export type GPURasterEmbeddingChangeClassifierOutput<FloatPort = FloatView, UintPort = UintView> = {
  /** Learned: softmax mass of classes 1 and up. Baseline: cosine dissimilarity (1 - cosine) / 2. */
  changeProbability: FloatPort;
  /** Class index (lowest on ties), or 0/1 for the baseline. Invalid = 0xffffffff. */
  labels: UintPort;
  /** One for valid classified pixels. Invalid pixels have NaN changeProbability. */
  validity: UintPort;
  /** Baseline only. One threshold in [0, 1], zero when there is no nonempty split. */
  threshold?: FloatPort;
  /** Fit only. Linear head relative to class 0 in dense-network layout. NaN if any class lacks examples. */
  fittedParameters?: FloatPort;
  /** Supply alongside zones. A zone with no valid pixels has a NaN mean and zero validCount. */
  zones?: {
    mean: FloatPort;
    validCount: UintPort;
  };
  status: ClassifierStatus<UintPort>;
};

export type GPURasterEmbeddingChangeClassifierProps<FloatPort = FloatView, UintPort = UintView> = {
  id?: string;
  pixelCount: number;
  dimensions: number;
  /** Co-registered, decoded float32 embeddings in pixel-major order (pixel * dimensions + band). */
  before: FloatPort;
  /** Embeddings of the later date in the same grid order. */
  after: FloatPort;
  /** A zero word excludes a pixel. */
  beforeMask?: UintPort;
  /** A zero word excludes a pixel. */
  afterMask?: UintPort;
  model: GPURasterEmbeddingChangeClassifierModel<FloatPort, UintPort>;
  /** One object/zone index per pixel. Keys outside [0, zoneCount) are ignored. */
  zones?: {zoneRaster: UintPort; zoneCount: number};
  output: GPURasterEmbeddingChangeClassifierOutput<FloatPort, UintPort>;
};

/**
 * Classifies co-registered packed embeddings using [before, after, |before-after|, before*after].
 * Fit derives equal-prior, unit-variance nearest-centroid logits relative to class zero. It
 * requires one usable example of each class. During fit, a pixel with a component outside
 * [-32768, 32768] is invalid. Learned routes require finite float32 lifted features per pixel,
 * including the absolute differences and products. The cosine route uses a 256-bin Otsu split.
 * A histogram with no nonempty split classifies all valid pixels as unchanged.
 * Both dates follow the caller's co-registered grid order.
 *
 * Per-frame: all view contents. Compile-time: pixelCount, dimensions, model kind, classNames,
 * hiddenWidth, training view lengths, zoneCount, and the presence and layouts of optional views.
 * Limits: 1,048,576 learned pixels or 65,536 cosine pixels. Up to 256 dimensions for learned
 * or 1,024 for cosine, 16 learned classes, 32 optional hidden units, 4,096 labelled examples
 * and 65,536 zones. Each packed binding
 * must fit within 128 MiB or the device's lower limit, and total learned scratch may use 128 MiB.
 * status.complete certifies a completed classification with the documented missing-pixel rules.
 * A missing training class, nonfinite weights, or nonfinite predictions in the dense batch clears
 * complete and makes all pixels invalid. status.approximation is one for the binned cosine
 * threshold and zero otherwise.
 */
export class GPURasterEmbeddingChangeClassifier implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPURasterEmbeddingChangeClassifierProps>;
  private readonly layout: GPUDenseNetworkLayout | undefined;
  private readonly scratch: Readonly<Record<string, number>>;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPURasterEmbeddingChangeClassifierProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'pixelCount',
      'dimensions',
      'before',
      'after',
      'beforeMask',
      'afterMask',
      'model',
      'zones',
      'output'
    ]);
    const id = fields.id ?? EMBEDDING_CHANGE_CLASSIFIER_ID;
    this.id = id;
    const {pixelCount, dimensions, before, after, beforeMask, afterMask} = fields;
    const model = snapshotEmbeddingChangeModel(id, fields.model);
    const output = snapshotEmbeddingChangeOutput(id, fields.output);
    const zones =
      fields.zones && captureConstructionFields(fields.zones, ['zoneRaster', 'zoneCount']);
    this.props = Object.freeze({...fields, model, output, zones});

    validateCapacity(
      id,
      'pixelCount',
      pixelCount,
      1,
      model.kind === 'cosine-otsu'
        ? MAXIMUM_COSINE_OTSU_PIXEL_COUNT
        : MAXIMUM_EMBEDDING_CHANGE_PIXEL_COUNT
    );
    const layout = planEmbeddingChangeModel(
      id,
      dimensions,
      model.kind === 'cosine-otsu' ? undefined : model.classNames.length,
      model.kind === 'weights' ? model.hiddenWidth : undefined
    );
    this.layout = layout;
    validateFittingView(id, 'before', before, 'float32', pixelCount * dimensions);
    validateFittingView(id, 'after', after, 'float32', pixelCount * dimensions);
    if (beforeMask !== undefined)
      validateFittingView(id, 'beforeMask', beforeMask, 'uint32', pixelCount);
    if (afterMask !== undefined)
      validateFittingView(id, 'afterMask', afterMask, 'uint32', pixelCount);
    validateFittingView(
      id,
      'output.changeProbability',
      output.changeProbability,
      'float32',
      pixelCount
    );
    validateFittingView(id, 'output.labels', output.labels, 'uint32', pixelCount);
    validateFittingView(id, 'output.validity', output.validity, 'uint32', pixelCount);
    validateFittingView(id, 'output.status.complete', output.status.complete, 'uint32', 1);
    validateFittingView(
      id,
      'output.status.approximation',
      output.status.approximation,
      'uint32',
      1
    );
    validateRequirement(
      id,
      output.threshold === undefined || model.kind === 'cosine-otsu',
      'output.threshold requires model.kind cosine-otsu'
    );
    validateRequirement(
      id,
      output.fittedParameters === undefined || model.kind === 'fit',
      'output.fittedParameters requires model.kind fit'
    );
    if (output.threshold !== undefined) {
      validateFittingView(id, 'output.threshold', output.threshold, 'float32', 1);
    }

    const inputViews: Record<string, GraphDataView | undefined> = {
      before,
      after,
      beforeMask,
      afterMask
    };
    const outputViews: Record<string, GraphDataView | undefined> = {
      'output.changeProbability': output.changeProbability,
      'output.labels': output.labels,
      'output.validity': output.validity,
      'output.status.complete': output.status.complete,
      'output.status.approximation': output.status.approximation,
      'output.threshold': output.threshold,
      'output.fittedParameters': output.fittedParameters
    };

    let nodeCount: number;
    if (!layout || model.kind === 'cosine-otsu') {
      this.scratch = {
        'cosine similarity': pixelCount,
        'cosine score': pixelCount,
        'cosine usable pixels': pixelCount,
        'cosine histogram': EMBEDDING_CHANGE_HISTOGRAM_BIN_COUNT,
        'cosine threshold': 1
      };
      // One block of two embedding-change commands, histogram clear and count, and Otsu.
      nodeCount = 2 + 2 + 1 + 3; // Score conversion, classification, and status publication.
    } else {
      let trainingRowCount = 0;
      if (model.kind === 'fit') {
        validateRequirement(
          id,
          Boolean(model.pixelRows),
          'model.pixelRows must be a packed uint32 view'
        );
        trainingRowCount = model.pixelRows.length;
        validateCapacity(
          id,
          'model.pixelRows.length',
          trainingRowCount,
          1,
          MAXIMUM_EMBEDDING_CHANGE_TRAINING_ROW_COUNT
        );
        validateFittingView(id, 'model.pixelRows', model.pixelRows, 'uint32', trainingRowCount);
        validateFittingView(id, 'model.labels', model.labels, 'uint32', trainingRowCount);
        inputViews['model.pixelRows'] = model.pixelRows;
        inputViews['model.labels'] = model.labels;
        if (output.fittedParameters !== undefined) {
          validateFittingView(
            id,
            'output.fittedParameters',
            output.fittedParameters,
            'float32',
            layout.parameterCount
          );
        }
      } else {
        validateFittingView(
          id,
          'model.parameters',
          model.parameters,
          'float32',
          layout.parameterCount
        );
        inputViews['model.parameters'] = model.parameters;
      }
      this.scratch = planEmbeddingChangeScratch(id, pixelCount, layout, trainingRowCount);
      const estimatedDenseNodes = 2 + 2 * layout.layers.length;
      // Features, controls, scores and status. Fit adds clear, accumulation and parameter passes.
      nodeCount =
        4 +
        estimatedDenseNodes +
        (model.kind === 'fit' ? 3 + Number(output.fittedParameters !== undefined) : 0);
    }

    validateRequirement(
      id,
      Boolean(zones) === Boolean(output.zones),
      'zones and output.zones must be supplied together'
    );
    if (zones && output.zones) {
      validateCapacity(
        id,
        'zones.zoneCount',
        zones.zoneCount,
        1,
        MAXIMUM_EMBEDDING_CHANGE_ZONE_COUNT
      );
      validateFittingView(id, 'zones.zoneRaster', zones.zoneRaster, 'uint32', pixelCount);
      validateFittingView(id, 'output.zones.mean', output.zones.mean, 'float32', zones.zoneCount);
      validateFittingView(
        id,
        'output.zones.validCount',
        output.zones.validCount,
        'uint32',
        zones.zoneCount
      );
      inputViews['zones.zoneRaster'] = zones.zoneRaster;
      outputViews['output.zones.mean'] = output.zones.mean;
      outputViews['output.zones.validCount'] = output.zones.validCount;
      validateGraphOutputsDisjointFromInputs(
        id,
        {
          'output.zones.mean': output.zones.mean,
          'output.zones.validCount': output.zones.validCount
        },
        {'output.changeProbability': output.changeProbability, 'output.validity': output.validity}
      );
      // With one chunk and the reduction budget, all supported zone counts fit a single partition.
      nodeCount += 4; // Mean partial and combine, count clear and accumulate.
    }
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    this.views = {...inputViews, ...outputViews};
    this.estimatedCommandNodeCount = nodeCount;
    validateCommandNodeBudget(id, nodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, layout} = this;
    const {limits} = graph.device;
    validateGraphChunkBindingRanges(graph, id, this.views);
    for (const [name, length] of Object.entries(this.scratch)) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        length * 4,
        'reduce pixelCount, dimensions or model size'
      );
      validateMaximumCount(id, `${name} byteLength`, length * 4, limits.maxBufferSize);
    }
    if (props.zones) {
      const byteLength = EMBEDDING_CHANGE_ZONE_SCRATCH_BYTES / 2;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'zone reduction scratch',
        byteLength,
        'requires the zone reduction scratch bound'
      );
      validateMaximumCount(
        id,
        'zone reduction scratch byteLength',
        byteLength,
        limits.maxBufferSize
      );
    }
    validateCapacity(id, 'maxComputeWorkgroupSizeX', limits.maxComputeWorkgroupSizeX, 256);
    validateCapacity(
      id,
      'maxComputeInvocationsPerWorkgroup',
      limits.maxComputeInvocationsPerWorkgroup,
      256
    );
    validateCapacity(
      id,
      'maxComputeWorkgroupStorageSize',
      limits.maxComputeWorkgroupStorageSize,
      props.zones ? 12_288 : 2048
    );
    validateCapacity(
      id,
      'maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      6
    );
    if (layout)
      validateCapacity(id, 'maxComputeWorkgroupSizeY', limits.maxComputeWorkgroupSizeY, 16);
    const nodes =
      layout && props.model.kind !== 'cosine-otsu'
        ? getEmbeddingChangeLearnedNodes(graph, id, {...props, model: props.model}, layout)
        : getEmbeddingChangeBaselineNodes(graph, id, props);
    if (props.zones && props.output.zones) {
      nodes.push(
        ...getEmbeddingChangeZoneNodes(graph, id, props.zones, props.output, props.output.zones)
      );
    }
    return nodes;
  }
}

export function snapshotEmbeddingChangeModel<FloatPort, UintPort>(
  id: string,
  model: GPURasterEmbeddingChangeClassifierModel<FloatPort, UintPort>
): GPURasterEmbeddingChangeClassifierModel<FloatPort, UintPort> {
  validateRequirement(id, Boolean(model), 'model.kind must be weights, fit or cosine-otsu');
  const {kind} = model;
  validateRequirement(
    id,
    kind === 'weights' || kind === 'fit' || kind === 'cosine-otsu',
    'model.kind must be weights, fit or cosine-otsu'
  );
  if (kind === 'cosine-otsu') return Object.freeze({kind});
  const {classNames} = captureConstructionFields(model, ['classNames']);
  validateRequirement(
    id,
    Array.isArray(classNames),
    `model.classNames must be an array of 2 to ${MAXIMUM_EMBEDDING_CHANGE_CLASS_COUNT} names`
  );
  validateCapacity(
    id,
    'model.classNames.length',
    classNames.length,
    2,
    MAXIMUM_EMBEDDING_CHANGE_CLASS_COUNT
  );
  const names = Object.freeze(Array.from(classNames));
  validateRequirement(
    id,
    names.every(name => typeof name === 'string' && name.trim().length > 0) &&
      new Set(names).size === names.length,
    'model.classNames must contain unique nonempty strings'
  );
  return kind === 'weights'
    ? Object.freeze({
        kind,
        ...captureConstructionFields(model, ['parameters', 'hiddenWidth']),
        classNames: names
      })
    : Object.freeze({
        kind,
        ...captureConstructionFields(model, ['pixelRows', 'labels']),
        classNames: names
      });
}

export function snapshotEmbeddingChangeOutput<FloatPort, UintPort>(
  id: string,
  output: GPURasterEmbeddingChangeClassifierOutput<FloatPort, UintPort>,
  destinations: WritableStatusDestinations = 'views'
): GPURasterEmbeddingChangeClassifierOutput<FloatPort, UintPort> {
  validateRequirement(
    id,
    Boolean(output),
    'output must supply changeProbability, labels, validity and status'
  );
  const fields = captureConstructionFields(output, [
    'changeProbability',
    'labels',
    'validity',
    'threshold',
    'fittedParameters',
    'zones',
    'status'
  ]);
  const {status, zones} = fields;
  validateRequirement(
    id,
    Boolean(status) && typeof status === 'object',
    'output.status must supply complete and approximation scalars'
  );
  return Object.freeze({
    ...fields,
    zones: zones && captureConstructionFields(zones, ['mean', 'validCount']),
    status: captureWritableStatusFields(
      id,
      status,
      ['complete', 'approximation'],
      'output.status',
      destinations
    )
  });
}
