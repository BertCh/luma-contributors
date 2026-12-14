// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../kernels/graph-chunk-dispatch';
import {createFillNode} from '../kernels/wgsl-kernel-nodes';
import {
  ENSEMBLE_CMA_ES_BATCH_ID,
  ENSEMBLE_CMA_ES_ID,
  MAXIMUM_ENSEMBLE_PARAMETER_COUNT,
  MAXIMUM_ENSEMBLE_POPULATION_SIZE
} from './ensemble-cma-es-parameters';

export type GPUEnsembleCMAESModelContext<Parameters = void> = {
  /** Use this graph to declare resources and build nodes. Scheduling is disabled during declaration. */
  readonly graph: GPUCommandGraph<Parameters>;
  readonly parameterCount: number;
  readonly populationSize: number;
  readonly parameters: GraphDataView<'float32'>;
  readonly seed: GraphDataView<'uint32'>;
  readonly scores: GraphDataView<'float32'>;
};

/** Return concrete nodes for one forward evaluation batch. */
export type GPUEnsembleCMAESModel = <Parameters>(
  context: GPUEnsembleCMAESModelContext<Parameters>
) => readonly GPUCommandNode<Parameters>[];

export type GPUEnsembleCMAESBatchProps = Omit<GPUEnsembleCMAESModelContext, 'graph'> & {
  readonly id?: string;
  readonly maximumModelCommandNodes: number;
  readonly addModelNodes: GPUEnsembleCMAESModel;
};

const SCHEDULING_METHODS = [
  'add',
  'addComputePass',
  'addCopyPass',
  'addRenderPass',
  'compile',
  'compileAsync'
] as const;

/** One replayable forward-model evaluation over a caller-owned population, seed and scores. */
export class GPUEnsembleCMAESBatch implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUEnsembleCMAESBatchProps>;

  constructor(props: GPUEnsembleCMAESBatchProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'parameterCount',
      'populationSize',
      'parameters',
      'seed',
      'scores',
      'maximumModelCommandNodes',
      'addModelNodes'
    ]);
    const {
      parameterCount,
      populationSize,
      maximumModelCommandNodes,
      addModelNodes,
      parameters,
      seed,
      scores
    } = snapshot;
    validateEnsembleBatchShape(parameterCount, populationSize);
    validateEnsembleModelAdapter(maximumModelCommandNodes, addModelNodes);
    validateViewLength(
      ENSEMBLE_CMA_ES_ID,
      'parameters',
      parameters,
      parameterCount * populationSize
    );
    validateViewLength(ENSEMBLE_CMA_ES_ID, 'seed', seed, 1);
    validateViewLength(ENSEMBLE_CMA_ES_ID, 'scores', scores, populationSize);
    validateSinglePackedView(parameters, ['float32'], 'parameters', ENSEMBLE_CMA_ES_ID);
    validateSinglePackedView(seed, ['uint32'], 'seed', ENSEMBLE_CMA_ES_ID);
    validateSinglePackedView(scores, ['float32'], 'scores', ENSEMBLE_CMA_ES_ID);
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      scores.buffer !== parameters.buffer && scores.buffer !== seed.buffer,
      'scores must use a different graph buffer from parameters and seed'
    );
    this.id = snapshot.id ?? ENSEMBLE_CMA_ES_BATCH_ID;
    this.estimatedCommandNodeCount = 1 + maximumModelCommandNodes;
    validateCommandNodeBudget(ENSEMBLE_CMA_ES_ID, this.estimatedCommandNodeCount);
    this.props = snapshot;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      parameterCount,
      populationSize,
      parameters,
      seed,
      scores,
      addModelNodes,
      maximumModelCommandNodes
    } = this.props;
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      graph.device.type === 'webgpu',
      'graph device must be WebGPU'
    );
    validateGraphChunkBindingRanges(graph, ENSEMBLE_CMA_ES_ID, {parameters, seed, scores});
    const scoreWords = graph.createDataView(scores.buffer, {
      format: 'uint32',
      length: populationSize,
      byteOffset: scores.byteOffset
    });
    const clear = createFillNode(graph, {
      id: `${this.id}-clear-scores`,
      operation: ENSEMBLE_CMA_ES_ID,
      view: scoreWords,
      type: 'u32',
      value: '0x7fc00000u'
    });
    const context = {graph, parameterCount, populationSize, parameters, seed, scores};
    const model = declareModelNodes(context, addModelNodes, maximumModelCommandNodes);
    let writesScores = false;
    for (const node of model) {
      for (const resource of node.resources ?? []) {
        if (!('buffer' in resource)) continue;
        const writes =
          resource.usage === 'storage-write' ||
          resource.usage === 'storage-read-write' ||
          resource.usage === 'copy-destination';
        if (!writes) continue;
        const handle =
          resource.buffer instanceof GraphDataView ? resource.buffer.buffer : resource.buffer;
        validateRequirement(
          ENSEMBLE_CMA_ES_ID,
          handle !== parameters.buffer && handle !== seed.buffer,
          'addModelNodes must treat parameters and seed as read-only'
        );
        writesScores ||= handle === scores.buffer;
      }
    }
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      writesScores,
      'addModelNodes must declare a write to scores'
    );
    return [clear, ...model];
  }
}

export function validateEnsembleBatchShape(parameterCount: number, populationSize: number): void {
  validateCapacity(
    ENSEMBLE_CMA_ES_ID,
    'parameterCount',
    parameterCount,
    1,
    MAXIMUM_ENSEMBLE_PARAMETER_COUNT
  );
  validateCapacity(
    ENSEMBLE_CMA_ES_ID,
    'populationSize',
    populationSize,
    2,
    MAXIMUM_ENSEMBLE_POPULATION_SIZE
  );
}

export function validateEnsembleModelAdapter(
  maximumModelCommandNodes: number,
  addModelNodes: unknown
): asserts addModelNodes is GPUEnsembleCMAESModel {
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    typeof addModelNodes === 'function',
    'addModelNodes must supply a GPU model adapter'
  );
  validateCapacity(ENSEMBLE_CMA_ES_ID, 'maximumModelCommandNodes', maximumModelCommandNodes);
}

function declareModelNodes<Parameters>(
  context: GPUEnsembleCMAESModelContext<Parameters>,
  addModelNodes: GPUEnsembleCMAESModel,
  maximumModelCommandNodes: number
): GPUCommandNode<Parameters>[] {
  const {graph} = context;
  const schedulingRequirement =
    'addModelNodes must return nodes without scheduling or compiling the graph';
  let attemptedScheduling = false;
  function refuseScheduling(): void {
    attemptedScheduling = true;
    validateRequirement(ENSEMBLE_CMA_ES_ID, false, schedulingRequirement);
  }
  // Guard the actual graph so its identity stays usable by kernel builders and supplied views.
  const previous = SCHEDULING_METHODS.map(
    name => [name, Object.getOwnPropertyDescriptor(graph, name)] as const
  );
  const guarded: (typeof SCHEDULING_METHODS)[number][] = [];
  try {
    for (const name of SCHEDULING_METHODS) {
      Object.defineProperty(graph, name, {configurable: true, value: refuseScheduling});
      guarded.push(name);
    }
    const nodes = addModelNodes(Object.freeze(context));
    validateRequirement(ENSEMBLE_CMA_ES_ID, !attemptedScheduling, schedulingRequirement);
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      Array.isArray(nodes),
      'addModelNodes must return an array of nodes'
    );
    const commandCount = nodes.length;
    validateCapacity(
      ENSEMBLE_CMA_ES_ID,
      'addModelNodes command count',
      commandCount,
      1,
      maximumModelCommandNodes
    );
    const capturedNodes = Array.from(
      {length: commandCount},
      (_, index): GPUCommandNode<Parameters> => {
        const node: GPUCommandNode<Parameters> = nodes[index];
        const captured = {...node};
        validateRequirement(
          ENSEMBLE_CMA_ES_ID,
          captured.type === 'compute' || captured.type === 'copy',
          'addModelNodes must return compute or copy nodes'
        );
        captured.resources = captured.resources?.map(resource => ({...resource}));
        captured.dependsOn = captured.dependsOn?.slice();
        captured.workload = captured.workload && {...captured.workload};
        captured.publication = captured.publication && {...captured.publication};
        captured.condition = captured.condition && {...captured.condition};
        return captured;
      }
    );
    validateRequirement(ENSEMBLE_CMA_ES_ID, !attemptedScheduling, schedulingRequirement);
    return capturedNodes;
  } finally {
    for (const [name, descriptor] of previous) {
      if (!guarded.includes(name)) continue;
      if (descriptor) Object.defineProperty(graph, name, descriptor);
      else Reflect.deleteProperty(graph, name);
    }
  }
}
