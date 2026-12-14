// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompletenessStatusPort} from '../../contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../kernels/construction-snapshot';
import {createContributorTransientView} from '../../kernels/contributor-transient-view';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../kernels/graph-chunk-dispatch';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../kernels/wgsl-kernel-nodes';
import {neuralBinding, NEURAL_WORKGROUP_SIZE, type NeuralFloatView} from '../neural-kernel';
import {
  DECODE_LOGIT_KEY_WGSL,
  getDecodeSamplingDrawWGSL,
  getDecodeSamplingLeavesWGSL,
  getDecodeSamplingParentWGSL
} from './decode-sampling-wgsl';
import {validateDecodeBindings, validateDecodeDispatch} from './decode-validation';
import {
  MAXIMUM_DECODE_VOCABULARY_SIZE,
  NEURAL_TOKEN_SAMPLING_PARAMETER_WORDS
} from './neural-decode-parameters';
import {markSamplerPrimitiveDispatches} from './sampler-dispatch';

/** A 32-bit radix sort has eight digit passes with a histogram, a scan and a scatter per digit. */
const DECODE_SORT_NODE_ALLOWANCE = 64;
/** The published packed reduction needs at most three 256-way levels at the vocabulary cap. */
const DECODE_REDUCTION_NODE_ALLOWANCE = 4;
/** Workgroup width of the published uint32 reduction and radix partition. */
const DECODE_SELECTION_PRIMITIVE_WORKGROUP_SIZE = 256;

export type GPUNeuralTokenSamplingOutput = {
  /** One token ID, or 0xffffffff if no token can be selected. */
  token: GraphDataView<'uint32'>;
  /** complete is one exactly when token contains a selected ID. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUNeuralTokenSamplingProps = {
  id?: string;
  device: Device;
  vocabularySize: number;
  logits: NeuralFloatView;
  output: GPUNeuralTokenSamplingOutput;
} & (
  | {mode: 'greedy'; parameters?: never}
  | {
      mode: 'sample';
      /** Eight uint32 words packed by getGPUNeuralTokenSamplingParameterValues. */
      parameters: GraphDataView<'uint32'>;
    }
);

/**
 * Greedy argmax uses the lowest token ID on ties. Sampling ranks the finite logits by
 * decreasing score then increasing ID, applies top-k, and keeps the smallest prefix reaching
 * top-p of the remaining softmax mass. It draws from that prefix using the counter random stream.
 * Nonfinite logits are excluded in both modes. Sampling uses a fixed-order f32 mass tree.
 * Compile-time: vocabulary size and mode. Per-frame: logits and sampling parameter contents.
 */
export class GPUNeuralTokenSampling implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly vocabularySize: number;
  private readonly logits: NeuralFloatView;
  private readonly token: GraphDataView<'uint32'>;
  private readonly complete: GraphDataView<'uint32'>;
  private readonly parameters?: GraphDataView<'uint32'>;
  private readonly leafCount: number;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUNeuralTokenSamplingProps) {
    const {
      id = 'neural-token-sampling',
      device,
      vocabularySize,
      logits,
      output,
      mode,
      parameters
    } = captureConstructionFields(props, [
      'id',
      'device',
      'vocabularySize',
      'logits',
      'output',
      'mode',
      'parameters'
    ]);
    validateCapacity(id, 'vocabularySize', vocabularySize, 1, MAXIMUM_DECODE_VOCABULARY_SIZE);
    validateRequirement(
      id,
      mode === 'greedy' || mode === 'sample',
      'mode must be greedy or sample'
    );
    validateRequirement(id, Boolean(output), 'output must supply token and status.complete');
    const {token, status} = captureConstructionFields(output, ['token', 'status']);
    validateRequirement(
      id,
      Boolean(status) && typeof status === 'object',
      'output.status must supply complete'
    );
    const {complete} = captureWritableStatusFields(id, status, ['complete']);
    neuralBinding(id, 'logits', logits, 'float32', vocabularySize);
    neuralBinding(id, 'output.token', token, 'uint32', 1, 'read_write');
    neuralBinding(id, 'output.status.complete', complete, 'uint32', 1, 'read_write');
    const inputs: Record<string, GraphDataView> = {logits};
    if (mode === 'sample') {
      validateRequirement(
        id,
        parameters !== undefined,
        'parameters must supply eight uint32 words in sample mode'
      );
      neuralBinding(id, 'parameters', parameters, 'uint32', NEURAL_TOKEN_SAMPLING_PARAMETER_WORDS);
      inputs['parameters'] = parameters;
    } else {
      validateRequirement(
        id,
        parameters === undefined,
        'parameters must be omitted in greedy mode'
      );
    }
    validateDecodeBindings(id, device, inputs, {
      'output.token': token,
      'output.status.complete': complete
    });
    validateDecodeDispatch(
      id,
      device,
      vocabularySize,
      NEURAL_WORKGROUP_SIZE,
      mode === 'sample' ? 5 : 3
    );
    validateDecodeDispatch(
      id,
      device,
      vocabularySize,
      DECODE_SELECTION_PRIMITIVE_WORKGROUP_SIZE,
      mode === 'sample' ? 5 : 2
    );

    const treeDepth = Math.ceil(Math.log2(vocabularySize));
    this.estimatedCommandNodeCount =
      mode === 'greedy'
        ? 4 + DECODE_REDUCTION_NODE_ALLOWANCE
        : 3 + treeDepth + DECODE_SORT_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.device = device;
    this.vocabularySize = vocabularySize;
    this.logits = logits;
    this.token = token;
    this.complete = complete;
    this.parameters = parameters;
    this.leafCount = 2 ** treeDepth;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, vocabularySize, logits, token, complete, parameters, leafCount, device} = this;
    validateRequirement(id, graph.device === device, 'graph.device must match device');
    const existing = this.commandNodes.get(graph);
    if (existing) return existing as readonly GPUCommandNode<Parameters>[];
    validateGraphChunkBindingRanges(graph, id, {
      logits,
      'output.token': token,
      'output.status.complete': complete,
      parameters
    });
    const scratchBytes =
      (parameters ? 2 * leafCount : vocabularySize) * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      device,
      id,
      'token selection scratch',
      scratchBytes,
      'reduce vocabularySize'
    );
    validateMaximumCount(
      id,
      'token selection scratch byteLength',
      scratchBytes,
      device.limits.maxBufferSize
    );

    const keys = createContributorTransientView(
      graph,
      `${id}-internal-keys`,
      'uint32',
      vocabularySize
    );
    const tokens = parameters
      ? createContributorTransientView(graph, `${id}-internal-token-ids`, 'uint32', vocabularySize)
      : undefined;
    const encode = createWGSLKernelNode(graph, {
      id: `${id}-encode-logits`,
      operation: id,
      invocationCount: vocabularySize,
      workgroupSize: NEURAL_WORKGROUP_SIZE,
      bindings: [
        getWGSLKernelBinding('logits', logits),
        getWGSLKernelBinding('keys', keys, 'read_write'),
        ...(tokens ? [getWGSLKernelBinding('tokens', tokens, 'read_write')] : [])
      ],
      declarations: DECODE_LOGIT_KEY_WGSL,
      body: `
  keys[keysOffset + index] = encodeLogit(logits[logitsOffset + index]);
  ${tokens ? 'tokens[tokensOffset + index] = index;' : ''}`
    });
    const nodes = Object.freeze(
      parameters && tokens
        ? [encode, ...this.getSampleNodes(graph, keys, tokens, parameters)]
        : [encode, ...this.getGreedyNodes(graph, keys)]
    );
    this.commandNodes.set(graph, nodes);
    return nodes;
  }

  private getGreedyNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    keys: GraphDataView<'uint32'>
  ) {
    const {id, vocabularySize, token, complete} = this;
    const maximum = createContributorTransientView(graph, `${id}-internal-maximum`, 'uint32', 1);
    const maximumBinding = getWGSLKernelBinding('maximum', maximum);
    return [
      ...markSamplerPrimitiveDispatches(
        new GPUReduction({
          id: `${id}-internal-reduce`,
          operation: 'max',
          input: keys,
          output: maximum
        }).getCommandNodes(graph)
      ),
      createFillNode(graph, {
        id: `${id}-initialize-greedy`,
        operation: id,
        view: token,
        type: 'u32',
        value: '0xffffffffu'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-lowest-tied-token`,
        operation: id,
        invocationCount: vocabularySize,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('keys', keys),
          maximumBinding,
          getWGSLKernelBinding('token', token, 'atomic')
        ],
        body: `
  let key = keys[keysOffset + index];
  if (key != 0u && key == maximum[maximumOffset]) {
    atomicMin(&token[tokenOffset], index);
  }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-greedy`,
        operation: id,
        invocationCount: 1,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('token', token),
          getWGSLKernelBinding('complete', complete, 'read_write')
        ],
        body: 'complete[completeOffset] = select(0u, 1u, token[tokenOffset] != 0xffffffffu);'
      })
    ];
  }

  private getSampleNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    keys: GraphDataView<'uint32'>,
    tokens: GraphDataView<'uint32'>,
    parameters: GraphDataView<'uint32'>
  ) {
    const {id, vocabularySize, leafCount, token, complete} = this;
    const sortedKeys = createContributorTransientView(
      graph,
      `${id}-internal-sorted-keys`,
      'uint32',
      vocabularySize
    );
    const sortedTokens = createContributorTransientView(
      graph,
      `${id}-internal-sorted-tokens`,
      'uint32',
      vocabularySize
    );
    const masses = createContributorTransientView(
      graph,
      `${id}-internal-masses`,
      'float32',
      2 * leafCount
    );
    const parametersBinding = getWGSLKernelBinding('parameters', parameters);
    const writableMasses = getWGSLKernelBinding('masses', masses, 'read_write');
    const nodes: GPUCommandNode<Parameters>[] = markSamplerPrimitiveDispatches(
      new GPUSort({
        id: `${id}-internal-sort`,
        keys,
        values: tokens,
        outputKeys: sortedKeys,
        outputValues: sortedTokens,
        direction: 'descending',
        algorithm: 'radix'
      }).getCommandNodes(graph)
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        ...getDecodeSamplingLeavesWGSL(vocabularySize, leafCount),
        id: `${id}-leaf-masses`,
        operation: id,
        invocationCount: leafCount,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('sortedKeys', sortedKeys),
          parametersBinding,
          writableMasses
        ]
      })
    );
    for (let width = leafCount / 2; width >= 1; width /= 2) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-mass-level-${width}`,
          operation: id,
          invocationCount: width,
          workgroupSize: NEURAL_WORKGROUP_SIZE,
          bindings: [writableMasses],
          body: getDecodeSamplingParentWGSL(width)
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        ...getDecodeSamplingDrawWGSL(leafCount),
        id: `${id}-draw`,
        operation: id,
        invocationCount: 1,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('masses', masses),
          getWGSLKernelBinding('sortedTokens', sortedTokens),
          parametersBinding,
          getWGSLKernelBinding('token', token, 'read_write'),
          getWGSLKernelBinding('complete', complete, 'read_write')
        ]
      })
    );
    return nodes;
  }
}
