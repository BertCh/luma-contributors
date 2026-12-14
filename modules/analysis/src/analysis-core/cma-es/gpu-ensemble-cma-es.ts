// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {GPUData} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../kernels/wgsl-kernel-nodes';
import {iterateEnsembleCMAES, publishEnsembleCMAESOutput} from './ensemble-cma-es-iterations';
import {
  ENSEMBLE_CMA_ES_ID,
  captureEnsembleCMAESOutput,
  resolveEnsembleCMAESConfiguration,
  type EnsembleCMAESConfiguration,
  type GPUEnsembleCMAESOptions,
  type GPUEnsembleCMAESOutput,
  type GPUEnsembleCMAESStatus
} from './ensemble-cma-es-parameters';
import {
  GPUEnsembleCMAESBatch,
  validateEnsembleModelAdapter,
  type GPUEnsembleCMAESModel
} from './gpu-ensemble-cma-es-batch';

const WORD_BYTE_LENGTH = Float32Array.BYTES_PER_ELEMENT;
const MAXIMUM_GENERATION_TOKEN = 0xffffffff;

export type GPUEnsembleCMAESBatchBuffers = {
  /** Packed float32 population, candidate-major, with parameterCount contiguous values per row. */
  readonly parameters: Buffer;
  /** One uint32 word, shared across every candidate in a generation. */
  readonly seed: Buffer;
  /** Packed float32 scores, one per candidate. Nonfinite scores represent failures. */
  readonly scores: Buffer;
};

export type GPUEnsembleCMAESProps = GPUEnsembleCMAESOptions & {
  readonly id?: string;
  readonly device: Device;
  readonly batch: GPUEnsembleCMAESBatchBuffers;
  readonly output: GPUEnsembleCMAESOutput;
  readonly maximumModelCommandNodes: number;
  readonly addModelNodes: GPUEnsembleCMAESModel;
};

type BatchExecution = {
  readonly graph: CompiledGPUCommandGraph;
  readonly generationToken: Buffer;
  readonly readback: Buffer;
  lastToken: number;
};

/**
 * Minimizes one scalar loss per scenario with positive-weight CMA-ES or a global-best particle swarm.
 * Reference tier: CMA-ES holds a dense float64 covariance on the host (at most 100 parameters).
 * Prefer `computeEnsembleCMAESOnCPU` when the forward model already runs on the CPU.
 *
 * Compile-time: shapes, device, adapter, command budget and buffer identities. The constructor
 * captures host run options. The population, common seed and borrowed model data are per-generation.
 * Use scores on a comparable scale across generations for retained swarm bests and the incumbent.
 * Scale the search so every sampled parameter fits finite float32. An overflowing lane stops the run
 * with numericalFailure before that population is submitted.
 *
 * `run()` starts a fresh search and reuses its GPU batch graph. A failed submission rejects the run
 * and preserves the caller's prior result. Keep borrowed resources live and dedicated to one run.
 * `graph.add(optimizer)` delegates to `GPUEnsembleCMAESBatch` for a single forward evaluation.
 */
export class GPUEnsembleCMAES implements GPUCommandNodeProducer {
  readonly id: string;
  /** Score clear, completion publication and the adapter's bound for one hosted generation. */
  readonly estimatedCommandNodeCount: number;
  private readonly configuration: EnsembleCMAESConfiguration;
  private readonly device: Device;
  private readonly batch: GPUEnsembleCMAESBatchBuffers;
  private readonly output: GPUEnsembleCMAESOutput;
  private readonly maximumModelCommandNodes: number;
  private readonly addModelNodes: GPUEnsembleCMAESModel;
  private execution?: BatchExecution;
  private running = false;
  private destroyed = false;

  constructor(props: GPUEnsembleCMAESProps) {
    const {
      id = ENSEMBLE_CMA_ES_ID,
      device,
      batch,
      output,
      maximumModelCommandNodes,
      addModelNodes
    } = captureConstructionFields(props, [
      'id',
      'device',
      'batch',
      'output',
      'maximumModelCommandNodes',
      'addModelNodes'
    ]);
    const configuration = resolveEnsembleCMAESConfiguration(props);
    validateRequirement(ENSEMBLE_CMA_ES_ID, device?.type === 'webgpu', 'device must be WebGPU');
    validateEnsembleModelAdapter(maximumModelCommandNodes, addModelNodes);
    const estimatedCommandNodeCount = 2 + maximumModelCommandNodes;
    validateCommandNodeBudget(ENSEMBLE_CMA_ES_ID, estimatedCommandNodeCount);

    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      Boolean(batch),
      'batch must supply parameters, seed and scores'
    );
    const batchSnapshot = captureConstructionFields(batch, ['parameters', 'seed', 'scores']);
    const parameterCount = configuration.initialParameters.length;
    validateBatchBuffer(
      device,
      'parameters',
      batchSnapshot.parameters,
      configuration.populationSize * parameterCount,
      Buffer.COPY_DST,
      'COPY_DST'
    );
    validateBatchBuffer(device, 'seed', batchSnapshot.seed, 1, Buffer.COPY_DST, 'COPY_DST');
    validateBatchBuffer(
      device,
      'scores',
      batchSnapshot.scores,
      configuration.populationSize,
      Buffer.COPY_SRC,
      'COPY_SRC'
    );
    const identities = Object.values(batchSnapshot).map(buffer => {
      const handle = buffer.handle;
      return handle !== null && (typeof handle === 'object' || typeof handle === 'function')
        ? handle
        : buffer;
    });
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      new Set(identities).size === 3,
      'batch.parameters, batch.seed and batch.scores must use distinct buffers'
    );

    this.id = id;
    this.configuration = configuration;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.device = device;
    this.batch = batchSnapshot;
    this.output = captureEnsembleCMAESOutput(output, parameterCount);
    this.maximumModelCommandNodes = maximumModelCommandNodes;
    this.addModelNodes = addModelNodes;
  }

  getCommandNodes(graph: GPUCommandGraph): readonly GPUCommandNode[] {
    return this.declareBatch(graph).nodes;
  }

  private declareBatch(graph: GPUCommandGraph) {
    validateRequirement(ENSEMBLE_CMA_ES_ID, !this.destroyed, 'optimizer must be live');
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      graph.device === this.device,
      'graph must use the optimizer device'
    );
    const {initialParameters, populationSize} = this.configuration;
    const parameterCount = initialParameters.length;
    for (const [name, length] of [
      ['parameters', populationSize * parameterCount],
      ['seed', 1],
      ['scores', populationSize]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        ENSEMBLE_CMA_ES_ID,
        `batch.${name}`,
        length * WORD_BYTE_LENGTH,
        'reduce the population size or parameter count'
      );
    }

    // Typed imports find compatible existing handles shared with adjacent graph nodes.
    const parameters = graph.importGPUData(
      `${this.id}-parameters`,
      new GPUData<'float32'>({
        buffer: this.batch.parameters,
        format: 'float32',
        length: populationSize * parameterCount,
        bufferOwnership: 'borrow'
      })
    );
    const seed = graph.importGPUData(
      `${this.id}-seed`,
      new GPUData<'uint32'>({
        buffer: this.batch.seed,
        format: 'uint32',
        length: 1,
        bufferOwnership: 'borrow'
      })
    );
    const scores = graph.importGPUData(
      `${this.id}-scores`,
      new GPUData<'float32'>({
        buffer: this.batch.scores,
        format: 'float32',
        length: populationSize,
        bufferOwnership: 'borrow'
      })
    );
    const batch = new GPUEnsembleCMAESBatch({
      id: this.id,
      parameters,
      seed,
      scores,
      parameterCount,
      populationSize,
      maximumModelCommandNodes: this.maximumModelCommandNodes,
      addModelNodes: this.addModelNodes
    });
    return {scores, nodes: batch.getCommandNodes(graph)};
  }

  private async compileBatch(): Promise<BatchExecution> {
    const {populationSize} = this.configuration;
    const graph = new GPUCommandGraph(this.device, {id: `${this.id}-batch`});
    const {scores, nodes} = this.declareBatch(graph);
    const readbackLength = populationSize + 1;
    validateGPUStorageBindingByteLength(
      graph.device,
      ENSEMBLE_CMA_ES_ID,
      'batch readback',
      readbackLength * WORD_BYTE_LENGTH,
      'reduce populationSize'
    );
    const generationToken = this.device.createBuffer({
      id: `${this.id}-generation-token`,
      byteLength: WORD_BYTE_LENGTH,
      usage: Buffer.STORAGE | Buffer.COPY_DST
    });
    let readback: Buffer | undefined;
    try {
      readback = this.device.createBuffer({
        id: `${this.id}-readback`,
        byteLength: readbackLength * WORD_BYTE_LENGTH,
        usage: Buffer.STORAGE | Buffer.COPY_SRC
      });
      const tokenView = graph.importGPUData(
        `${this.id}-generation-token`,
        new GPUData<'uint32'>({
          buffer: generationToken,
          format: 'uint32',
          length: 1,
          bufferOwnership: 'borrow'
        })
      );
      const readbackView = graph.importGPUData(
        `${this.id}-readback`,
        new GPUData<'uint32'>({
          buffer: readback,
          format: 'uint32',
          length: readbackLength,
          bufferOwnership: 'borrow'
        })
      );
      const scoreWords = graph.createDataView(scores.buffer, {
        format: 'uint32',
        length: populationSize
      });
      const completion = createWGSLKernelNode(graph, {
        id: `${this.id}-complete-generation`,
        operation: ENSEMBLE_CMA_ES_ID,
        bindings: [
          {name: 'scoreWords', view: scoreWords, type: 'u32', access: 'read'},
          {name: 'generationToken', view: tokenView, type: 'u32', access: 'read'},
          {name: 'readbackWords', view: readbackView, type: 'u32', access: 'read_write'}
        ],
        invocationCount: readbackLength,
        body: `if (index < ${populationSize}u) {
          readbackWords[readbackWordsOffset + index] = scoreWords[scoreWordsOffset + index];
        } else {
          readbackWords[readbackWordsOffset + index] = generationToken[generationTokenOffset];
        }`
      });
      graph.add([...nodes, {...completion, dependsOn: nodes.map(node => node.id)}]);
      return {graph: await graph.compileAsync(), generationToken, readback, lastToken: 0};
    } catch (error) {
      try {
        readback?.destroy();
      } finally {
        generationToken.destroy();
      }
      throw error;
    }
  }

  /** One forward submission and one readback of scores plus the completion word per generation. */
  async run(): Promise<GPUEnsembleCMAESStatus> {
    validateRequirement(ENSEMBLE_CMA_ES_ID, !this.destroyed, 'optimizer must be live');
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      !this.running,
      'run requires exclusive use of the optimizer'
    );
    this.running = true;
    try {
      const {initialParameters, populationSize, maximumIterations} = this.configuration;
      const parameterCount = initialParameters.length;
      const search = iterateEnsembleCMAES(this.configuration);
      const uploadWord = new Uint32Array(1);
      let next = search.next();
      if (next.done) return publishEnsembleCMAESOutput(this.output, parameterCount, next.value);
      if (!this.execution) this.execution = await this.compileBatch();
      const execution = this.execution;
      validateRequirement(
        ENSEMBLE_CMA_ES_ID,
        execution.lastToken + maximumIterations <= MAXIMUM_GENERATION_TOKEN,
        'generation token budget exhausted; construct a new optimizer'
      );
      while (!next.done) {
        const {parameters, seed, iterationIndex} = next.value;
        const token = ++execution.lastToken;
        this.batch.parameters.write(parameters);
        uploadWord[0] = seed;
        this.batch.seed.write(uploadWord);
        uploadWord[0] = token;
        execution.generationToken.write(uploadWord);
        this.submitBatch(execution.graph);
        const bytes = await execution.readback.readAsync(
          0,
          (populationSize + 1) * WORD_BYTE_LENGTH
        );
        const words = new Uint32Array(bytes.buffer, bytes.byteOffset, populationSize + 1);
        validateRequirement(
          ENSEMBLE_CMA_ES_ID,
          words[populationSize] === token,
          `generation ${iterationIndex + 1} did not complete on the GPU`
        );
        next = search.next(new Float32Array(bytes.buffer, bytes.byteOffset, populationSize));
      }
      return publishEnsembleCMAESOutput(this.output, parameterCount, next.value);
    } finally {
      this.running = false;
    }
  }

  /** Release the graph and its completion buffers. The caller retains its buffers and arrays. */
  destroy(): void {
    validateRequirement(
      ENSEMBLE_CMA_ES_ID,
      !this.running,
      'destroy requires the current run to finish'
    );
    this.destroyed = true;
    const execution = this.execution;
    if (execution) {
      try {
        execution.graph.destroy();
      } finally {
        try {
          execution.generationToken.destroy();
        } finally {
          execution.readback.destroy();
        }
      }
      this.execution = undefined;
    }
  }

  private submitBatch(compiled: CompiledGPUCommandGraph): void {
    const encoder = this.device.createCommandEncoder();
    try {
      compiled.encode(encoder, {parameters: undefined});
      this.device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  }
}

function validateBatchBuffer(
  device: Device,
  field: keyof GPUEnsembleCMAESBatchBuffers,
  buffer: Buffer,
  length: number,
  copyUsage: number,
  copyUsageName: 'COPY_SRC' | 'COPY_DST'
): void {
  const name = `batch.${field}`;
  const byteLength = length * WORD_BYTE_LENGTH;
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    buffer instanceof Buffer && buffer.device === device && !buffer.destroyed,
    `${name} must be a live buffer on device`
  );
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    buffer.byteLength >= byteLength,
    `${name} must hold at least ${byteLength} bytes`
  );
  const usage = Buffer.STORAGE | copyUsage;
  validateRequirement(
    ENSEMBLE_CMA_ES_ID,
    (buffer.usage & usage) === usage,
    `${name} must have STORAGE and ${copyUsageName} usage`
  );
}
