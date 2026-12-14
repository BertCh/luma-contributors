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
import {
  MAXIMUM_PACKED_WORD_COUNT,
  MAXIMUM_PERCENTILE_COUNT,
  resolveEnsembleFoldConfiguration
} from '../ensemble-fold/ensemble-fold-parameters';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateOption,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import {
  getScenarioEnsembleSummaryNodes,
  importScenarioEnsembleView
} from './scenario-ensemble-kernels';
import {getScenarioEnsembleModelNode} from './scenario-ensemble-model';
import {
  MAXIMUM_SCENARIO_COUNT,
  SCENARIO_BATCH_WORD_COUNT,
  SCENARIO_ENSEMBLE_ID,
  SCENARIO_SUMMARY_STATUS_FIELDS,
  type GPUScenarioEnsembleBatch,
  type GPUScenarioEnsembleFold,
  type GPUScenarioEnsembleLayout,
  type GPUScenarioEnsembleModel,
  type GPUScenarioEnsembleOutput,
  type ScenarioEnsembleSummaryPlan
} from './scenario-ensemble-parameters';

type SharedInput = GPUScenarioEnsembleLayout & {readonly buffer: Buffer};
type CheckedBatch = GPUScenarioEnsembleBatch & {
  readonly state: Readonly<Record<string, Buffer>>;
};
type StorageBindingRequirement = {readonly name: string; readonly byteLength: number};

export type GPUScenarioEnsembleProps = {
  readonly id?: string;
  readonly device: Device;
  readonly cellCount: number;
  readonly scenarioCount: number;
  /** First global RNG scenario ID. Defaults to zero. */
  readonly scenarioOffset?: number;
  /** Defaults to one independent state per scenario. Larger values enable a packed scenario axis. */
  readonly scenariosPerBatch?: number;
  readonly parameterCount: number;
  /** Upper bound on the number of model command nodes added per batch. */
  readonly maximumModelCommandNodes: number;
  /** Packed uint32 seed buffer, shared across every scenario. */
  readonly seed: Buffer;
  readonly shared?: Readonly<Record<string, SharedInput>>;
  readonly stateLayout?: Readonly<Record<string, GPUScenarioEnsembleLayout>>;
  readonly batches: readonly GPUScenarioEnsembleBatch[];
  readonly addModelNodes: GPUScenarioEnsembleModel;
  readonly fold: GPUScenarioEnsembleFold;
  readonly output: GPUScenarioEnsembleOutput;
};

const FOLD_STATE_FIELDS = [
  'moments',
  'histogram',
  'exceedanceCounts',
  'control',
  'parameters'
] as const;
const SUMMARY_FIELDS = [
  'validCount',
  'validity',
  'minimum',
  'maximum',
  'mean',
  'variance',
  'standardDeviation',
  'exceedanceProbability',
  'percentiles',
  'status'
] as const;
const SCALAR_FORMATS = ['float32', 'uint32', 'sint32'] as const;
const WORD_BYTE_LENGTH = Uint32Array.BYTES_PER_ELEMENT;

/**
 * One reusable GPU forward program over borrowed scenario states, followed by a streaming fold.
 * The adapter declares its GPU work using supplied graph views and must write every live result
 * (values and optional validity). Each live result belongs to exactly one lane and one cell.
 * Shared buffers are read-only. The adapter owns model stepping, bounds and dispatch splitting.
 * The last batch has the same capacity as the others; the adapter ignores its inactive lanes.
 *
 * Compile-time: device, shapes, layouts, scenario offset, adapter, budget and buffer identities.
 * Per-frame: seed, shared inputs, model parameters and state, and fold settings and percentiles.
 * Both `submit()` and `graph.add(ensemble)` run the model and summary in order.
 * Use `getSummaryCommandNodes(graph)` to fold results from an external producer.
 * Destroy the ensemble before the caller's buffers. On replay, model state continues from its
 * current GPU contents; the caller can upload fresh initial conditions to restart a model.
 */
export class GPUScenarioEnsemble implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly scenarioOffset: number;
  private readonly parameterCount: number;
  private readonly maximumModelCommandNodes: number;
  private readonly seed: Buffer;
  private readonly shared: Readonly<Record<string, SharedInput>>;
  private readonly stateLayout: Readonly<Record<string, GPUScenarioEnsembleLayout>>;
  private readonly batches: readonly CheckedBatch[];
  private readonly addModelNodes: GPUScenarioEnsembleModel;
  private readonly summaryPlan: ScenarioEnsembleSummaryPlan;
  private readonly modelStorageBinding: StorageBindingRequirement;
  private readonly summaryStorageBinding: StorageBindingRequirement;
  private compiled?: CompiledGPUCommandGraph;
  private readonly pendingReleases = new Map<() => void, unknown>();
  private destroyed = false;

  constructor(props: GPUScenarioEnsembleProps) {
    const {
      id = SCENARIO_ENSEMBLE_ID,
      device,
      cellCount,
      scenarioCount,
      scenarioOffset = 0,
      scenariosPerBatch = 1,
      parameterCount,
      maximumModelCommandNodes,
      seed,
      shared = {},
      stateLayout = {},
      batches,
      addModelNodes,
      fold,
      output
    } = captureConstructionFields(props, [
      'id',
      'device',
      'cellCount',
      'scenarioCount',
      'scenarioOffset',
      'scenariosPerBatch',
      'parameterCount',
      'maximumModelCommandNodes',
      'seed',
      'shared',
      'stateLayout',
      'batches',
      'addModelNodes',
      'fold',
      'output'
    ]);
    this.id = id;
    this.device = device;
    this.scenarioOffset = scenarioOffset;
    this.parameterCount = parameterCount;
    this.maximumModelCommandNodes = maximumModelCommandNodes;
    this.seed = seed;
    this.addModelNodes = addModelNodes;

    validateRequirement(id, device?.type === 'webgpu', 'device must be WebGPU');
    validateCapacity(id, 'cellCount', cellCount, 1, MAXIMUM_PACKED_WORD_COUNT);
    validateCapacity(id, 'scenarioCount', scenarioCount, 1, MAXIMUM_SCENARIO_COUNT);
    validateCapacity(id, 'scenarioOffset', scenarioOffset, 0, 0xffffffff - (scenarioCount - 1));
    validateCapacity(id, 'scenariosPerBatch', scenariosPerBatch, 1, scenarioCount);
    validateCapacity(id, 'parameterCount', parameterCount, 1, MAXIMUM_PACKED_WORD_COUNT);
    validateCapacity(id, 'maximumModelCommandNodes', maximumModelCommandNodes);
    validateRequirement(
      id,
      typeof addModelNodes === 'function',
      'addModelNodes must supply a GPU model adapter'
    );
    validateRequirement(
      id,
      Boolean(fold && output),
      'fold and output must supply scratch and result buffers'
    );
    const batchCount = Math.ceil(scenarioCount / scenariosPerBatch);
    validateRequirement(
      id,
      Array.isArray(batches) && batches.length === batchCount,
      `batches must have ${batchCount} entries`
    );
    // Capture memberships before any nested descriptor getter can change the caller's arrays.
    const batchEntries = Array.from({length: batchCount}, (_, index) => batches[index]);

    const {values, validity} = captureConstructionFields(output, ['values', 'validity']);
    validateRequirement(
      id,
      Array.isArray(values) && values.length === batchCount,
      `output.values must have ${batchCount} buffers`
    );
    validateRequirement(
      id,
      validity === undefined || (Array.isArray(validity) && validity.length === batchCount),
      `output.validity must have ${batchCount} buffers when supplied`
    );
    const valueEntries = Object.freeze(
      Array.from({length: batchCount}, (_, index) => values[index])
    );
    const validityEntries =
      validity && Object.freeze(Array.from({length: batchCount}, (_, index) => validity[index]));
    const foldFields = captureConstructionFields(fold, [
      'binCount',
      'thresholdCount',
      'parameters',
      'percentileParameters',
      'state'
    ]);
    const {summary} = captureConstructionFields(output, ['summary']);
    validateRequirement(
      id,
      Boolean(foldFields.state),
      'fold.state must supply the named scratch buffers'
    );
    validateRequirement(
      id,
      Boolean(summary),
      'output.summary must supply the named result buffers'
    );
    const summaryFields = captureConstructionFields(summary, SUMMARY_FIELDS);
    validateRequirement(
      id,
      Boolean(summaryFields.status),
      'output.summary.status must supply all four status buffers'
    );
    const foldSnapshot = Object.freeze({
      ...foldFields,
      state: captureConstructionFields(foldFields.state, FOLD_STATE_FIELDS)
    });
    const outputSnapshot = Object.freeze({
      values: valueEntries,
      validity: validityEntries,
      summary: Object.freeze({
        ...summaryFields,
        status: captureWritableStatusFields(
          id,
          summaryFields.status,
          SCENARIO_SUMMARY_STATUS_FIELDS,
          'output.summary.status'
        )
      })
    });
    const configuration = Object.freeze({
      cellCount,
      maximumIterations: scenarioCount,
      binCount: foldSnapshot.binCount,
      thresholdCount: foldSnapshot.thresholdCount
    });
    const {lengths, thresholdCount} = resolveEnsembleFoldConfiguration(id, configuration);
    const percentileCount = foldSnapshot.percentileParameters
      ? foldSnapshot.percentileParameters.byteLength / WORD_BYTE_LENGTH
      : 0;
    if (foldSnapshot.percentileParameters !== undefined) {
      validateCapacity(
        id,
        'fold.percentileParameters word count',
        percentileCount,
        1,
        MAXIMUM_PERCENTILE_COUNT
      );
    }
    validateRequirement(
      id,
      Boolean(foldSnapshot.state.exceedanceCounts) === thresholdCount > 0,
      'fold.state.exceedanceCounts must be present exactly when fold.thresholdCount is positive'
    );
    validateRequirement(
      id,
      Boolean(outputSnapshot.summary.exceedanceProbability) === thresholdCount > 0,
      'output.summary.exceedanceProbability must be present exactly when fold.thresholdCount is positive'
    );
    validateRequirement(
      id,
      Boolean(outputSnapshot.summary.percentiles) === percentileCount > 0,
      'output.summary.percentiles and fold.percentileParameters must be supplied together'
    );

    // The forward wrapper, reset, three nodes per scenario, finalize and the adapter's bound.
    this.estimatedCommandNodeCount =
      5 +
      3 * scenarioCount +
      Number(thresholdCount > 0) +
      Number(percentileCount > 0) +
      batchCount * maximumModelCommandNodes;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const uses = new Map<object, {name: string; writable: boolean}>();
    // Every port is a packed prefix at byte zero. The largest prefix bounds all bindings
    // within a phase, including its graph-owned scratch.
    let largestBinding: StorageBindingRequirement = {
      name: 'model batch descriptor',
      byteLength: SCENARIO_BATCH_WORD_COUNT * WORD_BYTE_LENGTH
    };
    const validateBuffer = (
      name: string,
      buffer: Buffer | undefined,
      length: number,
      writable = false,
      usage = Buffer.STORAGE
    ) => {
      validateMaximumCount(id, `${name} word count`, length, MAXIMUM_PACKED_WORD_COUNT);
      const byteLength = length * WORD_BYTE_LENGTH;
      if (byteLength > largestBinding.byteLength) largestBinding = {name, byteLength};
      validateRequirement(
        id,
        buffer instanceof Buffer && buffer.device === device && !buffer.destroyed,
        `${name} must be a live buffer on device`
      );
      validateRequirement(
        id,
        buffer.byteLength >= byteLength,
        `${name} must hold at least ${byteLength} bytes`
      );
      validateRequirement(
        id,
        (buffer.usage & usage) === usage,
        `${name} must have ${usage === Buffer.STORAGE ? 'STORAGE' : 'STORAGE and COPY_SRC'} usage`
      );
      const handle = buffer.handle;
      const identity =
        (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
          ? handle
          : buffer;
      const previous = uses.get(identity);
      validateRequirement(
        id,
        !previous || (!writable && !previous.writable),
        `${name} must not alias ${previous?.name} because one port is writable`
      );
      if (!previous) uses.set(identity, {name, writable});
    };

    validateBuffer('seed', seed, 1);
    this.shared = Object.freeze(
      Object.fromEntries(
        Object.entries(shared).map(([name, entry]) => {
          const layout = captureConstructionFields(entry, ['format', 'length', 'buffer']);
          validateLayout(id, `shared.${name}`, layout);
          validateBuffer(`shared.${name}.buffer`, layout.buffer, layout.length);
          return [name, layout];
        })
      )
    );
    this.stateLayout = Object.freeze(
      Object.fromEntries(
        Object.entries(stateLayout).map(([name, entry]) => {
          const layout = captureConstructionFields(entry, ['format', 'length']);
          validateLayout(id, `stateLayout.${name}`, layout);
          return [name, layout];
        })
      )
    );
    const batchLength = cellCount * scenariosPerBatch;
    this.batches = Object.freeze(
      batchEntries.map((batch: GPUScenarioEnsembleBatch, batchIndex) => {
        validateRequirement(id, Boolean(batch), `batches[${batchIndex}] must supply a batch`);
        const {parameters, state = {}} = captureConstructionFields(batch, ['parameters', 'state']);
        const stateSnapshot = Object.freeze(Object.fromEntries(Object.entries(state)));
        const path = `batches[${batchIndex}]`;
        validateBuffer(`${path}.parameters`, parameters, parameterCount * scenariosPerBatch);
        validateRequirement(
          id,
          Object.keys(stateSnapshot).every(name => Object.hasOwn(this.stateLayout, name)),
          `${path}.state must contain only names declared in stateLayout`
        );
        for (const [name, layout] of Object.entries(this.stateLayout)) {
          validateBuffer(
            `${path}.state.${name}`,
            stateSnapshot[name],
            layout.length * scenariosPerBatch,
            true
          );
        }
        validateBuffer(
          `output.values[${batchIndex}]`,
          outputSnapshot.values[batchIndex],
          batchLength,
          true,
          Buffer.STORAGE | Buffer.COPY_SRC
        );
        if (outputSnapshot.validity) {
          validateBuffer(
            `output.validity[${batchIndex}]`,
            outputSnapshot.validity[batchIndex],
            batchLength,
            true,
            Buffer.STORAGE | Buffer.COPY_SRC
          );
        }
        return Object.freeze({parameters, state: stateSnapshot});
      })
    );
    this.modelStorageBinding = largestBinding;

    largestBinding = {name: 'fold lane staging', byteLength: cellCount * WORD_BYTE_LENGTH};
    validateBuffer('fold.parameters', foldSnapshot.parameters, lengths.parameters);
    if (foldSnapshot.percentileParameters !== undefined) {
      validateBuffer(
        'fold.percentileParameters',
        foldSnapshot.percentileParameters,
        percentileCount
      );
    }
    for (const field of FOLD_STATE_FIELDS) {
      if (lengths[field] > 0) {
        validateBuffer(`fold.state.${field}`, foldSnapshot.state[field], lengths[field], true);
      }
    }
    for (const field of SUMMARY_FIELDS) {
      if (field === 'status') continue;
      const length =
        field === 'exceedanceProbability'
          ? lengths.exceedanceCounts
          : field === 'percentiles'
            ? cellCount * percentileCount
            : cellCount;
      if (length > 0)
        validateBuffer(`output.summary.${field}`, outputSnapshot.summary[field], length, true);
    }
    for (const field of SCENARIO_SUMMARY_STATUS_FIELDS) {
      validateBuffer(
        `output.summary.status.${field}`,
        outputSnapshot.summary.status[field],
        1,
        true
      );
    }
    this.summaryStorageBinding = largestBinding;
    this.summaryPlan = Object.freeze({
      cellCount,
      scenarioCount,
      scenariosPerBatch,
      configuration,
      percentileCount,
      fold: foldSnapshot,
      output: outputSnapshot
    });
  }

  /** Declare the forward model followed by a fold of its outputs. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    this.validateGraph(graph);
    this.validateStorageBinding(graph.device, this.modelStorageBinding);
    this.validateStorageBinding(graph.device, this.summaryStorageBinding);
    const {cellCount, scenarioCount, scenariosPerBatch, output} = this.summaryPlan;
    const seed = importScenarioEnsembleView(graph, `${this.id}-seed`, this.seed, 'uint32', 1);
    const shared = Object.fromEntries(
      Object.entries(this.shared).map(([name, {buffer, format, length}]) => [
        name,
        importScenarioEnsembleView(graph, `${this.id}-shared:${name}`, buffer, format, length)
      ])
    );
    const batches = this.batches.map((batch, batchIndex) => {
      const batchId = `${this.id}-batch-${batchIndex}`;
      const importView = <Format extends GPUScenarioEnsembleLayout['format']>(
        name: string,
        buffer: Buffer,
        format: Format,
        length: number
      ) => importScenarioEnsembleView(graph, `${batchId}-${name}`, buffer, format, length);
      return {
        parameters: importView(
          'parameters',
          batch.parameters,
          'float32',
          this.parameterCount * scenariosPerBatch
        ),
        state: Object.fromEntries(
          Object.entries(this.stateLayout).map(([name, layout]) => [
            name,
            importView(
              `state:${name}`,
              batch.state[name],
              layout.format,
              layout.length * scenariosPerBatch
            )
          ])
        ),
        values: importView(
          'values',
          output.values[batchIndex],
          'float32',
          cellCount * scenariosPerBatch
        ),
        validity:
          output.validity &&
          importView(
            'validity',
            output.validity[batchIndex],
            'uint32',
            cellCount * scenariosPerBatch
          )
      };
    });
    const model = getScenarioEnsembleModelNode<Parameters>(
      this.device,
      this.id,
      {
        cellCount,
        scenarioCount,
        scenariosPerBatch,
        seed,
        shared,
        batches,
        scenarioOffset: this.scenarioOffset,
        maximumModelCommandNodes: this.maximumModelCommandNodes,
        addModelNodes: this.addModelNodes
      },
      cleanup => this.release(cleanup)
    );
    const [reset, ...fold] = getScenarioEnsembleSummaryNodes(graph, this.id, this.summaryPlan);
    return [model, {...reset, dependsOn: [...(reset.dependsOn ?? []), model.id]}, ...fold];
  }

  /**
   * Declare only the fold of results written by another producer. Import any shared buffer into
   * the caller's graph before calling this method, and pass its existing view to other nodes.
   * A consumer can also use graph.importGPUData to obtain a view of an already imported buffer.
   */
  getSummaryCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    this.validateGraph(graph);
    this.validateStorageBinding(graph.device, this.summaryStorageBinding);
    return getScenarioEnsembleSummaryNodes(graph, this.id, this.summaryPlan);
  }

  /** Compile the command graph for submit. Direct graph users compile their own graph instead. */
  compile(): void {
    validateRequirement(this.id, !this.destroyed, 'ensemble must be live');
    if (this.compiled) return;
    const graph = new GPUCommandGraph(this.device, {id: `${this.id}-submission`});
    graph.add(this);
    this.compiled = graph.compile();
  }

  /** Encode every batch and finalize in one submission without reading back scenario data. */
  submit(): void {
    this.compile();
    const compiled = this.compiled as CompiledGPUCommandGraph;
    const encoder = this.device.createCommandEncoder();
    const cleanup = () => encoder.destroy();
    let submitted = false;
    try {
      compiled.encode(encoder, {parameters: undefined});
      this.device.submit(encoder.finish());
      submitted = true;
    } finally {
      this.release(cleanup);
      if (submitted && this.pendingReleases.has(cleanup)) throw this.pendingReleases.get(cleanup);
    }
  }

  /** Destroy caller-compiled graphs first. A later call retries any failed resource releases. */
  destroy(): void {
    this.destroyed = true;
    const previousFailures = [...this.pendingReleases.keys()];
    const compiled = this.compiled;
    this.compiled = undefined;
    if (compiled) this.release(() => compiled.destroy());
    for (const cleanup of previousFailures) this.release(cleanup);
    if (this.pendingReleases.size) {
      throw new AggregateError(
        [...this.pendingReleases.values()],
        `${this.id} resource cleanup failed`
      );
    }
  }

  private validateGraph<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    validateRequirement(this.id, !this.destroyed, 'ensemble must be live');
    validateRequirement(
      this.id,
      graph.device === this.device,
      'graph must use the ensemble device'
    );
  }

  private validateStorageBinding(
    device: Device,
    {name, byteLength}: StorageBindingRequirement
  ): void {
    validateGPUStorageBindingByteLength(
      device,
      this.id,
      name,
      byteLength,
      'reduce the buffer shape, scenariosPerBatch, or the fold bin or threshold count'
    );
  }

  /** Keep deferred ownership when destruction fails and allow the remaining releases to proceed. */
  private release(cleanup: () => void): void {
    try {
      cleanup();
      this.pendingReleases.delete(cleanup);
    } catch (error) {
      this.pendingReleases.set(cleanup, error);
    }
  }
}

function validateLayout(id: string, name: string, layout: GPUScenarioEnsembleLayout): void {
  validateOption(id, `${name}.format`, layout.format, SCALAR_FORMATS);
  validateCapacity(id, `${name}.length`, layout.length, 1, MAXIMUM_PACKED_WORD_COUNT);
}
