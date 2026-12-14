// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer, type Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView,
  GPUGraphTextureView as GraphTextureView,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphComputeNode as GPUComputeCommandNode,
  type GPUCommandGraphCopyNode as GPUCopyCommandNode,
  type GPUCommandGraphContributor,
  type GPUCommandGraphEntry as GPUNode,
  type GPUGraphBufferHandle as GraphBufferHandle,
  type GPUGraphBufferUse as GraphBufferUse
} from '@luma.gl/graph/api';
import {
  GPUParameterBuffer,
  validateCapacity,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import {
  SCENARIO_BATCH_WORD_COUNT,
  getScenarioEnsembleBatchParameterValues,
  type GPUScenarioEnsembleLayout,
  type GPUScenarioEnsembleModel
} from './scenario-ensemble-parameters';

type ModelFormat = GPUScenarioEnsembleLayout['format'];
type ModelPort = Readonly<Record<string, GraphDataView<ModelFormat>>>;
type ModelBatchViews = {
  readonly parameters: GraphDataView<'float32'>;
  readonly state: ModelPort;
  readonly values: GraphDataView<'float32'>;
  readonly validity?: GraphDataView<'uint32'>;
};
type ModelPlan = {
  readonly cellCount: number;
  readonly scenarioCount: number;
  readonly scenariosPerBatch: number;
  readonly scenarioOffset: number;
  readonly maximumModelCommandNodes: number;
  readonly seed: GraphDataView<'uint32'>;
  readonly shared: ModelPort;
  readonly batches: readonly ModelBatchViews[];
  readonly addModelNodes: GPUScenarioEnsembleModel;
};
type Release = (dispose: () => void) => void;
type ModelNode = GPUComputeCommandNode | GPUCopyCommandNode;

/** The adapter can create views and transient storage. Only checked returned nodes are scheduled. */
class ScenarioModelGraph extends GPUCommandGraph {
  private declaring = false;

  declareNodes<Result>(declare: () => Result): Result {
    this.declaring = true;
    try {
      return declare();
    } finally {
      this.declaring = false;
    }
  }

  override add(node: GPUNode): this;
  override add<Options extends {id: string}>(
    contributor: GPUCommandGraphContributor<void, Options>,
    options: Options
  ): this;
  override add<Options extends {id: string}>(
    ...args: [GPUNode] | [GPUCommandGraphContributor<void, Options>, Options]
  ): this {
    this.validateScheduling();
    return args.length === 1 ? super.add(args[0]) : super.add(args[0], args[1]);
  }

  override addComputePass(node: Parameters<GPUCommandGraph['addComputePass']>[0]): void {
    this.validateScheduling();
    super.addComputePass(node);
  }

  override addCopyPass(node: Parameters<GPUCommandGraph['addCopyPass']>[0]): void {
    this.validateScheduling();
    super.addCopyPass(node);
  }

  override addRenderPass(node: Parameters<GPUCommandGraph['addRenderPass']>[0]): void {
    this.validateScheduling();
    super.addRenderPass(node);
  }

  override compile(options?: Parameters<GPUCommandGraph['compile']>[0]) {
    this.validateScheduling();
    return super.compile(options);
  }

  override compileAsync(options?: Parameters<GPUCommandGraph['compileAsync']>[0]) {
    this.validateScheduling();
    return super.compileAsync(options);
  }

  override importBuffer(...args: Parameters<GPUCommandGraph['importBuffer']>) {
    validateRequirement(
      this.id,
      !this.declaring,
      'addModelNodes must use the supplied buffer ports'
    );
    return super.importBuffer(...args);
  }

  private validateScheduling(): void {
    validateRequirement(
      this.id,
      !this.declaring,
      'addModelNodes must return its nodes for scheduling'
    );
  }
}

function captureExecutable<Executable extends {destroy?: () => void}>(
  executable: Executable,
  release: Release
): Executable {
  const destroy = executable.destroy?.bind(executable);
  return destroy ? {...executable, destroy: () => release(destroy)} : executable;
}

function captureNode(node: ModelNode, release: Release): ModelNode {
  const resources = node.resources?.map(resource => ({...resource}));
  if (node.type === 'compute') {
    const compile = node.compile;
    const compileAsync = node.compileAsync;
    return {
      ...node,
      resources,
      compile: context => captureExecutable(compile.call(node, context), release),
      compileAsync:
        compileAsync &&
        (async context => captureExecutable(await compileAsync.call(node, context), release))
    };
  }
  const compile = node.compile;
  const compileAsync = node.compileAsync;
  return {
    ...node,
    resources,
    compile: context => captureExecutable(compile.call(node, context), release),
    compileAsync:
      compileAsync &&
      (async context => captureExecutable(await compileAsync.call(node, context), release))
  };
}

export function getScenarioEnsembleModelNode<Parameters>(
  device: Device,
  id: string,
  plan: ModelPlan,
  release: Release
): GPUCommandNode<Parameters> {
  const modelGraph = new ScenarioModelGraph(device, {id});
  const batchParameters = modelGraph.createDataView(
    modelGraph.importBuffer({
      id: 'batch',
      byteLength: SCENARIO_BATCH_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT,
      usage: Buffer.STORAGE | Buffer.COPY_SRC
    }),
    {format: 'uint32', length: SCENARIO_BATCH_WORD_COUNT}
  );
  const readOnly = new Set<GraphBufferHandle>([batchParameters.buffer]);
  const writable = new Set<GraphBufferHandle>();
  const ports: {name: string; views: readonly GraphDataView[]}[] = [];
  const declarePort = <Format extends ModelFormat>(
    name: string,
    views: readonly GraphDataView<Format>[],
    isWritable = false
  ): GraphDataView<Format> => {
    const {format, length, rowByteLength, buffer} = views[0];
    const usage = views.reduce((common, view) => common & view.buffer.usage, buffer.usage);
    const handle = modelGraph.importBuffer({id: name, byteLength: length * rowByteLength, usage});
    (isWritable ? writable : readOnly).add(handle);
    ports.push({name, views});
    return modelGraph.createDataView(handle, {format, length});
  };

  const seed = declarePort('seed', [plan.seed]);
  const parameters = declarePort(
    'parameters',
    plan.batches.map(batch => batch.parameters)
  );
  const shared = Object.fromEntries(
    Object.entries(plan.shared).map(([name, view]) => [name, declarePort(`shared:${name}`, [view])])
  );
  const state = Object.fromEntries(
    Object.keys(plan.batches[0].state).map(name => [
      name,
      declarePort(
        `state:${name}`,
        plan.batches.map(batch => batch.state[name]),
        true
      )
    ])
  );
  const values = declarePort(
    'values',
    plan.batches.map(batch => batch.values),
    true
  );
  const validity =
    plan.batches[0].validity &&
    declarePort(
      'validity',
      plan.batches.flatMap(batch => (batch.validity ? [batch.validity] : [])),
      true
    );
  const output = {values, validity};

  const returned: readonly GPUCommandNode[] = modelGraph.declareNodes(() =>
    plan.addModelNodes({
      graph: modelGraph,
      cellCount: plan.cellCount,
      scenariosPerBatch: plan.scenariosPerBatch,
      batch: batchParameters,
      seed,
      parameters,
      shared: Object.freeze(shared),
      state: Object.freeze(state),
      output: Object.freeze(output)
    })
  );
  validateRequirement(id, Array.isArray(returned), 'addModelNodes must return an array of nodes');
  const count = returned.length;
  validateCapacity(id, 'addModelNodes command count', count, 1, plan.maximumModelCommandNodes);
  const entries = Array.from({length: count}, (_, index) => returned[index]);
  const written = new Set<GraphBufferHandle>();
  const accesses = new Map<string, {read: boolean; write: boolean}>();
  const nodes = entries.map((node: GPUCommandNode) => {
    validateRequirement(
      id,
      node?.type === 'compute' || node?.type === 'copy',
      'addModelNodes must return concrete compute or copy nodes'
    );
    const captured = captureNode(node, release);
    const condition = captured.condition;
    const resources = [...(captured.resources ?? [])];
    if (condition?.source === 'gpu') {
      resources.push({buffer: condition.buffer, usage: 'indirect'});
    }
    for (const use of resources) {
      if ('texture' in use) {
        const handle = use.texture instanceof GraphTextureView ? use.texture.texture : use.texture;
        validateRequirement(
          id,
          handle.transient,
          `addModelNodes node ${node.id} must use graph-owned textures`
        );
        continue;
      }
      validateRequirement(
        id,
        'buffer' in use,
        `addModelNodes node ${node.id} must use only declared buffer ports and graph-owned scratch`
      );
      const handle = use.buffer instanceof GraphDataView ? use.buffer.buffer : use.buffer;
      validateRequirement(
        id,
        handle.graph === modelGraph &&
          (handle.transient || readOnly.has(handle) || writable.has(handle)),
        `addModelNodes node ${node.id} must use only declared buffer ports and graph-owned scratch`
      );
      const writes =
        use.usage === 'storage-write' ||
        use.usage === 'storage-read-write' ||
        use.usage === 'copy-destination';
      validateRequirement(
        id,
        !writes || !readOnly.has(handle),
        `addModelNodes node ${node.id} must treat ${handle.id} as read-only`
      );
      if (writes) written.add(handle);
      const access = accesses.get(handle.id) ?? {read: false, write: false};
      access.read ||= use.usage !== 'storage-write' && use.usage !== 'copy-destination';
      access.write ||= writes;
      accesses.set(handle.id, access);
    }
    return captured;
  });
  validateRequirement(
    id,
    written.has(values.buffer),
    'addModelNodes must declare a write to output.values'
  );
  validateRequirement(
    id,
    !validity || written.has(validity.buffer),
    'addModelNodes must declare a write to output.validity'
  );
  for (const node of nodes) {
    if (node.type === 'compute') modelGraph.addComputePass(node);
    else modelGraph.addCopyPass(node);
  }

  // The outer scheduler sees the same logical handles as adjacent producers and consumers.
  // Inner graph imports are rebound to those resources for each batch.
  const resources = ports.flatMap<GraphBufferUse>(({name, views}) => {
    const access = accesses.get(name);
    if (!access) return [];
    const usage: GraphBufferUse['usage'] = access.write
      ? access.read
        ? 'storage-read-write'
        : 'storage-write'
      : 'storage-read';
    return views.map(buffer => ({buffer, usage}));
  });
  return {
    type: 'copy',
    id: `${id}-forward`,
    resources,
    workload: {
      operation: 'GPUScenarioEnsemble',
      commandCount:
        nodes.reduce((count, node) => count + (node.workload?.commandCount ?? 1), 0) *
        plan.batches.length
    },
    compile: () => {
      const executable = modelGraph.compile();
      const descriptors: GPUParameterBuffer<'uint32'>[] = [];
      const destroy = () => {
        release(() => executable.destroy());
        for (const descriptor of descriptors) release(() => descriptor.destroy());
      };
      try {
        for (let batchIndex = 0; batchIndex < plan.batches.length; batchIndex++) {
          const firstScenario = batchIndex * plan.scenariosPerBatch;
          const active = Math.min(plan.scenariosPerBatch, plan.scenarioCount - firstScenario);
          descriptors.push(
            new GPUParameterBuffer(device, {
              id: `${id}-batch-${batchIndex}`,
              format: 'uint32',
              length: SCENARIO_BATCH_WORD_COUNT,
              values: getScenarioEnsembleBatchParameterValues(
                plan.scenarioOffset + firstScenario,
                active
              )
            })
          );
        }
      } catch (error) {
        destroy();
        throw error;
      }
      return {
        encode: ({commandEncoder, getBuffer}) => {
          for (const [batchIndex, descriptor] of descriptors.entries()) {
            const buffers: Record<string, Buffer> = {batch: descriptor.buffer};
            for (const {name, views} of ports) {
              buffers[name] = getBuffer(views[batchIndex] ?? views[0]);
            }
            executable.encode(commandEncoder, {parameters: undefined, buffers});
          }
        },
        destroy
      };
    }
  } satisfies GPUCommandGraphCopyNode<Parameters>;
}
