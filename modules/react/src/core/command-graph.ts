// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CommandEncoder, Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUCommandGraphEncodeOptions} from '@luma.gl/graph/api';
import type {Pipeline} from './pipeline';
import {createLeases, destroyResources, rollbackResources, type OwnedResource} from './resources';

/** The graph is compiled by the session. Register only resources allocated for this session. */
export type CommandPipelineContext<GraphParameters = void> = {
  readonly device: Device;
  readonly graph: GPUCommandGraph<GraphParameters>;
  own<Resource extends OwnedResource>(resource: Resource): Resource;
};

type CommandPlan<Input, Outputs extends object, GraphParameters> = {
  /** Stable, named outputs. Use imported storage for data that escapes the graph. */
  outputs: Outputs;
  /** Update scalar controls and bind borrowed resources synchronously before encoding. */
  bind(input: Input): GPUCommandGraphEncodeOptions<GraphParameters>;
};

export type CommandPipelineOptions<Setup, Input, Outputs extends object, GraphParameters = void> = {
  id: string;
  setupKey?(setup: Setup): readonly unknown[];
  inputKey?(input: Input): readonly unknown[];
  build(
    context: CommandPipelineContext<GraphParameters>,
    setup: Setup
  ):
    | CommandPlan<Input, Outputs, GraphParameters>
    | Promise<CommandPlan<Input, Outputs, GraphParameters>>;
};

export type CommandPipelineResult<Outputs extends object> = {
  readonly outputs: Readonly<Outputs>;
  readonly revision: number;
  /** False once another bind starts or the owning session retires. */
  isCurrent(): boolean;
  /** Pins the allocations, not their contents. The returned release function is idempotent. */
  retain(): () => void;
};

export type CommandPipelineSession<Input, Outputs extends object> = {
  /**
   * Encode and submit one invocation on a dedicated encoder. If encoding throws, recorded
   * commands on that encoder are discarded. Immediate writes by bind may already be visible.
   */
  run(input: Input): CommandPipelineResult<Outputs>;
  /**
   * Encode into a borrowed encoder. An exception can leave commands recorded on that encoder.
   * Prepare inputs before encoding and submit before reusing or disposing the session.
   */
  encode(encoder: CommandEncoder, input: Input): CommandPipelineResult<Outputs>;
  destroy(): void;
};

export type CommandPipeline<Setup, Input, Outputs extends object> = Pick<
  Pipeline<Setup, Input, CommandPipelineResult<Outputs>>,
  'setupKey' | 'inputKey'
> & {
  create(device: Device, setup: Setup): Promise<CommandPipelineSession<Input, Outputs>>;
};

/**
 * Share one compiled command graph per active pipeline key. Contributors declare storage
 * access, formats and hazards through luma's public graph. No CPU materialization is implied.
 */
export function defineCommandPipeline<
  Setup,
  Input,
  Outputs extends object,
  GraphParameters = void
>({
  id,
  build,
  setupKey,
  inputKey
}: CommandPipelineOptions<Setup, Input, Outputs, GraphParameters>): CommandPipeline<
  Setup,
  Input,
  Outputs
> {
  return {
    setupKey,
    inputKey,
    async create(device, setup) {
      if (device.isLost) throw new Error(`${id} session is unavailable`);
      const graph = new GPUCommandGraph<GraphParameters>(device, {id});
      const resources: OwnedResource[] = [];
      let building = true;
      let destroyed = false;
      let encoding = false;
      let valid = false;
      let revision = 0;

      function own<Resource extends OwnedResource>(resource: Resource): Resource {
        if (!building) throw new Error(`${id} can only register resources during build`);
        resources.push(resource);
        return resource;
      }

      const {retain, release} = createLeases(id, () => destroyResources(id, resources.splice(0)));

      function checkAvailable() {
        if (destroyed || device.isLost) throw new Error(`${id} session is unavailable`);
        if (encoding) throw new Error(`${id} session is already encoding`);
      }

      try {
        const plan = await build({device, graph, own}, setup);
        building = false;
        checkAvailable();
        // Compilation transfers contribution ownership from the builder to the executor.
        const executable = await graph.compileAsync();
        resources.push(executable);
        checkAvailable();
        function encode(encoder: CommandEncoder, input: Input) {
          checkAvailable();
          if (encoder.device !== device)
            throw new Error(`${id} requires an encoder on the same device`);
          encoding = true;
          try {
            // A failing bind may already have written to shared parameters or outputs.
            valid = false;
            const bindings = plan.bind(input);
            const current = ++revision;
            executable.encode(encoder, bindings);
            valid = true;
            return {
              outputs: plan.outputs,
              revision: current,
              isCurrent: () => valid && !destroyed && !device.isLost && current === revision,
              retain
            };
          } finally {
            encoding = false;
          }
        }
        return {
          encode,
          run(input) {
            checkAvailable();
            const encoder = device.createCommandEncoder();
            try {
              const result = encode(encoder, input);
              device.submit(encoder.finish());
              return result;
            } catch (error) {
              encoder.destroy();
              throw error;
            }
          },
          destroy() {
            if (destroyed) return;
            if (encoding) throw new Error(`${id} cannot retire during encoding`);
            destroyed = true;
            release();
          }
        };
      } catch (error) {
        building = false;
        rollbackResources(id, [...resources, graph], error);
      }
    }
  };
}
