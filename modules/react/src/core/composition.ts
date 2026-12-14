// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {Pipeline, PipelineSession} from './pipeline';
import {destroyResources, rollbackResources, type OwnedResource} from './resources';

type Keys<Setup, Input> = Pick<Pipeline<Setup, Input, unknown>, 'setupKey' | 'inputKey'>;

type StageName<Name extends string, Taken, All = Name> = Name extends Taken | 'then'
  ? never
  : [All] extends [Name]
    ? string extends Name
      ? never
      : Name
    : never;

/** Each input mapper sees only the named outputs already available at that point. */
export type PipelineComposition<Setup, Input, Results extends object = Record<never, never>> = {
  stage<Name extends string, StageSetup, StageInput, Output>(
    name: StageName<Name, keyof Results>,
    pipeline: Pipeline<StageSetup, StageInput, Output>,
    bindings: {
      setup: (setup: Setup) => NoInfer<StageSetup>;
      input: (input: Input, results: Readonly<Results>) => NoInfer<StageInput>;
    }
  ): PipelineComposition<Setup, Input, Results & Record<Name, Output>>;
  select<Output>(
    project: (results: Readonly<Results>, input: Input) => Output | Promise<Output>
  ): Pipeline<Setup, Input, Output>;
};

type StageSession<Input> = OwnedResource & {
  run(input: Input, results: Record<string, unknown>): Promise<void>;
};

type Stage<Setup, Input> = {
  name: string;
  create(device: Device, setup: Setup): Promise<StageSession<Input>>;
};

/**
 * Compose existing pipelines on one device. Definitions are immutable, so a common
 * prefix can describe several flows. Only the selected pipeline owns a sharing key.
 */
export function composePipeline<Setup, Input>(
  keys: Keys<Setup, Input> = {}
): PipelineComposition<Setup, Input> {
  function append<Results extends object>(
    stages: readonly Stage<Setup, Input>[]
  ): PipelineComposition<Setup, Input, Results> {
    return {
      stage(name: string, pipeline, bindings) {
        if (!name.trim() || name === 'then' || stages.some(stage => stage.name === name)) {
          throw new Error(`Invalid or duplicate pipeline stage "${name}"`);
        }
        const stage: Stage<Setup, Input> = {
          name,
          async create(device, setup) {
            const session = await pipeline.create(device, bindings.setup(setup));
            return {
              async run(input, results) {
                const mapped = bindings.input(input, results as Results);
                results[name] = await session.run(mapped);
              },
              destroy: () => session.destroy()
            };
          }
        };
        return append([...stages, stage]);
      },
      select(project) {
        return {
          setupKey: keys.setupKey?.bind(keys),
          inputKey: keys.inputKey?.bind(keys),
          create: (device, setup) =>
            createComposition(device, setup, stages, (results, input) =>
              project(results as Results, input)
            )
        };
      }
    };
  }

  return append([]);
}

async function createComposition<Setup, Input, Output>(
  device: Device,
  setup: Setup,
  stages: readonly Stage<Setup, Input>[],
  project: (results: Record<string, unknown>, input: Input) => Output | Promise<Output>
): Promise<PipelineSession<Input, Output>> {
  const sessions: StageSession<Input>[] = [];
  let running = false;
  let destroyed = false;
  function checkAvailable() {
    if (destroyed || device.isLost) throw new Error('Pipeline composition is unavailable');
  }
  try {
    checkAvailable();
    for (const stage of stages) {
      sessions.push(await stage.create(device, setup));
      checkAvailable();
    }
  } catch (error) {
    rollbackResources('Pipeline composition', sessions, error);
  }
  return {
    async run(input) {
      checkAvailable();
      if (running) throw new Error('Pipeline composition is already running');
      running = true;
      try {
        const results: Record<string, unknown> = Object.create(null);
        for (const session of sessions) {
          await session.run(input, results);
          checkAvailable();
        }
        const output = await project(results, input);
        checkAvailable();
        return output;
      } catch (cause) {
        if (destroyed) rollbackResources('Pipeline composition', sessions.splice(0), cause, 'run');
        throw cause;
      } finally {
        running = false;
      }
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      if (!running) destroyResources('Pipeline composition', sessions.splice(0));
    }
  };
}
