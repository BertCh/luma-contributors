// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapDataset} from '../session';
import {acquireSharedDevice} from './gpu/device';
import {activeSettings, getToolIssue} from './parameters';
import type {ProcessingTool, ToolEngine, ToolRun} from './types';

function getImplementation(tool: ProcessingTool, engine: ToolEngine) {
  return tool.engines ? tool.engines[engine]?.run : engine === tool.engine ? tool.run : undefined;
}

/** Cancel the caller's wait while keeping the underlying work observed through cleanup. */
export function waitForToolResult<Result>(
  pending: Promise<Result>,
  signal: AbortSignal | undefined,
  disposeLate?: (result: Result) => void
): Promise<Result> {
  if (!signal) return pending;
  return new Promise((resolve, reject) => {
    function abort() {
      signal?.removeEventListener('abort', abort);
      reject(signal?.reason);
    }
    signal.addEventListener('abort', abort, {once: true});
    if (signal.aborted) abort();
    void pending
      .then(
        result => {
          signal.removeEventListener('abort', abort);
          if (signal.aborted) disposeLate?.(result);
          else resolve(result);
        },
        error => {
          signal.removeEventListener('abort', abort);
          reject(error);
        }
      )
      .catch(reject);
  });
}

export async function executeTool(
  tool: ProcessingTool,
  run: ToolRun,
  worker?: (tool: ProcessingTool, input: ToolRun) => Promise<MapDataset>
): Promise<MapDataset> {
  run.signal.throwIfAborted();
  let engine = run.engine ?? tool.engine;
  let execute = getImplementation(tool, engine);
  if (!execute) throw new Error(tool.name + ' has no ' + engine + ' engine.');
  const values = activeSettings(tool, run.values);
  const issue = getToolIssue(tool, run, values);
  if (issue) throw new Error(issue);

  let device = run.device;
  let lease: Awaited<ReturnType<typeof acquireSharedDevice>> | undefined;
  let fallback: string | undefined;
  if (tool.engines?.[engine]?.supports?.({...run, values}) === false) {
    const cpu = getImplementation(tool, 'CPU');
    if (run.engine !== undefined || engine !== 'WebGPU' || !cpu)
      throw new Error(tool.name + ' does not support these inputs on ' + engine + '.');
    engine = 'CPU';
    execute = cpu;
    fallback = 'WebGPU does not support these inputs. Ran on CPU.';
  }
  if (engine === 'WebGPU') {
    try {
      if (device && (device.type !== 'webgpu' || device.isLost))
        throw new Error('The supplied WebGPU device is unavailable.');
      if (!device) {
        lease = await acquireSharedDevice(run.signal);
        device = lease.device;
      }
    } catch (error) {
      run.signal.throwIfAborted();
      const cpu = getImplementation(tool, 'CPU');
      if (run.engine !== undefined || !cpu)
        throw new Error(
          'WebGPU is unavailable. Use a supported browser or choose CPU when offered.',
          {
            cause: error
          }
        );
      engine = 'CPU';
      execute = cpu;
      fallback = 'WebGPU unavailable. Ran on CPU.';
    }
  }
  const signal = lease?.signal ? AbortSignal.any([run.signal, lease.signal]) : run.signal;
  const pending = (async () => {
    try {
      signal.throwIfAborted();
      const settings = {
        ...run,
        values,
        engine,
        signal,
        device: engine === 'WebGPU' ? device : undefined,
        progress:
          run.progress &&
          ((fraction: number, message: string) => {
            if (!signal.aborted) run.progress?.(fraction, message);
          })
      };
      const dataset = await (engine === 'CPU' && worker
        ? worker(tool, settings)
        : execute(settings));
      signal.throwIfAborted();
      if (!dataset.features.length)
        throw new Error('The operation returned no features. Adjust the inputs or parameters.');
      return {
        ...dataset,
        summary: [
          {label: 'Engine', value: engine},
          ...(fallback ? [{label: 'Engine selection', value: fallback}] : []),
          ...(dataset.summary ?? []).filter(item => item.label !== 'Engine')
        ]
      };
    } finally {
      lease?.release();
    }
  })();
  return waitForToolResult(pending, signal);
}
