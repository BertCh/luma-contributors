// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {projectWorkerInput} from './cpu/worker-input';
import {executeTool} from './execution';
import type {ProcessingTool, ToolEngine, ToolRun} from './types';
import type {MapDataset} from '../session';
import {loadToolForRun, withEngineSupportMessage, withPrimaryLayer} from './parameters';
import {processingTools} from './tools';

export {processingTools};
export {getToolDefaults, getToolIssue} from './parameters';

function runWorker(tool: ProcessingTool, run: ToolRun) {
  const input = projectWorkerInput(tool, run);
  run.signal.throwIfAborted();
  return new Promise<MapDataset>((resolve, reject) => {
    const worker = new Worker(new URL('./runner.worker.ts', import.meta.url), {type: 'module'});
    function finish() {
      worker.terminate();
      run.signal.removeEventListener('abort', cancel);
    }
    function cancel() {
      finish();
      reject(run.signal.reason);
    }
    run.signal.addEventListener('abort', cancel, {once: true});
    worker.onmessage = ({data}) => {
      if (data.type === 'progress') {
        run.progress?.(data.fraction, data.message);
        return;
      }
      finish();
      if (data.type === 'error') reject(new Error(data.message));
      else resolve(data.dataset);
    };
    worker.onerror = event => {
      finish();
      reject(new Error(event.message || 'Unable to start the analysis worker.'));
    };
    worker.onmessageerror = () => {
      finish();
      reject(new Error('Could not read the analysis result.'));
    };
    try {
      worker.postMessage({id: tool.id, input});
    } catch (error) {
      finish();
      reject(error);
    }
  });
}

export function getResultEngine(dataset?: MapDataset): ToolEngine | undefined {
  const value = dataset?.summary?.find(item => item.label === 'Engine')?.value;
  return value === 'CPU' || value === 'WebGPU' ? value : undefined;
}

export async function runTool(tool: ProcessingTool, run: ToolRun): Promise<MapDataset> {
  const worker =
    typeof Worker !== 'undefined' && typeof window !== 'undefined' && processingTools.includes(tool)
      ? runWorker
      : undefined;
  const engine = run.engine ?? tool.engine;
  const loaded =
    tool.engines?.[engine]?.load && !(engine === 'CPU' && worker)
      ? await loadToolForRun(tool, run)
      : tool;
  return executeTool(withEngineSupportMessage(loaded, run.engine), withPrimaryLayer(run), worker);
}
