// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {executeTool} from './execution';
import {cpuEngines} from './cpu';
import {gpuEngines} from './gpu';
import {vectorTools} from './vector';
import {pointTools} from './points';
import {statisticsTools} from './statistics';
import {networkTools} from './network';
import {rasterTools} from './raster';
import {motionTools} from './motion';
import {loadToolForRun, withEngineSupportMessage, withPrimaryLayer} from './parameters';
import type {ProcessingTool} from './types';

function withEngines(native: ProcessingTool): ProcessingTool {
  // Related catalog exports on CPU tools describe discovery links, not executed GPU code.
  const implementation = {
    run: native.run,
    contributors: native.engine === 'WebGPU' ? native.contributors : undefined
  };
  const engines = {
    CPU: native.engine === 'CPU' ? implementation : cpuEngines[native.id],
    WebGPU: native.engine === 'WebGPU' ? implementation : gpuEngines[native.id]
  };
  const engine = engines.WebGPU ? 'WebGPU' : 'CPU';
  const tool: ProcessingTool = {
    ...native,
    engine,
    engines,
    async run(input) {
      const loaded = await loadToolForRun(tool, input);
      return executeTool(withEngineSupportMessage(loaded, input.engine), withPrimaryLayer(input));
    }
  };
  return tool;
}

export const nativeProcessingTools: readonly ProcessingTool[] = [
  ...vectorTools,
  ...pointTools,
  ...statisticsTools,
  ...rasterTools,
  ...networkTools,
  ...motionTools
];

export const processingTools: readonly ProcessingTool[] = nativeProcessingTools.map(withEngines);
