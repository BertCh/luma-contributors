// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import {usePipeline, type PipelineOptions} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import type {ProcessingTool, ToolInput, ToolValues} from './processing/types';
import {runResidentTool, type ResidentToolResult} from './resident-result';

type Setup = {tool: ProcessingTool; input: ToolInput; deviceSignal?: AbortSignal};

/** The shared session owns the column. Consumers can retain it beyond their subscription. */
export type ResidentToolSnapshot = Omit<ResidentToolResult, 'destroy'> & {computeTime: number};

const residentTools = definePipeline<Setup, ToolValues, ResidentToolSnapshot>({
  setupKey: ({tool, input, deviceSignal}) => [
    tool,
    input.layer,
    input.kind,
    input.rows,
    deviceSignal,
    ...input.layers
  ],
  inputKey: values =>
    Object.keys(values)
      .sort()
      .flatMap(key => [key, values[key]]),
  create(device, {tool, input, deviceSignal}) {
    const controller = new AbortController();
    let current: ResidentToolResult | undefined;
    return {
      async run(values) {
        current?.destroy();
        current = undefined;
        const start = performance.now();
        current = await runResidentTool(
          tool,
          {
            ...input,
            values,
            device,
            engine: 'WebGPU',
            signal: controller.signal
          },
          deviceSignal
        );
        const {
          name,
          field,
          count,
          overlay,
          values: buffer,
          readRows,
          materialize,
          retain,
          isCurrent
        } = current;
        return {
          name,
          field,
          count,
          overlay,
          device,
          values: buffer,
          readRows,
          materialize,
          retain,
          isCurrent,
          computeTime: performance.now() - start
        };
      },
      destroy() {
        controller.abort();
        current?.destroy();
      }
    };
  }
});

/** Share the GPU column between views under one Analysis provider, without materializing features. */
export function useResidentTool(
  tool: ProcessingTool,
  input: ToolInput,
  values: ToolValues,
  options?: PipelineOptions,
  deviceSignal?: AbortSignal
) {
  return usePipeline(residentTools, {tool, input, deviceSignal}, values, options);
}
