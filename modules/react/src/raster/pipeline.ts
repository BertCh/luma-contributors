// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  makeGPURasterBand,
  GPURasterArithmetic,
  getGPURasterArithmeticParameterValues,
  GPU_RASTER_ARITHMETIC_PARAMETER_LENGTH,
  GPURasterConditional,
  getGPURasterConditionalParameterValues,
  GPU_RASTER_CONDITIONAL_PARAMETER_LENGTH,
  GPURasterRankFilter,
  GPURasterCellStatistics,
  getGPURasterCellStatisticsParameterValues,
  GPU_RASTER_CELL_STATISTICS_PARAMETER_LENGTH,
  GPUWeightedOverlay,
  getGPUWeightedOverlayParameterLength,
  getGPUWeightedOverlayParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {defineCommandPipeline, type CommandPipelineResult} from '../core/command-graph';
import {definePipeline} from '../core/pipeline';
import {validateBand} from '../terrain/terrain';
import {
  type RasterInput,
  type RasterRecipe,
  type RasterResult,
  type RasterSetup,
  type RasterStep,
  checkStage,
  getRasterSetup,
  rasterInputKey,
  rasterSetupKey
} from './recipe';

function pack(step: RasterStep, target: Float32Array) {
  switch (step.kind) {
    case 'arithmetic':
      return getGPURasterArithmeticParameterValues(step, target);
    case 'conditional':
      return getGPURasterConditionalParameterValues(step, target);
    case 'statistics':
      return getGPURasterCellStatisticsParameterValues(step, target);
    case 'overlay':
      return getGPUWeightedOverlayParameterValues(step, target, {hasTables: false});
    case 'rank':
      throw new Error('Rank filtering uses compile-time settings');
  }
}

type RasterBand = Pick<RasterResult, 'grid' | 'width' | 'height' | 'values'>;

const commands = defineCommandPipeline<RasterSetup, RasterInput, RasterBand>({
  id: 'raster-analysis',
  build({device, graph, own}, {grid, noDataValue, stages}) {
    const {width, height} = grid;
    validateBand(device, width, height);
    if (!stages.length) throw new Error('Raster analysis requires at least one step');
    const first = stages[0];
    const layerCount = 'layerCount' in first ? first.layerCount : 1;
    const cellCount = width * height;
    validateBand(device, width, height * layerCount);
    const byteLength = cellCount * Float32Array.BYTES_PER_ELEMENT;
    const values = own(
      device.createBuffer({
        id: 'raster-analysis-output',
        byteLength,
        usage: Buffer.STORAGE | Buffer.COPY_SRC
      })
    );
    const output = graph.createDataView(
      graph.importBuffer(
        {
          id: values.id,
          byteLength,
          usage: values.usage
        },
        values
      ),
      {format: 'float32', length: cellCount}
    );
    const controls = new Map<number, (step: RasterStep) => void>();
    function parameters(index: number, length: number) {
      const buffer = own(
        new GPUParameterBuffer(device, {
          id: `raster-settings-${index}`,
          format: 'float32',
          length
        })
      );
      const scratch = new Float32Array(length);
      const previous = new Float32Array(length);
      let initialized = false;
      controls.set(index, step => {
        const next = pack(step, scratch);
        if (!initialized || next.some((value, position) => !Object.is(previous[position], value))) {
          initialized = false;
          buffer.write(next);
          previous.set(next);
          initialized = true;
        }
      });
      return buffer.importToGraph(graph);
    }
    function source(id: string, length = cellCount) {
      return graph.createDataView(
        graph.importBuffer({
          id,
          byteLength: length * Float32Array.BYTES_PER_ELEMENT,
          usage: Buffer.STORAGE
        }),
        {format: 'float32', length}
      );
    }

    let current = source('raster-source', cellCount * layerCount);
    for (const [index, stage] of stages.entries()) {
      if (index && 'layerCount' in stage) {
        throw new Error('Raster statistics and overlay require a stack as the first step');
      }
      const id = `raster-step-${index}`;
      const target =
        index === stages.length - 1
          ? output
          : createTransientView(graph, `${id}-values`, 'float32', cellCount);
      // A computed zero must not acquire the input's finite nodata sentinel.
      const sentinel = index === 0 ? noDataValue : undefined;
      const common = {id, cellCount, grid, noDataValue: sentinel};
      switch (stage.kind) {
        case 'arithmetic': {
          const operand = stage.hasOperand ? source(`raster-operand-${index}`) : undefined;
          graph.add(
            new GPURasterArithmetic({
              ...common,
              a: current,
              b:
                operand && index > 0 && noDataValue !== undefined
                  ? makeGPURasterBand(operand, grid, {noDataValue})
                  : operand,
              parameters: parameters(index, GPU_RASTER_ARITHMETIC_PARAMETER_LENGTH),
              output: {values: target}
            })
          );
          break;
        }
        case 'conditional':
          graph.add(
            new GPURasterConditional({
              ...common,
              conditionValues: current,
              parameters: parameters(index, GPU_RASTER_CONDITIONAL_PARAMETER_LENGTH),
              output: {values: target}
            })
          );
          break;
        case 'rank':
          graph.add(
            new GPURasterRankFilter({
              id,
              grid,
              input: makeGPURasterBand(current, grid, {noDataValue: sentinel}),
              radius: stage.radius,
              quantile: stage.quantile,
              borderMode: stage.borderMode,
              noDataPolicy: stage.noDataPolicy,
              output: {
                values: target,
                validity: createTransientView(graph, `${id}-validity`, 'uint32', cellCount)
              }
            })
          );
          break;
        case 'statistics':
          graph.add(
            new GPURasterCellStatistics({
              ...common,
              layerCount,
              stack: current,
              parameters: parameters(index, GPU_RASTER_CELL_STATISTICS_PARAMETER_LENGTH),
              // Each selectable metric is a float32 output. Select exactly the requested one.
              output: {
                minimum: {minimum: target},
                maximum: {maximum: target},
                range: {range: target},
                sum: {sum: target},
                mean: {mean: target},
                standardDeviation: {standardDeviation: target},
                majority: {majority: target},
                minority: {minority: target}
              }[stage.statistic]
            })
          );
          break;
        case 'overlay':
          graph.add(
            new GPUWeightedOverlay({
              ...common,
              layerCount,
              stack: current,
              parameters: parameters(index, getGPUWeightedOverlayParameterLength(layerCount)),
              output: {score: target}
            })
          );
          break;
      }
      current = target;
    }
    function validateInput(buffer: Buffer, layers: number) {
      if (!buffer || ArrayBuffer.isView(buffer)) {
        throw new Error('Raster inputs must be resident WebGPU buffers');
      }
      validateBand(device, width, height * layers, buffer);
      if (buffer.handle === values.handle) throw new Error('Raster input cannot alias the output');
    }
    return {
      outputs: {values, grid, width, height},
      bind(input) {
        if (input.steps.length !== stages.length) throw new Error('Raster step count changed');
        validateInput(input.values, layerCount);
        const buffers: Record<string, Buffer> = {'raster-source': input.values};
        for (const [index, step] of input.steps.entries()) {
          checkStage(stages[index], step);
          if (step.kind === 'arithmetic' && step.operand) {
            validateInput(step.operand, 1);
            buffers[`raster-operand-${index}`] = step.operand;
          }
          controls.get(index)?.(step);
        }
        return {parameters: undefined, buffers};
      }
    };
  }
});

async function compile(device: Device, setup: RasterSetup) {
  const session = await commands.create(device, setup);
  function result({
    outputs,
    revision,
    isCurrent,
    retain
  }: CommandPipelineResult<RasterBand>): RasterResult {
    return {...outputs, revision, isCurrent, retain};
  }
  return {
    run(input: RasterInput) {
      return result(session.run(input));
    },
    encode(encoder: CommandEncoder, input: RasterInput) {
      return result(session.encode(encoder, input));
    },
    destroy: session.destroy
  };
}

/** Compile a recipe once. Rebind values and per-frame controls through run or encode. */
export function createRasterAnalysisSession(device: Device, recipe: RasterRecipe) {
  return compile(device, getRasterSetup(recipe));
}

export const rasterAnalysisPipeline = definePipeline<RasterSetup, RasterInput, RasterResult>({
  create: compile,
  setupKey: rasterSetupKey,
  inputKey: rasterInputKey
});
