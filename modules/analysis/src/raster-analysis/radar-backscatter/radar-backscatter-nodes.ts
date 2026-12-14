// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GALILEO_RADAR_NORMALIZATION_WGSL,
  getBackscatterConversionWGSL,
  getLeeSpeckleDeclarationsWGSL,
  getRadarBandWGSL,
  LEE_SPECKLE_BODY_WGSL
} from './radar-backscatter-kernels';
import type {
  LeeSpeckleBorderMode,
  RadarBackscatterEncoding,
  RadarBandPlan
} from './radar-backscatter-parameters';

type RadarOperation =
  | {encoding: RadarBackscatterEncoding}
  | {galileo: {mean: number; fourDeviations: number}}
  | {radius: number; borderMode: LeeSpeckleBorderMode; parameters: GraphDataView<'float32'>};

export function createRadarBackscatterNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: RadarBandPlan,
  operation: RadarOperation
): GPUCommandNode<Parameters> {
  const {id, grid, input, inputComplete, output, pixelCount, views} = plan;
  validateGraphChunkBindingRanges(graph, id, views);
  const lee = 'parameters' in operation ? operation : undefined;
  const galileo = 'galileo' in operation ? operation.galileo : undefined;
  const hasNoDataValue = input.noDataValue !== undefined;
  const bandDeclarations = getRadarBandWGSL({
    hasValidity: Boolean(input.validity),
    hasNoDataValue,
    allowSignedOutput: Boolean(galileo)
  });
  const operationBody =
    'encoding' in operation
      ? getBackscatterConversionWGSL(operation.encoding)
      : galileo
        ? GALILEO_RADAR_NORMALIZATION_WGSL
        : LEE_SPECKLE_BODY_WGSL;
  return createWGSLKernelNode(graph, {
    id: `${id}-compute`,
    operation: lee
      ? 'GPURasterLeeSpeckleFilter'
      : galileo
        ? 'GPUGalileoRadarNormalize'
        : 'GPURasterBackscatter',
    invocationCount: pixelCount,
    constants: {
      ...(input.noDataValue === undefined ? {} : {NO_DATA_VALUE: input.noDataValue}),
      ...(lee ? {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height, WINDOW_RADIUS: lee.radius} : {}),
      ...(galileo
        ? {GALILEO_MEAN_DB: galileo.mean, GALILEO_FOUR_DEVIATIONS_DB: galileo.fourDeviations}
        : {})
    },
    bindings: [
      getWGSLKernelBinding('sourceValues', input.values),
      ...(input.validity ? [getWGSLKernelBinding('sourceValidity', input.validity)] : []),
      ...(inputComplete ? [getWGSLKernelBinding('sourceComplete', inputComplete)] : []),
      ...(lee ? [getWGSLKernelBinding('parameters', lee.parameters)] : []),
      getWGSLKernelBinding('resultValues', output.values, 'read_write'),
      getWGSLKernelBinding('resultValidity', output.validity, 'read_write'),
      getWGSLKernelBinding('isComplete', output.complete, 'read_write')
    ],
    declarations:
      bandDeclarations +
      (lee ? getLeeSpeckleDeclarationsWGSL(lee.borderMode) : '') +
      (galileo ? 'override GALILEO_MEAN_DB: f32; override GALILEO_FOUR_DEVIATIONS_DB: f32;' : ''),
    body: /* wgsl */ `
${lee ? 'let noiseVariance = parameters[parametersOffset];' : ''}
let usableInput = ${inputComplete ? 'sourceComplete[sourceCompleteOffset] == 1u' : 'true'};
let usableParameters = ${lee ? 'isPower(noiseVariance)' : 'true'};
let complete = usableInput && usableParameters;
if (index == 0u) { isComplete[isCompleteOffset] = u32(complete); }
if (!complete) {
  writeValue(index, getNaN());
  return;
}
${operationBody}
`
  });
}
