// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GUIDE_PREDICTION, PACKED_PLANAR_GUIDE} from './guided-filter-kernels';
import {
  createGuidedCoefficients,
  createGuidedSignalScale,
  getSkyCompletenessNodes,
  GUIDED_SIGNAL_SCALE,
  MAXIMUM_SKY_REDUCTION_NODES
} from './guided-filter-nodes';
import {resolveGuidedFilterParameters} from './guided-filter-parameters';
import {
  checkSkyView,
  resolveSkyBand,
  resolveSkyCompleteStatus,
  resolveSkyRasterGrid,
  SKY_RASTER_WORKGROUP_SIZE,
  validateSkyRasterDevice,
  validateSkyScratch,
  type SkyRasterGrid
} from './sky-raster-validation';

export type GPURasterGuidedFilterOutput = {
  /** One unbounded regression prediction per cell. Missing cells receive NaN. */
  values: GraphDataView<'float32'>;
  /** One at finite predictions for valid source and guide cells, zero elsewhere. */
  validity: GraphDataView<'uint32'>;
  /** Complete certifies that all grid cells have a valid prediction. */
  status?: GPUCompletenessStatusPort;
};

export type GPURasterGuidedFilterProps = {
  id?: string;
  device: Device;
  /** Source and guide share this row-major grid and retain its affine. */
  grid: SkyRasterGrid;
  source: GPURasterBufferBand<'float32'>;
  /** One guide band or three RGB bands, all normalized to [0, 1]. */
  guide:
    | GPURasterBufferBand<'float32'>
    | readonly [
        GPURasterBufferBand<'float32'>,
        GPURasterBufferBand<'float32'>,
        GPURasterBufferBand<'float32'>
      ];
  /** Clipped window radius in grid cells. Defaults to min(4, max(width, height) - 1). */
  radius?: number;
  /** Static regularization, default 1e-3. */
  epsilon?: number;
  /** Alternative to epsilon. One float32 from getGPURasterGuidedFilterParameterValues. */
  parameters?: GraphDataView<'float32'>;
  output: GPURasterGuidedFilterOutput;
};

/**
 * He–Sun–Tang guided filter with clipped windows and local colour regression. A scalar guide
 * uses two constant auxiliary channels, preserving scalar epsilon.
 * Invalid samples are excluded from moment fitting and invalid center cells remain missing.
 *
 * Compile-time: device, grid shape, radius, static epsilon and view topology.
 * Per-frame: source, guide, validity and optional packed epsilon.
 */
export class GPURasterGuidedFilter implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof resolveGuidedFilter>;

  constructor(props: GPURasterGuidedFilterProps) {
    this.plan = resolveGuidedFilter(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, device, pixelCount, guides, source, parameters, complete, output, inputs, outputs} =
      this.plan;
    validateRequirement(id, graph.device === device, 'device must match the target graph device');
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    const {parameters: epsilon, nodes} = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-parameters`,
      parameters ?? Float32Array.of(this.plan.filter.epsilon)
    );
    const guide = createTransientView(graph, `${id}-guide`, 'float32', 4 * pixelCount);
    const bindings = guides.flatMap((band, channel) => [
      getWGSLKernelBinding(`guideChannel${channel}`, band.values),
      ...(band.validity ? [getWGSLKernelBinding(`guideValidity${channel}`, band.validity)] : [])
    ]);
    const colour = guides.map(
      (_, channel) => `guideChannel${channel}[guideChannel${channel}Offset + index]`
    );
    const valid = guides.flatMap((band, channel) => [
      `isFiniteValue(${colour[channel]}) && ${colour[channel]} >= 0.0 && ${colour[channel]} <= 1.0`,
      ...(band.validity
        ? [`guideValidity${channel}[guideValidity${channel}Offset + index] != 0u`]
        : [])
    ]);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-pack-guide`,
        operation: id,
        invocationCount: pixelCount,
        workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
        bindings: [...bindings, getWGSLKernelBinding('guide', guide, 'read_write')],
        declarations: 'override PIXEL_COUNT: u32;' + IS_FINITE_VALUE_WGSL,
        constants: {PIXEL_COUNT: pixelCount},
        body: `
let valid = ${valid.join(' && ')};
guide[guideOffset + index] = select(0.0, ${colour[0]}, valid);
guide[guideOffset + PIXEL_COUNT + index] = select(0.0, ${colour[1] ?? '0.5'}, valid);
guide[guideOffset + 2u * PIXEL_COUNT + index] = select(0.0, ${colour[2] ?? '0.5'}, valid);
guide[guideOffset + 3u * PIXEL_COUNT + index] = f32(valid);
`
      })
    );
    const signalScale = this.plan.filter.rangePasses.length
      ? createGuidedSignalScale(graph, id, pixelCount, guide, source.values, source.validity, nodes)
      : undefined;
    const {nodes: coefficientNodes, coefficients} = createGuidedCoefficients(
      graph,
      id,
      this.plan.filter,
      guide,
      source.values,
      epsilon,
      source.validity,
      signalScale
    );
    nodes.push(
      ...coefficientNodes,
      createWGSLKernelNode(graph, {
        id: `${id}-evaluate`,
        operation: id,
        invocationCount: pixelCount,
        workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('guide', guide),
          getWGSLKernelBinding('coefficients', coefficients),
          getWGSLKernelBinding('source', source.values),
          ...(signalScale ? [getWGSLKernelBinding('signalScale', signalScale)] : []),
          ...(source.validity ? [getWGSLKernelBinding('sourceValidity', source.validity)] : []),
          getWGSLKernelBinding('values', output.values, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write')
        ],
        declarations:
          'override PIXEL_COUNT: u32;' +
          PACKED_PLANAR_GUIDE +
          GUIDE_PREDICTION +
          IS_FINITE_VALUE_WGSL +
          GET_NAN_WGSL,
        constants: {PIXEL_COUNT: pixelCount},
        body: `
let value = predict(index, PIXEL_COUNT)${
          signalScale
            ? ` * select(1.0, f32(${GUIDED_SIGNAL_SCALE}), signalScale[signalScaleOffset] != 0u)`
            : ''
        };
let valid = guide[guideOffset + 3u * PIXEL_COUNT + index] != 0.0 &&
  isFiniteValue(source[sourceOffset + index]) && isFiniteValue(value)
  ${source.validity ? '&& sourceValidity[sourceValidityOffset + index] != 0u' : ''};
values[valuesOffset + index] = select(getNaN(), value, valid);
validity[validityOffset + index] = u32(valid);
`
      }),
      ...getSkyCompletenessNodes(graph, id, output.validity, pixelCount, complete)
    );
    return nodes;
  }
}

function resolveGuidedFilter(props: GPURasterGuidedFilterProps) {
  const {
    id = 'raster-guided-filter',
    device,
    grid,
    source,
    guide,
    radius,
    epsilon,
    parameters,
    output
  } = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'source',
    'guide',
    'radius',
    'epsilon',
    'parameters',
    'output'
  ]);
  validateSkyRasterDevice(id, device, 0);
  const {width, height, pixelCount} = resolveSkyRasterGrid(id, 'grid', grid);
  validateSkyScratch(id, device, 'grid RGB and validity scratch', 4 * pixelCount);
  validateRequirement(
    id,
    !Array.isArray(guide) || guide.length === 3,
    'guide must supply one scalar band or exactly three RGB bands'
  );
  const guideBands: GPURasterBufferBand<'float32'>[] = Array.isArray(guide)
    ? [...guide]
    : [guide as GPURasterBufferBand<'float32'>];
  const guides = guideBands.map((band, channel) =>
    resolveSkyBand(id, device, guidesName(guideBands.length, channel), band, 'float32', pixelCount)
  );
  const signal = resolveSkyBand(id, device, 'source', source, 'float32', pixelCount);
  validateRequirement(
    id,
    parameters === undefined || epsilon === undefined,
    'parameters and epsilon are mutually exclusive'
  );
  if (parameters !== undefined) checkSkyView(id, device, 'parameters', parameters, 'float32', 1);
  const filter = resolveGuidedFilterParameters(
    id,
    device,
    {width, height},
    radius ?? Math.min(4, Math.max(width, height) - 1),
    epsilon ?? 1e-3
  );
  const tracksScale = filter.rangePasses.length > 0;
  const bindingCount = Math.max(
    5 + Number(Boolean(signal.validity)) + Number(tracksScale),
    1 + guides.reduce((count, band) => count + 1 + Number(Boolean(band.validity)), 0)
  );
  validateSkyRasterDevice(id, device, bindingCount);
  validateRequirement(id, Boolean(output), 'output must supply values and validity views');
  const {values, validity, status} = captureConstructionFields(output, [
    'values',
    'validity',
    'status'
  ]);
  checkSkyView(id, device, 'output.values', values, 'float32', pixelCount);
  checkSkyView(id, device, 'output.validity', validity, 'uint32', pixelCount);
  const complete = resolveSkyCompleteStatus(id, device, status);
  const outputs = {
    'output.values': values,
    'output.validity': validity,
    'output.status.complete': complete
  };
  const inputs: Record<string, GraphDataView | undefined> = {
    'source.storage.values': signal.values,
    'source.validity': signal.validity,
    parameters,
    ...Object.fromEntries(
      guides.flatMap((band, channel) => {
        const name = guidesName(guides.length, channel);
        return [
          [`${name}.storage.values`, band.values],
          [`${name}.validity`, band.validity]
        ];
      })
    )
  };
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const estimatedCommandNodeCount =
    filter.commandNodeCount +
    (tracksScale ? 1 + MAXIMUM_SKY_REDUCTION_NODES : 0) +
    2 +
    Number(!parameters) +
    (complete ? MAXIMUM_SKY_REDUCTION_NODES + 1 : 0);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    device,
    pixelCount,
    guides,
    filter,
    source: signal,
    parameters,
    output: {values, validity},
    complete,
    inputs,
    outputs,
    estimatedCommandNodeCount
  };
}

function guidesName(count: number, channel: number): string {
  return count === 1 ? 'guide' : `guide[${channel}]`;
}
