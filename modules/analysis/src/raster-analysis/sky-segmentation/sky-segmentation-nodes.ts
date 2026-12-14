// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUConvolution, GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {SkySegmentationPlan} from './gpu-image-sky-segmentation';
import {GUIDE_PREDICTION, PACKED_PLANAR_GUIDE} from './guided-filter-kernels';
import {createGuidedCoefficients, getSkyCompletenessNodes} from './guided-filter-nodes';
import {SKY_RASTER_WORKGROUP_SIZE} from './sky-raster-validation';
import {resizeSkyPlanes} from './sky-resize';
import {
  NORMALIZE_SKY_RGB,
  SKY_CROSSING_CANDIDATES,
  SKY_PIXEL_PUBLICATION,
  SKY_REFINE_BAND,
  SKYLINE_PUBLICATION,
  UNPACK_SKY_GUIDE
} from './sky-segmentation-kernels';
import {createSkyNetworkNodes} from './u2netp-nodes';

export function createSkySegmentationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SkySegmentationPlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, imageGrid, modelGrid, source, output, complete} = plan;
  const {width, height, pixelCount} = imageGrid;
  const {parameters, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    plan.parameters ?? Float32Array.of(plan.filter.epsilon)
  );
  const kernel = (
    name: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'workgroupSize'>
  ) =>
    nodes.push(
      createWGSLKernelNode(graph, {
        ...props,
        id: `${id}-${name}`,
        operation: id,
        workgroupSize: SKY_RASTER_WORKGROUP_SIZE
      })
    );
  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');

  const guide = floats('guide', 4 * pixelCount);
  kernel('unpack-image', {
    invocationCount: pixelCount,
    declarations: 'override PIXEL_COUNT: u32;',
    constants: {PIXEL_COUNT: pixelCount},
    bindings: [read('image', source.values), write('guide', guide)],
    body: UNPACK_SKY_GUIDE
  });
  const modelGuide = resizeSkyPlanes(graph, id, 'model-guide', plan.resize.guide, guide, nodes);
  const normalized = floats('model-input', 3 * modelGrid.pixelCount);
  kernel('normalize-model-input', {
    invocationCount: modelGrid.pixelCount,
    declarations: 'override PIXEL_COUNT: u32;' + PACKED_PLANAR_GUIDE,
    constants: {PIXEL_COUNT: modelGrid.pixelCount},
    bindings: [read('guide', modelGuide), write('normalizedRGB', normalized)],
    body: NORMALIZE_SKY_RGB
  });
  const network = createSkyNetworkNodes(graph, id, plan.network, normalized);
  nodes.push(...network.nodes);
  const refinement = createGuidedCoefficients(
    graph,
    `${id}-guided`,
    plan.filter,
    modelGuide,
    network.probability,
    parameters
  );
  nodes.push(...refinement.nodes);

  const band = floats('refinement-band', modelGrid.pixelCount);
  const dimensions = 'override WIDTH: u32; override HEIGHT: u32;';
  const modelDimensions = {WIDTH: modelGrid.width, HEIGHT: modelGrid.height};
  kernel('refinement-band', {
    invocationCount: band.length,
    declarations: dimensions,
    constants: modelDimensions,
    bindings: [read('probability', network.probability), write('band', band)],
    body: SKY_REFINE_BAND
  });
  const bandKernel = floats('band-taps', 9);
  const bandSums = floats('band-sums', band.length);
  const bandAverage = floats('band-average', band.length);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-fill-band-taps`,
      operation: id,
      view: bandKernel,
      type: 'f32',
      value: '1.0'
    })
  );
  nodes.push(
    ...new GPUConvolution({
      id: `${id}-smooth-band`,
      input: band,
      output: bandSums,
      kernel: bandKernel,
      width: modelGrid.width,
      height: modelGrid.height,
      kernelWidth: 3,
      kernelHeight: 3,
      strategy: 'direct',
      boundary: 'zero'
    }).getCommandNodes(graph)
  );
  kernel('normalize-band', {
    invocationCount: band.length,
    declarations: dimensions,
    constants: modelDimensions,
    bindings: [read('band', bandSums), write('average', bandAverage)],
    body: `
let column = index % WIDTH;
let row = index / WIDTH;
let countAcross = 1u + u32(column > 0u) + u32(column + 1u < WIDTH);
let countDown = 1u + u32(row > 0u) + u32(row + 1u < HEIGHT);
average[averageOffset + index] = band[bandOffset + index] / f32(countAcross * countDown);
`
  });

  const imageProbability = resizeSkyPlanes(
    graph,
    id,
    'resize-probability',
    plan.resize.probability,
    network.probability,
    nodes
  );
  const imageCoefficients = resizeSkyPlanes(
    graph,
    id,
    'resize-coefficients',
    plan.resize.coefficients,
    refinement.coefficients,
    nodes
  );
  const imageBand = resizeSkyPlanes(
    graph,
    id,
    'resize-band',
    plan.resize.probability,
    bandAverage,
    nodes
  );
  const minimumValidity = source.validity && words('minimum-image-validity', 1);
  if (source.validity && minimumValidity) {
    const validity = graph.createDataView(source.validity.buffer, {
      format: 'uint32',
      length: pixelCount,
      byteOffset: source.validity.byteOffset
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-reduce-image-validity`,
        input: validity,
        output: minimumValidity,
        operation: 'min'
      }).getCommandNodes(graph)
    );
  }
  const inputValidityBindings = minimumValidity ? [read('minimumValidity', minimumValidity)] : [];
  const inputValidity = `fn imageIsValid() -> bool {
  return ${minimumValidity ? 'minimumValidity[minimumValidityOffset] != 0u' : 'true'};
}`;
  kernel('publish-pixels', {
    invocationCount: pixelCount,
    declarations:
      'override PIXEL_COUNT: u32;' +
      PACKED_PLANAR_GUIDE +
      GUIDE_PREDICTION +
      IS_FINITE_VALUE_WGSL +
      GET_NAN_WGSL +
      inputValidity,
    constants: {PIXEL_COUNT: pixelCount},
    bindings: [
      read('probability', imageProbability),
      read('guide', guide),
      read('coefficients', imageCoefficients),
      read('band', imageBand),
      ...inputValidityBindings,
      write('refined', output.skyProbability),
      write('validity', output.validity),
      write('mask', output.skyMask)
    ],
    body: SKY_PIXEL_PUBLICATION
  });
  if (output.rawSkyProbability) {
    kernel('publish-raw', {
      invocationCount: pixelCount,
      declarations: inputValidity + IS_FINITE_VALUE_WGSL + GET_NAN_WGSL,
      bindings: [
        read('probability', imageProbability),
        ...inputValidityBindings,
        write('raw', output.rawSkyProbability)
      ],
      body: `
let value = probability[probabilityOffset + index];
raw[rawOffset + index] = select(getNaN(), value, imageIsValid() && isFiniteValue(value));
`
    });
  }

  const candidates = words('crossing-candidates', pixelCount);
  const segmentOffsets = words('column-offsets', width + 1);
  const firstRows = words('first-crossing-rows', width);
  kernel('crossing-candidates', {
    invocationCount: pixelCount,
    declarations: dimensions + IS_FINITE_VALUE_WGSL,
    constants: {WIDTH: width, HEIGHT: height},
    bindings: [read('refined', output.skyProbability), write('candidates', candidates)],
    body: SKY_CROSSING_CANDIDATES
  });
  kernel('column-offsets', {
    invocationCount: width + 1,
    declarations: 'override HEIGHT: u32;',
    constants: {HEIGHT: height},
    bindings: [write('offsets', segmentOffsets)],
    body: 'offsets[offsetsOffset + index] = index * HEIGHT;'
  });
  nodes.push(
    ...new GPUSegmentedReduction({
      id: `${id}-first-crossing-per-column`,
      input: candidates,
      segmentOffsets,
      output: firstRows,
      operation: 'min'
    }).getCommandNodes(graph)
  );
  kernel('publish-skyline', {
    invocationCount: width,
    declarations: 'override WIDTH: u32;' + GET_NAN_WGSL,
    constants: {WIDTH: width},
    bindings: [
      read('rows', firstRows),
      read('refined', output.skyProbability),
      write('skyline', output.skylineRow),
      write('skylineValidity', output.skylineValidity)
    ],
    body: SKYLINE_PUBLICATION
  });
  nodes.push(...getSkyCompletenessNodes(graph, id, output.validity, pixelCount, complete));
  return nodes;
}
