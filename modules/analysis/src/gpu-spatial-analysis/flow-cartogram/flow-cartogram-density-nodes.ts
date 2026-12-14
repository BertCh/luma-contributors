// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getRasterBufferBandNodes} from '../../raster-analysis/raster-band-utils';
import {GPUPolygonRasterization} from '../../raster-analysis/polygon-rasterization/gpu-polygon-rasterization';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {FLOW_VALUE_RANGE_WGSL} from './flow-cartogram-kernels';

type FlowGeometryViews = {
  positions: GraphDataView<'float32x2'>;
  featureOffsets: GraphDataView<'uint32'>;
  polygonOffsets: GraphDataView<'uint32'>;
  ringOffsets: GraphDataView<'uint32'>;
};

export function createPolygonDensityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    grid: GPURasterMetadata;
    geometry: FlowGeometryViews;
    areas: GraphDataView<'float32'>;
    weights: GraphDataView<'float32'>;
    totals: GraphDataView<'float32'>;
    crossingCapacity: number;
    density: GraphDataView<'float32'>;
    rasterOverflow: GraphDataView<'uint32'>;
    unresolvedCount: GraphDataView<'uint32'>;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    grid,
    geometry,
    crossingCapacity,
    areas,
    weights,
    totals,
    density,
    rasterOverflow,
    unresolvedCount
  } = props;
  const extent = createTransientView(graph, `${id}-raster-extent`, 'float32', 4);
  const zones = createTransientView(graph, `${id}-zones`, 'uint32', density.length);
  const represented = createTransientView(graph, `${id}-represented`, 'uint32', weights.length);
  const unresolved = createTransientView(
    graph,
    `${id}-unresolved-features`,
    'uint32',
    weights.length
  );
  // The positions have already been converted to local cell coordinates, with local Y
  // increasing in stored row order even on a world grid whose rows run southwards.
  const rasterizer = new GPUPolygonRasterization({
    id: `${id}-rasterize`,
    grid: {
      width: grid.width,
      height: grid.height,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    },
    parameters: extent,
    ...geometry,
    crossingCapacity,
    output: {zones, status: {overflow: rasterOverflow}}
  });
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-raster-extent`,
      operation: 'GPUFlowCartogram',
      invocationCount: 1,
      bindings: [getWGSLKernelBinding('extent', extent, 'read_write')],
      body: `extent[extentOffset] = 0.0;
extent[extentOffset + 1u] = 0.0;
extent[extentOffset + 2u] = 1.0;
extent[extentOffset + 3u] = 1.0;`
    }),
    ...rasterizer.getCommandNodes(graph),
    createFillNode(graph, {
      id: `${id}-reset-represented`,
      operation: 'GPUFlowCartogram',
      view: represented,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-polygon-density`,
      operation: 'GPUFlowCartogram',
      invocationCount: density.length,
      bindings: [
        getWGSLKernelBinding('zones', zones),
        getWGSLKernelBinding('areas', areas),
        getWGSLKernelBinding('weights', weights),
        getWGSLKernelBinding('totals', totals),
        getWGSLKernelBinding('density', density, 'read_write'),
        getWGSLKernelBinding('represented', represented, 'atomic')
      ],
      body: `let feature = zones[zonesOffset + index];
let totalArea = totals[totalsOffset + 2u];
let totalWeight = totals[totalsOffset + 1u];
var value = 1.0;
if (feature < ${weights.length}u && totalArea > 0.0 && totalWeight > 0.0) {
  let area = areas[areasOffset + feature];
  let weight = weights[weightsOffset + feature];
  if (area > 0.0 && weight > 0.0) {
    value = (weight / totalWeight) / (area / totalArea);
    atomicOr(&represented[representedOffset + feature], 1u);
  }
}
density[densityOffset + index] = value;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-check-represented`,
      operation: 'GPUFlowCartogram',
      invocationCount: weights.length,
      bindings: [
        getWGSLKernelBinding('represented', represented),
        getWGSLKernelBinding('weights', weights),
        getWGSLKernelBinding('unresolved', unresolved, 'read_write'),
        getWGSLKernelBinding('rasterOverflow', rasterOverflow)
      ],
      body: `let missing = represented[representedOffset + index] == 0u && weights[weightsOffset + index] > 0.0;
unresolved[unresolvedOffset + index] = u32(missing && rasterOverflow[rasterOverflowOffset] == 0u);`
    }),
    ...new GPUReduction({
      id: `${id}-count-unresolved`,
      operation: 'sum',
      input: unresolved,
      output: unresolvedCount
    }).getCommandNodes(graph)
  ];
}

export function createRasterDensityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    grid: GPURasterMetadata;
    band: GPURasterBufferBand<'float32'>;
    density: GraphDataView<'float32'>;
    rasterOverflow: GraphDataView<'uint32'>;
    densityInvalid: GraphDataView<'uint32'>;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {id, grid, band, density, rasterOverflow, densityInvalid} = props;
  const source = getRasterBufferBandNodes(graph, `${id}-canonical`, band, grid, true);
  const validity = source.band.validity!;
  const usable = createTransientView(graph, `${id}-usable-density`, 'float32', density.length);
  const rejected = createTransientView(graph, `${id}-rejected-density`, 'uint32', density.length);
  const sampleSum = createTransientView(graph, `${id}-density-sum`, 'float32', 1);
  const sampleCount = createTransientView(graph, `${id}-density-count`, 'uint32', 1);
  const rejectedCount = createTransientView(graph, `${id}-density-rejected-count`, 'uint32', 1);
  return [
    ...source.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-usable-density`,
      operation: 'GPUFlowCartogram',
      invocationCount: density.length,
      bindings: [
        getWGSLKernelBinding('bandValues', source.band.storage.values),
        getWGSLKernelBinding('bandValidity', validity),
        getWGSLKernelBinding('usable', usable, 'read_write'),
        getWGSLKernelBinding('rejected', rejected, 'read_write')
      ],
      declarations: `${FLOW_VALUE_RANGE_WGSL}\n${IS_FINITE_VALUE_WGSL}`,
      body: `let value = bandValues[bandValuesOffset + index];
let present = bandValidity[bandValidityOffset + index] != 0u;
let usableValue = isFiniteValue(value) &&
  (value == 0.0 || (value >= MINIMUM_POSITIVE_VALUE && value <= MAXIMUM_VALUE));
usable[usableOffset + index] = select(0.0, value, present && usableValue);
rejected[rejectedOffset + index] = u32(present && !usableValue);`
    }),
    ...new GPUReduction({
      id: `${id}-sum-density`,
      input: usable,
      output: sampleSum,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-count-density`,
      input: validity,
      output: sampleCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-count-rejected-density`,
      input: rejected,
      output: rejectedCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-normalize-density`,
      operation: 'GPUFlowCartogram',
      invocationCount: density.length,
      bindings: [
        getWGSLKernelBinding('usable', usable),
        getWGSLKernelBinding('bandValidity', validity),
        getWGSLKernelBinding('sampleSum', sampleSum),
        getWGSLKernelBinding('sampleCount', sampleCount),
        getWGSLKernelBinding('rejectedCount', rejectedCount),
        getWGSLKernelBinding('density', density, 'read_write'),
        getWGSLKernelBinding('densityInvalid', densityInvalid, 'read_write')
      ],
      body: `let sum = sampleSum[sampleSumOffset];
let count = sampleCount[sampleCountOffset];
let valid = sum > 0.0 && count > 0u && rejectedCount[rejectedCountOffset] == 0u;
var value = 1.0;
if (valid && bandValidity[bandValidityOffset + index] != 0u) {
  value = usable[usableOffset + index] / (sum / f32(count));
}
density[densityOffset + index] = value;
if (index == 0u) { densityInvalid[densityInvalidOffset] = u32(!valid); }`
    }),
    createFillNode(graph, {
      id: `${id}-no-raster-overflow`,
      operation: 'GPUFlowCartogram',
      view: rasterOverflow,
      type: 'u32',
      value: '0u'
    })
  ];
}
