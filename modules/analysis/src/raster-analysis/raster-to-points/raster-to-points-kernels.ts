// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBand, GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import {
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {validateRasterAlgebraInputBindings} from '../raster-algebra/raster-algebra-input';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import type {GPURasterToPointsProps} from './gpu-raster-to-points';

const OPERATION = 'GPURasterToPoints';
// The installed raster canonicalization kernels use fixed 8 by 8 workgroups.
const BAND_WORKGROUP_SIDE = 8;
// Published portable GPUScan uses 256 invocations in one dimension.
const SCAN_WORKGROUP_SIZE = 256;
// The unsegmented portable scan uses one shared uint32 word per lane.
const SCAN_WORKGROUP_BYTES = SCAN_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT;
// These passes dominate the binding needs of canonicalization (at most four) and scan (three).
const SCATTER_STORAGE_BINDINGS = 7;
const STATUS_STORAGE_BINDINGS = 5;

/** Declares a stable rank per valid cell, guarded scatter and exact cardinality. @internal */
export function getRasterToPointsCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterToPointsProps>,
  cellCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {grid, values, parameters, output} = props;
  const capacity = output.ids.length;
  const {count, requiredCount, overflow} = output.status;
  const scatterViews = [parameters, output.ids, output.positions, output.values];
  validateGraphViewsBelongToGraph(id, graph, scatterViews);
  validateRasterAlgebraInputBindings(graph, id, [values], grid);
  validateRasterStorageBindings(
    graph,
    id,
    [count, requiredCount, overflow, ...(capacity > 0 ? scatterViews : [])],
    {'cell ranks': cellCount * Uint32Array.BYTES_PER_ELEMENT}
  );
  const limits = graph.device.limits;
  validateMaximumCount(
    id,
    capacity > 0 ? 'scatter storage bindings' : 'status storage bindings',
    capacity > 0 ? SCATTER_STORAGE_BINDINGS : STATUS_STORAGE_BINDINGS,
    limits.maxStorageBuffersPerShaderStage
  );
  if (values.storage.kind === 'texture') {
    validateMaximumCount(
      id,
      'values sampled texture bindings',
      1,
      limits.maxSampledTexturesPerShaderStage
    );
  }
  validateRequirement(
    id,
    limits.maxComputeWorkgroupSizeX >= SCAN_WORKGROUP_SIZE &&
      limits.maxComputeInvocationsPerWorkgroup >= SCAN_WORKGROUP_SIZE &&
      limits.maxComputeWorkgroupSizeY >= BAND_WORKGROUP_SIDE,
    'grid conversion requires device support for 256-invocation scan and 8 by 8 band workgroups'
  );
  validateMaximumCount(
    id,
    'scan workgroup storage bytes',
    SCAN_WORKGROUP_BYTES,
    limits.maxComputeWorkgroupStorageSize
  );
  const maximumBandAxis = BAND_WORKGROUP_SIDE * limits.maxComputeWorkgroupsPerDimension;
  validateMaximumCount(id, 'grid.width for band conversion', grid.width, maximumBandAxis);
  validateMaximumCount(id, 'grid.height for band conversion', grid.height, maximumBandAxis);

  const internalId = `${id}-internal`;
  const boundedBand = borrowRasterCellPrefix(graph, values, cellCount);
  const source = getRasterBufferBandNodes(graph, `${internalId}-band`, boundedBand, grid, true);
  // Retain the converter's native nodata and mask decisions. Verify finite words before scanning.
  const bandValues = source.band.storage.values as GraphDataView<'float32'>;
  const flags = source.band.validity!;
  const ranks = createTransientView(graph, `${internalId}-ranks`, 'uint32', cellCount);
  const nodes: GPUCommandNode<Parameters>[] = [
    ...source.nodes,
    createFinitePointFlagsNode(graph, id, boundedBand, grid.width, bandValues, flags),
    ...new GPUScan({
      id: `${internalId}-scan`,
      input: flags,
      output: ranks,
      mode: 'exclusive'
    }).getCommandNodes(graph)
  ];

  if (capacity > 0) {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-scatter`,
        operation: OPERATION,
        variant: 'scatter',
        bindings: [
          getWGSLKernelBinding('bandValues', bandValues),
          getWGSLKernelBinding('flags', flags),
          getWGSLKernelBinding('ranks', ranks),
          getWGSLKernelBinding('placement', parameters),
          getWGSLKernelBinding('cellRows', output.ids, 'read_write'),
          getWGSLKernelBinding('positions', output.positions, 'read_write'),
          getWGSLKernelBinding('pointValues', output.values, 'read_write')
        ],
        invocationCount: cellCount,
        declarations: 'override CAPACITY: u32;\noverride GRID_WIDTH: u32;',
        constants: {CAPACITY: capacity, GRID_WIDTH: grid.width},
        body: `let destination = ranks[ranksOffset + index];
  if (destination >= CAPACITY || flags[flagsOffset + index] == 0u) { return; }
  let column = f32(index % GRID_WIDTH);
  let row = f32(index / GRID_WIDTH);
  let positionWord = positionsOffset + 2u * destination;
  positions[positionWord] = placement[placementOffset + 2u]
    + column * placement[placementOffset] + row * placement[placementOffset + 1u];
  positions[positionWord + 1u] = placement[placementOffset + 5u]
    + column * placement[placementOffset + 3u] + row * placement[placementOffset + 4u];
  pointValues[pointValuesOffset + destination] = bandValues[bandValuesOffset + index];
  cellRows[cellRowsOffset + destination] = index;`
      })
    );
  }

  // Flags are 0 or 1, so neither the prefix nor the exact total can exceed cellCount.
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      variant: 'publish-status',
      bindings: [
        getWGSLKernelBinding('flags', flags),
        getWGSLKernelBinding('ranks', ranks),
        getWGSLKernelBinding('countOut', count, 'read_write'),
        getWGSLKernelBinding('requiredCountOut', requiredCount, 'read_write'),
        getWGSLKernelBinding('overflowOut', overflow, 'read_write')
      ],
      invocationCount: 1,
      declarations: 'override CAPACITY: u32;\noverride LAST_CELL: u32;',
      constants: {CAPACITY: capacity, LAST_CELL: cellCount - 1},
      body: `let total = ranks[ranksOffset + LAST_CELL] + flags[flagsOffset + LAST_CELL];
  countOut[countOutOffset] = min(total, CAPACITY);
  requiredCountOut[requiredCountOutOffset] = total;
  overflowOut[overflowOutOffset] = select(0u, 1u, total > CAPACITY);`
    })
  );
  return nodes;
}

/** Work around the published converters' float comparisons until they check exponent bits. */
function createFinitePointFlagsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  band: GPURasterBand,
  width: number,
  calibrated: GraphDataView<'float32'>,
  flags: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {storage, format} = band;
  const rawBuffer = format === 'float32' && storage.kind === 'buffer' ? storage.values : undefined;
  const rawTexture = format === 'float32' && storage.kind === 'texture' ? storage : undefined;
  const rawWord = rawBuffer
    ? 'rawWords[rawWordsOffset + index]'
    : rawTexture
      ? `bitcast<u32>(textureLoad(rawTexels, vec2i(i32(index % ${width}u), i32(index / ${width}u)), 0)[${rawTexture.channel ?? 0}])`
      : undefined;
  return createWGSLKernelNode(graph, {
    id: `${id}-finite-point-flags`,
    operation: OPERATION,
    variant: 'finite-point-flags',
    invocationCount: calibrated.length,
    bindings: [
      {name: 'calibratedWords', view: calibrated, type: 'u32', access: 'read'},
      getWGSLKernelBinding('flags', flags, 'read_write'),
      ...(rawBuffer
        ? [{name: 'rawWords', view: rawBuffer, type: 'u32', access: 'read'} as const]
        : [])
    ],
    textures: rawTexture
      ? [{name: 'rawTexels', texture: rawTexture.view, sampleType: 'unfilterable-float'}]
      : undefined,
    declarations: IS_FINITE_VALUE_BITS_WGSL,
    body: `let flagAddress = flagsOffset + index;
  if (flags[flagAddress] == 0u) { return; }
  let finiteCalibrated = isFiniteValueBits(calibratedWords[calibratedWordsOffset + index]);
  flags[flagAddress] = u32(finiteCalibrated${rawWord ? ` && isFiniteValueBits(${rawWord})` : ''});`
  });
}

/** Borrow exact grid prefixes for the published converter, preserving padding offsets. */
function borrowRasterCellPrefix<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  band: GPURasterBand,
  length: number
): GPURasterBand {
  const prefix = <Format extends GPURasterScalarFormat>(view: GraphDataView<Format>) =>
    view.length === length
      ? view
      : graph.createDataView(view.buffer, {
          format: view.format,
          byteOffset: view.byteOffset,
          length
        });
  const validity = band.validity && prefix(band.validity);
  if (band.storage.kind === 'texture') return {...band, validity};
  const {values} = band.storage;
  // Slicing the original packed view preserves its correlation with band.format.
  return {
    ...band,
    validity,
    storage: {kind: 'buffer', values: prefix(values)}
  } as GPURasterBand;
}
