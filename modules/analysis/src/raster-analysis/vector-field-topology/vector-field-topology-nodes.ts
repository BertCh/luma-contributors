// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import type {GPUVectorFieldTopologyOutput} from './gpu-vector-field-topology';
import {
  CRITICAL_POINT_BODY,
  CRITICAL_POINT_DECLARATIONS,
  CRITICAL_POINT_METADATA_WGSL
} from './vector-field-critical-points-wgsl';
import {
  getTopologyGridWGSL,
  READ_TOPOLOGY_VELOCITY_WGSL,
  TOPOLOGY_DIAGNOSTIC_BODY,
  TOPOLOGY_DIAGNOSTIC_DECLARATIONS
} from './vector-field-topology-kernels';

const OPERATION = 'GPUVectorFieldTopology';

export function getVectorFieldTopologyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    grid: GPURasterMetadata;
    bandU: GPURasterBand;
    bandV: GPURasterBand;
    parameters: GraphDataView<'float32'>;
    cellSizeMode: GPURasterCellSizeMode;
    output: GPUVectorFieldTopologyOutput;
  }
): GPUCommandNode<Parameters>[] {
  const {id, grid, bandU, bandV, parameters, cellSizeMode, output} = options;
  const {width, height, pixelInterpretation} = grid;
  const cellCount = (width - 1) * (height - 1);
  const sourceU = getRasterBufferBandNodes(graph, `${id}-u`, bandU, grid, 'reuse-canonical');
  const sourceV = getRasterBufferBandNodes(graph, `${id}-v`, bandV, grid, 'reuse-canonical');
  const settingsBinding = getWGSLKernelBinding('settings', parameters);
  const fieldBindings = [
    settingsBinding,
    getWGSLKernelBinding('velocityU', sourceU.band.storage.values),
    getWGSLKernelBinding('velocityV', sourceV.band.storage.values),
    getWGSLKernelBinding('validityU', sourceU.band.validity!),
    getWGSLKernelBinding('validityV', sourceV.band.validity!)
  ];
  const gridWGSL = getTopologyGridWGSL(width, height, pixelInterpretation, cellSizeMode);
  const fieldWGSL = gridWGSL + READ_TOPOLOGY_VELOCITY_WGSL;
  const positions = createTransientView(graph, `${id}-root-positions`, 'float32x4', cellCount);
  const metadata = createTransientView(graph, `${id}-root-metadata`, 'uint32', cellCount);
  const counts = createTransientView(graph, `${id}-counts`, 'uint32', cellCount);
  const unresolved = createTransientView(graph, `${id}-unresolved`, 'uint32', cellCount);
  const offsets = createTransientView(graph, `${id}-offsets`, 'uint32', cellCount);
  const {criticalPoints} = output;
  const {status} = criticalPoints;
  const capacity = criticalPoints.ids.length;
  return [
    ...sourceU.nodes,
    ...sourceV.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-diagnostics`,
      operation: OPERATION,
      variant: 'diagnostics',
      invocationCount: width * height,
      bindings: [
        ...fieldBindings,
        getWGSLKernelBinding('diagnostics', output.diagnostics, 'read_write'),
        getWGSLKernelBinding('swirlingStrength', output.swirlingStrength, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      declarations: fieldWGSL + TOPOLOGY_DIAGNOSTIC_DECLARATIONS,
      body: TOPOLOGY_DIAGNOSTIC_BODY
    }),
    // Materialize the coarse world origin before computing the local offset. A single shader
    // can regroup these additions under fast math and round away a small offset. The origin
    // occupies the first two words of each cell's existing root-position scratch for one pass.
    createWGSLKernelNode(graph, {
      id: `${id}-cell-origins`,
      operation: OPERATION,
      variant: 'cell-origins',
      invocationCount: cellCount,
      bindings: [settingsBinding, getWGSLKernelBinding('rootPositions', positions, 'read_write')],
      declarations: gridWGSL,
      body: /* wgsl */ `
  let origin = cellWorldOrigin(index % CELL_WIDTH, index / CELL_WIDTH);
  let base = rootPositionsOffset + 4u * index;
  rootPositions[base] = origin.x;
  rootPositions[base + 1u] = origin.y;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-critical-points`,
      operation: OPERATION,
      variant: 'critical-points',
      invocationCount: cellCount,
      bindings: [
        ...fieldBindings,
        getWGSLKernelBinding('rootPositions', positions, 'read_write'),
        getWGSLKernelBinding('rootMetadata', metadata, 'read_write')
      ],
      declarations: fieldWGSL + CRITICAL_POINT_DECLARATIONS,
      body: CRITICAL_POINT_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-counts`,
      operation: OPERATION,
      variant: 'counts',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('rootMetadata', metadata),
        getWGSLKernelBinding('counts', counts, 'read_write'),
        getWGSLKernelBinding('unresolved', unresolved, 'read_write')
      ],
      declarations: CRITICAL_POINT_METADATA_WGSL,
      body: /* wgsl */ `
  let metadata = rootMetadata[rootMetadataOffset + index];
  counts[countsOffset + index] = u32(readRootClass(metadata, 0u) != 0u) + u32(readRootClass(metadata, 1u) != 0u);
  unresolved[unresolvedOffset + index] = u32((metadata & UNRESOLVED_BIT) != 0u);
`
    }),
    ...new GPUScan({id: `${id}-scan`, input: counts, output: offsets}).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-reduce-unresolved`,
      input: unresolved,
      output: status.unresolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...(capacity > 0
      ? [
          createWGSLKernelNode(graph, {
            id: `${id}-scatter`,
            operation: OPERATION,
            variant: 'scatter',
            invocationCount: cellCount,
            bindings: [
              getWGSLKernelBinding('rootMetadata', metadata),
              getWGSLKernelBinding('rootPositions', positions),
              getWGSLKernelBinding('offsets', offsets),
              getWGSLKernelBinding('outputPositions', criticalPoints.positions, 'read_write'),
              getWGSLKernelBinding('outputClasses', criticalPoints.classes, 'read_write'),
              getWGSLKernelBinding('outputIds', criticalPoints.ids, 'read_write')
            ],
            declarations: CRITICAL_POINT_METADATA_WGSL + '\noverride CAPACITY: u32;',
            constants: {CAPACITY: capacity},
            body: /* wgsl */ `
  let metadata = rootMetadata[rootMetadataOffset + index];
  let offset = offsets[offsetsOffset + index];
  for (var slot = 0u; slot < 2u; slot++) {
    let pointClass = readRootClass(metadata, slot);
    let destination = offset + slot;
    if (pointClass == 0u || destination >= CAPACITY) { return; }
    let source = rootPositionsOffset + 4u * index + 2u * slot;
    outputPositions[outputPositionsOffset + 2u * destination] = rootPositions[source];
    outputPositions[outputPositionsOffset + 2u * destination + 1u] = rootPositions[source + 1u];
    outputClasses[outputClassesOffset + destination] = pointClass;
    outputIds[outputIdsOffset + destination] = index;
  }
`
          })
        ]
      : []),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      variant: 'status',
      invocationCount: 1,
      bindings: [
        settingsBinding,
        getWGSLKernelBinding('counts', counts),
        getWGSLKernelBinding('offsets', offsets),
        getWGSLKernelBinding('unresolvedCount', status.unresolvedCount),
        getWGSLKernelBinding('written', status.count, 'read_write'),
        getWGSLKernelBinding('required', status.requiredCount, 'read_write'),
        getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      declarations: gridWGSL + '\noverride CAPACITY: u32;',
      constants: {CAPACITY: capacity},
      body: /* wgsl */ `
  let last = CELL_WIDTH * CELL_HEIGHT - 1u;
  let total = offsets[offsetsOffset + last] + counts[countsOffset + last];
  let dropped = total > CAPACITY;
  written[writtenOffset] = min(CAPACITY, total);
  required[requiredOffset] = total;
  overflow[overflowOffset] = u32(dropped);
  complete[completeOffset] = u32(!dropped && unresolvedCount[unresolvedCountOffset] == 0u && isGridUsable());
`
    })
  ];
}
