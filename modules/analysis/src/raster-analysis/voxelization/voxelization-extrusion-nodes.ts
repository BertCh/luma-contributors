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
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUPolygonRasterization} from '../polygon-rasterization/gpu-polygon-rasterization';
import {
  getOffsetRangeSearchSource,
  GPU_POLYGON_RASTERIZATION_NO_ZONE
} from '../polygon-rasterization/polygon-rasterization-parameters';
import {FOOTPRINT_COVERAGE_WGSL, FOOTPRINT_ROW_WGSL} from './voxelization-footprint-wgsl';
import {VOXEL_GRID_COMPARISON_WGSL} from './voxelization-predicates-wgsl';
import type {
  GPUVolumeVoxelizationExtrudedPolygons,
  GPUVolumeVoxelizationOutput
} from './gpu-volume-voxelization';
import type {GPUVolumeVoxelizationGrid} from './voxelization-parameters';
import {
  createVolumeBinaryDensityNode,
  getVolumeDimensions,
  VOLUME_DIMENSIONS_WGSL,
  VOLUME_GRID_WGSL,
  VOLUME_LOCAL_POSITION_WGSL,
  VOLUME_MARK_OCCUPANCY_WGSL,
  VOLUME_VOXELIZATION_OPERATION,
  type VolumeDiagnostics
} from './voxelization-kernels';

// The first and end vertex, layer, and polygon.
const FEATURE_RANGE_WORD_COUNT = 6;

export function createVolumeExtrusionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPUVolumeVoxelizationGrid,
  input: GPUVolumeVoxelizationExtrudedPolygons,
  output: GPUVolumeVoxelizationOutput,
  diagnostics: VolumeDiagnostics
): GPUCommandNode<Parameters>[] {
  const {WIDTH: width, HEIGHT: height} = getVolumeDimensions(grid);
  const cellCount = output.density.length;
  const normalized = createTransientView(
    graph,
    `${id}-normalized-footprints`,
    'float32x2',
    input.positions.length
  );
  const offsetPlanes = getFootprintOffsetPlanes(input);
  const footprint = {
    positions: createTransientView(
      graph,
      `${id}-footprint-positions`,
      'float32x2',
      input.positions.length
    ),
    featureOffsets: createTransientView(
      graph,
      `${id}-safe-feature-offsets`,
      'uint32',
      input.featureOffsets.length
    ),
    polygonOffsets: createTransientView(
      graph,
      `${id}-safe-polygon-offsets`,
      'uint32',
      input.polygonOffsets.length
    ),
    ringOffsets: createTransientView(
      graph,
      `${id}-safe-ring-offsets`,
      'uint32',
      input.ringOffsets.length
    ),
    ranges: createTransientView(
      graph,
      `${id}-feature-ranges`,
      'uint32',
      input.heightRanges.length * FEATURE_RANGE_WORD_COUNT
    ),
    parameters: createTransientView(graph, `${id}-footprint-affine`, 'float32', 4),
    zones: createTransientView(graph, `${id}-footprint-zones`, 'uint32', width * height),
    boundary: createTransientView(graph, `${id}-footprint-boundary`, 'uint32', width * height),
    overflow: createTransientView(graph, `${id}-footprint-overflow`, 'uint32', 1)
  };
  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-clear-occupancy`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      view: output.occupancy,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-footprint-affine-values`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'unit-footprint-affine',
      bindings: [getWGSLKernelBinding('extent', footprint.parameters, 'read_write')],
      invocationCount: 4,
      body: 'extent[extentOffset + index] = select(0.0, 1.0, index >= 2u);'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-normalize-footprint`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'normalize-footprint',
      bindings: [
        getWGSLKernelBinding('positions', input.positions),
        getWGSLKernelBinding('parameters', grid.parameters),
        getWGSLKernelBinding('normalized', normalized, 'read_write'),
        getWGSLKernelBinding('diagnostics', diagnostics, 'atomic')
      ],
      invocationCount: input.positions.length,
      declarations: `${VOLUME_LOCAL_POSITION_WGSL}
override HEIGHT: u32;
${FOOTPRINT_ROW_WGSL}`,
      constants: {HEIGHT: height},
      body: `if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) != 0u) { return; }
  let start = positionsOffset + index * 2u;
  let position = getLocalVoxelPosition(vec3f(positions[start], positions[start + 1u], getOrigin().z));
  if (!position.valid) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    atomicStore(&diagnostics[diagnosticsOffset + 3u], 1u);
    return;
  }
  let destination = normalizedOffset + index * 2u;
  normalized[destination] = position.coordinates.x;
  normalized[destination + 1u] =
    preserveFootprintRow(positions[start + 1u], position.coordinates.y, getOrigin().y, getVoxelSize());`
    }),
    createOffsetValidationNode(graph, id, diagnostics, offsetPlanes),
    createWGSLKernelNode(graph, {
      id: `${id}-sanitize-offsets`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'sanitize-footprint-offsets',
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics),
        ...offsetPlanes.flatMap(([name, view]) => [
          getWGSLKernelBinding(name, view),
          getWGSLKernelBinding(`${name}Safe`, footprint[name], 'read_write')
        ])
      ],
      invocationCount: Math.max(...offsetPlanes.map(([, view]) => view.length)),
      body: `let valid = (diagnostics[diagnosticsOffset + 2u] | diagnostics[diagnosticsOffset + 3u]) == 0u;
  ${offsetPlanes
    .map(
      ([name, view, terminal]) => `if (index < ${view.length}u) {
    // A zero-based partition with the correct terminal stays safe even on invalid input.
    let emptyOffset = select(${terminal}u, 0u, index == 0u);
    ${name}Safe[${name}SafeOffset + index] = select(emptyOffset, ${name}[${name}Offset + index], valid);
  }`
    )
    .join('\n  ')}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-feature-ranges`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'prepare-footprint-and-height',
      bindings: [
        getWGSLKernelBinding('featureOffsets', footprint.featureOffsets),
        getWGSLKernelBinding('polygonOffsets', footprint.polygonOffsets),
        getWGSLKernelBinding('ringOffsets', footprint.ringOffsets),
        getWGSLKernelBinding('heightRanges', input.heightRanges),
        getWGSLKernelBinding('parameters', grid.parameters),
        getWGSLKernelBinding('diagnostics', diagnostics, 'atomic'),
        getWGSLKernelBinding('ranges', footprint.ranges, 'read_write')
      ],
      invocationCount: input.heightRanges.length,
      declarations: `${VOLUME_GRID_WGSL}
${VOXEL_GRID_COMPARISON_WGSL}
override DEPTH: u32;`,
      constants: {DEPTH: grid.dimensions[2]},
      body: `let range = rangesOffset + index * ${FEATURE_RANGE_WORD_COUNT}u;
  ranges[range] = 0u;
  ranges[range + 1u] = 0u;
  ranges[range + 2u] = 0u;
  ranges[range + 3u] = 0u;
  ranges[range + 4u] = 0u;
  ranges[range + 5u] = 0u;
  if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) != 0u) { return; }
  let rangeStart = heightRangesOffset + index * 2u;
  let base = heightRanges[rangeStart];
  let top = heightRanges[rangeStart + 1u];
  if (!isFiniteValue(base) || !isFiniteValue(top) || compareVoxelCoordinates(base, top) >= 0) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    return;
  }
  if (atomicLoad(&diagnostics[diagnosticsOffset + 3u]) != 0u) { return; }
  let origin = getOrigin().z;
  let size = getVoxelSize();
  let first = getVoxelThreshold(base, origin, size, DEPTH, 0.5, false);
  let end = getVoxelThreshold(top, origin, size, DEPTH, 0.5, false);
  if (first == end) { return; }
  let polygonStart = featureOffsets[featureOffsetsOffset + index];
  let polygonEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
  let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
  ranges[range] = ringOffsets[ringOffsetsOffset + ringStart];
  ranges[range + 1u] = ringOffsets[ringOffsetsOffset + ringEnd];
  ranges[range + 2u] = first;
  ranges[range + 3u] = end;
  ranges[range + 4u] = polygonStart;
  ranges[range + 5u] = polygonEnd;`
    })
  ];

  // Keep the full valid zero-based topology. Inactive rings collapse outside the grid and emit no
  // crossings. A single combined zone raster would discard overlapping height intervals.
  for (let feature = 0; feature < input.heightRanges.length; feature++) {
    const featureId = `${id}-feature-${feature}`;
    const ranges = graph.createDataView(footprint.ranges.buffer, {
      format: 'uint32',
      byteOffset: feature * FEATURE_RANGE_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT,
      length: FEATURE_RANGE_WORD_COUNT
    });
    nodes.push(
      // The published rasterizer's exclusive offsets are uint32. If the shape admits wrap,
      // establish overflow before handing it any active geometry.
      ...(input.positions.length * height >= 2 ** 32
        ? createFootprintBudgetNodes(
            graph,
            featureId,
            normalized,
            footprint.ringOffsets,
            ranges,
            diagnostics,
            height
          )
        : []),
      createWGSLKernelNode(graph, {
        id: `${featureId}-mask-footprint`,
        operation: VOLUME_VOXELIZATION_OPERATION,
        variant: 'mask-inactive-footprint',
        bindings: [
          getWGSLKernelBinding('normalized', normalized),
          getWGSLKernelBinding('ranges', ranges),
          getWGSLKernelBinding('diagnostics', diagnostics),
          getWGSLKernelBinding('masked', footprint.positions, 'read_write')
        ],
        invocationCount: input.positions.length,
        body: `var position = vec2f(-2.0);
  if (diagnostics[diagnosticsOffset + 1u] == 0u &&
      index >= ranges[rangesOffset] && index < ranges[rangesOffset + 1u]) {
    let source = normalizedOffset + index * 2u;
    position = vec2f(normalized[source], normalized[source + 1u]);
  }
  let destination = maskedOffset + index * 2u;
  masked[destination] = position.x;
  masked[destination + 1u] = position.y;`
      }),
      ...new GPUPolygonRasterization({
        id: `${featureId}-rasterize`,
        grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
        parameters: footprint.parameters,
        positions: footprint.positions,
        featureOffsets: footprint.featureOffsets,
        polygonOffsets: footprint.polygonOffsets,
        ringOffsets: footprint.ringOffsets,
        crossingCapacity: input.crossingCapacity,
        output: {
          zones: footprint.zones,
          boundary: footprint.boundary,
          status: {overflow: footprint.overflow}
        }
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${featureId}-refine-footprint`,
        operation: VOLUME_VOXELIZATION_OPERATION,
        variant: 'refine-translated-footprint-boundary',
        bindings: [
          getWGSLKernelBinding('parameters', grid.parameters),
          getWGSLKernelBinding('positions', input.positions),
          getWGSLKernelBinding('ranges', ranges),
          getWGSLKernelBinding('polygonOffsets', footprint.polygonOffsets),
          getWGSLKernelBinding('ringOffsets', footprint.ringOffsets),
          getWGSLKernelBinding('boundary', footprint.boundary),
          getWGSLKernelBinding('rasterOverflow', footprint.overflow),
          getWGSLKernelBinding('zones', footprint.zones, 'read_write')
        ],
        invocationCount: width * height,
        constants: {WIDTH: width, FEATURE_ROW: feature},
        declarations: `${VOLUME_GRID_WGSL}
${VOXEL_GRID_COMPARISON_WGSL}
override WIDTH: u32;
override FEATURE_ROW: u32;
${FOOTPRINT_COVERAGE_WGSL}`,
        // The rasterizer pads around each normalized edge before marking boundary cells.
        // Only those cells can change sides after correcting rounding in the local footprint.
        body: `if (boundary[boundaryOffset + index] == 0u ||
      rasterOverflow[rasterOverflowOffset] != 0u) { return; }
  let firstPolygon = ranges[rangesOffset + 4u];
  let endPolygon = ranges[rangesOffset + 5u];
  let origin = getOrigin().xy;
  let size = getVoxelSize();
  if (firstPolygon == endPolygon ||
      (size == 1.0 && all((bitcast<vec2u>(origin) & vec2u(0x7fffffffu)) == vec2u(0u)))) { return; }
  let center = vec2f(f32(index % WIDTH), f32(index / WIDTH)) + vec2f(0.5);
  let covered = coversFootprintCenter(firstPolygon, endPolygon, origin, size, center);
  zones[zonesOffset + index] = select(${GPU_POLYGON_RASTERIZATION_NO_ZONE}u, FEATURE_ROW, covered);`
      }),
      createWGSLKernelNode(graph, {
        id: `${featureId}-fill`,
        operation: VOLUME_VOXELIZATION_OPERATION,
        variant: 'extrude-footprint',
        bindings: [
          getWGSLKernelBinding('zones', footprint.zones),
          getWGSLKernelBinding('rasterOverflow', footprint.overflow),
          getWGSLKernelBinding('ranges', ranges),
          getWGSLKernelBinding('diagnostics', diagnostics, 'atomic'),
          getWGSLKernelBinding('occupancy', output.occupancy, 'atomic')
        ],
        invocationCount: cellCount,
        constants: {...getVolumeDimensions(grid), FEATURE_ROW: feature},
        declarations: `${VOLUME_DIMENSIONS_WGSL}
override FEATURE_ROW: u32;
${VOLUME_MARK_OCCUPANCY_WGSL}`,
        body: `if (rasterOverflow[rasterOverflowOffset] != 0u) {
    if (index == 0u) { atomicStore(&diagnostics[diagnosticsOffset + 1u], 1u); }
    return;
  }
  let columns = WIDTH * HEIGHT;
  let layer = index / columns;
  if (layer >= ranges[rangesOffset + 2u] && layer < ranges[rangesOffset + 3u] &&
      zones[zonesOffset + index % columns] == FEATURE_ROW) {
    markOccupied(index);
  }`
      })
    );
  }

  nodes.push(createVolumeBinaryDensityNode(graph, id, diagnostics, cellCount, output));
  return nodes;
}

function getFootprintOffsetPlanes(input: GPUVolumeVoxelizationExtrudedPolygons) {
  return [
    ['featureOffsets', input.featureOffsets, input.polygonOffsets.length - 1, 1],
    ['polygonOffsets', input.polygonOffsets, input.ringOffsets.length - 1, 1],
    ['ringOffsets', input.ringOffsets, input.positions.length, 3]
  ] as const;
}

function createOffsetValidationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  diagnostics: VolumeDiagnostics,
  planes: ReturnType<typeof getFootprintOffsetPlanes>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-validate-offsets`,
    operation: VOLUME_VOXELIZATION_OPERATION,
    variant: 'validate-footprint-offsets',
    bindings: [
      ...planes.map(([name, view]) => getWGSLKernelBinding(name, view)),
      getWGSLKernelBinding('diagnostics', diagnostics, 'atomic')
    ],
    invocationCount: Math.max(...planes.map(([, view]) => view.length)),
    body: `if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) != 0u) { return; }
  var invalidRows = 0u;
  ${planes
    .map(
      ([name, view, terminal, minimum]) => `if (index < ${view.length}u) {
    let value = ${name}[${name}Offset + index];
    var invalid = value > ${terminal}u || (index == 0u && value != 0u);
    if (index + 1u < ${view.length}u) {
      let next = ${name}[${name}Offset + index + 1u];
      invalid = invalid || next < value || next - value < ${minimum}u;
    } else {
      invalid = invalid || value != ${terminal}u;
    }
    invalidRows += select(0u, 1u, invalid);
  }`
    )
    .join('\n  ')}
  if (invalidRows != 0u) {
    atomicAdd(&diagnostics[diagnosticsOffset], invalidRows);
    atomicStore(&diagnostics[diagnosticsOffset + 3u], 1u);
  }`
  });
}

// Each stripe has at most ceil(1,048,576 / 256) edges, with at most 8192 crossings per edge.
// Round the stripe totals up to units of 256 before reducing, so both stages fit in uint32.
const FOOTPRINT_CROSSING_STRIPES = 256;

function createFootprintBudgetNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'>,
  ringOffsets: GraphDataView<'uint32'>,
  ranges: GraphDataView<'uint32'>,
  diagnostics: VolumeDiagnostics,
  height: number
): GPUCommandNode<Parameters>[] {
  const stripes = createTransientView(
    graph,
    `${id}-crossing-stripes`,
    'uint32',
    FOOTPRINT_CROSSING_STRIPES
  );
  const rounded = createTransientView(
    graph,
    `${id}-rounded-crossing-stripes`,
    'uint32',
    FOOTPRINT_CROSSING_STRIPES
  );
  const total = createTransientView(graph, `${id}-crossing-budget-total`, 'uint32', 1);
  return [
    createFillNode(graph, {
      id: `${id}-clear-crossing-stripes`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      view: stripes,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-count-crossing-stripes`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'count-crossings-before-rasterizer',
      bindings: [
        getWGSLKernelBinding('positions', positions),
        getWGSLKernelBinding('ringOffsets', ringOffsets),
        getWGSLKernelBinding('ranges', ranges),
        getWGSLKernelBinding('diagnostics', diagnostics),
        getWGSLKernelBinding('stripes', stripes, 'atomic')
      ],
      invocationCount: positions.length,
      declarations: `override HEIGHT: u32;
${getOffsetRangeSearchSource('findFootprintRing', 'ringOffsets', ringOffsets.length - 1)}
fn getFootprintRowThreshold(vertex: u32) -> u32 {
  // GPUPolygonRasterization's row threshold for the unit, area-pixel affine.
  let y = positions[positionsOffset + vertex * 2u + 1u];
  return u32(clamp(ceil(y - 0.5), 0.0, f32(HEIGHT)));
}`,
      constants: {HEIGHT: height},
      body: `if (diagnostics[diagnosticsOffset + 1u] != 0u ||
      index < ranges[rangesOffset] || index >= ranges[rangesOffset + 1u]) { return; }
  let ring = findFootprintRing(index);
  if (ring == 0xffffffffu) { return; }
  let first = ringOffsets[ringOffsetsOffset + ring];
  let end = ringOffsets[ringOffsetsOffset + ring + 1u];
  let next = select(index + 1u, first, index + 1u == end);
  if (positions[positionsOffset + index * 2u + 1u] == positions[positionsOffset + next * 2u + 1u]) { return; }
  let left = getFootprintRowThreshold(index);
  let right = getFootprintRowThreshold(next);
  // One extra row at either endpoint covers f32 threshold evaluation at integer ties.
  let count = min(HEIGHT, max(left, right) - min(left, right) + 2u);
  atomicAdd(&stripes[stripesOffset + index % ${FOOTPRINT_CROSSING_STRIPES}u], count);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-round-crossing-stripes`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'round-crossing-counts-up',
      bindings: [
        getWGSLKernelBinding('stripes', stripes),
        getWGSLKernelBinding('rounded', rounded, 'read_write')
      ],
      invocationCount: FOOTPRINT_CROSSING_STRIPES,
      body: 'rounded[roundedOffset + index] = (stripes[stripesOffset + index] + 255u) / 256u;'
    }),
    ...new GPUReduction({
      id: `${id}-sum-crossing-stripes`,
      input: rounded,
      output: total,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-guard-footprint-crossings`,
      operation: VOLUME_VOXELIZATION_OPERATION,
      variant: 'guard-footprint-crossing-emission',
      bindings: [
        getWGSLKernelBinding('total', total),
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write')
      ],
      invocationCount: 1,
      // Reaching the wrap threshold implies overflow: padding is at most four crossings per
      // vertex plus 255 per stripe, far below the gap to the largest allowed crossingCapacity.
      body: `if (total[totalOffset] >= 16777216u) { diagnostics[diagnosticsOffset + 1u] = 1u; }`
    })
  ];
}
