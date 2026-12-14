// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  createWGSLKernelNode,
  preflightWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {CONTOUR_PLACEMENT_LENGTH, getContourPlacementWGSL} from '../isolines/contour-placement';
import type {GPURasterMaskPolygonsProps} from './gpu-raster-mask-polygons';
import {
  MASK_POLYGON_CYCLE_BODY,
  MASK_POLYGON_CYCLE_DECLARATIONS,
  MASK_POLYGON_LATTICE_WGSL,
  MASK_POLYGON_NONE_WGSL,
  MASK_POLYGON_PARENT_BODY,
  MASK_POLYGON_PLACEMENT_WGSL,
  MASK_POLYGON_RANK_BODY,
  MASK_POLYGON_RANK_INITIAL_BODY,
  MASK_POLYGON_STATUS_FIELDS,
  getMaskPolygonTraceBody,
  MASK_POLYGON_TRACE_DECLARATIONS,
  MASK_POLYGON_WORLD_LOOKUP_WGSL
} from './mask-polygons-kernels';
import {MASK_POLYGON_NODATA_WORD} from './mask-polygons-parameters';

const OPERATION = 'GPURasterMaskPolygons';
const RADIX_SORT_WORKGROUP_SIZE = 256;

type MaskPolygonNodesProps = Pick<
  GPURasterMaskPolygonsProps,
  'grid' | 'input' | 'parameters' | 'output'
> & {
  id: string;
  cellCount: number;
  connectivity: 4 | 8;
  doublingRounds: number;
};

export function createMaskPolygonNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: MaskPolygonNodesProps
): GPUCommandNode<Parameters>[] {
  const {id, grid, input, parameters, output, cellCount, connectivity, doublingRounds} = props;
  const edgeCount = cellCount * 4;
  const invalidKey = 2 * cellCount;
  const sortId = `${id}-sort-rings`;
  // The upstream radix histogram and scatter use a fixed 256-lane bounded dispatch.
  const {layout: sortLayout} = preflightWGSLKernelNode(graph, {
    id: sortId,
    operation: sortId,
    bindings: [],
    invocationCount: edgeCount,
    workgroupSize: RADIX_SORT_WORKGROUP_SIZE
  });
  const sortWorkgroupCount = sortLayout.x * sortLayout.y * sortLayout.z;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratch = <Format extends 'uint32' | 'uint32x2' | 'uint32x4' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const kernel = (
    variant: string,
    settings: Omit<WGSLKernelProps<Parameters>, 'id' | 'variant' | 'operation'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: OPERATION,
        variant,
        ...settings
      })
    );
  };
  const read = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read'});
  const write = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});

  const classes = scratch('classes', 'uint32', cellCount);
  const runStarts = scratch('run-starts', 'uint32', cellCount);
  const runUnits = scratch('run-units', 'uint32', cellCount);
  const runLengths = scratch('run-lengths', 'uint32', cellCount);
  kernel('classify', {
    bindings: [
      read('values', input.storage.values),
      ...(input.validity ? [read('validity', input.validity)] : []),
      read('params', parameters),
      write('classes', classes)
    ],
    invocationCount: cellCount,
    declarations: MASK_POLYGON_NONE_WGSL,
    body: `
  let value = values[valuesOffset + index];
  let noDataValue = params[paramsOffset + ${MASK_POLYGON_NODATA_WORD}u];
  classes[classesOffset + index] = select(value, MISSING, value == MISSING || value == noDataValue
    ${input.validity ? ' || validity[validityOffset + index] == 0u' : ''});`
  });
  kernel('mark-runs', {
    bindings: [
      read('classes', classes),
      write('runStarts', runStarts),
      write('runUnits', runUnits)
    ],
    invocationCount: cellCount,
    declarations: 'override GRID_WIDTH: u32;',
    constants: {GRID_WIDTH: grid.width},
    body: `
  var starts = true;
  if (index % GRID_WIDTH != 0u) {
    starts = classes[classesOffset + index] != classes[classesOffset + index - 1u];
  }
  runStarts[runStartsOffset + index] = u32(starts);
  runUnits[runUnitsOffset + index] = 1u;`
  });
  nodes.push(
    ...new GPUScan({
      id: `${id}-run-lengths`,
      input: runUnits,
      output: runLengths,
      segmentFlags: runStarts,
      mode: 'inclusive'
    }).getCommandNodes(graph)
  );

  // Project each lattice vertex once, so all incident rings compare and copy identical bits.
  const latticeVertexCount = (grid.width + 1) * (grid.height + 1);
  const worldVertices = scratch('world-vertices', 'float32x2', latticeVertexCount);
  kernel('project-vertices', {
    bindings: [read('params', parameters, 'f32'), write('worldVertices', worldVertices, 'f32')],
    invocationCount: latticeVertexCount,
    declarations: `override VERTEX_STRIDE: u32;
${MASK_POLYGON_PLACEMENT_WGSL}`,
    constants: {VERTEX_STRIDE: grid.width + 1},
    body: `
  let vertex = vec2<i32>(i32(index % VERTEX_STRIDE), i32(index / VERTEX_STRIDE));
  let position = placeVertex(vertex);
  worldVertices[worldVerticesOffset + 2u * index] = position.x;
  worldVertices[worldVerticesOffset + 2u * index + 1u] = position.y;`
  });

  const edges = scratch('edges', 'uint32x2', edgeCount);
  const cycleFirst = scratch('cycle-first', 'uint32x4', edgeCount);
  const cycleSecond = scratch('cycle-second', 'uint32x4', edgeCount);
  function double<Format extends 'uint32' | 'uint32x4'>(
    name: string,
    prior: GraphDataView<Format>,
    state: GraphDataView<Format>,
    declarations: string,
    body: string,
    additionalBindings: WGSLKernelBinding[] = [],
    constants?: Readonly<Record<string, number>>
  ): GraphDataView<Format> {
    for (let round = 0; round < doublingRounds; round++) {
      kernel(`${name}-${round}`, {
        bindings: [read('prior', prior), write('state', state), ...additionalBindings],
        invocationCount: edgeCount,
        declarations,
        constants,
        body
      });
      [prior, state] = [state, prior];
    }
    return prior;
  }
  const rankFirst = scratch('rank-first', 'uint32x4', edgeCount);
  const rankSecond = scratch('rank-second', 'uint32x4', edgeCount);
  // Reuse the same ping-pong buffers after the first trace has published edge ownership.
  function traceRings(suffix: string, owners?: GraphDataView<'uint32'>) {
    kernel(`trace-edges${suffix}`, {
      bindings: [
        read('classes', classes),
        ...(owners ? [read('owners', owners)] : []),
        write('edges', edges),
        write('state', cycleFirst)
      ],
      invocationCount: edgeCount,
      declarations: MASK_POLYGON_TRACE_DECLARATIONS,
      constants: {
        GRID_WIDTH: grid.width,
        GRID_HEIGHT: grid.height,
        CORNER_CONNECTED: Number(connectivity === 8 || owners !== undefined)
      },
      body: getMaskPolygonTraceBody(owners !== undefined)
    });
    const cycle = double(
      `identify-cycle${suffix}`,
      cycleFirst,
      cycleSecond,
      MASK_POLYGON_CYCLE_DECLARATIONS,
      MASK_POLYGON_CYCLE_BODY,
      [read('worldVertices', worldVertices, 'f32')],
      {GRID_WIDTH: grid.width}
    );

    kernel(`break-cycles${suffix}`, {
      bindings: [read('edges', edges), read('cycle', cycle), write('state', rankFirst)],
      invocationCount: edgeCount,
      declarations: `${MASK_POLYGON_NONE_WGSL}\noverride GRID_WIDTH: u32;`,
      constants: {GRID_WIDTH: grid.width},
      body: MASK_POLYGON_RANK_INITIAL_BODY
    });
    const ranks = double(
      `rank-cycle${suffix}`,
      rankFirst,
      rankSecond,
      MASK_POLYGON_NONE_WGSL,
      MASK_POLYGON_RANK_BODY
    );

    return {cycle, ranks};
  }
  let {cycle, ranks} = traceRings('');

  const parentFirst = scratch('parent-first', 'uint32', edgeCount);
  const parentSecond = scratch('parent-second', 'uint32', edgeCount);
  kernel('assign-ring-parents', {
    bindings: [
      read('cycle', cycle),
      read('ranks', ranks),
      read('runLengths', runLengths),
      write('state', parentFirst)
    ],
    invocationCount: edgeCount,
    declarations: MASK_POLYGON_NONE_WGSL,
    body: MASK_POLYGON_PARENT_BODY
  });
  const shell = double(
    'resolve-ring-parent',
    parentFirst,
    parentSecond,
    MASK_POLYGON_NONE_WGSL,
    `
  let parent = prior[priorOffset + index];
  var ancestor = MISSING;
  if (parent != MISSING) { ancestor = prior[priorOffset + parent]; }
  state[stateOffset + index] = ancestor;`
  );

  let owners: GraphDataView<'uint32'> | undefined;
  if (connectivity === 4) {
    owners = scratch('edge-owners', 'uint32', edgeCount);
    // The first trace pairs diagonals locally and its shell identifies a 4-connected region.
    // On the second trace, pair diagonals across the corner only within that same region. This
    // separates two touching holes while keeping distinct regions of the same class apart.
    kernel('assign-edge-owners', {
      bindings: [read('cycle', cycle), read('shell', shell), write('owners', owners)],
      invocationCount: edgeCount,
      declarations: MASK_POLYGON_NONE_WGSL,
      body: `
  let leader = cycle[cycleOffset + 4u * index + 1u];
  var owner = MISSING;
  if (leader != MISSING) {
    let root = shell[shellOffset + leader];
    owner = cycle[cycleOffset + 4u * root + 2u] / 4u;
  }
  owners[ownersOffset + index] = owner;`
    });
    ({cycle, ranks} = traceRings('-split', owners));
  }

  const keys = scratch('ring-keys', 'uint32', edgeCount);
  const ringIds = scratch('ring-ids', 'uint32', edgeCount);
  const sortedKeys = scratch('sorted-keys', 'uint32', edgeCount);
  const sortedRings = scratch('sorted-rings', 'uint32', edgeCount);
  kernel('key-rings', {
    bindings: [
      read('cycle', cycle),
      read('ranks', ranks),
      ...(owners ? [read('owners', owners)] : [read('shell', shell)]),
      write('keys', keys),
      write('ringIds', ringIds)
    ],
    invocationCount: edgeCount,
    declarations: 'override INVALID_KEY: u32;',
    constants: {INVALID_KEY: invalidKey},
    body: `
  var key = INVALID_KEY;
  if (cycle[cycleOffset + 4u * index + 1u] == index) {
    ${
      owners
        ? 'let sourceCell = owners[ownersOffset + index];'
        : `let root = shell[shellOffset + index];
    let sourceCell = cycle[cycleOffset + 4u * root + 2u] / 4u;`
    }
    let hole = bitcast<i32>(ranks[ranksOffset + 4u * index + 2u]) < 0;
    key = 2u * sourceCell + u32(hole);
  }
  keys[keysOffset + index] = key;
  ringIds[ringIdsOffset + index] = index;`
  });
  nodes.push(
    ...new GPUSort({
      id: sortId,
      keys,
      values: ringIds,
      outputKeys: sortedKeys,
      outputValues: sortedRings,
      algorithm: 'radix',
      keyBits: Math.ceil(Math.log2(invalidKey + 1))
    })
      .getCommandNodes(graph)
      .map(node => {
        const stage = /-radix-digit-\d+-(histogram|scatter)$/.exec(node.id)?.[1];
        if (!stage || node.workload) return node;
        return {
          ...node,
          workload: {
            operation: OPERATION,
            variant: `sort-rings-${stage}`,
            commandCount: 1,
            maximumWorkgroupCount: sortWorkgroupCount,
            maximumInvocationCount: sortWorkgroupCount * RADIX_SORT_WORKGROUP_SIZE
          }
        };
      })
  );

  const polygonFlags = scratch('polygon-flags', 'uint32', edgeCount + 1);
  const vertexCounts = scratch('vertex-counts', 'uint32', edgeCount + 1);
  const ringAreas = scratch('ring-areas', 'uint32', edgeCount + 1);
  const areaPrefix = scratch('area-prefix', 'uint32', edgeCount + 1);
  const polygonPrefix = scratch('polygon-prefix', 'uint32', edgeCount + 1);
  const vertexPrefix = scratch('vertex-prefix', 'uint32', edgeCount + 1);
  const sortDeclarations = 'override EDGE_COUNT: u32;\noverride INVALID_KEY: u32;';
  const sortConstants = {EDGE_COUNT: edgeCount, INVALID_KEY: invalidKey};
  kernel('measure-rings', {
    bindings: [
      read('sortedKeys', sortedKeys),
      read('sortedRings', sortedRings),
      read('ranks', ranks),
      write('polygonFlags', polygonFlags),
      write('vertexCounts', vertexCounts),
      write('ringAreas', ringAreas)
    ],
    invocationCount: edgeCount + 1,
    declarations: sortDeclarations,
    constants: sortConstants,
    body: `
  var polygon = 0u;
  var vertices = 0u;
  var areaIntegral = 0u;
  if (index < EDGE_COUNT && sortedKeys[sortedKeysOffset + index] < INVALID_KEY) {
    polygon = 1u - (sortedKeys[sortedKeysOffset + index] % 2u);
    let leader = sortedRings[sortedRingsOffset + index];
    vertices = ranks[ranksOffset + 4u * leader + 1u] + 1u;
    areaIntegral = ranks[ranksOffset + 4u * leader + 2u];
  }
  polygonFlags[polygonFlagsOffset + index] = polygon;
  vertexCounts[vertexCountsOffset + index] = vertices;
  ringAreas[ringAreasOffset + index] = areaIntegral;`
  });
  for (const [name, inputCounts, offsets] of [
    ['polygons', polygonFlags, polygonPrefix],
    ['vertices', vertexCounts, vertexPrefix],
    ['area', ringAreas, areaPrefix]
  ] as const) {
    nodes.push(
      ...new GPUScan({
        id: `${id}-scan-${name}`,
        input: inputCounts,
        output: offsets
      }).getCommandNodes(graph)
    );
  }

  const ringStarts = scratch('ring-starts', 'uint32', cellCount + 1);
  const vertexStarts = scratch('vertex-starts', 'uint32', cellCount + 1);
  const requiredPolygons = scratch('required-polygons', 'uint32', 1);
  kernel('polygon-extents', {
    bindings: [
      read('sortedKeys', sortedKeys),
      read('polygonFlags', polygonFlags),
      read('polygonPrefix', polygonPrefix),
      read('vertexPrefix', vertexPrefix),
      write('ringStarts', ringStarts),
      write('vertexStarts', vertexStarts),
      write('requiredPolygons', requiredPolygons)
    ],
    invocationCount: edgeCount + 1,
    declarations: sortDeclarations,
    constants: sortConstants,
    body: `
  var terminal = index == EDGE_COUNT || sortedKeys[sortedKeysOffset + index] == INVALID_KEY;
  if (terminal && index != 0u) {
    terminal = sortedKeys[sortedKeysOffset + index - 1u] != INVALID_KEY;
  }
  if (terminal || polygonFlags[polygonFlagsOffset + index] != 0u) {
    let polygon = polygonPrefix[polygonPrefixOffset + index];
    ringStarts[ringStartsOffset + polygon] = index;
    vertexStarts[vertexStartsOffset + polygon] = vertexPrefix[vertexPrefixOffset + index];
    if (terminal) { requiredPolygons[requiredPolygonsOffset] = polygon; }
  }`
  });

  const counts = scratch('counts', 'uint32', MASK_POLYGON_STATUS_FIELDS.length);
  const polygonCapacity = output.polygonOffsets.length - 1;
  kernel('apply-capacities', {
    bindings: [
      read('requiredPolygons', requiredPolygons),
      read('ringStarts', ringStarts),
      read('vertexStarts', vertexStarts),
      write('counts', counts)
    ],
    invocationCount: 1,
    declarations: `
override POLYGON_CAPACITY: u32;
override RING_CAPACITY: u32;
override VERTEX_CAPACITY: u32;
${getBinarySearchWGSL('ringStarts')}
${getBinarySearchWGSL('vertexStarts')}`,
    constants: {
      POLYGON_CAPACITY: polygonCapacity,
      RING_CAPACITY: output.ringOffsets.length - 1,
      VERTEX_CAPACITY: output.positions.length
    },
    body: `
  let requiredCount = requiredPolygons[requiredPolygonsOffset];
  let end = min(requiredCount, POLYGON_CAPACITY) + 1u;
  let ringBound = upperBoundRingStarts(0u, end, RING_CAPACITY) - 1u;
  let vertexBound = upperBoundVertexStarts(0u, end, VERTEX_CAPACITY) - 1u;
  let count = min(ringBound, vertexBound);
  counts[countsOffset] = count;
  counts[countsOffset + 1u] = requiredCount;
  counts[countsOffset + 2u] = ringStarts[ringStartsOffset + count];
  counts[countsOffset + 3u] = ringStarts[ringStartsOffset + requiredCount];
  counts[countsOffset + 4u] = vertexStarts[vertexStartsOffset + count];
  counts[countsOffset + 5u] = vertexStarts[vertexStartsOffset + requiredCount];
  counts[countsOffset + 6u] = u32(count < requiredCount);
  counts[countsOffset + 7u] = u32(count == requiredCount);`
  });

  const ringPlacement = scratch('ring-placement', 'uint32', edgeCount);
  kernel('publish-ring-offsets', {
    bindings: [
      read('sortedRings', sortedRings),
      read('vertexPrefix', vertexPrefix),
      read('counts', counts),
      write('ringPlacement', ringPlacement),
      write('ringOffsets', output.ringOffsets)
    ],
    invocationCount: edgeCount + 1,
    body: `
  let vertexBase = vertexPrefix[vertexPrefixOffset + index];
  if (index < counts[countsOffset + 3u]) {
    ringPlacement[ringPlacementOffset + sortedRings[sortedRingsOffset + index]] = vertexBase;
  }
  if (index <= counts[countsOffset + 2u]) {
    ringOffsets[ringOffsetsOffset + index] = vertexBase;
  }`
  });
  kernel('publish-polygon-offsets', {
    bindings: [
      read('ringStarts', ringStarts),
      read('counts', counts),
      write('polygonOffsets', output.polygonOffsets)
    ],
    invocationCount: Math.min(polygonCapacity, cellCount) + 1,
    body: `
  if (index <= counts[countsOffset]) {
    polygonOffsets[polygonOffsetsOffset + index] = ringStarts[ringStartsOffset + index];
  }`
  });
  if (polygonCapacity > 0) {
    kernel('publish-polygon-columns', {
      bindings: [
        read('ringStarts', ringStarts),
        read('sortedKeys', sortedKeys),
        read('counts', counts),
        read('classes', classes),
        read('areaPrefix', areaPrefix),
        read('params', parameters, 'f32'),
        write('classValues', output.polygonClassValue),
        write('areas', output.polygonArea, 'f32')
      ],
      invocationCount: Math.min(polygonCapacity, cellCount),
      body: `
  if (index < counts[countsOffset]) {
    let firstRing = ringStarts[ringStartsOffset + index];
    let sourceCell = sortedKeys[sortedKeysOffset + firstRing] / 2u;
    classValues[classValuesOffset + index] = classes[classesOffset + sourceCell];
    let lastRing = ringStarts[ringStartsOffset + index + 1u];
    // Subtract modulo uint32 to include negative hole integrals. The result is the exact cell count.
    let cellCount = areaPrefix[areaPrefixOffset + lastRing] - areaPrefix[areaPrefixOffset + firstRing];
    areas[areasOffset + index] = f32(cellCount) *
      params[paramsOffset + ${CONTOUR_PLACEMENT_LENGTH}u];
  }`
    });
    kernel('publish-provenance', {
      bindings: [
        read('ringStarts', ringStarts),
        read('sortedKeys', sortedKeys),
        read('counts', counts),
        write('sourceRows', output.sourceFeatureRows)
      ],
      invocationCount: Math.min(polygonCapacity, cellCount),
      body: `
  if (index < counts[countsOffset]) {
    let firstRing = ringStarts[ringStartsOffset + index];
    sourceRows[sourceRowsOffset + index] = sortedKeys[sortedKeysOffset + firstRing] / 2u;
  }`
    });
  }
  if (output.positions.length > 0) {
    kernel('publish-positions', {
      bindings: [
        read('edges', edges),
        read('cycle', cycle),
        read('ranks', ranks),
        read('ringPlacement', ringPlacement),
        read('counts', counts),
        read('params', parameters, 'f32'),
        read('worldVertices', worldVertices, 'f32'),
        write('positions', output.positions, 'f32')
      ],
      invocationCount: edgeCount,
      declarations:
        MASK_POLYGON_LATTICE_WGSL + MASK_POLYGON_WORLD_LOOKUP_WGSL + getContourPlacementWGSL(0),
      constants: {GRID_WIDTH: grid.width},
      body: `
  if (edges[edgesOffset + 2u * index + 1u] == 0u) { return; }
  let leader = cycle[cycleOffset + 4u * index + 1u];
  let start = ringPlacement[ringPlacementOffset + leader];
  if (start >= counts[countsOffset + 4u]) { return; }
  let ringSize = ranks[ranksOffset + 4u * leader + 1u];
  let rank = ringSize - ranks[ranksOffset + 4u * index + 1u];
  let ordered = select(rank, ringSize - rank, isContourReflected() && rank != 0u);
  let position = getEdgeWorldEnd(index);
  let destination = positionsOffset + 2u * (start + ordered);
  positions[destination] = position.x;
  positions[destination + 1u] = position.y;
  if (index == leader) {
    let closure = positionsOffset + 2u * (start + ringSize);
    positions[closure] = position.x;
    positions[closure + 1u] = position.y;
  }`
    });
  }
  for (const [word, name] of MASK_POLYGON_STATUS_FIELDS.entries()) {
    kernel(`publish-status-${name}`, {
      bindings: [read('counts', counts), write('status', output.status[name])],
      invocationCount: 1,
      declarations: 'override WORD: u32;',
      constants: {WORD: word},
      body: 'status[statusOffset] = counts[countsOffset + WORD];'
    });
  }
  return nodes;
}
