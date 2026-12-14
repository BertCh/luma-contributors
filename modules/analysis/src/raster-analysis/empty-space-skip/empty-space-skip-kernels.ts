// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  EMPTY_SPACE_SKIP_OPERATION,
  GPU_EMPTY_SPACE_SKIP_MISSING,
  type EmptySpaceSkipPlan
} from './empty-space-skip-parameters';
import type {
  EmptySpaceSkipStorage,
  GPUEmptySpaceSkipFieldOutput
} from './gpu-empty-space-skip-field';

const MISSING = `${GPU_EMPTY_SPACE_SKIP_MISSING}u`;
// Greater than every real distance, including after adding all empty cells on a line.
const UNSEEDED = '0x80000000u';

const LINE_INDEX_WGSL = /* wgsl */ `
override AXIS_LENGTH: u32;
override AXIS_STRIDE: u32;

fn getEmptySpaceLineCell(line: u32, coordinate: u32) -> u32 {
  return (line / AXIS_STRIDE * AXIS_LENGTH + coordinate) * AXIS_STRIDE + line % AXIS_STRIDE;
}

fn getEmptySpaceCellLine(cell: u32) -> u32 {
  return cell / (AXIS_STRIDE * AXIS_LENGTH) * AXIS_STRIDE + cell % AXIS_STRIDE;
}
`;

const DIRECTION_WGSL = /* wgsl */ `
${LINE_INDEX_WGSL}
override REVERSE_LINE: u32;

fn getEmptySpaceScanCell(scanIndex: u32) -> u32 {
  let coordinate = scanIndex % AXIS_LENGTH;
  return getEmptySpaceLineCell(
    scanIndex / AXIS_LENGTH,
    select(coordinate, AXIS_LENGTH - 1u - coordinate, REVERSE_LINE != 0u)
  );
}
`;

const CHEBYSHEV_QUERY_WGSL = /* wgsl */ `
${LINE_INDEX_WGSL}
override LEAF_COUNT: u32;
override LEVEL_COUNT: u32;

fn hasEmptySpaceSeed(treeBase: u32, coordinate: u32, radius: u32) -> bool {
  var left = LEAF_COUNT + coordinate - min(coordinate, radius);
  var right = LEAF_COUNT + min(AXIS_LENGTH, coordinate + radius + 1u);
  // The half-open interval is decomposed into disjoint dyadic intervals. After peeling
  // an unpaired node at each end, ascend one level. The root can be visited once.
  // contract-allow: single-invocation line tree depth is bounded by GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS (8192).
  for (var level = 0u; level <= LEVEL_COUNT && left < right; level++) {
    if ((left & 1u) != 0u) {
      if (lineTree[treeBase + left] <= radius) { return true; }
      left += 1u;
    }
    if ((right & 1u) != 0u) {
      right -= 1u;
      if (lineTree[treeBase + right] <= radius) { return true; }
    }
    left >>= 1u;
    right >>= 1u;
  }
  return false;
}

fn getEmptySpaceChebyshevDistance(treeBase: u32, coordinate: u32) -> u32 {
  var lower = lineTree[treeBase + 1u];
  if (lower == ${MISSING}) { return ${MISSING}; }
  let farthest = max(coordinate, AXIS_LENGTH - 1u - coordinate);
  // The seed attaining the root minimum is at most farthest cells away. The current
  // leaf gives another upper bound because its axial displacement is zero.
  var upper = min(max(lower, farthest), lineTree[treeBase + LEAF_COUNT + coordinate]);
  // A radius is feasible iff an input distance <= radius exists within radius axial cells.
  // contract-allow: single-invocation at most 14 bisections by GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS (8192).
  while (lower < upper) {
    let middle = lower + (upper - lower) / 2u;
    if (hasEmptySpaceSeed(treeBase, coordinate, middle)) {
      upper = middle;
    } else {
      lower = middle + 1u;
    }
  }
  return lower;
}
`;

export function createEmptySpaceSkipNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: EmptySpaceSkipStorage,
  output: GPUEmptySpaceSkipFieldOutput,
  plan: EmptySpaceSkipPlan
): readonly GPUCommandNode<Parameters>[] {
  const createNode = (props: Omit<WGSLKernelProps<Parameters>, 'operation'>) =>
    createWGSLKernelNode(graph, {...props, operation: EMPTY_SPACE_SKIP_OPERATION});
  const {axes, cellCount, directionCount} = plan;
  const occupancyBindings = [
    getWGSLKernelBinding('occupancy', input.occupancy),
    ...(input.validity ? [getWGSLKernelBinding('validity', input.validity)] : []),
    ...(input.complete ? [getWGSLKernelBinding('sourceComplete', input.complete)] : [])
  ];
  const fieldBindings = [
    getWGSLKernelBinding('distances', output.directionalDistances, 'read_write')
  ];
  const sourceIsComplete = input.complete
    ? 'sourceComplete[sourceCompleteOffset] == 1u'
    : String(input.authoritative);
  const occupiedExpression = [
    // Withhold all clearance when this submission has no evidence of complete occupancy.
    ...(!input.authoritative ? [`!(${sourceIsComplete})`] : []),
    directionCount === 4
      ? 'occupancy[occupancyOffset + cell] != 0u'
      : '(occupancy[occupancyOffset + cell / 32u] & (1u << (cell % 32u))) != 0u',
    ...(input.validity ? ['validity[validityOffset + cell] == 0u'] : [])
  ].join(' || ');
  const nodes: GPUCommandNode<Parameters>[] = [];
  const createScanScratch = () => ({
    values: createTransientView(graph, `${id}-scan-values`, 'uint32', cellCount),
    flags: createTransientView(graph, `${id}-scan-flags`, 'uint32', cellCount),
    prefix: createTransientView(graph, `${id}-scan-prefix`, 'uint32', cellCount)
  });
  let scan: ReturnType<typeof createScanScratch> | undefined;

  for (const [axis, {length, stride}] of axes.slice(0, directionCount / 2).entries()) {
    if (length === 1) {
      nodes.push(
        createNode({
          id: `${id}-axis-${axis}-singleton`,
          variant: 'singleton-axis',
          bindings: [...occupancyBindings, ...fieldBindings],
          invocationCount: cellCount,
          body: /* wgsl */ `
  let cell = index;
  let distance = select(${MISSING}, 0u, ${occupiedExpression});
  let word = distancesOffset + cell * ${directionCount}u + ${2 * axis}u;
  distances[word] = distance;
  distances[word + 1u] = distance;`
        })
      );
      continue;
    }
    scan ??= createScanScratch();
    for (const direction of [0, 1]) {
      const lane = 2 * axis + direction;
      const prefix = `${id}-direction-${lane}`;
      const constants = {AXIS_LENGTH: length, AXIS_STRIDE: stride, REVERSE_LINE: direction};
      nodes.push(
        createNode({
          id: `${prefix}-prepare`,
          variant: 'prepare-direction',
          invocationCount: cellCount,
          constants,
          declarations: DIRECTION_WGSL,
          bindings: [
            ...occupancyBindings,
            getWGSLKernelBinding('scanValues', scan.values, 'read_write'),
            getWGSLKernelBinding('scanFlags', scan.flags, 'read_write')
          ],
          body: /* wgsl */ `
  let cell = getEmptySpaceScanCell(index);
  let occupied = ${occupiedExpression};
  let first = index % AXIS_LENGTH == 0u;
  // A line with no seed yet carries the high bit. An occupied cell resets to zero
  // and subsequent empty cells accumulate their distance to that seed.
  scanValues[scanValuesOffset + index] = select(select(1u, ${UNSEEDED}, first), 0u, occupied);
  scanFlags[scanFlagsOffset + index] = select(0u, 1u, first || occupied);`
        }),
        ...new GPUScan({
          id: `${prefix}-scan`,
          input: scan.values,
          segmentFlags: scan.flags,
          output: scan.prefix,
          mode: 'inclusive'
        }).getCommandNodes(graph),
        createNode({
          id: `${prefix}-scatter`,
          variant: 'scatter-direction',
          invocationCount: cellCount,
          constants,
          declarations: DIRECTION_WGSL,
          bindings: [getWGSLKernelBinding('scanPrefix', scan.prefix), ...fieldBindings],
          body: /* wgsl */ `
  let cell = getEmptySpaceScanCell(index);
  let distance = scanPrefix[scanPrefixOffset + index];
  distances[distancesOffset + cell * ${directionCount}u + ${lane}u] =
    select(distance, ${MISSING}, distance >= ${UNSEEDED});`
        })
      );
    }
  }

  if (output.chebyshevDistance) {
    nodes.push(
      ...createChebyshevNodes(
        graph,
        id,
        output.directionalDistances,
        output.chebyshevDistance,
        plan
      )
    );
  }
  nodes.push(
    createNode({
      id: `${id}-complete`,
      variant: 'publish-status',
      invocationCount: 1,
      bindings: [
        ...(input.complete ? [getWGSLKernelBinding('sourceComplete', input.complete)] : []),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write')
      ],
      body: `complete[completeOffset] = select(0u, 1u, ${sourceIsComplete});`
    })
  );
  return nodes;
}

function createChebyshevNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  directions: GPUEmptySpaceSkipFieldOutput['directionalDistances'],
  distance: NonNullable<GPUEmptySpaceSkipFieldOutput['chebyshevDistance']>,
  plan: EmptySpaceSkipPlan
): readonly GPUCommandNode<Parameters>[] {
  const {cellCount, directionCount, chebyshevPasses, treeLength} = plan;
  const createNode = (props: Omit<WGSLKernelProps<Parameters>, 'operation'>) =>
    createWGSLKernelNode(graph, {...props, operation: EMPTY_SPACE_SKIP_OPERATION});
  const directionsRead = getWGSLKernelBinding('distances', directions);
  const boxDistanceRead = getWGSLKernelBinding('boxDistance', distance);
  const boxDistanceWrite = getWGSLKernelBinding('boxDistance', distance, 'read_write');
  const readXDistance = (cell: string) => /* wgsl */ `
  let word = distancesOffset + ${cell} * ${directionCount}u;
  let axialDistance = min(distances[word], distances[word + 1u]);`;
  if (treeLength === 0) {
    return [
      createNode({
        id: `${id}-chebyshev-x`,
        variant: 'chebyshev-single-line',
        invocationCount: cellCount,
        bindings: [directionsRead, boxDistanceWrite],
        body: `${readXDistance('index')}
  boxDistance[boxDistanceOffset + index] = axialDistance;`
      })
    ];
  }

  const tree = createTransientView(graph, `${id}-line-tree`, 'uint32', treeLength);
  const treeWrite = getWGSLKernelBinding('lineTree', tree, 'read_write');
  const treeRead = getWGSLKernelBinding('lineTree', tree);
  const nodes: GPUCommandNode<Parameters>[] = [];
  for (const [pass, {length, stride, levels, leafCount, lineCount}] of chebyshevPasses.entries()) {
    const prefix = `${id}-chebyshev-${pass}`;
    const axisConstants = {AXIS_LENGTH: length, AXIS_STRIDE: stride, LEAF_COUNT: leafCount};
    const readLeaf =
      pass === 0
        ? `${readXDistance('cell')}
    inputDistance = axialDistance;`
        : 'inputDistance = boxDistance[boxDistanceOffset + cell];';
    nodes.push(
      createNode({
        id: `${prefix}-leaves`,
        variant: 'chebyshev-leaves',
        invocationCount: lineCount * leafCount,
        constants: axisConstants,
        declarations: `${LINE_INDEX_WGSL}\noverride LEAF_COUNT: u32;`,
        bindings: [pass === 0 ? directionsRead : boxDistanceRead, treeWrite],
        body: /* wgsl */ `
  let line = index / LEAF_COUNT;
  let coordinate = index % LEAF_COUNT;
  var inputDistance = ${MISSING};
  if (coordinate < AXIS_LENGTH) {
    let cell = getEmptySpaceLineCell(line, coordinate);
    ${readLeaf}
  }
  lineTree[lineTreeOffset + line * (2u * LEAF_COUNT) + LEAF_COUNT + coordinate] = inputDistance;`
      })
    );
    // Each dispatch reads the previous level and writes uniquely owned words at the next level.
    for (let levelWidth = leafCount / 2; levelWidth >= 1; levelWidth /= 2) {
      nodes.push(
        createNode({
          id: `${prefix}-parents-${levelWidth}`,
          variant: 'chebyshev-parents',
          invocationCount: lineCount * levelWidth,
          constants: {LEAF_COUNT: leafCount, LEVEL_WIDTH: levelWidth},
          declarations: 'override LEAF_COUNT: u32;\noverride LEVEL_WIDTH: u32;',
          bindings: [treeWrite],
          body: /* wgsl */ `
  let base = lineTreeOffset + index / LEVEL_WIDTH * (2u * LEAF_COUNT);
  let parent = LEVEL_WIDTH + index % LEVEL_WIDTH;
  let child = base + 2u * parent;
  lineTree[base + parent] = min(lineTree[child], lineTree[child + 1u]);`
        })
      );
    }
    nodes.push(
      createNode({
        id: `${prefix}-distance`,
        variant: 'chebyshev-distance',
        invocationCount: cellCount,
        constants: {...axisConstants, LEVEL_COUNT: levels},
        declarations: CHEBYSHEV_QUERY_WGSL,
        bindings: [treeRead, boxDistanceWrite],
        body: /* wgsl */ `
  let coordinate = (index / AXIS_STRIDE) % AXIS_LENGTH;
  let base = lineTreeOffset + getEmptySpaceCellLine(index) * (2u * LEAF_COUNT);
  boxDistance[boxDistanceOffset + index] = getEmptySpaceChebyshevDistance(base, coordinate);`
      })
    );
  }
  return nodes;
}
