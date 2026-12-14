// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {Texture} from '@luma.gl/core/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {getMaskUnionNodes} from './instance-deduplication-mask-union';
import {
  getRasterLabelBandNodes,
  validateRasterGrid,
  validateRasterLabelBand
} from '../raster-band-utils';
import type {
  GPUInstanceDeduplicationMaskProps,
  GPUInstanceDeduplicationMaskTile
} from './gpu-instance-deduplication';
import {
  DEDUPLICATION_BACKGROUND,
  DEDUPLICATION_NO_OBSERVATION,
  DEFAULT_DEDUPLICATION_ITERATIONS,
  MAXIMUM_DEDUPLICATION_INSTANCE_COUNT,
  MAXIMUM_DEDUPLICATION_ITERATIONS,
  MAXIMUM_DEDUPLICATION_PAIR_CAPACITY,
  MAXIMUM_DEDUPLICATION_TILE_CELL_COUNT
} from './instance-deduplication-layout';

const OPERATION = 'GPUInstanceDeduplication';

type PlannedTile = GPUInstanceDeduplicationMaskTile & {
  grid: GPURasterMetadata;
  firstCell: number;
  firstInstance: number;
  cellCount: number;
};

type TileOverlap = {
  left: number;
  right: number;
  column: number;
  row: number;
  width: number;
  height: number;
};

export type InstanceDeduplicationMaskPlan = {
  tiles: readonly PlannedTile[];
  overlaps: readonly TileOverlap[];
  instanceCount: number;
  atlasCellCount: number;
  iterations: number;
};

export function planInstanceDeduplicationMasks(
  id: string,
  props: GPUInstanceDeduplicationMaskProps
): InstanceDeduplicationMaskPlan {
  const {grid} = props;
  validateRasterGrid(id, grid);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area',
    "grid.pixelInterpretation must be 'area'"
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine determinant must be finite and nonzero'
  );
  const maximumInstances = props.maximumInstances ?? MAXIMUM_DEDUPLICATION_INSTANCE_COUNT;
  validateCapacity(
    id,
    'maximumInstances',
    maximumInstances,
    0,
    MAXIMUM_DEDUPLICATION_INSTANCE_COUNT
  );
  validateCapacity(id, 'pairCapacity', props.pairCapacity, 0, MAXIMUM_DEDUPLICATION_PAIR_CAPACITY);
  const maximumIterations = props.maximumIterations ?? DEFAULT_DEDUPLICATION_ITERATIONS;
  validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_DEDUPLICATION_ITERATIONS);

  let atlasCellCount = 0;
  let instanceCount = 0;
  const tiles: PlannedTile[] = props.tiles.map((tile, index) => {
    const path = `tiles[${index}]`;
    validateCapacity(id, `${path}.columnOffset`, tile.columnOffset, 0, grid.width - 1);
    validateCapacity(id, `${path}.rowOffset`, tile.rowOffset, 0, grid.height - 1);
    validateCapacity(id, `${path}.width`, tile.width, 1, grid.width - tile.columnOffset);
    validateCapacity(id, `${path}.height`, tile.height, 1, grid.height - tile.rowOffset);
    validateCapacity(id, `${path}.instanceCount`, tile.instanceCount, 0, maximumInstances);
    const cellCount = tile.width * tile.height;
    const firstCell = atlasCellCount;
    const firstInstance = instanceCount;
    atlasCellCount += cellCount;
    instanceCount += tile.instanceCount;
    validateCapacity(
      id,
      'sum of tile cell counts',
      atlasCellCount,
      1,
      MAXIMUM_DEDUPLICATION_TILE_CELL_COUNT
    );
    validateCapacity(id, 'sum of tiles[].instanceCount', instanceCount, 0, maximumInstances);

    const tileGrid: GPURasterMetadata = {
      width: tile.width,
      height: tile.height,
      affine: [
        columnX,
        rowX,
        originX + columnX * tile.columnOffset + rowX * tile.rowOffset,
        columnY,
        rowY,
        originY + columnY * tile.columnOffset + rowY * tile.rowOffset
      ],
      pixelInterpretation: grid.pixelInterpretation,
      coordinateReferenceSystem: grid.coordinateReferenceSystem,
      level: grid.level
    };
    validateRequirement(
      id,
      tileGrid.affine.every(Number.isFinite),
      `${path} translated affine must be finite`
    );
    validateRequirement(
      id,
      tile.labels.format === 'uint32',
      `${path}.labels.format must be uint32`
    );
    if (tile.labels.storage.kind === 'buffer') {
      const valuesPath = `${path}.labels.storage.values`;
      validateSinglePackedView(
        tile.labels.storage.values,
        ['uint32'],
        {id, contributor: OPERATION},
        valuesPath
      );
      validateViewLength(id, valuesPath, tile.labels.storage.values, cellCount);
    } else {
      validateRequirement(
        id,
        tile.labels.storage.view?.texture != null,
        `${path}.labels.storage.view must be a graph texture view`
      );
      validateRequirement(
        id,
        (tile.labels.storage.view.texture.usage & Texture.SAMPLE) !== 0,
        `${path}.labels.storage.view.texture.usage must include Texture.SAMPLE`
      );
    }
    if (tile.labels.validity) {
      validateViewLength(id, `${path}.labels.validity`, tile.labels.validity, cellCount);
    }
    validateRasterLabelBand(`${id} ${path}.labels`, tile.labels, tileGrid);
    return {...tile, grid: tileGrid, firstCell, firstInstance, cellCount};
  });
  const overlaps: TileOverlap[] = [];
  for (const [left, leftTile] of tiles.entries()) {
    for (let right = left + 1; right < tiles.length; right++) {
      const rightTile = tiles[right];
      if (leftTile.instanceCount === 0 || rightTile.instanceCount === 0) continue;
      const column = Math.max(leftTile.columnOffset, rightTile.columnOffset);
      const row = Math.max(leftTile.rowOffset, rightTile.rowOffset);
      const width =
        Math.min(leftTile.columnOffset + leftTile.width, rightTile.columnOffset + rightTile.width) -
        column;
      const height =
        Math.min(leftTile.rowOffset + leftTile.height, rightTile.rowOffset + rightTile.height) -
        row;
      if (width > 0 && height > 0) overlaps.push({left, right, column, row, width, height});
    }
  }
  return {
    tiles,
    overlaps,
    instanceCount,
    atlasCellCount,
    iterations: overlaps.length > 0 && props.pairCapacity > 0 ? maximumIterations : 0
  };
}

export function getInstanceDeduplicationMaskNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUInstanceDeduplicationMaskProps,
  plan: InstanceDeduplicationMaskPlan
): GPUCommandNode<Parameters>[] {
  const {tiles, overlaps, instanceCount, atlasCellCount, iterations} = plan;
  const {pairCapacity, output} = props;
  const instanceSlots = Math.max(1, instanceCount);
  const pairSlots = instanceSlots ** 2;
  const marginalSlots = tiles.length * instanceSlots;
  const atlas = createTransientView(graph, `${id}-atlas`, 'uint32', atlasCellCount);
  const owners = createTransientView(graph, `${id}-owners`, 'uint32', instanceSlots);
  const invalidCells = createTransientView(graph, `${id}-invalid-cells`, 'uint32', 1);
  const roots = createTransientView(graph, `${id}-roots`, 'uint32', instanceSlots);
  const area = createTransientView(graph, `${id}-area`, 'uint32', instanceSlots);
  const state = createTransientView(graph, `${id}-mask-round-state`, 'uint32', 4);
  // Word zero records pair loss; word one records whether the threshold is usable.
  const pairStatus = createTransientView(graph, `${id}-pair-status`, 'uint32', 2);

  const background = `${DEDUPLICATION_BACKGROUND}u`;
  const unobserved = `${DEDUPLICATION_NO_OBSERVATION}u`;
  // The parameter view carries float32 bytes. Reading the word as u32 preserves its encoding.
  const thresholdBinding = {...binding('parameters', props.parameters), type: 'u32' as const};
  const thresholdDeclarations = /* wgsl */ `
fn usableThreshold(bits: u32) -> bool {
  return bits <= 0x3f800000u || bits == 0x80000000u;
}
`;
  const exactComparison =
    UINT64_WGSL +
    /* wgsl */ `
fn exceedsMaskThreshold(intersection: u32, unionArea: u32, threshold: u32) -> bool {
  let exponent = (threshold >> 23u) & 0xffu;
  // Subnormal thresholds and zero are smaller than any positive IoU under the cell limit.
  if (exponent == 0u) { return intersection != 0u; }
  let significand = (threshold & 0x007fffffu) | 0x00800000u;
  // An integer exceeds threshold * union exactly when it exceeds its integer floor.
  let scaledUnion = multiplyUint32Wide(unionArea, significand);
  return intersection > shiftRightUint64(scaledUnion, 150u - exponent).y;
}
`;
  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-clear-invalid-cells`,
      operation: OPERATION,
      view: invalidCells,
      type: 'u32',
      value: '0u'
    }),
    createFillNode(graph, {
      id: `${id}-clear-area`,
      operation: OPERATION,
      view: area,
      type: 'u32',
      value: '0u'
    })
  ];

  for (const [tileIndex, tile] of tiles.entries()) {
    const source = getRasterLabelBandNodes(
      graph,
      `${id}-source-${tileIndex}`,
      tile.labels,
      tile.grid
    );
    nodes.push(
      ...source.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-pack-tile-${tileIndex}`,
        operation: OPERATION,
        invocationCount: Math.max(tile.cellCount, tile.instanceCount),
        bindings: [
          binding('sourceLabels', source.band.storage.values),
          binding('sourceValidity', source.band.validity!),
          binding('atlas', atlas, 'read_write'),
          binding('owners', owners, 'read_write'),
          binding('invalidCells', invalidCells, 'atomic')
        ],
        body: /* wgsl */ `
if (index < ${tile.instanceCount}u) {
  owners[ownersOffset + ${tile.firstInstance}u + index] = ${tileIndex}u;
}
if (index >= ${tile.cellCount}u) { return; }
let label = sourceLabels[sourceLabelsOffset + index];
var stored = ${unobserved};
if (sourceValidity[sourceValidityOffset + index] != 0u) {
  if (label < ${tile.instanceCount}u) {
    stored = ${tile.firstInstance}u + label;
  } else if (label == ${background}) {
    stored = ${background};
  } else {
    atomicAdd(&invalidCells[invalidCellsOffset], 1u);
  }
}
atlas[atlasOffset + ${tile.firstCell}u + index] = stored;`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-mask-initialize-roots`,
      operation: OPERATION,
      invocationCount: instanceSlots,
      bindings: [binding('roots', roots, 'read_write')],
      body: 'roots[rootsOffset + index] = index;'
    })
  );
  if (overlaps.length > 0) {
    const intersections = createTransientView(graph, `${id}-intersections`, 'uint32', pairSlots);
    const marginals = createTransientView(graph, `${id}-marginals`, 'uint32', marginalSlots);
    const eligible = createTransientView(graph, `${id}-eligible-pairs`, 'uint32', pairSlots);
    const prefix = createTransientView(graph, `${id}-pair-prefix`, 'uint32', pairSlots);
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-intersections`,
        operation: OPERATION,
        view: intersections,
        type: 'u32',
        value: '0u'
      }),
      createFillNode(graph, {
        id: `${id}-clear-marginals`,
        operation: OPERATION,
        view: marginals,
        type: 'u32',
        value: '0u'
      })
    );
    for (const {left, right, column, row, width, height} of overlaps) {
      const leftTile = tiles[left];
      const rightTile = tiles[right];
      const leftFirst =
        leftTile.firstCell +
        (row - leftTile.rowOffset) * leftTile.width +
        column -
        leftTile.columnOffset;
      const rightFirst =
        rightTile.firstCell +
        (row - rightTile.rowOffset) * rightTile.width +
        column -
        rightTile.columnOffset;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-overlap-${left}-${right}`,
          operation: OPERATION,
          invocationCount: width * height,
          bindings: [
            binding('atlas', atlas),
            binding('intersections', intersections, 'atomic'),
            binding('marginals', marginals, 'atomic')
          ],
          body: /* wgsl */ `
let column = index % ${width}u;
let row = index / ${width}u;
let leftLabel = atlas[atlasOffset + ${leftFirst}u + row * ${leftTile.width}u + column];
let rightLabel = atlas[atlasOffset + ${rightFirst}u + row * ${rightTile.width}u + column];
if (leftLabel == ${unobserved} || rightLabel == ${unobserved}) { return; }
if (leftLabel < ${instanceCount}u) {
  atomicAdd(&marginals[marginalsOffset + ${right * instanceSlots}u + leftLabel], 1u);
}
if (rightLabel < ${instanceCount}u) {
  atomicAdd(&marginals[marginalsOffset + ${left * instanceSlots}u + rightLabel], 1u);
}
if (leftLabel < ${instanceCount}u && rightLabel < ${instanceCount}u) {
  atomicAdd(&intersections[intersectionsOffset + leftLabel * ${instanceSlots}u + rightLabel], 1u);
}`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-threshold-pairs`,
        operation: OPERATION,
        invocationCount: pairSlots,
        bindings: [
          binding('intersections', intersections),
          binding('marginals', marginals),
          binding('owners', owners),
          thresholdBinding,
          binding('eligible', eligible, 'read_write')
        ],
        declarations: thresholdDeclarations + exactComparison,
        body: /* wgsl */ `
let intersection = intersections[intersectionsOffset + index];
let threshold = parameters[parametersOffset];
var qualifies = 0u;
if (intersection != 0u && usableThreshold(threshold)) {
  let leftLabel = index / ${instanceSlots}u;
  let rightLabel = index % ${instanceSlots}u;
  let leftTile = owners[ownersOffset + leftLabel];
  let rightTile = owners[ownersOffset + rightLabel];
  let leftSize = marginals[marginalsOffset + rightTile * ${instanceSlots}u + leftLabel];
  let rightSize = marginals[marginalsOffset + leftTile * ${instanceSlots}u + rightLabel];
  let unionArea = leftSize + rightSize - intersection;
  qualifies = u32(exceedsMaskThreshold(intersection, unionArea, threshold));
}
eligible[eligibleOffset + index] = qualifies;`
      }),
      ...new GPUScan({
        id: `${id}-scan-pairs`,
        input: eligible,
        output: prefix,
        mode: 'inclusive'
      }).getCommandNodes(graph)
    );

    if (iterations > 0) {
      nodes.push(
        ...getMaskUnionNodes(graph, {
          id,
          maximumIterations: iterations,
          eligible,
          prefix,
          roots,
          state,
          pairCapacity
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-pair-status`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          binding('prefix', prefix),
          thresholdBinding,
          binding('pairStatus', pairStatus, 'read_write')
        ],
        declarations: thresholdDeclarations,
        body: /* wgsl */ `
pairStatus[pairStatusOffset] = u32(prefix[prefixOffset + ${pairSlots - 1}u] > ${pairCapacity}u);
pairStatus[pairStatusOffset + 1u] = u32(usableThreshold(parameters[parametersOffset]));`
      })
    );
  } else {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-no-pairs`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [thresholdBinding, binding('pairStatus', pairStatus, 'read_write')],
        declarations: thresholdDeclarations,
        body: /* wgsl */ `
pairStatus[pairStatusOffset] = 0u;
pairStatus[pairStatusOffset + 1u] = u32(usableThreshold(parameters[parametersOffset]));`
      })
    );
  }

  if (iterations === 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-trivial-convergence`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [binding('state', state, 'read_write')],
        body: 'state[stateOffset] = 1u; state[stateOffset + 1u] = 0u;'
      })
    );
  }
  if (instanceCount > 0) {
    // Each tile votes only where no earlier tile already observes this component at this pixel.
    for (const [tileIndex, tile] of tiles.entries()) {
      if (tile.instanceCount === 0) continue;
      const preceding = overlaps.filter(overlap => overlap.right === tileIndex);
      const earlierTileChecks = preceding
        .map(({left, column, row, width, height}) => {
          const earlier = tiles[left];
          return /* wgsl */ `
if (column >= ${column}u && column < ${column + width}u && row >= ${row}u && row < ${row + height}u) {
  let earlierLabel = atlas[atlasOffset + ${earlier.firstCell}u +
    (row - ${earlier.rowOffset}u) * ${earlier.width}u + (column - ${earlier.columnOffset}u)];
  if (earlierLabel < ${instanceCount}u && roots[rootsOffset + earlierLabel] == root) { return; }
}`;
        })
        .join('\n');
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-tile-area-${tileIndex}`,
          operation: OPERATION,
          invocationCount: tile.cellCount,
          bindings: [
            binding('atlas', atlas),
            binding('roots', roots),
            binding('area', area, 'atomic')
          ],
          body: /* wgsl */ `
let label = atlas[atlasOffset + ${tile.firstCell}u + index];
if (label >= ${instanceCount}u) { return; }
let root = roots[rootsOffset + label];
let column = ${tile.columnOffset}u + index % ${tile.width}u;
let row = ${tile.rowOffset}u + index / ${tile.width}u;
${earlierTileChecks}
atomicAdd(&area[areaOffset + root], 1u);`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-mask-results`,
        operation: OPERATION,
        invocationCount: instanceCount,
        bindings: [
          binding('roots', roots),
          binding('area', area),
          binding('globalIds', output.globalIds, 'read_write'),
          binding('mergedArea', output.mergedArea, 'read_write')
        ],
        body: /* wgsl */ `
let root = roots[rootsOffset + index];
globalIds[globalIdsOffset + index] = root;
mergedArea[mergedAreaOffset + index] = area[areaOffset + root];`
      })
    );
  }
  const {status} = output;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-mask-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('invalidCells', invalidCells),
        binding('pairStatus', pairStatus),
        binding('state', state),
        binding('candidateOverflow', status.candidateOverflow, 'read_write'),
        binding('invalidCount', status.invalidCount, 'read_write'),
        binding('complete', status.complete, 'read_write')
      ],
      body: /* wgsl */ `
let lostPairs = pairStatus[pairStatusOffset];
let didConverge = state[stateOffset];
let invalid = invalidCells[invalidCellsOffset];
candidateOverflow[candidateOverflowOffset] = lostPairs;
invalidCount[invalidCountOffset] = invalid;
complete[completeOffset] = u32(didConverge != 0u && lostPairs == 0u && invalid == 0u && pairStatus[pairStatusOffset + 1u] != 0u);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-iteration-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('state', state),
        binding('iterationCount', status.iterationCount, 'read_write'),
        binding('converged', status.converged, 'read_write'),
        binding('iterationLimitReached', status.iterationLimitReached, 'read_write')
      ],
      body: /* wgsl */ `
let didConverge = state[stateOffset];
iterationCount[iterationCountOffset] = state[stateOffset + 1u];
converged[convergedOffset] = didConverge;
iterationLimitReached[iterationLimitReachedOffset] = 1u - didConverge;`
    })
  );
  return nodes;
}
