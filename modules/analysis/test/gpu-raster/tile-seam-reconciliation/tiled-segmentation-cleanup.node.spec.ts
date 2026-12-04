// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPUSegmentationTopologyCleanupOutput} from '../../../src/raster-analysis/segmentation-topology-cleanup/gpu-segmentation-topology-cleanup';
import {
  GPUTiledSegmentationTopologyCleanup,
  type GPUTiledSegmentationTopologyCleanupProps
} from '../../../src/raster-analysis/tile-seam-reconciliation/gpu-tiled-segmentation-topology-cleanup';
import type {GPUTileSeamEvidence} from '../../../src/raster-analysis/tile-seam-reconciliation/tile-seam-evidence';
import {getSeamSegments} from '../../../src/raster-analysis/tile-seam-reconciliation/tile-seam-layout';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeTopologyCleanupOracle,
  MISSING
} from '../segmentation-topology-cleanup/segmentation-topology-cleanup-oracle';
import {getSeamGrid} from './tile-seam-oracle';
import {
  computeTiledSegmentationOracle,
  makeBlockedBridgeScene,
  makeFourTileScene,
  makeMissingObservationScene,
  makeMixedClassScene
} from './tiled-segmentation-cleanup-oracle';

const ID = 'tiled-cleanup-validation';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `tiled-cleanup-fixture-${serial++}`, format, length);
  const output = (length: number): GPUSegmentationTopologyCleanupOutput => ({
    classes: view('uint32', length),
    instanceIds: view('uint32', length),
    validity: view('uint32', length),
    status: {
      iterationCount: view('uint32', 1),
      converged: view('uint32', 1),
      iterationLimitReached: view('uint32', 1),
      complete: view('uint32', 1)
    }
  });
  const grid = getSeamGrid(4, 2);
  const bounds = [
    [0, 0, 2, 2],
    [2, 0, 4, 2]
  ] as const;
  const tiles = bounds.map(pixelBounds => ({
    pixelBounds,
    cleanup: output(4),
    seamEvidence: {kind: 'neighbor-mask', values: view('uint32', 4)} satisfies GPUTileSeamEvidence
  }));
  const props: GPUTiledSegmentationTopologyCleanupProps = {
    id: ID,
    grid,
    tiles,
    probability: {
      id: 'probability',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', 8)}
    },
    parameters: view('float32', 2),
    maximumIterations: 4,
    output: output(8)
  };
  return {device, graph, props, output, view};
}

it('validates bounds, evidence mode, raster planes and status with contributor-prefixed messages', () => {
  const {device, props, output, view} = makeFixture();
  const [first, second] = props.tiles;
  const refuse = (modified: GPUTiledSegmentationTopologyCleanupProps, message: string) =>
    expect(() => new GPUTiledSegmentationTopologyCleanup(modified)).toThrow(`${ID} ${message}`);
  try {
    refuse({...props, maximumIterations: 65}, 'maximumIterations must be an integer in [1, 64]');
    refuse({...props, tiles: []}, 'tiles.length must be an integer in [1, 256]');
    refuse(
      {...props, tiles: [42 as unknown as typeof first]},
      'tiles[0] must describe a tile core'
    );
    refuse(
      {...props, tiles: Array(257).fill(first)},
      'tiles.length must be an integer in [1, 256]'
    );
    refuse({...props, grid: getSeamGrid(511, 511)}, '(grid.width + 2) * (grid.height + 2)');
    refuse(
      {...props, tiles: [first, {...second, pixelBounds: first.pixelBounds}]},
      'tiles[1].pixelBounds must not overlap tiles[0].pixelBounds'
    );
    refuse(
      {...props, tiles: [first, {...second, pixelBounds: [2, 0, 5, 2]}]},
      'tiles[1].pixelBounds maximumColumn must be an integer in [3, 4]'
    );
    refuse(
      {...props, tiles: [first, {...second, seamEvidence: undefined}]},
      'tiles[1].seamEvidence is required for multiple tiles'
    );
    refuse(
      {...props, tiles: [first, {...second, seamEvidence: null as unknown as GPUTileSeamEvidence}]},
      'tiles[1].seamEvidence must supply border evidence'
    );
    for (const [seamEvidence, message] of [
      [
        {kind: 'watershed-equivalence', values: view('uint32', 4)},
        'tiles[1].seamEvidence must use the same mode on every tile'
      ],
      [{kind: 'proximity', values: view('uint32', 4)}, 'tiles[1].seamEvidence.kind must be'],
      [
        {kind: 'neighbor-mask', values: view('uint32', 3)},
        'tiles[1].seamEvidence.values must have 4 rows'
      ],
      [
        {kind: 'neighbor-mask', values: view('float32', 4)},
        'tiles[1].seamEvidence.values must be packed, uint32-aligned uint32'
      ]
    ] as const) {
      refuse(
        {...props, tiles: [first, {...second, seamEvidence: seamEvidence as GPUTileSeamEvidence}]},
        message
      );
    }
    refuse(
      {
        ...props,
        tiles: [first, {...second, cleanup: {...second.cleanup, instanceIds: view('uint32', 3)}}]
      },
      'tiles[1].cleanup.instanceIds must have 4 rows'
    );
    refuse(
      {
        ...props,
        tiles: [
          first,
          {
            ...second,
            cleanup: {
              ...second.cleanup,
              status: {...second.cleanup.status, complete: view('uint32', 2)}
            }
          }
        ]
      },
      'tiles[1].cleanup.status.complete must have 1 rows'
    );
    refuse({...props, parameters: view('float32', 1)}, 'parameters must have 2 rows');
    refuse(
      {...props, probability: {...props.probability, validity: view('uint32', 7)}},
      'probability.validity must have 8 rows'
    );
    refuse(
      {...props, output: {...props.output, classes: view('uint32', 7)}},
      'output.classes must have 8 rows'
    );
    refuse(
      {...props, output: {...props.output, validity: props.output.classes}},
      'output[2] chunk 0 logical byte ranges'
    );
    refuse(
      {
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, complete: first.cleanup.status.complete}
        }
      },
      'outputs must not share buffers with inputs: output.status.complete conflicts with tiles[0].cleanup.status.complete'
    );
    refuse(
      {
        ...props,
        grid: getSeamGrid(512, 2),
        tiles: Array.from({length: 256}, (_, index) => ({
          ...first,
          pixelBounds: [2 * index, 0, 2 * index + 2, 2] as const
        })),
        probability: {
          ...props.probability,
          storage: {kind: 'buffer', values: view('float32', 1024)}
        },
        maximumIterations: 64,
        output: output(1024)
      },
      'estimated command node count must be at most 32768'
    );
  } finally {
    device.destroy();
  }
});

it('assigns forward evidence to the correct endpoint at a four-tile junction', () => {
  const bounds = [
    [1, 1, 2, 2],
    [0, 0, 1, 1],
    [0, 1, 1, 2],
    [1, 0, 2, 1]
  ] as const;
  const tiles = bounds.map((pixelBounds, tileIndex) => ({
    pixelBounds,
    tileIndex,
    width: 1,
    height: 1,
    cellOffset: tileIndex
  }));
  const seams = getSeamSegments(tiles, 8);
  expect(seams).toHaveLength(6);
  expect(
    seams.map(({firstTileIndex, secondTileIndex, directionBit}) => [
      firstTileIndex,
      secondTileIndex,
      directionBit
    ])
  ).toEqual(
    expect.arrayContaining([
      [1, 3, 1],
      [2, 0, 1],
      [1, 2, 2],
      [3, 0, 2],
      [1, 0, 4],
      [3, 2, 8]
    ])
  );
});

it('declares evidence gating, checked staging and verbatim single-tile publication', () => {
  const {device, graph, props, output, view} = makeFixture();
  try {
    for (const kind of ['neighbor-mask', 'watershed-equivalence'] as const) {
      const tiles = props.tiles.map(tile => ({
        ...tile,
        seamEvidence: {kind, values: tile.seamEvidence!.values} as GPUTileSeamEvidence
      }));
      const id = `${ID}-${kind}`;
      const contributor = new GPUTiledSegmentationTopologyCleanup({...props, id, tiles});
      // Mode and bounds belong to the construction snapshot. The GPU view stays live.
      tiles[0].seamEvidence.kind =
        kind === 'neighbor-mask' ? 'watershed-equivalence' : 'neighbor-mask';
      tiles[0].seamEvidence.values = view('uint32', 2);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const maskIndex = nodes.findIndex(node => node.id === `${id}-observation-mask`);
      const localIndex = nodes.findIndex(node => node.id === `${id}-mask-instances-0`);
      const seamIndex = nodes.findIndex(node => node.id === `${id}-seam-border-0`);
      expect(maskIndex).toBeGreaterThanOrEqual(0);
      expect(localIndex).toBeGreaterThan(maskIndex);
      expect(seamIndex).toBeGreaterThan(localIndex);
      const source = getParsedKernelSources(
        nodes.filter(
          node =>
            node.id.endsWith('-border-0') ||
            node.id.endsWith('-assemble-tile-1') ||
            node.id.endsWith('-local-topology') ||
            node.id === `${id}-publish-complete`
        )
      );
      const border = source.get(`${id}-seam-border-0`);
      expect(border).toContain('firstEvidence[firstEvidenceOffset + (firstCell - 0u)]');
      expect(border).toContain(
        'categories[categoriesOffset + firstCell] == categories[categoriesOffset + secondCell]'
      );
      expect(source.get(`${id}-seam-local-topology`)).not.toContain('categoriesOffset');
      if (kind === 'neighbor-mask') {
        expect(border).toContain('& 1u) != 0u');
        expect(border).not.toContain('secondEvidence');
      } else {
        expect(border).toContain('!= 4294967295u');
        expect(border).toContain('secondEvidence[secondEvidenceOffset + (secondCell - 4u)]');
      }
      expect(source.get(`${id}-assemble-tile-1`)).toContain(
        'instances[instancesOffset + cell] = label + 1u'
      );
      expect(source.get(`${id}-publish-complete`)).toContain('seamWord & cleanupWord');
    }
    const single = new GPUTiledSegmentationTopologyCleanup({
      ...props,
      id: `${ID}-single`,
      tiles: [{pixelBounds: [0, 0, 4, 2], cleanup: output(8)}]
    });
    const copyNodes = single.getCommandNodes(graph);
    expect(copyNodes).toHaveLength(7);
    expect(copyNodes.every(node => node.id.startsWith(`${ID}-single-copy-`))).toBe(true);
    expect(getParsedKernelSources(copyNodes).get(`${ID}-single-copy-complete`)).toContain(
      'destination[destinationOffset] = source[sourceOffset]'
    );
  } finally {
    device.destroy();
  }
});

it('declares a two-tile graph with distinct seam result and internal status resources', () => {
  const {device, graph, props, output, view} = makeFixture();
  try {
    const operation = new GPUTiledSegmentationTopologyCleanup({
      ...props,
      grid: getSeamGrid(3, 1),
      tiles: ([0, 2] as const).map(column => ({
        pixelBounds: [column, 0, column + 1, 1] as const,
        cleanup: output(1),
        seamEvidence: {kind: 'neighbor-mask' as const, values: view('uint32', 1)}
      })),
      probability: {...props.probability, storage: {kind: 'buffer', values: view('float32', 3)}},
      output: output(3)
    });
    const nodes = operation.getCommandNodes(graph);
    expect(nodes.some(node => node.id === `${ID}-seam-initialize-control`)).toBe(true);
    expect(nodes.some(node => node.id === `${ID}-seam-publish-status`)).toBe(true);
    expect(nodes.some(node => node.id.includes('-border-'))).toBe(false);
    expect(nodes.length).toBeLessThanOrEqual(operation.estimatedCommandNodeCount);
    const probabilityKernelId = `${ID}-prepare-probabilities`;
    const source = getParsedKernelSources(
      nodes.filter(node => node.id === probabilityKernelId)
    ).get(probabilityKernelId);
    expect(source).toContain('fn getNaN() -> f32');
    expect(source).toContain('var effective = getNaN();');
    expect(source).not.toContain('bitcast<f32>(0x7fc00000u)');
  } finally {
    device.destroy();
  }
});

it.each([
  'neighbor-mask',
  'watershed-equivalence'
] as const)('%s floods four cores, repairs the enclosed hole, and keeps touching unlinked basins separate', kind => {
  for (const open of [false, true]) {
    const {monolithic, local, hole, ring, expectedInstances} = makeFourTileScene(kind, open);
    const tiles = local.map(({input, ...tile}) => ({
      ...tile,
      ...computeTopologyCleanupOracle(input)
    }));
    const tiled = computeTiledSegmentationOracle(monolithic, tiles, kind);
    const untiled = computeTopologyCleanupOracle(monolithic);
    expect(tiled.reconciled.slice(2, 4)).toEqual(open ? [3, 3] : [3, 4]);
    expect(ring.map(cell => tiled.reconciled[cell])).toEqual(ring.map(() => 8));
    expect(hole.map(cell => tiled.reconciled[cell])).toEqual([0, 0, 0, 0]);
    expect(tiled.instanceIds).toEqual(expectedInstances);
    expect(untiled.instanceIds).toEqual(expectedInstances);
    expect(tiled.classes).toEqual(untiled.classes);
    expect(tiled.validity).toEqual(Array<number>(36).fill(1));
    expect(tiled.complete).toBe(true);
  }
});

it('keeps authoritative tile decisions and gaps at a zero threshold', () => {
  const input = {
    width: 4,
    height: 1,
    probabilities: [0, 0.875, 0.5, 0.875],
    classes: [4, 0, 0, 9],
    instances: [1, 0, 0, 2],
    instanceCount: 4,
    probabilityThreshold: 0
  };
  const tiled = computeTiledSegmentationOracle(
    input,
    [
      {
        pixelBounds: [0, 0, 2, 1],
        classes: [4, 0],
        instanceIds: [1, 0],
        validity: [1, 1],
        evidence: [0, 0]
      },
      {pixelBounds: [3, 0, 4, 1], classes: [9], instanceIds: [2], validity: [1], evidence: [0]}
    ],
    'neighbor-mask'
  );
  expect(tiled.instanceIds).toEqual([1, 0, MISSING, 4]);
  expect(tiled.validity).toEqual([1, 1, 0, 1]);
});

it('globally prunes the second piece of a reconciled instance after a forbidden contact', () => {
  const {monolithic, local, expectedInstances} = makeBlockedBridgeScene();
  const tiles = local.map(({input, ...tile}) => ({
    ...tile,
    ...computeTopologyCleanupOracle(input)
  }));
  const tiled = computeTiledSegmentationOracle(monolithic, tiles, 'neighbor-mask');
  expect(tiled.reconciled.slice(5)).toEqual([6, 6, 6, 6, 6]);
  expect(tiled.instanceIds).toEqual(expectedInstances);
  expect(computeTopologyCleanupOracle(monolithic).instanceIds).toEqual(expectedInstances);
  expect(tiled.complete).toBe(true);
});

it.each([
  2, 3
] as const)('excludes missing observations before linking a width-%i tile', leftWidth => {
  const {input, local, expectedInstances} = makeMissingObservationScene(leftWidth);
  const tiles = local.map(({input: tileInput, ...tile}) => ({
    ...tile,
    ...computeTopologyCleanupOracle(tileInput)
  }));
  const tiled = computeTiledSegmentationOracle(input, tiles, 'neighbor-mask');
  expect(tiled.reconciled).toEqual(expectedInstances);
  expect(tiled.instanceIds).toEqual(expectedInstances);
  expect(tiled.validity).toEqual(input.validity);
});

it('keeps the two class-4 endpoints in the same local instance through class 9', () => {
  const {input, local, expectedInstances} = makeMixedClassScene();
  const tiles = local.map(({input: tileInput, ...tile}) => ({
    ...tile,
    ...computeTopologyCleanupOracle(tileInput)
  }));
  expect(tiles[0].instanceIds).toEqual([1, 1, 1]);
  const tiled = computeTiledSegmentationOracle(input, tiles, 'neighbor-mask');
  expect(tiled.reconciled).toEqual(expectedInstances);
  expect(tiled.instanceIds).toEqual(expectedInstances);
  expect(tiled.classes).toEqual([4, 9, 4, 0]);
});
