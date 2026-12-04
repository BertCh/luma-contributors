// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUTileSeamReconciliation,
  type GPUTileSeamReconciliationProps
} from '../../../src/raster-analysis/tile-seam-reconciliation/gpu-tile-seam-reconciliation';
import {getSeamSegments} from '../../../src/raster-analysis/tile-seam-reconciliation/tile-seam-layout';
import {getGPUTileSeamReconciliationParameterValues} from '../../../src/raster-analysis/tile-seam-reconciliation/tile-seam-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeUntiledLabels,
  CORNER_CLASSES,
  CORNER_TILES,
  createPartitionedTiles,
  getSeamGrid,
  MISSING,
  RAGGED_CLASSES,
  RAGGED_TILES,
  reconcileSeamsOnCPU,
  SHIFTED_TILES,
  sliceSeamTile
} from './tile-seam-oracle';

const ID = 'seam-validation';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'sint32'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${serial++}`, format, length);
  const scalar = () => view('uint32', 1);
  const bounds = [
    [0, 0, 2, 2],
    [2, 0, 4, 2]
  ] as const;
  const tiles = bounds.map((pixelBounds, tileIndex) => ({
    pixelBounds,
    labels: {
      id: 'labels',
      format: 'uint32' as const,
      storage: {kind: 'buffer' as const, values: view('uint32', 4)},
      validity: view('uint32', 4)
    },
    classes: {
      id: 'classes',
      format: 'uint32' as const,
      storage: {kind: 'buffer' as const, values: view('uint32', 4)},
      validity: view('uint32', 4)
    },
    parameters: view('uint32', 3),
    inputComplete: tileIndex === 0 ? scalar() : undefined
  }));
  const output = {
    tiles: bounds.map(() => ({labels: view('uint32', 4), validity: view('uint32', 4)})),
    status: {
      iterationCount: scalar(),
      converged: scalar(),
      iterationLimitReached: scalar(),
      complete: scalar(),
      inputIncomplete: scalar()
    }
  };
  const props = {
    id: ID,
    grid: getSeamGrid(4, 2),
    tiles,
    connectivity: 4 as const,
    output,
    maximumIterations: 3
  };
  return {device, graph, props, view};
}

it('names invalid tile geometry, shape and solver budget', () => {
  const {device, props} = createFixture();
  const invalid = (modified: GPUTileSeamReconciliationProps, message: string) =>
    expect(() => new GPUTileSeamReconciliation(modified)).toThrow(`${ID} ${message}`);
  const [first, second] = props.tiles;
  try {
    invalid({...props, grid: getSeamGrid(0, 2)}, 'grid dimensions must be positive integers');
    invalid(
      {...props, grid: getSeamGrid(0x100000000, 1)},
      'grid cell count (4294967296) must be at most 4294967295'
    );
    invalid(
      {...props, grid: {...props.grid, affine: [1, 0, 0, 0, NaN, 0]}},
      'grid affine must be six finite values'
    );
    invalid(
      {
        ...props,
        grid: getSeamGrid(65536, 32769),
        connectivity: 8,
        tiles: [{...first, pixelBounds: [0, 0, 65536, 32769]}, second]
      },
      'tiles cell count must be at most 2147483648'
    );
    invalid({...props, connectivity: 6 as 4}, 'connectivity must be 4 or 8');
    invalid(
      {...props, localRegionKey: 'class' as 'label'},
      'localRegionKey must be label-and-class or label'
    );
    for (const maximumIterations of [0, 1.5, 1025]) {
      invalid({...props, maximumIterations}, 'maximumIterations must be an integer in [1, 1024]');
    }
    invalid({...props, tiles: []}, 'tiles.length must be an integer in [1, 256]');
    invalid(
      {...props, tiles: [42 as unknown as typeof first, second]},
      'tiles[0] must describe a raster tile core'
    );
    invalid(
      {...props, tiles: new Array(257).fill(first)},
      'tiles.length must be an integer in [1, 256]'
    );
    invalid(
      {
        ...props,
        tiles: [{...first, pixelBounds: [0, 0, 2] as unknown as typeof first.pixelBounds}, second]
      },
      'tiles[0].pixelBounds must contain four integer coordinates'
    );
    invalid(
      {...props, tiles: [{...first, pixelBounds: [-1, 0, 2, 2]}, second]},
      'tiles[0].pixelBounds minimumColumn must be an integer in [0, 3]'
    );
    invalid(
      {...props, tiles: [{...first, pixelBounds: [0, -1, 2, 2]}, second]},
      'tiles[0].pixelBounds minimumRow must be an integer in [0, 1]'
    );
    invalid(
      {...props, tiles: [first, {...second, pixelBounds: [2, 0, 5, 2]}]},
      'tiles[1].pixelBounds maximumColumn must be an integer in [3, 4]'
    );
    invalid(
      {...props, tiles: [first, {...second, pixelBounds: [2, 0, 4, 0]}]},
      'tiles[1].pixelBounds maximumRow must be an integer in [1, 2]'
    );
    invalid(
      {...props, tiles: [first, {...second, pixelBounds: [1, 0, 3, 2]}]},
      'tiles[1].pixelBounds must not overlap tiles[0].pixelBounds'
    );
    invalid(
      {...props, output: {...props.output, tiles: []}},
      'output.tiles.length must be an integer in [2, 2]'
    );
  } finally {
    device.destroy();
  }
});

it('refuses invalid band formats, layouts, masks, status destinations and aliases', () => {
  const {device, props, view} = createFixture();
  const [first, second] = props.tiles;
  const {output} = props;
  const invalid = (modified: GPUTileSeamReconciliationProps, message: string) =>
    expect(() => new GPUTileSeamReconciliation(modified)).toThrow(`${ID} ${message}`);
  try {
    const signedClasses = {
      ...second.classes,
      format: 'sint32' as const,
      storage: {kind: 'buffer' as const, values: view('sint32', 4)}
    };
    invalid(
      {...props, tiles: [first, {...second, classes: signedClasses}]},
      'tiles[1].classes.format must be uint32'
    );
    invalid(
      {
        ...props,
        tiles: [
          {
            ...first,
            labels: {
              ...first.labels,
              storage: {
                kind: 'buffer',
                values: view('sint32', 4) as unknown as typeof first.labels.storage.values
              }
            }
          },
          second
        ]
      },
      'tiles[0].labels.storage.values must be packed, uint32-aligned uint32 GPU data'
    );
    invalid(
      {...props, tiles: [{...first, labels: {...first.labels, scale: 2}}, second]},
      'tiles[0].labels.scale and offset must be identity (1 and 0)'
    );
    invalid(
      {...props, tiles: [{...first, labels: {...first.labels, noDataValue: -1}}, second]},
      'tiles[0].labels.noDataValue must be an integer in [0, 4294967295]'
    );
    invalid(
      {
        ...props,
        tiles: [
          {
            ...first,
            labels: {
              ...first.labels,
              storage: {kind: 'texture'} as unknown as typeof first.labels.storage
            }
          },
          second
        ]
      },
      'tiles[0].labels.storage.kind must be buffer'
    );
    invalid(
      {
        ...props,
        tiles: [
          {
            ...first,
            labels: {...first.labels, storage: {kind: 'buffer', values: view('uint32', 2)}}
          },
          second
        ]
      },
      'tiles[0].labels.storage.values must have 4 rows'
    );
    invalid(
      {
        ...props,
        tiles: [{...first, classes: {...first.classes, validity: view('uint32', 3)}}, second]
      },
      'tiles[0].classes.validity must have 4 rows'
    );
    invalid(
      {...props, tiles: [{...first, inputComplete: view('uint32', 2)}, second]},
      'tiles[0].inputComplete must have 1 rows'
    );
    invalid(
      {...props, tiles: [{...first, parameters: view('uint32', 2)}, second]},
      'tiles[0].parameters must have 3 rows'
    );
    invalid(
      {
        ...props,
        output: {
          ...output,
          tiles: [{...output.tiles[0], validity: view('uint32', 3)}, output.tiles[1]]
        }
      },
      'output.tiles[0].validity must have 4 rows'
    );
    invalid(
      {...props, output: {...output, status: {...output.status, converged: view('uint32', 2)}}},
      'output.status.converged must have 1 rows'
    );
    const unsupported = {...output.status, overflow: view('uint32', 1)};
    invalid(
      {...props, output: {...output, status: unsupported}},
      'output.status.overflow has no writer'
    );
    invalid(
      {
        ...props,
        output: {
          ...output,
          tiles: [{...output.tiles[0], labels: first.labels.storage.values}, output.tiles[1]]
        }
      },
      'outputs must not share buffers with inputs: output.tiles[0].labels conflicts with tiles[0].labels.storage.values'
    );
    expect(
      () =>
        new GPUTileSeamReconciliation({
          ...props,
          output: {...output, tiles: [output.tiles[0], output.tiles[0]]}
        })
    ).toThrow(/^seam-validation .*output\.tiles\[.*overlap/);
  } finally {
    device.destroy();
  }
});

it('checks graph membership and scratch binding size before declaring nodes', () => {
  const {device, graph, props} = createFixture();
  try {
    const operation = new GPUTileSeamReconciliation(props);
    expect(() => operation.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      `${ID} views must belong to the target graph`
    );
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 28});
    expect(() => operation.getCommandNodes(graph)).toThrow(/^seam-validation .*tile cell plane/);
  } finally {
    device.destroy();
  }
});

it('checks the separate binding for indexed seam candidate pairs', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const bounds = [
      [0, 0, 1, 6],
      [1, 0, 2, 6]
    ] as const;
    const tiles = props.tiles.map((tile, index) => ({
      ...tile,
      pixelBounds: bounds[index],
      labels: {
        ...tile.labels,
        storage: {kind: 'buffer' as const, values: view('uint32', 6)},
        validity: undefined
      },
      classes: {
        ...tile.classes,
        storage: {kind: 'buffer' as const, values: view('uint32', 6)},
        validity: undefined
      }
    }));
    const operation = new GPUTileSeamReconciliation({
      ...props,
      grid: getSeamGrid(2, 6),
      tiles,
      connectivity: 8,
      output: {
        ...props.output,
        tiles: bounds.map(() => ({labels: view('uint32', 6), validity: view('uint32', 6)}))
      }
    });
    // Twelve cell words fit. The six rows and ten shifted diagonals require sixteen pairs.
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 64});
    expect(() => operation.getCommandNodes(graph)).toThrow(
      /^seam-validation .*seam candidate pairs/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots nested ports and gates separated root proposals and commits', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const operation = new GPUTileSeamReconciliation(props);
    const originalLabels = props.output.tiles[0].labels;
    props.tiles.reverse();
    props.output.tiles[0].labels = view('uint32', 1);
    props.maximumIterations = 1025;
    const nodes = operation.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(operation.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.includes('-border-'))).toHaveLength(1);
    const publish = nodes.find(node => node.id === `${ID}-publish-tile-0`);
    expect(
      publish?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalLabels &&
          resource.usage === 'storage-read-write'
      )
    ).toBe(true);
    const proposals = nodes.filter(node => node.id.endsWith('-propose'));
    expect(proposals).toHaveLength(3);
    for (const node of proposals) {
      expect(node).toMatchObject({type: 'compute', condition: {source: 'gpu', mode: 'indirect'}});
    }
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-pack-tile-0`)).toContain('labelValidityOffset + index');
    expect(sources.get(`${ID}-pack-tile-0`)).toContain('category != settings[settingsOffset + 2u]');
    expect(sources.get(`${ID}-local-topology`)).toContain('step < 32u');
    expect(sources.get(`${ID}-border-0`)).toContain(
      'categories[categoriesOffset + firstCell] == categories[categoriesOffset + secondCell]'
    );
    expect(sources.get(`${ID}-border-0`)).toContain('anchors[anchorsOffset + secondCell]');
    expect(sources.get(`${ID}-iteration-0-propose`)).toContain(
      'parents[parentsOffset + firstRoot] != firstRoot'
    );
    expect(sources.get(`${ID}-iteration-0-propose`)).not.toContain('atomicMin(&parents');
    expect(sources.get(`${ID}-iteration-0-snapshot`)).toContain(
      'previousParents[previousParentsOffset + index] = parents[parentsOffset + index]'
    );
    const commit = sources.get(`${ID}-iteration-0-commit`);
    expect(commit).toContain('if (parent == index)');
    expect(commit).toContain('= previousParents[previousParentsOffset + parent]');
    expect(commit).not.toContain('atomicLoad(&parents');
    expect(sources.get(`${ID}-minimum-tile-1`)).toContain('row * 4u + column');
  } finally {
    device.destroy();
  }
});

it('declares no seam or union work for a single core', () => {
  const {device, graph, props} = createFixture();
  try {
    const nodes = new GPUTileSeamReconciliation({
      ...props,
      tiles: [props.tiles[0]],
      output: {...props.output, tiles: [props.output.tiles[0]]}
    }).getCommandNodes(graph);
    expect(nodes.some(node => /-(border|iteration|flatten)-/.test(node.id))).toBe(false);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-initialize-control`)).toContain('converged[convergedOffset] = 1u');
  } finally {
    device.destroy();
  }
});

it('packs unsigned label nodata and signed class bits with independent enable flags', () => {
  const pack = getGPUTileSeamReconciliationParameterValues;
  expect(
    Array.from(pack({classFormat: 'sint32', labelNoDataValue: 0, classNoDataValue: -9}))
  ).toEqual([3, 0, 0xfffffff7]);
  expect(Array.from(pack({classFormat: 'sint32', classNoDataValue: -8}))).toEqual([
    2, 0, 0xfffffff8
  ]);
  expect(Array.from(pack({classFormat: 'uint32', labelNoDataValue: 19}))).toEqual([1, 19, 0]);
  expect(Array.from(pack({classFormat: 'uint32'}))).toEqual([0, 0, 0]);
  expect(() => pack({classFormat: 'float32' as 'sint32'})).toThrow(
    'getGPUTileSeamReconciliationParameterValues classFormat must be uint32 or sint32'
  );
  expect(() => pack({classFormat: 'uint32', classNoDataValue: -1})).toThrow(
    'classNoDataValue must be an integer'
  );
  expect(() => pack({classFormat: 'sint32', labelNoDataValue: -1})).toThrow(
    'labelNoDataValue must be an integer'
  );
});

it('enumerates every forward cross-tile neighbor exactly once on ragged and junction layouts', () => {
  for (const bounds of [CORNER_TILES, RAGGED_TILES, SHIFTED_TILES]) {
    let cellOffset = 0;
    const cells: {column: number; row: number; tileIndex: number}[] = [];
    const layouts = bounds.map((pixelBounds, tileIndex) => {
      const [left, top, right, bottom] = pixelBounds;
      const layout = {
        pixelBounds,
        tileIndex,
        width: right - left,
        height: bottom - top,
        cellOffset
      };
      for (let row = top; row < bottom; row++) {
        for (let column = left; column < right; column++) cells.push({column, row, tileIndex});
      }
      cellOffset += layout.width * layout.height;
      return layout;
    });
    for (const connectivity of [4, 8] as const) {
      const seams = getSeamSegments(layouts, connectivity);
      const actual = seams.flatMap(seam =>
        Array.from(
          {length: seam.length},
          (_, index) =>
            `${seam.firstCell + index * seam.firstStride}/${seam.secondCell + index * seam.secondStride}`
        )
      );
      expect(
        seams.flatMap(seam =>
          Array.from({length: seam.length}, (_, index) => seam.pairOffset + index)
        )
      ).toEqual(Array.from({length: actual.length}, (_, index) => index));
      const offsets =
        connectivity === 4
          ? [
              [1, 0],
              [0, 1]
            ]
          : [
              [1, 0],
              [0, 1],
              [1, 1],
              [-1, 1]
            ];
      const expected = cells.flatMap((first, firstIndex) =>
        cells.flatMap((second, secondIndex) => {
          if (first.tileIndex === second.tileIndex) return [];
          const direction = offsets.findIndex(
            ([column, row]) =>
              second.column - first.column === column && second.row - first.row === row
          );
          return direction < 0 ? [] : [`${firstIndex}/${secondIndex}`];
        })
      );
      expect(actual.sort()).toEqual(expected.sort());
    }
  }
});

it('the oracle joins remote minima transitively, preserves separate classes, and treats corner links as diagonal', () => {
  const raggedGrid = getSeamGrid(6, 5);
  const tiles = createPartitionedTiles(6, RAGGED_CLASSES, RAGGED_TILES, 4);
  const expected = [
    0,
    0,
    MISSING,
    3,
    3,
    3,
    MISSING,
    0,
    0,
    0,
    MISSING,
    3,
    0,
    0,
    MISSING,
    0,
    0,
    3,
    MISSING,
    MISSING,
    MISSING,
    0,
    MISSING,
    MISSING,
    24,
    24,
    MISSING,
    0,
    MISSING,
    MISSING
  ];
  expect(computeUntiledLabels(6, 5, RAGGED_CLASSES, 4)).toEqual(expected);
  expect(reconcileSeamsOnCPU(raggedGrid, tiles, 4).map(tile => tile.labels)).toEqual(
    RAGGED_TILES.map(bounds => sliceSeamTile(6, expected, bounds))
  );
  const cornerGrid = getSeamGrid(2, 2);
  const corners = createPartitionedTiles(2, CORNER_CLASSES, CORNER_TILES, 4);
  expect(reconcileSeamsOnCPU(cornerGrid, corners, 4).map(tile => tile.labels)).toEqual([
    [3],
    [1],
    [2],
    [0]
  ]);
  expect(reconcileSeamsOnCPU(cornerGrid, corners, 8).map(tile => tile.labels)).toEqual([
    [0],
    [1],
    [1],
    [0]
  ]);
});
