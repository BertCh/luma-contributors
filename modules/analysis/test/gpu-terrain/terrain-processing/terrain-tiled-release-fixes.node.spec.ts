// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {
  GPUTerrainTiledFlow,
  type GPUTerrainFlowTile
} from '../../../src/gpu-terrain/terrain-processing/gpu-terrain-tiled-flow';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const GRID = {
  width: 2,
  height: 1,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'area'
} as const;

function makeTile(graph: GPUCommandGraph, column: number): GPUTerrainFlowTile {
  return {
    column,
    row: 0,
    width: 1,
    height: 1,
    owned: [0, 0, 1, 1],
    flowDirections: createTransientView(graph, `directions-${column}`, 'uint32', 1),
    runoff: createTransientView(graph, `runoff-${column}`, 'float32', 1),
    streams: createTransientView(graph, `streams-${column}`, 'uint32', 1),
    output: {
      accumulation: createTransientView(graph, `accumulation-${column}`, 'float32', 1),
      status: createTransientView(graph, `status-${column}`, 'uint32', 1),
      reachIds: createTransientView(graph, `reach-ids-${column}`, 'uint32', 1)
    }
  };
}

describe.each(['resident', 'tiled'] as const)('%s tiled-flow route', execution => {
  it('rejects complete on the original aggregate status map', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const tiles = [makeTile(graph, 0), makeTile(graph, 1)];
      const converged = createTransientView(graph, 'converged', 'uint32', 1);
      const complete = createTransientView(graph, 'complete', 'uint32', 1);
      const status = {converged, complete};
      const inheritedStatus: typeof status = Object.create(
        Object.defineProperty({converged}, 'complete', {value: complete})
      );

      for (const suppliedStatus of [status, inheritedStatus]) {
        expect(
          () =>
            new GPUTerrainTiledFlow({
              grid: GRID,
              tiles,
              execution,
              output: {status: suppliedStatus}
            })
        ).toThrow('terrain-tiled-flow output.status.complete has no writer');
      }
    } finally {
      device.destroy();
    }
  });

  it('captures inherited aggregate status fields and declares writers for all three', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const tiles = [makeTile(graph, 0), makeTile(graph, 1)];
      const views = {
        converged: createTransientView(graph, 'converged', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'iteration-limit-reached', 'uint32', 1),
        invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)
      };
      class AggregateStatus {
        get converged() {
          return views.converged;
        }
        get iterationLimitReached() {
          return views.iterationLimitReached;
        }
        get invalidCount() {
          return views.invalidCount;
        }
      }
      const output = {status: new AggregateStatus()};
      const contributor = new GPUTerrainTiledFlow({grid: GRID, tiles, execution, output});
      output.status = {...views, converged: createTransientView(graph, 'replacement', 'uint32', 1)};
      const nodes = contributor.getCommandNodes(graph);

      for (const [name, view] of Object.entries(views)) {
        expect(contributor.props.output?.status[name as keyof typeof views]).toBe(view);
        expect(
          nodes.some(node =>
            node.resources?.some(
              resource =>
                'buffer' in resource &&
                resource.buffer === view &&
                resource.usage === 'storage-read-write'
            )
          ),
          `writer for output.status.${name}`
        ).toBe(true);
      }
    } finally {
      device.destroy();
    }
  });

  it.each([
    ['flowDirections', 'uint32', 'sint32'],
    ['runoff', 'float32', 'uint32'],
    ['streams', 'uint32', 'float32'],
    ['output.accumulation', 'float32', 'uint32'],
    ['output.status', 'uint32', 'float32'],
    ['output.reachIds', 'uint32', 'float32']
  ] as const)('rejects the wrong format for tiles[1].%s', (port, expectedFormat, wrongFormat) => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const tiles = [makeTile(graph, 0), makeTile(graph, 1)];
      const [field, outputField] = port.split('.');
      const target = outputField ? tiles[1].output : tiles[1];
      Object.assign(target, {
        [outputField ?? field]: createTransientView(graph, 'wrong-format', wrongFormat, 1)
      });

      expect(
        () => new GPUTerrainTiledFlow({id: 'format-check', grid: GRID, tiles, execution})
      ).toThrow(`format-check tiles[1].${port} must have format ${expectedFormat}`);
    } finally {
      device.destroy();
    }
  });
});

it('rejects the wrong format for branching fractions with the correct row count', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const tiles = [makeTile(graph, 0), makeTile(graph, 1)];
    tiles[0].fractions = createTransientView(graph, 'fractions', 'float32', 8);
    Object.assign(tiles[1], {
      fractions: createTransientView(graph, 'wrong-fractions', 'uint32', 8)
    });

    expect(() => new GPUTerrainTiledFlow({grid: GRID, tiles, routing: 'branching'})).toThrow(
      /^terrain-tiled-flow tiles\[1\]\.fractions must have format float32/
    );
  } finally {
    device.destroy();
  }
});
