// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {snapshotSplatNeighborsPort} from '../../../src/splat-analysis/operations/splat-overlap-neighbor-snapshot';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

it.each([
  {label: 'foreign', matchesScene: false},
  {label: 'matching', matchesScene: true}
])('checks $label positions in a partial neighbor port', ({matchesScene}) => {
  const graph = new GPUCommandGraph(device);
  const scenePositions = createTransientView(graph, 'scene-positions', 'float32x3', 1);
  const positions = matchesScene
    ? scenePositions
    : createTransientView(graph, 'foreign-positions', 'float32x3', 1);
  let positionReads = 0;
  const neighbors = {
    indices: createTransientView(graph, 'neighbor-indices', 'uint32', 1),
    counts: createTransientView(graph, 'neighbor-counts', 'uint32', 1),
    capacity: 1,
    get positions() {
      positionReads++;
      return positions;
    }
  };
  const snapshot = () => snapshotSplatNeighborsPort('probe', neighbors, 1, {scenePositions});

  if (matchesScene) {
    expect(snapshot().indices).toBe(neighbors.indices);
  } else {
    expect(snapshot).toThrow('probe neighbors.positions must match');
  }
  expect(positionReads).toBe(1);
});
