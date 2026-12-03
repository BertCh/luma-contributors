// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {contoursMode} from '../../../../../examples/deck/spatial-analysis-explorer/modes/contours-mode';
import type {SpatialAnalysisModeContext} from '../../../../../examples/deck/spatial-analysis-explorer/spatial-analysis-mode';
import {getGPUDistanceFieldParameterValues} from '../../../src/raster-analysis/distance-field/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {computeDistanceFieldOnCPU} from '../distance-field/distance-field-oracle';

// The seed upload precedes layer construction. Keep the explorer's deck.gl version out
// of the shared Node worker, where other specs use the kepler deck.gl version.
vi.mock('../../../../../examples/deck/spatial-analysis-explorer/spatial-analysis-layers', () => {
  class UnusedLayer {
    constructor() {
      throw new Error('Seed upload must occur before layer construction');
    }
  }
  return {SpatialAnalysisRasterLayer: UnusedLayer, SpatialAnalysisSegmentLayer: UnusedLayer};
});

it('uploads the projected terrain midpoint when no parking seed is inside the terrain', async () => {
  const device = createNullWebGPUDevice();
  const stoppedAtSeedUpload = new Error('Seed upload captured');
  const createBuffer = device.createBuffer.bind(device);
  let positions: Float32Array | undefined;
  vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    if (typeof props !== 'number' && 'id' in props && props.id === 'contours-seed-positions') {
      if (!(props.data instanceof Float32Array)) {
        throw new Error('Expected float32 seed coordinates');
      }
      positions = props.data;
      throw stoppedAtSeedUpload;
    }
    return createBuffer(props);
  });
  try {
    const bounds = [
      -7333.760643522196, -12306.033551357883, 7326.059175275721, 6219.071387487328
    ] as const;
    const width = 3;
    const height = 3;
    const cellSize = [(bounds[2] - bounds[0]) / width, (bounds[1] - bounds[3]) / height] as const;
    const terrain = {
      width,
      height,
      bounds,
      cellSize,
      origin: [-122.44, 37.735],
      elevation: new Float32Array(width * height).fill(1)
    };
    // Terminate at the real mode's seed upload. Controls and rendering are unused up to that point.
    const context = {
      device,
      signal: new AbortController().signal,
      data: {
        getSanFranciscoTerrain: async () => terrain,
        getSanFranciscoBikeParking: async () => ({positions: Float32Array.of(100000, 100000)})
      }
    } as unknown as SpatialAnalysisModeContext;
    await expect(contoursMode.create(context)).rejects.toBe(stoppedAtSeedUpload);
    expect(positions?.[1]).toBeCloseTo(-3043.48108, 3);
    const settings = getGPUDistanceFieldParameterValues(
      {},
      {
        width,
        height,
        pixelInterpretation: 'area',
        affine: [cellSize[0], 0, bounds[0], 0, cellSize[1], bounds[3]]
      }
    );
    const result = computeDistanceFieldOnCPU({width, height, settings, positions});
    expect(result.distances[4]).toBe(0);
  } finally {
    device.destroy();
  }
});
