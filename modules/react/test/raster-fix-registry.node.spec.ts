// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';

vi.mock('@luma.gl/graph/api', () => {
  throw new Error('Loading the processing registry must defer GPU graph code.');
});

test('loads the raster tool descriptors in the main registry without the graph runtime', async () => {
  const {processingTools} = await import('../src/workspace/processing/registry');
  for (const id of ['terrain-derivatives', 'band-math']) {
    const tool = processingTools.find(tool => tool.id === id);
    expect(tool?.engines?.WebGPU?.run).toBeTypeOf('function');
    expect(tool?.engines?.CPU?.run).toBeTypeOf('function');
  }
});
