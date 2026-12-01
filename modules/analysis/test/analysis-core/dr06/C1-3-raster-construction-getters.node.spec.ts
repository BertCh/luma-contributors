// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPURasterFillHoles,
  GPURasterReconstruction
} from '../../../src/raster-analysis/gpu-raster-reconstruction';
import {snapshotRasterBand} from '../../../src/raster-analysis/raster-band-utils';
import {createRasterContributorFixture} from '../../gpu-raster/raster-grid/raster-contributor-test-fixture';

it('captures a band storage discriminator once and retains the selected view', () => {
  const {graph, view} = createRasterContributorFixture(1, 1);
  try {
    const values = view('float32');
    let kindReads = 0;
    const storage = {kind: 'buffer' as const, values};
    Object.defineProperty(storage, 'kind', {
      get: () => (++kindReads === 1 ? 'buffer' : 'texture')
    });

    const snapshot = snapshotRasterBand({id: 'changing-kind', format: 'float32', storage});
    expect(kindReads).toBe(1);
    expect(snapshot.storage.kind).toBe('buffer');
    if (snapshot.storage.kind === 'buffer') expect(snapshot.storage.values).toBe(values);
    expect(Object.isFrozen(snapshot.storage)).toBe(true);
  } finally {
    graph.device.destroy();
  }
});

class RasterGridWithGetters implements GPURasterMetadata {
  readonly affine = [1, 0, 0, 0, 1, 0] as const;
  readonly pixelInterpretation = 'area';
  readonly dimensionReads: string[] = [];

  get width(): number {
    this.dimensionReads.push('width');
    return 1;
  }

  get height(): number {
    this.dimensionReads.push('height');
    return 1;
  }
}

it('captures reconstruction grid dimensions from prototype getters in order', () => {
  const {graph, view} = createRasterContributorFixture(1, 1);
  try {
    const grid = new RasterGridWithGetters();
    const reconstruction = new GPURasterReconstruction({
      grid,
      marker: view('float32'),
      mask: view('float32'),
      output: {
        values: view('float32'),
        validity: view('uint32'),
        status: {converged: view('uint32')}
      }
    });
    expect(grid.dimensionReads).toEqual(['width', 'height']);
    expect(reconstruction.props.grid).toMatchObject({width: 1, height: 1});
    expect(Object.isFrozen(reconstruction.props.grid)).toBe(true);
  } finally {
    graph.device.destroy();
  }
});

it('captures fill-holes grid dimensions from prototype getters in order', () => {
  const {graph, view} = createRasterContributorFixture(1, 1);
  try {
    const grid = new RasterGridWithGetters();
    const fillHoles = new GPURasterFillHoles({
      grid,
      input: view('uint32'),
      output: {values: view('uint32'), status: {converged: view('uint32')}}
    });
    expect(grid.dimensionReads).toEqual(['width', 'height']);
    expect(fillHoles.props.grid).toMatchObject({width: 1, height: 1});
    expect(Object.isFrozen(fillHoles.props.grid)).toBe(true);
  } finally {
    graph.device.destroy();
  }
});
