// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUDatumGridTransform,
  GPU_DATUM_GRID_TRANSFORM_STATUS,
  type GPUDatumGrid
} from '../../src/geospatial-analysis/datum-grid-transform/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../utils/gpu-contributor-test-utils';

it('GPU_DATUM_GRID_TRANSFORM_STATUS exposes the documented status bits', () => {
  expect(GPU_DATUM_GRID_TRANSFORM_STATUS).toEqual({
    success: 0,
    invalid: 1,
    noCoverage: 2,
    nodata: 4,
    inverseExhausted: 8
  });
});

it('GPUDatumGridTransform kernels write the named status values', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const contributor = new GPUDatumGridTransform({
    positions: createTransientView(graph, 'positions', 'float32x3', 4),
    samples: createTransientView(graph, 'samples', 'float32x3', 4),
    mask: createTransientView(graph, 'mask', 'uint32', 4),
    grids: [{width: 2, height: 2, sampleOffset: 0, origin: [0, 0], spacing: [1, 1]}],
    operation: 'horizontal',
    direction: 'inverse',
    output: {
      positions: createTransientView(graph, 'output', 'float32x3', 4),
      status: createTransientView(graph, 'status', 'uint32', 4)
    }
  });
  const [kernel] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
  const {invalid, noCoverage, nodata, inverseExhausted} = GPU_DATUM_GRID_TRANSFORM_STATUS;
  expect(kernel.source).toContain(`GridSample(vec3f(0.0), ${invalid}u)`);
  expect(kernel.source).toContain(`GridSample(vec3f(0.0), ${noCoverage}u)`);
  expect(kernel.source).toContain(`GridSample(vec3f(0.0), ${nodata}u)`);
  expect(kernel.source).toContain(`failure = ${inverseExhausted}u`);
});

it('GPUDatumGridTransform validates the grid records it captures', () => {
  const lower = (useGetters: boolean) => {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    const origin: [number, number] = [10, 20];
    const spacing: [number, number] = [0.5, -0.5];
    let widthReads = 0;
    const grid: GPUDatumGrid = useGetters
      ? Object.setPrototypeOf(
          {
            get width() {
              return ++widthReads === 1 ? 2 : 1;
            },
            sampleOffset: 0,
            origin,
            spacing
          },
          {
            get height() {
              return 2;
            }
          }
        )
      : {width: 2, height: 2, sampleOffset: 0, origin, spacing};
    const grids = [grid];
    const positions = createTransientView(graph, 'positions', 'float32x3', 1);
    const samples = createTransientView(graph, 'samples', 'float32x3', 4);
    const mask = createTransientView(graph, 'mask', 'uint32', 4);
    const contributor = new GPUDatumGridTransform({
      positions,
      samples,
      mask,
      grids,
      operation: 'horizontal',
      output: {
        positions: createTransientView(graph, 'output', 'float32x3', 1),
        status: createTransientView(graph, 'status', 'uint32', 1)
      }
    });
    if (useGetters) {
      grid.sampleOffset = 7;
      origin[0] = -10;
      spacing[1] = 0;
      grids.length = 0;
      expect(widthReads).toBe(1);
    }
    expect(contributor.props.positions).toBe(positions);
    expect(contributor.props.samples).toBe(samples);
    expect(contributor.mask).toBe(mask);
    expect(contributor.props.grids).toEqual([
      {width: 2, height: 2, sampleOffset: 0, origin: [10, 20], spacing: [0.5, -0.5]}
    ]);
    return getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).map(
      kernel => kernel.source
    );
  };
  expect(lower(true)).toEqual(lower(false));
});
