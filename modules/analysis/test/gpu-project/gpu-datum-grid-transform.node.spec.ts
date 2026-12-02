// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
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

function createAdjacentGridProps(graph: GPUCommandGraph) {
  const grids: GPUDatumGrid[] = [
    {width: 2, height: 2, sampleOffset: 0, origin: [0, 0], spacing: [1, 1]},
    {width: 2, height: 2, sampleOffset: 4, origin: [1, 0], spacing: [1, 1]}
  ];
  return {
    id: 'adjacent-datum-grids',
    grids,
    positions: createTransientView(graph, 'positions', 'float32x3', 1),
    samples: createTransientView(graph, 'samples', 'float32x3', 8),
    mask: createTransientView(graph, 'mask', 'uint32', 8),
    operation: 'vertical' as const,
    sourceVerticalReference: 'source',
    targetVerticalReference: 'target',
    output: {
      positions: createTransientView(graph, 'output', 'float32x3', 1),
      status: createTransientView(graph, 'status', 'uint32', 1)
    }
  };
}

it.each([
  'origin',
  'spacing'
] as const)('GPUDatumGridTransform requires exactly two present %s components', field => {
  const device = createNullWebGPUDevice();
  try {
    const props = createAdjacentGridProps(new GPUCommandGraph(device));
    const tupleWithHole = new Array<number>(2);
    tupleWithHole[1] = 7;
    for (const malformed of [[7], [7, 8, 9], tupleWithHole]) {
      props.grids[1][field] = malformed as unknown as GPUDatumGrid[typeof field];
      expect(() => new GPUDatumGridTransform(props)).toThrow(
        `adjacent-datum-grids grids[1].${field} must have length 2 with both components present`
      );
    }
  } finally {
    device.destroy();
  }
});

it('GPUDatumGridTransform gives the earlier adjacent grid priority within the shared-edge margin', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUDatumGridTransform(createAdjacentGridProps(graph));
    const [kernel] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
    // WgslExec's vector mix needs a vector factor, so splat the scalar in the emitted calls.
    const source = kernel.source
      .replace(/^\s*_ = .*;$/gm, '')
      .replaceAll(/, fraction\.([xy])\)/g, ', vec3f(fraction.$1))');
    const output = new Float32Array(3).fill(NaN);
    const status = new Uint32Array(1).fill(0xffffffff);
    const longitude = 1 + 2 ** -18;
    const shifts = Float32Array.from([1, 1, 1, 1, 9, 9, 9, 9].flatMap(shift => [0, 0, shift]));
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
      kernel.entryPoint,
      1,
      {
        0: {
          0: Float32Array.of(longitude, 0.5, 10),
          1: shifts,
          2: new Uint32Array(8).fill(1),
          3: output,
          4: status
        }
      },
      {constants: kernel.constants}
    );
    expect([...output]).toEqual([longitude, 0.5, 11]);
    expect(status[0]).toBe(GPU_DATUM_GRID_TRANSFORM_STATUS.success);
  } finally {
    device.destroy();
  }
});
