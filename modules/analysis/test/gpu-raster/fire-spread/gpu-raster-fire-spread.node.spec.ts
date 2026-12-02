// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterFireSpread,
  GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
  getGPURasterFireSpreadParameterValues,
  type GPURasterFireSpreadProps
} from '../../../src/raster-analysis/fire-spread/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {computeFireSpread} from './fire-spread-oracle';

function createFixture(
  graph = new GPUCommandGraph(createNullWebGPUDevice()),
  width = 3,
  height = 2,
  prefix = ''
) {
  const grid = makeGPURasterMetadata({width, height, cellSize: [2, 3]});
  const cellCount = grid.width * grid.height;
  function view<Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `${prefix}${name}`, format, length);
  }
  const headRate = makeGPURasterBand(view('head-rate', 'float32', cellCount), grid, {id: 'rate'});
  const props = {
    id: 'fire',
    headRate,
    grid,
    ignitionMask: view('ignition-mask', 'uint32', cellCount),
    parameters: view('parameters', 'float32', GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH),
    barrierMask: view('barrier-mask', 'uint32', cellCount),
    lengthToBreadth: view('ratios', 'float32', cellCount),
    headDirectionRadians: view('angles', 'float32', cellCount),
    maximumIterations: 3,
    output: {
      arrivalTime: view('arrival-time', 'float32', cellCount),
      spreadDirection: view('spread-direction', 'float32x2', cellCount),
      status: {
        converged: view('converged', 'uint32', 1),
        iterationCount: view('iterations', 'uint32', 1),
        iterationLimitReached: view('limit-reached', 'uint32', 1),
        approximation: view('approximation', 'uint32', 1)
      }
    }
  } satisfies GPURasterFireSpreadProps;
  return {graph, props, cellCount};
}

it('packs rectangular ground size and scalar shape, with named refusals', () => {
  const grid = makeGPURasterMetadata({width: 3, height: 2, cellSize: [2, 3], origin: [0, 100]});
  const values = new Float32Array(7).fill(99);
  expect(getGPURasterFireSpreadParameterValues({}, grid, values)).toBe(values);
  expect([...values]).toEqual([2, 3, 100, 94, 1, 0, 99]);
  expect(
    [
      ...getGPURasterFireSpreadParameterValues(
        {
          lengthToBreadth: 2,
          headDirectionRadians: 2 * Math.PI
        },
        grid
      )
    ].slice(4)
  ).toEqual([2, Math.fround(2 * Math.PI)]);
  for (const [settings, message] of [
    [{lengthToBreadth: 0.5}, /lengthToBreadth must be a finite number in \[1, 16\]/],
    [{lengthToBreadth: 17}, /lengthToBreadth must be a finite number in \[1, 16\]/],
    [{headDirectionRadians: Infinity}, /headDirectionRadians must be a finite number/],
    [{headDirectionRadians: 7}, /headDirectionRadians must be a finite number/]
  ] as const) {
    expect(() => getGPURasterFireSpreadParameterValues(settings, grid)).toThrow(message);
  }
  expect(() => getGPURasterFireSpreadParameterValues({}, grid, new Float32Array(5))).toThrow(
    /^getGPURasterFireSpreadParameterValues target must hold 6 values/
  );
});

it('validates iteration budget, metadata, packed shapes and named writable ports', () => {
  const {graph, props, cellCount} = createFixture();
  const build = (changes: Partial<GPURasterFireSpreadProps>) =>
    new GPURasterFireSpread({...props, ...changes});
  expect(() => build({maximumIterations: -1})).toThrow(/^fire maximumIterations .*\[0, 1024\]/);
  expect(() => build({maximumIterations: 1025})).toThrow(/^fire maximumIterations .*\[0, 1024\]/);
  expect(() => build({maximumIterations: 1.5})).toThrow(/^fire maximumIterations .*\[0, 1024\]/);
  expect(() => build({stencil: 4 as 8})).toThrow(/^fire stencil must be 8 or 16/);
  expect(() => build({grid: {...props.grid, width: 0}})).toThrow(
    /^fire grid dimensions must be positive integers/
  );
  expect(() => build({grid: {...props.grid, width: 2 ** 29, height: 3}})).toThrow(
    /^fire grid cell count .*1073741824/
  );
  expect(() => build({grid: {...props.grid, affine: [2, 0, Infinity, 0, -3, 0]}})).toThrow(
    /^fire grid affine must be six finite values/
  );
  expect(() => build({grid: {...props.grid, affine: [0, 0, 0, 0, -3, 0]}})).toThrow(
    /^fire grid.affine pixel-axis lengths must be positive and finite/
  );
  expect(() => build({grid: {...props.grid, affine: [2, 1, 0, 0, -3, 0]}})).toThrow(
    /^fire grid.affine must have orthogonal pixel axes/
  );
  expect(() => build({cellSizeMode: 'degrees' as 'geographic'})).toThrow(
    /^fire cellSizeMode must be uniform, web-mercator, or geographic/
  );
  expect(() =>
    build({
      grid: {...props.grid, affine: [0, 3, 0, 2, 0, 0]},
      cellSizeMode: 'geographic'
    })
  ).toThrow(/^fire geographic cell sizes need an axis-aligned grid/);
  expect(() => build({headRate: {...props.headRate, scale: Infinity}})).toThrow(
    /^fire headRate.scale must be a finite number/
  );
  expect(() => build({headRate: {...props.headRate, offset: Infinity}})).toThrow(
    /^fire headRate.offset must be a finite number/
  );
  expect(() => build({grid: {...props.grid, width: 4}})).toThrow(
    /^fire headRate rate values must contain exactly one sample per pixel/
  );
  expect(() =>
    build({parameters: createTransientView(graph, 'short-parameters', 'float32', 5)})
  ).toThrow(/^fire parameters must have 6 rows/);
  expect(() =>
    build({ignitionMask: props.lengthToBreadth as unknown as typeof props.ignitionMask})
  ).toThrow(/^fire ignitionMask must be packed, uint32-aligned uint32/);
  expect(() => build({barrierMask: props.output.status.converged})).toThrow(
    /^fire barrierMask must have 6 rows/
  );
  expect(() =>
    build({
      lengthToBreadth: props.parameters,
      headDirectionRadians: createTransientView(graph, 'short-angles', 'float32', 1)
    })
  ).toThrow(/^fire headDirectionRadians must have 6 rows/);
  expect(() =>
    build({lengthToBreadth: createTransientView(graph, 'short-ratios', 'float32', 1)})
  ).toThrow(/^fire lengthToBreadth must have 6 rows/);
  expect(() => build({output: {...props.output, arrivalTime: props.lengthToBreadth}})).toThrow(
    /^fire output.arrivalTime must use a buffer distinct from lengthToBreadth/
  );
  expect(() =>
    build({
      output: {
        ...props.output,
        spreadDirection: createTransientView(graph, 'short-output', 'float32x2', cellCount - 1)
      }
    })
  ).toThrow(/^fire output.spreadDirection must have 6 rows/);
  expect(() =>
    build({
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          iterationCount: props.output.status.converged
        }
      }
    })
  ).toThrow(
    /^fire output.status.converged must use a buffer distinct from output.status.iterationCount/
  );
  const unsupportedStatus = {...props.output.status, complete: props.output.status.converged};
  expect(() => build({output: {...props.output, status: unsupportedStatus}})).toThrow(
    /^fire output.status.complete is not supported/
  );
  expect(() =>
    build({output: {...props.output, status: {...props.output.status, converged: undefined!}}})
  ).toThrow(/^fire output.status.converged must be a packed uint32 view with 1 rows/);
});

it('rejects hidden or inherited status certificates without reading their values', () => {
  const {props} = createFixture();
  const hidden = Object.defineProperty({...props.output.status}, 'complete', {
    value: props.output.status.converged
  });
  const inherited = {...props.output.status};
  let reads = 0;
  Object.setPrototypeOf(inherited, {
    get complete() {
      reads++;
      return props.output.status.converged;
    }
  });
  for (const status of [hidden, inherited]) {
    expect(() => new GPURasterFireSpread({...props, output: {...props.output, status}})).toThrow(
      /^fire output.status.complete is not supported/
    );
  }
  expect(reads).toBe(0);
});

it('rejects geographic row edges beyond either pole and accepts edges on the poles', () => {
  const {graph, props} = createFixture();
  for (const origin of [94, -94]) {
    expect(
      () =>
        new GPURasterFireSpread({
          ...props,
          grid: {...props.grid, affine: [1, 0, 0, 0, -1, origin]},
          cellSizeMode: 'geographic'
        })
    ).toThrow(/^fire grid.affine geographic row edges must lie in \[-90, 90\] degrees/);
  }
  expect(() =>
    graph.add(
      new GPURasterFireSpread({
        ...props,
        grid: {...props.grid, affine: [1, 0, 0, 0, 90, -90]},
        cellSizeMode: 'geographic'
      })
    )
  ).not.toThrow();
});

it('refuses a texture without sampling usage at construction and allows the same graph and ID on retry', () => {
  const {graph, props} = createFixture();
  const makeHeadRate = (id: string, usage: number) => ({
    id: 'texture-rate',
    format: 'float32' as const,
    storage: {
      kind: 'texture' as const,
      view: graph.createTextureView(
        graph.createTransientTexture({
          id,
          format: 'r32float',
          width: props.grid.width,
          height: props.grid.height,
          usage
        })
      )
    }
  });
  expect(
    () => new GPURasterFireSpread({...props, headRate: makeHeadRate('unsampled', Texture.COPY_DST)})
  ).toThrow(/^fire headRate.*usage must include Texture.SAMPLE/);
  expect(() =>
    graph.add(
      new GPURasterFireSpread({...props, headRate: makeHeadRate('sampled', Texture.SAMPLE)})
    )
  ).not.toThrow();
});

it('reads calibrated integer textures in their original sample domain', () => {
  const {graph, props} = createFixture();
  const view = graph.createTextureView(
    graph.createTransientTexture({
      id: 'integer-rate-texture',
      format: 'rgba32sint',
      width: props.grid.width,
      height: props.grid.height,
      usage: Texture.SAMPLE
    })
  );
  const nodes = new GPURasterFireSpread({
    ...props,
    headRate: {
      id: 'integer-rate',
      format: 'sint32',
      offset: 2 ** 24,
      noDataValue: -(2 ** 24),
      storage: {kind: 'texture', view, channel: 2}
    }
  }).getCommandNodes(graph);
  const physics = getParsedKernelSources(nodes).configurations.find(
    kernel => kernel.id === 'fire-prepare-physics'
  );
  expect(physics?.source).toContain('var rateTexture: texture_2d<i32>');
  expect(physics?.source).toContain('i32(index / GRID_WIDTH)), 0)[2]');
  expect(physics?.source).toContain('if (bitcast<u32>(rawRate) == 4278190080u) { return 0.0; }');
});

it('checks graph membership and storage limits before adding scratch', () => {
  const {graph, props} = createFixture();
  const contributor = new GPURasterFireSpread(props);
  const foreign = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => contributor.getCommandNodes(foreign)).toThrow(
    /^fire views must belong to the target graph/
  );

  const noStorage = graph.device.createBuffer({
    id: 'no-storage',
    byteLength: 24,
    usage: Buffer.COPY_SRC
  });
  try {
    const badMask = importGraphBuffer(graph, 'no-storage', noStorage, 'uint32', 6);
    expect(() =>
      new GPURasterFireSpread({...props, ignitionMask: badMask}).getCommandNodes(graph)
    ).toThrow(/^fire .*STORAGE/);
  } finally {
    noStorage.destroy();
  }
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 80});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^fire fire physics scratch needs 96 bytes in one binding \(limit 80\)/
  );
});

it('refuses a wide band conversion before mutating the graph so a smaller retry can reuse the ID', () => {
  const {graph, props} = createFixture(undefined, 524281, 1, 'wide-');
  expect(() => new GPURasterFireSpread(props).getCommandNodes(graph)).toThrow(
    /^fire headRate conversion horizontal workgroups .*65535/
  );
  const smaller = createFixture(graph, 3, 2, 'small-');
  expect(() => graph.add(new GPURasterFireSpread(smaller.props))).not.toThrow();
});

it('captures nested metadata and emits bounded gated kernels under the node estimate', () => {
  const {graph, props} = createFixture();
  const contributor = new GPURasterFireSpread({...props, stencil: 8});
  props.grid.width = 1;
  props.headRate.scale = 8;
  props.output.status.converged = props.output.status.iterationCount;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const pipeline = getParsedKernelSources(nodes).configurations;
  const rounds = pipeline.filter(kernel => kernel.id.includes('-relax-'));
  expect(rounds).toHaveLength(3);
  expect(new Set(rounds.map(kernel => kernel.configurationKey)).size).toBe(1);
  expect(rounds[0].source).toContain('const GRID_WIDTH: u32 = 3u');
  expect(rounds[0].source).toContain('const STENCIL_SIZE: u32 = 8u');
  expect(rounds[0].source).toContain('atomicOr(&status[statusOffset], 1u)');
  expect(rounds[0].source).toContain('getFireTimeRoundingError(partial.x, remainder, rounded)');
  expect(pipeline.every(kernel => getStorageBindingCount(kernel.source) <= 8)).toBe(true);
  expect(
    nodes
      .filter(node => node.id.startsWith('fire-relax-'))
      .map(node => node.condition?.source === 'gpu' && node.condition.mode)
  ).toEqual(['indirect', 'indirect', 'indirect']);
  expect(pipeline.find(kernel => kernel.id === 'fire-publish')?.source).toContain(
    '(status[statusOffset + 2u] & 1u)'
  );
});

it('distinguishes the octagonal metric from knight travel', () => {
  const input = {
    width: 3,
    height: 2,
    headRate: new Float32Array(6).fill(1),
    ignitionMask: Uint32Array.of(1, 0, 0, 0, 0, 0)
  };
  const eight = computeFireSpread({...input, stencil: 8}).times;
  const sixteen = computeFireSpread(input).times;
  expect([...eight.slice(0, 4)]).toEqual([0, 1, 2, 1]);
  expect(eight[4]).toBeCloseTo(Math.SQRT2, 12);
  expect(eight[5]).toBeCloseTo(1 + Math.SQRT2, 12);
  expect(sixteen[5]).toBeCloseTo(Math.sqrt(5), 12);
});

it('uses the rear-focus ellipse and rotates the head as specified', () => {
  const input = {
    width: 3,
    height: 3,
    headRate: new Float32Array(9).fill(5),
    ignitionMask: Uint32Array.of(0, 0, 0, 0, 1, 0, 0, 0, 0),
    lengthToBreadth: 5 / 3
  };
  // Eccentricity 4/5: the head, perpendicular ray, and back rates are 5, 1, and 5/9.
  const east = computeFireSpread(input).times;
  expect(east[5]).toBeCloseTo(0.2, 6);
  expect(east[7]).toBeCloseTo(1, 6);
  expect(east[3]).toBeCloseTo(1.8, 6);
  const south = computeFireSpread({...input, headDirectionRadians: Math.PI / 2}).times;
  expect(south[7]).toBeCloseTo(0.2, 6);
  expect(south[5]).toBeCloseTo(1, 6);
  expect(south[1]).toBeCloseTo(1.8, 6);
});

it('integrates knight interiors and refuses a corner squeeze or a jump through a wall', () => {
  const input = {
    width: 3,
    height: 2,
    headRate: Float32Array.of(2, 1, 2, 2, 0.5, 2),
    ignitionMask: Uint32Array.of(1, 0, 0, 0, 0, 0)
  };
  const {incoming} = computeFireSpread(input);
  // The direct knight's path crosses cells 0, 1, 4, 5, each for one quarter.
  expect(incoming[5].find(edge => edge.origin === 0)?.time).toBeCloseTo(Math.sqrt(5), 12);
  const wall = computeFireSpread({...input, barrierMask: Uint32Array.of(0, 1, 0, 0, 7, 0)});
  expect(wall.times[5]).toBe(Infinity);
  const diagonal = computeFireSpread({...input, barrierMask: Uint32Array.of(0, 1, 0, 1, 0, 0)});
  expect(diagonal.times[4]).toBe(Infinity);
});

it('uses both ignitions yet excludes invalid, masked and nonburnable cells', () => {
  const result = computeFireSpread({
    width: 8,
    height: 1,
    headRate: Float32Array.of(1, 1, 1, 0, 1, 1, NaN, 1),
    ignitionMask: Uint32Array.of(1, 0, 1, 1, 1, 1, 1, 1),
    validity: Uint32Array.of(1, 1, 1, 1, 0, 1, 1, 1),
    barrierMask: Uint32Array.of(0, 0, 0, 0, 0, 2, 0, 0),
    lengthToBreadth: Float32Array.of(1, 1, 1, 1, 1, 1, 1, NaN)
  });
  expect([...result.times]).toEqual([0, 1, 0, Infinity, Infinity, Infinity, Infinity, Infinity]);
});
