// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPURadiositySolve,
  type GPURadiositySolveProps
} from '../../../src/raster-analysis/view-factor-radiosity/gpu-radiosity-solve';
import {
  GPUViewFactorHits,
  type GPUViewFactorHitsProps
} from '../../../src/raster-analysis/view-factor-radiosity/gpu-view-factor-hits';
import {
  getGPURadiositySolveParameterValues,
  getGPUViewFactorHitsParameterValues,
  GPU_RADIOSITY_MAXIMUM_ITERATIONS,
  GPU_VIEW_FACTOR_HITS_PARAMETER_LENGTH,
  GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT,
  GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
} from '../../../src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  createClosedBox,
  createCoaxialDiscs,
  createConcentricSpheres,
  createNoncontractingRows,
  createRoundedStall,
  solveRadiosityOracle
} from './radiosity-oracle';
import {createHitOutput, createSolveOutput, type CreateView} from './radiosity-test-ports';
import {
  coaxialDiscFactor,
  createCanyon,
  parallelStripFactor,
  traceViewFactorOracle
} from './view-factor-oracle';

function createFixture(width = 3, height = 2, capacity = 30, includeWalls = true) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view: CreateView = (name, format, length) =>
    createTransientView(graph, name, format, length);
  const cellCount = width * height;
  const elementCount = cellCount * (includeWalls ? 3 : 1);
  const hitProps: GPUViewFactorHitsProps = {
    grid: makeGPURasterMetadata({width, height}),
    elevation: {
      id: 'DSM',
      format: 'float32',
      storage: {kind: 'buffer', values: view('elevation', 'float32', cellCount)}
    },
    parameters: view('hit-parameters', 'uint32', GPU_VIEW_FACTOR_HITS_PARAMETER_LENGTH),
    maximumVisibilityBytes: 8 * Math.min(capacity, GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT),
    samplesPerElement: 32,
    includeWalls,
    output: createHitOutput(
      (name, format, length) => view(`hits-${name}`, format, length),
      elementCount,
      capacity
    )
  };
  const solveProps: GPURadiositySolveProps = {
    hits: hitProps.output,
    emission: view('emission', 'float32', elementCount),
    reflectance: view('reflectance', 'float32', elementCount),
    parameters: view('tolerance', 'float32', 1),
    maximumIterations: 2,
    output: createSolveOutput(
      (name, format, length) => view(`solve-${name}`, format, length),
      elementCount
    )
  };
  return {graph, hitProps, solveProps, view};
}

it('sampled whole canyon floor and parallel walls agree with distinct infinite-strip closed forms', () => {
  const {scene, wallHeight, floorElement, westElement, eastElements} = createCanyon(8192);
  const oracle = traceViewFactorOracle(scene, [floorElement, westElement]);
  const expectedSky = parallelStripFactor(1, wallHeight);
  const expectedWall = parallelStripFactor(wallHeight, 1);
  expect(expectedSky).toBeCloseTo(Math.sqrt(5) - 2, 12);
  expect(expectedWall).toBeCloseTo((Math.sqrt(5) - 1) / 2, 12);
  expect(Math.abs(oracle.sky[floorElement] - expectedSky)).toBeLessThan(0.022);
  const measuredWall = eastElements.reduce(
    (sum, element) => sum + (oracle.rows[westElement].get(element) ?? 0),
    0
  );
  expect(Math.abs(measuredWall - expectedWall)).toBeLessThan(0.022);
  // A centre-point approximation would give 1/sqrt(17), a different expectation for the floor.
  expect(Math.abs(oracle.sky[floorElement] - expectedSky)).toBeLessThan(
    Math.abs(oracle.sky[floorElement] - 1 / Math.sqrt(17))
  );
});

it('distinguishes coaxial disc directions, verifies reciprocity and solves the analytic two-row system', () => {
  expect(coaxialDiscFactor(1, 1, 1)).toBeCloseTo((3 - Math.sqrt(5)) / 2, 12);
  const discs = createCoaxialDiscs();
  expect(discs.factors[0][1]).toBeCloseTo(4 * discs.factors[1][0], 12);
  const result = solveRadiosityOracle(discs.factors, discs.emission, discs.reflectance, 64, 1e-9);
  expect(result.converged).toBe(1);
  expect(result.radiosity[0]).toBeCloseTo(discs.exact[0], 8);
  expect(result.radiosity[1]).toBeCloseTo(discs.exact[1], 8);
});

it('conserves total emitted and absorbed power in a reciprocal closed box', () => {
  const {factors, emission, reflectance} = createClosedBox();
  const result = solveRadiosityOracle(factors, emission, reflectance, 64, 1e-10);
  expect(result.converged).toBe(1);
  const absorbed = factors.reduce(
    (total, row, index) =>
      total +
      (1 - reflectance[index]) *
        row.reduce((sum, factor, target) => sum + factor * result.radiosity[target], 0),
    0
  );
  expect(absorbed).toBeCloseTo(
    emission.reduce((sum, value) => sum + value, 0),
    8
  );
  expect(
    solveRadiosityOracle(
      [
        [0, 1],
        [1, 0]
      ],
      [4, 0],
      [0.5, 0.5],
      2,
      0
    )
  ).toEqual({
    radiosity: [4, 2],
    iterationCount: 2,
    residual: 1,
    converged: 0,
    iterationLimitReached: 1
  });
});

it('validates hit sampling, raster model, visibility budget and output ports', () => {
  const {hitProps: props, view} = createFixture();
  const prefix = 'gpu-view-factor-hits';
  expect(() => new GPUViewFactorHits({...props, samplesPerElement: 0})).toThrow(
    `${prefix} samplesPerElement must be an integer in [1, 8192]`
  );
  expect(() => new GPUViewFactorHits({...props, maximumRayCells: 4097})).toThrow(
    `${prefix} maximumRayCells must be an integer in [1, 4096]`
  );
  expect(() => new GPUViewFactorHits({...props, maximumVisibilityBytes: -1})).toThrow(
    `${prefix} maximumVisibilityBytes must be an integer in [0, 33554432]`
  );
  expect(
    () => new GPUViewFactorHits({...props, grid: makeGPURasterMetadata({width: 65535, height: 1})})
  ).toThrow(/gpu-view-factor-hits elementCount .*65534/);
  expect(
    () =>
      new GPUViewFactorHits({
        ...props,
        grid: makeGPURasterMetadata({width: 172, height: 1}),
        samplesPerElement: GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
      })
  ).toThrow(/gpu-view-factor-hits elementCount \* samplesPerElement .*4194304/);
  expect(
    () => new GPUViewFactorHits({...props, grid: {...props.grid, affine: [1, 1, 0, 0, -1, 0]}})
  ).toThrow(`${prefix} grid.affine must be axis-aligned`);
  expect(
    () =>
      new GPUViewFactorHits({
        ...props,
        grid: makeGPURasterMetadata({width: 3, height: 2, cellSize: 1e-13})
      })
  ).toThrow(`${prefix} grid.affine cell sizes must lie in [1e-12, 1000000000000]`);
  expect(() => new GPUViewFactorHits({...props, cellSizeMode: 'geographic' as 'uniform'})).toThrow(
    `${prefix} cellSizeMode must be 'uniform'`
  );
  expect(
    () => new GPUViewFactorHits({...props, elevation: {...props.elevation, scale: 0}})
  ).toThrow(`${prefix} elevation.scale must be a normal, finite, nonzero float32`);
  expect(
    () => new GPUViewFactorHits({...props, elevation: {...props.elevation, offset: Infinity}})
  ).toThrow(`${prefix} elevation.offset must be finite in float32`);
  expect(
    () => new GPUViewFactorHits({...props, elevation: {...props.elevation, noDataValue: Infinity}})
  ).toThrow(`${prefix} elevation.noDataValue must be finite in float32 or NaN`);
  expect(
    () =>
      new GPUViewFactorHits({
        ...props,
        parameters: view('bad-seed', 'float32', 1) as unknown as typeof props.parameters
      })
  ).toThrow(`${prefix} parameters must be packed, uint32-aligned uint32 GPU data`);
  expect(
    () =>
      new GPUViewFactorHits({
        ...props,
        output: {...props.output, weights: view('short-weights', 'float32', 29)}
      })
  ).toThrow(`${prefix} output.weights must have 30 rows`);
  expect(
    () => new GPUViewFactorHits({...props, output: {...props.output, rowSum: props.output.area}})
  ).toThrow(/gpu-view-factor-hits .*area.*rowSum/);
});

it('rejects disjoint imported views with mixed storage access in the same hit dispatch', () => {
  const {graph, hitProps} = createFixture();
  const physical = graph.device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  try {
    const shared = graph.importBuffer(
      {id: 'shared-hit-output', byteLength: physical.byteLength, usage: physical.usage},
      physical
    );
    const {output} = hitProps;
    const invalidCount = graph.createDataView(shared, {format: 'uint32', length: 1});
    const complete = graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset: 256});
    expect(
      () =>
        new GPUViewFactorHits({
          ...hitProps,
          output: {...output, status: {...output.status, invalidCount, complete}}
        })
    ).toThrow(
      'gpu-view-factor-hits output.status.complete must not share a buffer with read-only output.status.invalidCount in one dispatch'
    );

    const length = output.area.length;
    const area = graph.createDataView(shared, {format: 'float32', length});
    const reciprocityError = graph.createDataView(shared, {
      format: 'float32',
      length,
      byteOffset: 256
    });
    const aliased = {...hitProps, output: {...output, area, reciprocityError}};
    expect(() => new GPUViewFactorHits(aliased)).toThrow(
      'gpu-view-factor-hits output.reciprocityError must not share a buffer with read-only output.area in one dispatch'
    );
    expect(() => new GPUViewFactorHits({...aliased, maximumVisibilityBytes: 0})).not.toThrow();
  } finally {
    physical.destroy();
    graph.device.destroy();
  }
});

it('validates solve budgets, packed CSR and material shape, certificate, and status destinations', () => {
  const {solveProps: props, view} = createFixture();
  const prefix = 'gpu-radiosity-solve';
  expect(
    () => new GPURadiositySolve({...props, maximumIterations: GPU_RADIOSITY_MAXIMUM_ITERATIONS + 1})
  ).toThrow(`${prefix} maximumIterations must be an integer in [0, 128]`);
  expect(
    () =>
      new GPURadiositySolve({
        ...props,
        hits: {...props.hits, offsets: view('empty-offsets', 'uint32', 1)}
      })
  ).toThrow(/gpu-radiosity-solve hits.offsets elementCount .*65534/);
  expect(
    () => new GPURadiositySolve({...props, emission: view('short-emission', 'float32', 17)})
  ).toThrow(`${prefix} emission must have 18 rows`);
  expect(
    () =>
      new GPURadiositySolve({
        ...props,
        hits: {...props.hits, status: {complete: view('wrong-complete', 'uint32', 2)}}
      })
  ).toThrow(`${prefix} hits.status.complete must have 1 rows`);
  expect(
    () =>
      new GPURadiositySolve({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, overflow: props.output.status.complete}
        }
      } as GPURadiositySolveProps)
  ).toThrow(`${prefix} output.status.overflow is unsupported`);
  expect(
    () => new GPURadiositySolve({...props, output: {...props.output, radiosity: props.emission}})
  ).toThrow(/gpu-radiosity-solve .*radiosity conflicts with emission/);
  expect(() => getGPURadiositySolveParameterValues(-1)).toThrow(
    `${prefix} tolerance must be nonnegative and finite in float32`
  );
  expect(() =>
    getGPUViewFactorHitsParameterValues(makeGPURasterMetadata({width: 1, height: 1}), {
      seed: 2 ** 32
    })
  ).toThrow(/gpu-view-factor-hits seed .*4294967295/);
});

it.each([
  30, 0
])('parses shaders, preserves constructed shapes, and bounds recorded nodes with capacity %i', capacity => {
  const {graph, hitProps, solveProps, view} = createFixture(3, 2, capacity);
  const capturedCertificate = hitProps.output.status.complete;
  const hits = new GPUViewFactorHits(hitProps);
  const solve = new GPURadiositySolve(solveProps);
  hitProps.samplesPerElement = 17;
  hitProps.output.status.complete = view('late-hit-status', 'uint32', 1);
  solveProps.maximumIterations = 0;
  const hitNodes = hits.getCommandNodes(graph);
  const solveNodes = solve.getCommandNodes(graph);
  const hitSources = getParsedKernelSources(hitNodes);
  const solveSources = getParsedKernelSources(solveNodes);
  expect(hitNodes.length).toBeLessThanOrEqual(hits.estimatedCommandNodeCount);
  expect(solveNodes.length).toBeLessThanOrEqual(solve.estimatedCommandNodeCount);
  expect(hitSources.constantsById.get('gpu-view-factor-hits-trace-rays')).toMatchObject({
    SAMPLES_PER_ELEMENT: 32
  });
  expect(hitSources.get('gpu-view-factor-hits-trace-rays')).toContain('philox4x32');
  expect(hitSources.get('gpu-view-factor-hits-reciprocity')).toContain(
    capacity ? 'lowerBoundTargets' : '= 0.0;'
  );
  expect(solveSources.has('gpu-radiosity-solve-iteration-2')).toBe(true);
  const iterations = solveNodes.filter(node => /-iteration-[0-9]+$/.test(node.id));
  expect(iterations).toHaveLength(3);
  expect(
    iterations.every(
      node =>
        node.type === 'compute' &&
        node.condition?.source === 'gpu' &&
        node.condition.mode === 'indirect'
    )
  ).toBe(true);
  const initialize = solveNodes.find(node => node.id === 'gpu-radiosity-solve-initialize');
  expect(
    initialize?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === capturedCertificate
    )
  ).toBe(true);
  for (const source of [...hitSources.values(), ...solveSources.values()]) {
    expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
  }
});

it('keeps radix and convergence dispatches inside the estimate at maximal key width and sweep count', () => {
  const {graph, hitProps, solveProps} = createFixture(32767, 2, 64, false);
  const hits = new GPUViewFactorHits({...hitProps, samplesPerElement: 64});
  const solver = new GPURadiositySolve({
    ...solveProps,
    maximumIterations: GPU_RADIOSITY_MAXIMUM_ITERATIONS
  });
  const rayNodes = hits.getCommandNodes(graph);
  const solverNodes = solver.getCommandNodes(graph);
  expect(hits.elementCount).toBe(65534);
  expect(rayNodes.length).toBeLessThanOrEqual(hits.estimatedCommandNodeCount);
  expect(solverNodes.length).toBe(solver.estimatedCommandNodeCount);
  const multiplyNodes = solverNodes.filter(node => node.id.includes('-spmv-'));
  expect(multiplyNodes).toHaveLength(16 * (GPU_RADIOSITY_MAXIMUM_ITERATIONS + 1));
  expect(
    multiplyNodes.every(
      node =>
        node.type === 'compute' &&
        node.condition?.source === 'gpu' &&
        node.condition.mode === 'indirect'
    )
  ).toBe(true);

  expect(
    solverNodes.filter(node => node.id.startsWith('gpu-radiosity-solve-reduce-residual')).length
  ).toBe(3 * (GPU_RADIOSITY_MAXIMUM_ITERATIONS + 1));
});

it('rejects malformed metadata, input bindings and named destinations before graph declaration', () => {
  const {hitProps, solveProps, view} = createFixture();
  const hitPrefix = 'gpu-view-factor-hits';
  const solvePrefix = 'gpu-radiosity-solve';
  expect(
    () => new GPUViewFactorHits({...hitProps, grid: {...hitProps.grid, affine: [1, 0, 0, 0, 0, 0]}})
  ).toThrow(new RegExp(`${hitPrefix} grid.affine must be invertible`));
  expect(
    () => new GPUViewFactorHits({...hitProps, includeWalls: 'yes' as unknown as boolean})
  ).toThrow(`${hitPrefix} includeWalls must be boolean`);
  expect(
    () =>
      new GPUViewFactorHits({
        ...hitProps,
        elevation: {...hitProps.elevation, validity: view('bad-mask', 'uint32', 5)}
      })
  ).toThrow(`${hitPrefix} elevation.validity must have 6 rows`);
  expect(
    () =>
      new GPUViewFactorHits({
        ...hitProps,
        elevation: {
          ...hitProps.elevation,
          storage: {kind: 'buffer', values: view('bad-height', 'float32', 5)}
        }
      })
  ).toThrow(`${hitPrefix} elevation.storage.values must have 6 rows`);
  expect(
    () => new GPUViewFactorHits({...hitProps, parameters: view('bad-seed-size', 'uint32', 2)})
  ).toThrow(`${hitPrefix} parameters must have ${GPU_VIEW_FACTOR_HITS_PARAMETER_LENGTH} rows`);
  for (const name of [
    'area',
    'skyFraction',
    'belowHorizonEscapeFraction',
    'rowSum',
    'reciprocityError'
  ] as const) {
    expect(
      () =>
        new GPUViewFactorHits({
          ...hitProps,
          output: {
            ...hitProps.output,
            [name]: view(`bad-${name}`, 'float32', 17)
          }
        })
    ).toThrow(`${hitPrefix} output.${name} must have 18 rows`);
  }
  for (const name of Object.keys(hitProps.output.status)) {
    expect(
      () =>
        new GPUViewFactorHits({
          ...hitProps,
          output: {
            ...hitProps.output,
            status: {
              ...hitProps.output.status,
              [name]: view(`bad-hit-status-${name}`, 'uint32', 2)
            }
          }
        })
    ).toThrow(`${hitPrefix} output.status.${name} must have 1 rows`);
  }
  for (const name of Object.keys(solveProps.output.status)) {
    expect(
      () =>
        new GPURadiositySolve({
          ...solveProps,
          output: {
            ...solveProps.output,
            status: {
              ...solveProps.output.status,
              [name]: view(`bad-solve-status-${name}`, 'uint32', 2)
            }
          }
        })
    ).toThrow(`${solvePrefix} output.status.${name} must have 1 rows`);
  }
});

it('names missing top-level maps and supported view shapes in constructor refusals', () => {
  const {hitProps, solveProps, view} = createFixture();
  const hitPrefix = 'gpu-view-factor-hits';
  const solvePrefix = 'gpu-radiosity-solve';
  function omitBoundField<Props extends object>(props: Props, name: keyof Props): Props {
    return {...props, [name]: undefined};
  }

  expect(() => new GPUViewFactorHits(omitBoundField(hitProps, 'grid'))).toThrow(
    `${hitPrefix} grid must be supplied`
  );
  expect(
    () => new GPUViewFactorHits({...hitProps, grid: omitBoundField(hitProps.grid, 'affine')})
  ).toThrow(`${hitPrefix} grid.affine must contain six finite values`);
  expect(() => new GPUViewFactorHits(omitBoundField(hitProps, 'elevation'))).toThrow(
    `${hitPrefix} elevation must be a packed float32 buffer band`
  );
  expect(() => new GPUViewFactorHits(omitBoundField(hitProps, 'output'))).toThrow(
    `${hitPrefix} output must be supplied`
  );
  expect(
    () => new GPUViewFactorHits({...hitProps, output: omitBoundField(hitProps.output, 'status')})
  ).toThrow(`${hitPrefix} output.status must be supplied`);
  expect(
    () =>
      new GPUViewFactorHits({
        ...hitProps,
        output: {...hitProps.output, status: omitBoundField(hitProps.output.status, 'overflow')}
      })
  ).toThrow(`${hitPrefix} output.status.overflow must be one packed uint32 row`);
  expect(
    () =>
      new GPUViewFactorHits({
        ...hitProps,
        output: {
          ...hitProps.output,
          targets: view('oversize-hit-targets', 'uint32', GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT + 1)
        }
      })
  ).toThrow(/gpu-view-factor-hits output.targets capacity .*4194304/);
  expect(
    () =>
      new GPUViewFactorHits({
        ...hitProps,
        output: {...hitProps.output, offsets: view('short-hit-offsets', 'uint32', 18)}
      })
  ).toThrow(`${hitPrefix} output.offsets must have 19 rows`);
  expect(
    () =>
      new GPUViewFactorHits({
        ...hitProps,
        output: {...hitProps.output, validity: view('short-hit-validity', 'uint32', 17)}
      })
  ).toThrow(`${hitPrefix} output.validity must have 18 rows`);

  expect(() => new GPURadiositySolve(omitBoundField(solveProps, 'hits'))).toThrow(
    `${solvePrefix} hits must supply packed CSR views and status.complete`
  );
  expect(
    () => new GPURadiositySolve({...solveProps, hits: omitBoundField(solveProps.hits, 'status')})
  ).toThrow(`${solvePrefix} hits.status.complete must be supplied`);
  expect(() => new GPURadiositySolve(omitBoundField(solveProps, 'output'))).toThrow(
    `${solvePrefix} output must be supplied`
  );
  expect(
    () =>
      new GPURadiositySolve({
        ...solveProps,
        hits: {
          ...solveProps.hits,
          targets: view('oversize-solve-targets', 'uint32', GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT + 1)
        }
      })
  ).toThrow(/gpu-radiosity-solve hits.targets capacity .*4194304/);
  expect(
    () =>
      new GPURadiositySolve({
        ...solveProps,
        hits: {...solveProps.hits, weights: view('short-solve-weights', 'float32', 29)}
      })
  ).toThrow(`${solvePrefix} hits.weights must have 30 rows`);
  expect(
    () =>
      new GPURadiositySolve({
        ...solveProps,
        hits: {...solveProps.hits, validity: view('short-solve-hit-validity', 'uint32', 17)}
      })
  ).toThrow(`${solvePrefix} hits.validity must have 18 rows`);
  expect(
    () =>
      new GPURadiositySolve({...solveProps, reflectance: view('short-reflectance', 'float32', 17)})
  ).toThrow(`${solvePrefix} reflectance must have 18 rows`);
  expect(
    () =>
      new GPURadiositySolve({...solveProps, parameters: view('wrong-tolerance-size', 'float32', 2)})
  ).toThrow(`${solvePrefix} parameters must have 1 rows`);
  expect(
    () =>
      new GPURadiositySolve({
        ...solveProps,
        output: {...solveProps.output, radiosity: view('short-radiosity', 'float32', 17)}
      })
  ).toThrow(`${solvePrefix} output.radiosity must have 18 rows`);
  expect(
    () =>
      new GPURadiositySolve({
        ...solveProps,
        output: {...solveProps.output, validity: view('short-solve-validity', 'uint32', 17)}
      })
  ).toThrow(`${solvePrefix} output.validity must have 18 rows`);
  expect(
    () =>
      new GPURadiositySolve({
        ...solveProps,
        output: {...solveProps.output, residual: view('wrong-residual-size', 'float32', 2)}
      })
  ).toThrow(`${solvePrefix} output.residual must have 1 rows`);
});

it('generates missing floats at runtime and uses a finite DDA boundary sentinel', () => {
  const {graph, hitProps, solveProps} = createFixture();
  const hitSources = getParsedKernelSources(new GPUViewFactorHits(hitProps).getCommandNodes(graph));
  const solveSources = getParsedKernelSources(
    new GPURadiositySolve(solveProps).getCommandNodes(graph)
  );
  const missingValueKernels = [
    hitSources.get('gpu-view-factor-hits-count-hits'),
    solveSources.get('gpu-radiosity-solve-publish-rows'),
    solveSources.get('gpu-radiosity-solve-publish-status')
  ];
  for (const source of missingValueKernels) {
    expect(source).toContain('getNaN()');
    expect(source).not.toMatch(/bitcast<f32>\s*\(\s*0x7fc00000u\s*\)/);
  }
  const preparation = hitSources.get('gpu-view-factor-hits-prepare-dsm');
  expect(preparation).toContain('raw: array<u32>');
  expect(preparation).toContain('select(0x7fc00000u, rawBits, valid)');
  expect(preparation).toContain('rawBits != noDataBits');
  const raySource = hitSources.get('gpu-view-factor-hits-trace-rays');
  expect(raySource).toContain('NO_AXIS_CROSSING_DISTANCE');
  expect(raySource).not.toMatch(/bitcast<f32>\s*\(\s*0x7f800000u\s*\)/);
});

it('has analytic counterexamples for the rounded iterate and the large-first contraction sum', () => {
  const stall = createRoundedStall();
  expect(
    solveRadiosityOracle(stall.factors, stall.emission, stall.reflectance, 2, 0, Math.fround)
  ).toEqual({
    radiosity: [16777216, 1],
    iterationCount: 2,
    residual: 0.5,
    converged: 0,
    iterationLimitReached: 1
  });
  expect(
    solveRadiosityOracle(
      [
        [0, 1],
        [0, 0]
      ],
      [2 ** -110, 2],
      [0.5, 0],
      2,
      0,
      Math.fround
    )
  ).toEqual({
    radiosity: [1, 2],
    iterationCount: 2,
    residual: 2 ** -110,
    converged: 0,
    iterationLimitReached: 1
  });
  const {eigenvalue, factors, reflectance} = createNoncontractingRows();
  expect(eigenvalue).toBeGreaterThan(1);
  const roundedSum = factors[0].reduce((sum, weight) => Math.fround(sum + weight), 0);
  expect(roundedSum).toBe(1);
  expect(roundedSum * reflectance[0]).toBeLessThan(1);

  const spheres = createConcentricSpheres();
  expect(spheres.factors).toEqual([
    [0, 1],
    [0.25, 0.75]
  ]);
  const result = solveRadiosityOracle(
    spheres.factors,
    spheres.emission,
    spheres.reflectance,
    64,
    1e-10
  );
  expect(result.radiosity[0]).toBeCloseTo(spheres.exact[0], 8);
  expect(result.radiosity[1]).toBeCloseTo(spheres.exact[1], 8);
});

it('packs live raster parameters without converting the uint32 seed to float32', () => {
  const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: [2, 3]});
  const words = getGPUViewFactorHitsParameterValues(grid, {
    seed: 0xabcdef01,
    scale: -1.5,
    noDataValue: 12000002
  });
  expect(words).toHaveLength(GPU_VIEW_FACTOR_HITS_PARAMETER_LENGTH);
  expect(words[0]).toBe(0xabcdef01);
  expect(Array.from(new Float32Array(words.buffer).subarray(1))).toEqual([2, 3, -1.5, 12000002]);
});

it('generates a residual path that returns the uncancelled magnitude directly', () => {
  const {graph, solveProps} = createFixture();
  const sources = getParsedKernelSources(new GPURadiositySolve(solveProps).getCommandNodes(graph));
  const evaluation = sources.get('gpu-radiosity-solve-iteration-2');
  expect(evaluation).toContain('max(sourceBits, reflectedBits)');
  expect(evaluation).toContain('let difference = largerTerm - current');
  expect(evaluation).toContain('residualRows[residualRowsOffset + index] = smallerBits;');
  expect(sources.get('gpu-radiosity-solve-iteration-2-finish')).toContain(
    'if (residualBits <= toleranceBits)'
  );
});

it('splits an unobstructed vertical wall’s resolved escape about the horizon', () => {
  const scene = {
    width: 2,
    height: 1,
    elevation: [100, 0],
    cellSizes: [1, 1],
    seed: 212,
    sampleCount: 4096
  } as const;
  const wall = 1;
  const result = traceViewFactorOracle(scene, [wall]);
  expect(Math.abs(result.sky[wall] - 0.5)).toBeLessThan(0.02);
  expect(result.belowHorizon[wall]).toBeGreaterThan(0.45);
  const floorHit = result.rows[wall].get(3) ?? 0;
  expect(floorHit).toBeGreaterThan(0);
  expect(result.sky[wall] + result.belowHorizon[wall] + floorHit).toBe(1);
});
