// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphComputeExecutable,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {afterAll, expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPULocalKriging} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging';
import {GPULocalRBF} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-rbf';
import {getGPULocalKrigingParameterValues} from '../../../src/gpu-spatial-analysis/spatial-interpolation/prediction-covariance';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {adaptMultipartNearestUniforms} from '../spatial-join/multipart-nearest-executor';
import {createNullWebGPUDevice, createVectorView} from '../../utils/gpu-contributor-test-utils';
import {
  COINCIDENT_AFFINE_SCENE,
  COINCIDENT_GRID_BOUNDARY_SCENE,
  COINCIDENT_OMITTED_ADMISSION_SCENE,
  COINCIDENT_RANKING_SCENE,
  COINCIDENT_SUPPORT_CASES,
  COINCIDENT_TINY_RADIUS_SCENES,
  predictCoincidentSupportOnCPU,
  TIGHT_KRIGING_SEARCH_RADIUS
} from './local-kriging-coincident-support-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());
useCPUExecutorTestHooks();

const covariance = {model: 'exponential', sill: 1, range: 2} as const;

function createFixture() {
  const graph = new GPUCommandGraph(device);
  recordWGSLKernelNodes(graph);
  const memory = createCPUGraphMemory();
  function input<Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    words: number[]
  ) {
    const width = format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
    const view = createTransientView(graph, name, format, words.length / width);
    memory.write(view, format === 'uint32' ? Uint32Array.from(words) : Float32Array.from(words));
    return view;
  }
  function execute(nodes: readonly GPUCommandNode[]) {
    // The interpreter lacks vector comparisons and the uniform vec4 lookup. Retain the
    // actual dispatch words and rewrite vector equality as scalar component comparisons.
    const adapted = adaptMultipartNearestUniforms(nodes) as typeof nodes;
    const scalarNodes = adapted.map((node): GPUCommandNode => {
      if (node.type !== 'compute' || !node.compile) return node;
      return {
        ...node,
        compile(context) {
          const compiled = node.compile!(context);
          return {
            ...compiled,
            encode(encoding: Parameters<GPUCommandGraphComputeExecutable<void>['encode']>[0]) {
              const pass = new Proxy(encoding.computePass, {
                get(target, key) {
                  if (key === 'setPipeline') {
                    return (
                      pipeline: Parameters<typeof target.setPipeline>[0] & {source: string}
                    ) => {
                      const source = pipeline.source
                        .replace(
                          'all(first == second)',
                          '(first.x == second.x && first.y == second.y)'
                        )
                        // Index a named vector so the interpreter retains the selected lane.
                        .replace(
                          'let value = select((read_positions(neighbors[row]) - center)[',
                          'let centeredPosition = read_positions(neighbors[row]) - center;\n' +
                            '    let value = select(centeredPosition['
                        )
                        // Keep array members out of the executor's vector-member rewrite.
                        .replace(/(result\.\w+\[)(\w+)(\] =)/g, '$1$2 + 0u$3');
                      target.setPipeline({
                        ...pipeline,
                        source
                      } as typeof pipeline);
                    };
                  }
                  return Reflect.get(target, key);
                }
              });
              compiled.encode({...encoding, computePass: pass});
            }
          };
        }
      };
    });
    executeCommandNodesOnCPU(scalarNodes, memory);
  }
  return {graph, memory, input, execute};
}

function runRbf(offsets: number[], chunked: boolean) {
  const {graph, memory, input, execute} = createFixture();
  const backing = input('one-physical-word', 'uint32', [0]);
  const queries = [input('queries', 'float32x2', [4, 0])];
  const values = createTransientView(graph, 'results', 'float32x4', 1);
  const status = createTransientView(graph, 'status', 'uint32', 1);
  const contributor = new GPULocalRBF<
    GraphDataView<'float32x2'> | GraphVectorView<'float32x2'>,
    GraphDataView<'float32x4'> | GraphVectorView<'float32x4'>,
    GraphDataView<'uint32'> | GraphVectorView<'uint32'>
  >({
    positions: input('positions', 'float32x2', [4, 0]),
    values: input('values', 'float32', [7]),
    queries: chunked ? createVectorView('queries', 'float32x2', queries) : queries[0],
    neighborhoods: graph.createDataView(backing.buffer, {format: 'uint32', length: 0}),
    neighborhoodOffsets: input('offsets', 'uint32', offsets),
    kernel: 'gaussian',
    degree: -1,
    neighborCount: 1,
    output: chunked
      ? {
          values: createVectorView('results', 'float32x4', [values]),
          status: createVectorView('status', 'uint32', [status])
        }
      : {values, status}
  });
  execute(contributor.getCommandNodes(graph));
  return {values: [...memory.readFloat32(values)], status: memory.readUint32(status)[0]};
}

type KrigingFixtureOptions = {
  sampleIndex?: 'brute-force' | 'grid';
  positions?: number[];
  observations?: number[];
  supports?: number[];
  mean?: number;
  offsets?: number[];
  neighborCount?: number;
  searchRadius?: number;
  mode?: 'simple' | 'ordinary' | 'universal';
};

function createKrigingFixture({
  sampleIndex = 'brute-force',
  positions = [4, 0],
  observations = [7, 0, 0, 1],
  supports = [4, 0, 1, 0],
  mean = 0,
  offsets,
  neighborCount = 1,
  searchRadius,
  mode = 'simple'
}: KrigingFixtureOptions = {}) {
  const {graph, memory, input, execute} = createFixture();
  const values = createTransientView(graph, 'results', 'float32x4', 1);
  const status = createTransientView(graph, 'status', 'uint32', 1);
  const weights = createTransientView(graph, 'weights', 'float32', neighborCount);
  const backing = input('one-physical-word', 'uint32', [0]);
  const props = {
    positions: input('positions', 'float32x2', positions),
    observations: input('observations', 'float32x4', observations),
    supports: input('supports', 'float32x4', supports),
    supportCount: supports.length / 4,
    sampleIndex,
    ...(offsets && {
      neighborhoods: graph.createDataView(backing.buffer, {format: 'uint32', length: 0}),
      neighborhoodOffsets: input('offsets', 'uint32', offsets)
    }),
    parameters: input('params', 'float32', [...getGPULocalKrigingParameterValues({covariance})]),
    mode,
    means: [mean],
    emptyNeighborhood: mode === 'simple' ? ('prior' as const) : undefined,
    neighborCount,
    searchRadius,
    output: {values, status, weights: offsets ? undefined : weights}
  };
  return {graph, memory, execute, values, status, weights, props};
}

function runKriging(options: KrigingFixtureOptions = {}) {
  const {graph, memory, execute, values, status, weights, props} = createKrigingFixture(options);
  const contributor = new GPULocalKriging(props);
  const nodes = contributor.getCommandNodes(graph);
  if (props.sampleIndex === 'brute-force') {
    execute(nodes);
  } else {
    const prepareIndex = nodes.findIndex(node => node.id === 'local-kriging-index-prepare');
    execute(nodes.slice(0, prepareIndex + 1));
    const pack = nodes.find(node => node.id === 'local-kriging-index-pack-targets')!;
    const candidate = nodes.find(node => node.id === 'local-kriging-candidates')!;
    const view = (node: GPUCommandNode, binding: string) =>
      getWGSLKernelNodeRecord(graph, node.id)!.bindings.find(entry => entry.name === binding)!.view;

    // Emulate the published unit-domain GPUGridIndex, whose workgroups use barriers.
    // The preceding reduction/encoding and the following pack, walk and solve use emitted WGSL.
    const prepared = memory.readFloat32(view(nodes[prepareIndex], 'gridPositions'));
    const side = Math.ceil(Math.sqrt(props.positions.length / 2));
    const cells = Array.from({length: side * side}, () => [] as number[]);
    for (let row = 0; row < props.positions.length; row++) {
      const [x, y] = prepared.subarray(row * 2, row * 2 + 2);
      if (Number.isFinite(x) && Number.isFinite(y)) {
        const column = Math.min(side - 1, Math.floor(Math.fround(x * side)));
        const cellRow = Math.min(side - 1, Math.floor(Math.fround(y * side)));
        cells[cellRow * side + column].push(row);
      }
    }
    const sortedRows = cells.flat();
    const cellOffsets = [0];
    for (const cell of cells) cellOffsets.push(cellOffsets.at(-1)! + cell.length);
    memory.write(view(pack, 'rows'), Uint32Array.from(sortedRows));
    memory.write(view(pack, 'count'), Uint32Array.of(sortedRows.length));
    memory.write(view(candidate, 'cellOffsets'), Uint32Array.from(cellOffsets));
    execute(nodes.slice(nodes.indexOf(pack)));
  }
  return {
    values: [...memory.readFloat32(values)],
    words: [...memory.readUint32(values), ...memory.readUint32(weights)],
    status: memory.readUint32(status)[0],
    weights: [...memory.readFloat32(weights)]
  };
}

it.each([false, true])('rejects CSR offsets beyond an empty RBF view (chunked=%s)', chunked => {
  expect(runRbf([0, 0], chunked)).toEqual({values: [NaN, 0, 0, 0], status: 1});
  expect(runRbf([0, 1], chunked)).toEqual({values: [NaN, 0, 0, 0], status: 1});
});

it('rejects CSR offsets beyond an empty kriging view before applying the prior', () => {
  expect(runKriging({offsets: [0, 0]})).toMatchObject({values: [0, 1, 1, 0], status: 0});
  expect(runKriging({offsets: [0, 1]})).toMatchObject({values: [NaN, NaN, 0, 0], status: 1});
});

it.each([
  'brute-force',
  'grid'
] as const)('recovers a large-mean exact hit for coincident supports (%s)', sampleIndex => {
  const supports = [4, 0, 1, 0, 4, 0, 1, 0];
  for (const geometry of [[4, 0, 1, 0], supports, [...supports, 10, 0, 0, 0]]) {
    expect.soft(runKriging({sampleIndex, supports: geometry, mean: 2 ** 30})).toMatchObject({
      values: [7, 0, 1, 1],
      status: 0,
      weights: [1]
    });
  }
  const fractional = runKriging({sampleIndex, supports, mean: 11.3, observations: [0.7, 0, 0, 1]});
  expect(fractional.status).toBe(0);
  expect(fractional.words).toEqual([0x3f333330, 0, 0x3f800000, 0x3f800000, 0x3f800000]);
  const noisy = runKriging({sampleIndex, supports, mean: 2 ** 30, observations: [7, 1, 0, 1]});
  expect(noisy).toMatchObject({values: [2 ** 29, 0.5, 1, 1], status: 0, weights: [0.5]});
});

it('preserves noise and solve checks for exact simple kriging', () => {
  const noisy = runKriging({observations: [7, 1, 0, 1]});
  expect(noisy).toMatchObject({values: [3.5, 0.5, 1, 1], status: 0, weights: [0.5]});
  const singular = runKriging({
    mean: 2 ** 30,
    positions: [4, 0, 4, 0],
    observations: [7, 0, 0, 1, 8, 0, 0, 1],
    neighborCount: 2
  });
  expect(singular).toMatchObject({values: [NaN, NaN, 0, 0], status: 2, weights: [0, 0]});
});

it('represents both legacy centroids one float32 step below the common support coordinate', () => {
  const coordinate = Math.fround(0.7);
  const lowerCoordinate = coordinate - 2 ** -24;
  const singleton = Math.fround(Math.fround(coordinate * 13) / 13);
  const pair = Math.fround(Math.fround(Math.fround(coordinate * 3) + coordinate * 4) / 7);
  expect(singleton).toBe(lowerCoordinate);
  expect(pair).toBe(lowerCoordinate);
  expect(coordinate - lowerCoordinate).toBeGreaterThan(TIGHT_KRIGING_SEARCH_RADIUS);
});

it.each(COINCIDENT_SUPPORT_CASES)('corrects tight radius admission for $name', scene => {
  const expected = predictCoincidentSupportOnCPU(scene);
  expect(expected.values[3]).toBe(scene.admitted ? 1 : 0);
  for (const sampleIndex of ['brute-force', 'grid'] as const) {
    const result = runKriging({...scene, sampleIndex, searchRadius: TIGHT_KRIGING_SEARCH_RADIUS});
    expect(result.status, sampleIndex).toBe(expected.status);
    expect(result.values.slice(2), sampleIndex).toEqual(expected.values.slice(2));
    expect(result.values[0], sampleIndex).toBeCloseTo(expected.values[0], 5);
    expect(result.values[1], sampleIndex).toBeCloseTo(expected.values[1], 5);
    expect(result.weights[0], sampleIndex).toBeCloseTo(expected.weights[0], 5);
  }
});

it('reviews the full grid list when its exact-center ordering can hide a legacy nearer row', () => {
  const scene = COINCIDENT_GRID_BOUNDARY_SCENE;
  const scan = runKriging({...scene, sampleIndex: 'brute-force'});
  expect(scan.status).toBe(0);
  expect(scan.values[0]).toBeCloseTo(23, 4);
  expect(scan.values[3]).toBe(1);
  expect(runKriging({...scene, sampleIndex: 'grid'})).toEqual(scan);
});

it.each([
  'brute-force',
  'grid'
] as const)('uses one center for every ranked neighbor (%s)', sampleIndex => {
  const result = runKriging({...COINCIDENT_RANKING_SCENE, sampleIndex});
  expect(result).toMatchObject({values: [7, 0, 1, 1], status: 0, weights: [1]});
});

it.each([
  'brute-force',
  'grid'
] as const)('reproduces affine drift at the recovered support (%s)', sampleIndex => {
  const result = runKriging({...COINCIDENT_AFFINE_SCENE, sampleIndex});
  // The three noncollinear samples uniquely constrain the affine weights to [1, 0, 0].
  expect(result.status).toBe(0);
  expect(result.values[0]).toBeCloseTo(0, 5);
  expect(result.values[1]).toBeCloseTo(0, 5);
  expect(result.values[3]).toBe(3);
  expect(result.weights[0]).toBeCloseTo(1, 5);
  expect(result.weights[1]).toBeCloseTo(0, 5);
  expect(result.weights[2]).toBeCloseTo(0, 5);
});

it.each([
  'brute-force',
  'grid'
] as const)('detects changed admission beyond the retained prefix (%s)', sampleIndex => {
  const result = runKriging({...COINCIDENT_OMITTED_ADMISSION_SCENE, sampleIndex});
  expect(result).toMatchObject({values: [7, 0, 1, 1], status: 0, weights: [1]});
});

it.each(COINCIDENT_TINY_RADIUS_SCENES)('retains the in-radius sample for $name', scene => {
  for (const sampleIndex of ['brute-force', 'grid'] as const) {
    const result = runKriging({...scene, sampleIndex, mode: 'ordinary'});
    expect(result.status, sampleIndex).toBe(0);
    expect(result.values[0], sampleIndex).toBeCloseTo(7, 5);
    expect(result.values[1], sampleIndex).toBeCloseTo(0, 5);
    expect(Number.isFinite(result.values[2]) && result.values[2] > 0, sampleIndex).toBe(true);
    expect(result.values[3], sampleIndex).toBe(1);
    expect(result.weights[0], sampleIndex).toBeCloseTo(1, 5);
  }
});

it.each([
  0,
  Number.MIN_VALUE,
  NaN,
  1e40
])('rejects an unrepresentable searchRadius %s at construction', searchRadius => {
  const {props} = createKrigingFixture({searchRadius});
  expect(() => new GPULocalKriging(props)).toThrow(
    /^local-kriging searchRadius must be a finite number other than 0/
  );
});

it('rejects a negative searchRadius at construction', () => {
  const {props} = createKrigingFixture({searchRadius: -1});
  expect(() => new GPULocalKriging(props)).toThrow(
    /^local-kriging .*searchRadius must be positive when supplied/
  );
});

it.each([
  ['nonfinite coordinate at zero weight', NaN, 0],
  ['negative weight', 0, -1],
  ['infinite weight', 0, Infinity]
] as const)('retains invalid-support status for %s with an otherwise recoverable sample', (_name, positionX, weight) => {
  const scene = COINCIDENT_SUPPORT_CASES[0];
  for (const sampleIndex of ['brute-force', 'grid'] as const) {
    const result = runKriging({
      ...scene,
      sampleIndex,
      supports: [...scene.supports, positionX, 0, weight, 0],
      searchRadius: TIGHT_KRIGING_SEARCH_RADIUS
    });
    expect(result, sampleIndex).toMatchObject({values: [NaN, NaN, 0, 0], status: 1, weights: [0]});
  }
});

it.each([
  'brute-force',
  'grid'
] as const)('retains the sample at the base centroid of large equal weights (%s)', sampleIndex => {
  const weight = 2 ** 125;
  const result = runKriging({
    sampleIndex,
    positions: [0, 0],
    supports: [1, 0, weight, 0, 4, 0, weight, 0, -5, 0, weight, 0],
    searchRadius: 1e-8
  });
  expect(result.status).toBe(0);
  expect(result.values[0]).toBe(0.5277113318443298);
  expect(result.values[3]).toBe(1);
  expect(result.words).toEqual([0x3f071817, 0x3ea908f6, 0x3f800000, 0x3f800000, 0x3d9a64ad]);
});

it.each([
  'brute-force',
  'grid'
] as const)('retains the base result for a finite unevenly weighted centroid (%s)', sampleIndex => {
  const result = runKriging({
    sampleIndex,
    positions: [2 ** -48, 0],
    supports: [0, 0, 2 ** 70, 0, 2 ** 120, 0, 2 ** -98, 0],
    searchRadius: 2 ** -50
  });
  expect(result).toMatchObject({values: [7, 0, 1, 1], status: 0, weights: [1]});
  expect(result.words).toEqual([0x40e00000, 0, 0x3f800000, 0x3f800000, 0x3f800000]);
});

it('matches the exhaustive kriging scan when the grid extent overflows', () => {
  const data = {
    positions: [4, 0, -3e38, 0, 3e38, 0],
    observations: [7, 0, 0, 1, 8, 0, 0, 0, 9, 0, 0, 0]
  };
  const scan = runKriging(data);
  expect(scan).toMatchObject({values: [7, 0, 1, 1], status: 0, weights: [1]});
  expect(runKriging({...data, sampleIndex: 'grid'})).toEqual(scan);
});

it.each([
  'brute-force',
  'grid'
] as const)('preserves pre-change float32 output words (%s)', sampleIndex => {
  const block = runKriging({
    sampleIndex,
    positions: [0, 0, 1, 0, 3, 1, -1, -1],
    observations: [5, 0, 0, 1, 8, 0.04, 0, 1, 12, 0.1, 0, 1, 3, 0, 0, 1],
    supports: [1.125, -0.375, 0.7, 0, 2.75, 0.625, 3.1, 0],
    neighborCount: 2,
    mean: 0.5
  });
  const pointProps = {
    sampleIndex,
    // The old product/divide moved the ordinary singleton one float32 step to the lower row.
    positions: [12.399998664855957, 0, 12.399999618530273, 0],
    observations: [11, 0, 0, 1, 7, 0, 0, 1],
    supports: [12.399999618530273, 0, 1.5, 0]
  };
  const point = runKriging(pointProps);
  expect([block.status, point.status]).toEqual([0, 0]);
  // Captured from the pre-fix shaders, including the two retained block weights.
  expect(block.words).toEqual([
    1086008691, 1057590609, 1065335313, 1073741824, 1052873993, 1040757917
  ]);
  expect(point.words).toEqual([1093664752, 910163968, 1065353216, 1065353216, 1065353192]);
  expect(runKriging({...pointProps, searchRadius: 1e-3})).toEqual(point);
});

it.each([
  'brute-force',
  'grid'
] as const)('publishes the observed value with a second retained neighbor (%s)', sampleIndex => {
  const data = {
    sampleIndex,
    positions: [4, 0, 10, 0],
    observations: [7, 0, 0, 1, 8, 0, 0, 1],
    neighborCount: 2
  };
  const ordinary = runKriging({...data, mean: 1.25});
  expect(ordinary.words).toEqual([0x40e00000, 0, 0x3f800000, 0x40000000, 0x3f800000, 0]);
  expect(runKriging({...data, mean: 2 ** 30})).toEqual(ordinary);
  const fractional = runKriging({...data, mean: 11.3, observations: [0.7, 0, 0, 1, 8, 0, 0, 1]});
  // The original mean-centered arithmetic rounds the ordinary observation.
  expect(fractional.words).toEqual([0x3f333330, 0, 0x3f800000, 0x40000000, 0x3f800000, 0]);
});
