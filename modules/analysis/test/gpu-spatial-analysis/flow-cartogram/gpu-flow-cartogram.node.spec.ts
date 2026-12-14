// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, ComputePass, ComputePipeline} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT,
  getGPUFlowCartogramParameterValues,
  GPUFlowCartogram,
  GPUFlowCartogramOperation,
  type GPUFlowCartogramProps
} from '../../../src/gpu-spatial-analysis/flow-cartogram';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  concentratedCartogramDensity,
  computeFlowCartogramReference,
  CROSSING_CARTOGRAM_FIXTURE,
  hasCollapsedOrDoubledEdges,
  hasProperCrossings,
  maxAreaError,
  PADDED_CARTOGRAM_FIXTURE,
  rectangle,
  ringArea,
  WALL_CARTOGRAM_FIXTURE
} from './flow-cartogram-reference';

function makeProps(
  width = 8,
  height = 4,
  vertexCount = 12,
  device = createNullWebGPUDevice(),
  featureCount = 2
) {
  const graph = new GPUCommandGraph(device);
  let counter = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${counter++}`, format, length);
  const props: GPUFlowCartogramProps = {
    positions: view('float32x2', vertexCount),
    featureOffsets: view('uint32', featureCount + 1),
    polygonOffsets: view('uint32', featureCount + 1),
    ringOffsets: view('uint32', featureCount + 1),
    values: view('float32', featureCount),
    grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    parameters: view('float32', 8),
    maximumIterations: 4,
    output: {
      positions: view('float32x2', vertexCount * DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT),
      ringOffsets: view('uint32', featureCount + 1),
      displacement: view('float32x2', width * height),
      sourceFeatureRows: view('uint32', featureCount),
      maxAreaError: view('float32', 1),
      status: {
        validity: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        approximation: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        crossingDetected: view('uint32', 1)
      }
    }
  };
  const band = {
    id: 'density',
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', width * height)}
  } as const;
  return {graph, props, view, band};
}

function getCommandView(node: GPUCommandNode<undefined>, suffix: string) {
  for (const resource of node.resources ?? []) {
    if (
      'buffer' in resource &&
      'length' in resource.buffer &&
      resource.buffer.buffer.id.endsWith(suffix)
    ) {
      return resource.buffer;
    }
  }
  throw new Error(`${node.id} has no view ending in ${suffix}`);
}

it('refuses unsupported coordinates, affine layouts, and graph dimensions', () => {
  const {props, view} = makeProps();
  const refuse = (overrides: Partial<GPUFlowCartogramProps>, message: RegExp) =>
    expect(() => new GPUFlowCartogram({...props, ...overrides})).toThrow(message);
  refuse(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /^flow-cartogram .*longitude-latitude.*planar/
  );
  refuse({grid: {...props.grid, width: 3}}, /^flow-cartogram grid.width.*power of two.*1024/);
  refuse({grid: {...props.grid, height: 2048}}, /^flow-cartogram grid.height.*1024/);
  refuse(
    {grid: {...props.grid, affine: [1, 0.1, 0, 0, 1, 0]}},
    /^flow-cartogram grid.affine.*axis-aligned/
  );
  refuse(
    {grid: {...props.grid, affine: [1, 0, 0, 0, 0, 0]}},
    /^flow-cartogram grid.affine absolute row step/
  );
  refuse(
    {grid: {...props.grid, affine: [0, 0, 0, 0, 1, 0]}},
    /^flow-cartogram grid.affine column step/
  );
  refuse(
    {grid: {...props.grid, affine: [17, 0, 0, 0, 1, 0]}},
    /^flow-cartogram grid.affine cell aspect ratio.*16/
  );
  refuse(
    {grid: {...props.grid, affine: [1, 0, 2 ** 21, 0, 1, 0]}},
    /^flow-cartogram grid.affine column corner origin.*1048576/
  );
  refuse({positions: view('float32x2', 2)}, /^flow-cartogram positions rows.*1048576/);
  refuse({ringOffsets: view('uint32', 6)}, /^flow-cartogram ringOffsets rows.*5/);
  refuse({polygonOffsets: view('uint32', 4)}, /^flow-cartogram polygonOffsets rows.*3/);
  refuse({featureOffsets: view('uint32', 1)}, /^flow-cartogram featureOffsets rows.*2/);
  refuse({maximumIterations: 513}, /^flow-cartogram maximumIterations.*512/);
  refuse({maximumIterations: -1}, /^flow-cartogram maximumIterations.*0/);
  refuse({edgeSubdivisionCount: 3}, /^flow-cartogram edgeSubdivisionCount.*power of two.*4/);
  refuse({crossingCapacity: 1}, /^flow-cartogram crossingCapacity.*1048576/);
  refuse({crossingCapacity: 2 ** 20 + 1}, /^flow-cartogram crossingCapacity.*1048576/);
});

it('validates packed input shapes, exact status rows, and disjoint caller destinations', () => {
  const {props, view, band} = makeProps();
  const refuse = (overrides: Partial<GPUFlowCartogramProps>, message: RegExp) =>
    expect(() => new GPUFlowCartogram({...props, ...overrides})).toThrow(message);
  refuse({parameters: view('float32', 7)}, /^flow-cartogram parameters.*8/);
  refuse({values: view('float32', 1)}, /^flow-cartogram values.*2/);
  refuse(
    {values: view('uint32', 2) as unknown as GPUFlowCartogramProps['values']},
    /^flow-cartogram values must be packed.*float32/
  );
  refuse(
    {output: {...props.output, positions: view('float32x2', 47)}},
    /^flow-cartogram output.positions.*48/
  );
  refuse(
    {output: {...props.output, ringOffsets: view('uint32', 2)}},
    /^flow-cartogram output.ringOffsets.*3/
  );
  refuse(
    {output: {...props.output, displacement: view('float32x2', 31)}},
    /^flow-cartogram output.displacement.*32/
  );
  refuse(
    {output: {...props.output, sourceFeatureRows: view('uint32', 1)}},
    /^flow-cartogram output.sourceFeatureRows.*2/
  );
  refuse(
    {output: {...props.output, maxAreaError: view('float32', 0)}},
    /^flow-cartogram output.maxAreaError.*1/
  );
  for (const name of Object.keys(props.output.status)) {
    refuse(
      {output: {...props.output, status: {...props.output.status, [name]: view('uint32', 2)}}},
      new RegExp(`^flow-cartogram output.status.${name} must contain one uint32 row`)
    );
  }
  refuse(
    {
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          complete: view('uint32', 1)
        } as GPUFlowCartogramProps['output']['status']
      }
    },
    /^flow-cartogram output.status.complete.*supported/
  );
  refuse(
    {
      output: {
        ...props.output,
        status: Object.assign(
          Object.create(Object.create(null, {complete: {value: view('uint32', 1)}})),
          props.output.status
        )
      }
    },
    /^flow-cartogram output.status.complete.*supported/
  );
  refuse(
    {output: {...props.output, ringOffsets: props.ringOffsets}},
    /^flow-cartogram outputs must not share buffers with inputs: output.ringOffsets conflicts with ringOffsets/
  );
  refuse(
    {
      output: {
        ...props.output,
        status: {...props.output.status, converged: props.output.status.validity}
      }
    },
    /^flow-cartogram .*validity and .*converged.*overlap/
  );
  refuse(
    {densityRaster: band, crossingCapacity: 2},
    /^flow-cartogram crossingCapacity must be omitted/
  );
  refuse({densityRaster: {...band, id: ''}}, /^flow-cartogram densityRaster.id.*nonempty/);
  refuse(
    {densityRaster: {...band, storage: {...band.storage, values: view('float32', 31)}}},
    /^flow-cartogram densityRaster.storage.values.*32/
  );
  refuse(
    {densityRaster: {...band, validity: view('uint32', 31)}},
    /^flow-cartogram densityRaster.validity.*32/
  );
  refuse(
    {densityRaster: {...band, scale: Infinity}},
    /^flow-cartogram densityRaster.scale.*finite/
  );
});

it('accepts both inclusive float32 affine step endpoints in the constructor and packer', () => {
  const {props} = makeProps();
  for (const step of [1e-12, 1e12]) {
    const grid = {...props.grid, affine: [step, 0, 0, 0, -step, 0] as const};
    expect(() => new GPUFlowCartogram({...props, grid})).not.toThrow();
    expect(Array.from(getGPUFlowCartogramParameterValues(grid).slice(2, 4))).toEqual([
      Math.fround(step),
      Math.fround(-step)
    ]);
  }
});

it('packs flipped point rasters and bounds the per-frame control values', () => {
  const grid = {
    ...makeProps().props.grid,
    affine: [2, 0, 11, 0, -4, 21] as const,
    pixelInterpretation: 'point' as const
  };
  expect(
    Array.from(
      getGPUFlowCartogramParameterValues(grid, {
        areaErrorTolerance: 0.25,
        minimumDensity: 0.125,
        smoothing: 0.5,
        maximumTimeStep: 0.125
      })
    )
  ).toEqual([10, 23, 2, -4, 0.25, 0.125, 0.5, 0.125]);
  for (const [parameter, value, limit] of [
    ['areaErrorTolerance', 0.51, '0.5'],
    ['minimumDensity', 0, '0.0009765625'],
    ['smoothing', 1.5, '1'],
    ['maximumTimeStep', 1, '0.25']
  ] as const) {
    expect(() => getGPUFlowCartogramParameterValues(grid, {[parameter]: value})).toThrow(
      new RegExp(`^getGPUFlowCartogramParameterValues ${parameter}.*${limit}`)
    );
  }
  expect(() => getGPUFlowCartogramParameterValues(grid, {}, new Float32Array(7))).toThrow(
    /^getGPUFlowCartogramParameterValues target must hold 8/
  );
});

it('plans two reflected published FFTs and GPU-disarms advection while retaining captured views', () => {
  const {graph, props, view} = makeProps();
  const contributor = new GPUFlowCartogram({...props, maximumCorrections: 0});
  const originalDestination = props.output.status.converged;
  props.output.status.converged = view('uint32', 1);
  props.maximumIterations = 0;
  props.grid.width = 4;
  expect(contributor.props.output.status.converged).toBe(originalDestination);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(
    nodes.filter(node => node.id.startsWith('flow-cartogram-forward-')).length
  ).toBeGreaterThan(1);
  expect(
    nodes.filter(node => node.id.startsWith('flow-cartogram-inverse-')).length
  ).toBeGreaterThan(1);
  const advection = nodes.filter(node => node.id.startsWith('flow-cartogram-advect-'));
  expect(advection).toHaveLength(4);
  expect(
    advection.every(node => node.condition?.source === 'gpu' && node.condition.mode === 'indirect')
  ).toBe(true);
  const controllers = nodes.filter(node => node.id.startsWith('flow-cartogram-advance-time-'));
  expect(controllers).toHaveLength(4);
  for (const [attempt, node] of controllers.entries()) {
    const condition = node.condition;
    expect(condition?.source).toBe('gpu');
    if (condition?.source !== 'gpu') throw new Error('Missing controller dispatch');
    expect(condition.mode).toBe('indirect');
    expect(condition.byteOffset).toBe(12 * Math.floor(attempt / 2));
    expect(
      node.resources
        ?.filter(resource => {
          if (!('buffer' in resource)) return false;
          const buffer = 'length' in resource.buffer ? resource.buffer.buffer : resource.buffer;
          return buffer === condition.buffer;
        })
        .map(resource => resource.usage)
    ).toEqual(['indirect']);
  }
  const sources = getParsedKernelSources(
    nodes.filter(node => node.workload?.operation === 'GPUFlowCartogram')
  );
  for (const {source, id, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  expect(sources.get('flow-cartogram-even-extension')).toContain('const WIDTH: u32 = 8u;');
  expect(sources.get('flow-cartogram-flux-spectrum')).toContain('fluxX + vec2f(-fluxY.y, fluxY.x)');
  expect(sources.get('flow-cartogram-initialize-controllers')).toContain(
    'index == 0u && shouldRun'
  );
  expect(sources.get('flow-cartogram-advance-time-0')).toContain(
    'if (next > time && nextAttempt < 4u)'
  );
  expect(sources.get('flow-cartogram-publish-result-status')).toContain(
    'topologyFailure[topologyFailureOffset] == 0u'
  );
});

it('accepts each density route’s explicit correction default and bounds both maximal plans', () => {
  for (const withBand of [false, true]) {
    const vertexCount = 2 ** 20;
    const {graph, props, band} = makeProps(
      1024,
      1024,
      vertexCount,
      undefined,
      Math.floor(vertexCount / 3)
    );
    const contributor = new GPUFlowCartogram({
      ...props,
      ...(withBand ? {densityRaster: band} : {crossingCapacity: 2 ** 20}),
      maximumCorrections: withBand ? 0 : 5,
      maximumIterations: 512
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.includes('-rasterize-sort-polygon'))).toBe(!withBand);
    expect(nodes.some(node => node.id.includes('-normalize-density'))).toBe(withBand);
    expect(nodes.some(node => node.id === 'flow-cartogram-correction-5-begin-flow')).toBe(
      !withBand
    );
  }
});

it('preflights the reflected plane against the device storage limit before declaring nodes', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'limits', {
    value: {...device.limits, maxStorageBufferBindingSize: 4 * 1024 * 1024}
  });
  const {graph, props} = makeProps(512, 512, 12, device);
  expect(() => new GPUFlowCartogram(props).getCommandNodes(graph)).toThrow(
    /^flow-cartogram grid.width and grid.height must fit reflected GPUFFT2D device limits/
  );
});

it('compiles small command graphs for both density routes without aliasing dependencies', () => {
  for (const [width, height, withBand] of [
    [8, 4, false],
    [2, 2, false],
    [8, 4, true]
  ] as const) {
    const device = createNullWebGPUDevice();
    Object.defineProperty(device, 'props', {
      value: {...device.props, _cacheShaders: false, _cachePipelines: false}
    });
    Object.defineProperty(device, 'createComputePipeline', {
      value: () => ({hash: '', destroy() {}}) as unknown as ComputePipeline
    });
    const {graph, props, band} = makeProps(width, height, 12, device);
    graph.add(new GPUFlowCartogram({...props, densityRaster: withBand ? band : undefined}));
    try {
      graph.compile().destroy();
    } finally {
      device.destroy();
    }
  }
});

it('declares the GPUGraph operation ports and rejects an aliased output graph value', () => {
  const props = {
    grid: makeProps().props.grid,
    vertexCount: 12,
    featureCount: 2,
    ringCount: 2,
    positions: 'original',
    featureOffsets: 'features',
    polygonOffsets: 'polygons',
    ringOffsets: 'rings',
    values: 'weights',
    parameters: 'parameters',
    densityRaster: {values: 'population-raster', validity: 'raster-validity'},
    output: {
      positions: 'moved',
      ringOffsets: 'moved-rings',
      displacement: 'displacement',
      sourceFeatureRows: 'source-features',
      maxAreaError: 'maximum-error',
      status: {
        validity: 'validity',
        iterationCount: 'iteration-count',
        converged: 'converged',
        iterationLimitReached: 'iteration-limit-reached',
        candidateOverflow: 'candidate-overflow',
        approximation: 'approximation',
        unresolvedCount: 'unresolved-count',
        crossingDetected: 'crossing-detected'
      }
    }
  };
  const operation = new GPUFlowCartogramOperation(props);
  expect(operation.inputs).toMatchObject({
    densityValues: 'population-raster',
    densityValidity: 'raster-validity'
  });
  expect(operation.getOutput('movedPositions')).toEqual({
    value: 'moved',
    format: 'float32x2',
    length: 48
  });
  expect(operation.getOutput('movedRingOffsets')).toEqual({
    value: 'moved-rings',
    format: 'uint32',
    length: 3
  });
  expect(operation.getOutput('displacement')).toEqual({
    value: 'displacement',
    format: 'float32x2',
    length: 32
  });
  expect(operation.getOutput('sourceFeatureRows')).toEqual({
    value: 'source-features',
    format: 'uint32',
    length: 2
  });
  expect(operation.getOutput('validity')).toEqual({value: 'validity', format: 'uint32', length: 1});
  expect(
    () =>
      new GPUFlowCartogramOperation({...props, output: {...props.output, positions: 'original'}})
  ).toThrow(/^flow-cartogram .*original/);
  expect(
    () =>
      new GPUFlowCartogramOperation({
        ...props,
        output: {
          ...props.output,
          status: Object.assign(Object.create({complete: 'stale-certificate'}), props.output.status)
        }
      })
  ).toThrow(/^flow-cartogram output.status.complete.*supported/);
  operation.destroy();
});

it('subdivides a disjoint coverage whose moved corner chords cross within the area tolerance', () => {
  const options = {density: concentratedCartogramDensity(), areaErrorTolerance: 0.5};
  const coarse = computeFlowCartogramReference(CROSSING_CARTOGRAM_FIXTURE, {
    ...options,
    edgeSubdivisionCount: 1
  });
  expect(coarse.maxAreaError).toBeCloseTo(0.29334128, 7);
  expect(coarse.crossingDetected).toBe(1);
  expect(coarse.converged).toBe(0);
  const subdivided = computeFlowCartogramReference(CROSSING_CARTOGRAM_FIXTURE, options);
  expect(subdivided.geometryRings.map(ring => ring.length)).toEqual([16, 16]);
  expect(subdivided.crossingDetected).toBe(0);
  expect(subdivided.converged).toBe(1);
});

it('counts a rejected first trial without moving its geometry', () => {
  const fixture = {
    width: 8,
    height: 8,
    rings: [rectangle(2, 2, 5, 5)],
    weights: [1]
  };
  const options = {density: concentratedCartogramDensity()};
  const zero = computeFlowCartogramReference(fixture, {...options, maximumIterations: 0});
  const rejected = computeFlowCartogramReference(fixture, {...options, maximumIterations: 1});
  expect(rejected.geometryRings).toEqual(zero.geometryRings);
  expect(rejected.displacement).toEqual(zero.displacement);
  expect([zero.iterationCount, rejected.iterationCount, rejected.iterationLimitReached]).toEqual([
    0, 1, 1
  ]);
});

it('executes only pending GPU controllers and clears their gates on replay', () => {
  const {graph, props} = makeProps();
  const nodes = new GPUFlowCartogram({...props, maximumCorrections: 0}).getCommandNodes(graph);
  const initialize = nodes.find(node => node.id.endsWith('-initialize-controllers'))!;
  const controllers = nodes.filter(node => node.id.includes('-advance-time-'));
  const state = getCommandView(initialize, '-integration-state');
  const correction = getCommandView(initialize, '-correction-state');
  const stepError = getCommandView(controllers[0], '-step-error');
  const memory = createCPUGraphMemory();
  memory.write(props.parameters, Float32Array.of(0, 0, 1, 1, 0.05, 0.05, 0, 0.125));
  memory.write(correction, Uint32Array.of(1, 0));
  const counts = () => controllers.map(node => memory.workgroupCounts.get(node.id));

  memory.write(state, Float32Array.of(0, 1, 0, 1, 1, 0));
  memory.write(stepError, Float32Array.of(0));
  executeCommandNodesOnCPU([initialize, ...controllers], memory);
  expect(counts()).toEqual([1, 0, 0, 0]);
  expect(memory.readFloat32(state)[2]).toBe(1);

  memory.workgroupCounts.clear();
  memory.write(state, Float32Array.of(0, 0.125, 0, 1, 1, 0));
  memory.write(stepError, Float32Array.of(2));
  executeCommandNodesOnCPU([initialize, ...controllers], memory);
  expect(counts()).toEqual([1, 1, 1, 1]);
  const [time, proposedTime, iterationCount] = memory.readFloat32(state);
  expect(time).toBe(0);
  expect(proposedTime).toBeGreaterThan(0);
  expect(iterationCount).toBe(4);

  memory.workgroupCounts.clear();
  memory.write(state, Float32Array.of(1, 1, 0, 1, 1, 0));
  executeCommandNodesOnCPU([initialize, ...controllers], memory);
  expect(counts()).toEqual([0, 0, 0, 0]);
});

it('routes cancellation-prone determinants to integer orientation arithmetic', () => {
  const {graph, props} = makeProps(128, 128, 3, undefined, 1);
  const nodes = new GPUFlowCartogram({...props, maximumIterations: 0}).getCommandNodes(graph);
  const measure = nodes.find(node => node.id.endsWith('-original-geometry-edge-cross'))!;
  const source = getParsedKernelSources([measure]).get(measure.id);
  expect(source).toContain('area = 0.5 * orientExactDeterminant(origin, start, finish);');
  const delta = 1 / 256;
  for (const shift of [0, 1]) {
    const [startX, startY, finishX, finishY] = Float32Array.of(
      shift + 64 + delta,
      shift + 64 + 2 * delta,
      shift + 64 - 2 * delta,
      shift + 64 - delta
    );
    const positive = (startX - shift) * (finishY - shift);
    const negative = (startY - shift) * (finishX - shift);
    expect(Math.fround(positive) - Math.fround(negative)).toBe(0);
    expect((positive - negative) / 2).toBe(1.5 * delta ** 2);
  }
});

it('executes exact totals and cross-products for shares that round to equal float32 values', () => {
  for (const featureCount of [2, 34]) {
    const {graph, props} = makeProps(8, 8, 3 * featureCount, undefined, featureCount);
    const nodes = new GPUFlowCartogram({...props, maximumCorrections: 0}).getCommandNodes(graph);
    const totals = nodes.filter(node =>
      /-sum-(original-world-areas|target-weights)-/.test(node.id)
    );
    const compare = nodes.find(node => node.id === 'flow-cartogram-area-errors')!;
    expect(getParsedKernelSources([compare]).get(compare.id)).not.toMatch(/\b(?:WIDTH|HEIGHT)\b/);
    const areas = getCommandView(compare, '-areas');
    const weights = getCommandView(compare, '-usable-weights');
    const state = getCommandView(compare, '-integration-state');
    const errors = getCommandView(compare, '-area-errors');
    const memory = createCPUGraphMemory();
    const nextWeight = Math.fround(14 + 2 ** -20);
    memory.write(props.parameters, Float32Array.of(0, 0, 1, 1, 0, 0.05, 0, 0.125));
    memory.write(state, Float32Array.of(1, 1, 0, 1, 1, 0));
    const originalAreas = new Float32Array(featureCount).fill(1);
    const targetWeights = new Float32Array(featureCount).fill(7);
    originalAreas[1] = 2;
    const areaSum = featureCount + 1;
    for (const weight of [14, nextWeight]) {
      targetWeights[1] = weight;
      memory.write(areas, originalAreas);
      memory.write(weights, targetWeights);
      executeCommandNodesOnCPU([...totals, compare], memory);
      const weightSum = 7 * (featureCount - 1) + weight;
      const expected = Array.from(originalAreas, (area, feature) => {
        const targetProduct = areaSum * targetWeights[feature];
        return Math.abs(area * weightSum - targetProduct) / targetProduct;
      });
      expect(Array.from(memory.readFloat32(errors))).toEqual(
        expected.map(error => expect.closeTo(error, 14))
      );
    }
  }
});

it('keeps uniform density at identity even with zero budget, and reports an unachieved area target', () => {
  const fixture = {...WALL_CARTOGRAM_FIXTURE, weights: [1, 1]};
  const reference = computeFlowCartogramReference(fixture, {maximumIterations: 0});
  expect(reference.rings).toEqual(fixture.rings);
  expect(reference.displacement.every(value => value === 0)).toBe(true);
  expect([
    reference.iterationCount,
    reference.converged,
    reference.iterationLimitReached,
    reference.maxAreaError
  ]).toEqual([0, 1, 0, 0]);
  const inconsistent = computeFlowCartogramReference(WALL_CARTOGRAM_FIXTURE, {
    density: Array(128).fill(3),
    maximumIterations: 0
  });
  expect(inconsistent.rings).toEqual(WALL_CARTOGRAM_FIXTURE.rings);
  expect([
    inconsistent.maxAreaError,
    inconsistent.converged,
    inconsistent.iterationLimitReached
  ]).toEqual([1, 0, 0]);
});

it('builds a no-flux box and moves area toward 3:1 from a hand-checked 1:1 layout', () => {
  const fixture = WALL_CARTOGRAM_FIXTURE;
  expect(fixture.rings.map(ringArea)).toEqual([64, 64]);
  expect(maxAreaError(fixture.rings, fixture)).toBe(1);
  const result = computeFlowCartogramReference(fixture, {areaErrorTolerance: 0.05});
  expect(result.iterationCount).toBeGreaterThanOrEqual(8);
  expect(Math.abs(result.rings[0][8][0] - 12)).toBeLessThan(0.15);
  expect(result.rings[0][8]).toEqual(result.rings[1][0]);
  expect(result.rings[0][8][1]).toBeLessThan(1e-12);
  expect(result.rings[0][0]).toEqual([0, 0]);
  expect(result.maxAreaError).toBeLessThan(0.05);
  expect(result.converged).toBe(1);
  expect(hasProperCrossings(result.rings)).toBe(false);
  for (let row = 0; row < fixture.height; row++) {
    for (let column = 0; column < fixture.width; column++) {
      const x = row * (fixture.width + 1) + column;
      const y = row * fixture.width + column;
      const divergence =
        result.horizontalFlux[x + 1] -
        result.horizontalFlux[x] +
        result.verticalFlux[y + fixture.width] -
        result.verticalFlux[y];
      expect(divergence).toBeCloseTo(result.density[y] - result.densityMean, 11);
    }
  }
});

it('returns a partial valid flow when the adaptive step budget is exhausted', () => {
  const fixture = PADDED_CARTOGRAM_FIXTURE;
  const initial = computeFlowCartogramReference(fixture, {maximumIterations: 0});
  const partial = computeFlowCartogramReference(fixture, {maximumIterations: 2});
  const complete = computeFlowCartogramReference(fixture);
  expect(initial.maxAreaError).toBe(1);
  expect(partial.iterationCount).toBeGreaterThan(0);
  expect(partial.iterationCount).toBeLessThanOrEqual(2);
  expect(partial.iterationLimitReached).toBe(1);
  expect(partial.converged).toBe(0);
  expect(partial.maxAreaError).toBeLessThan(initial.maxAreaError);
  expect(complete.maxAreaError).toBeLessThan(partial.maxAreaError);
  expect(hasProperCrossings(complete.rings)).toBe(false);
});

it('spots a collapsed edge and collinear backtracking that a strict crossing test misses', () => {
  expect(
    hasCollapsedOrDoubledEdges([
      [
        [0, 0],
        [2, 0],
        [1, 0],
        [1, 1]
      ]
    ])
  ).toBe(true);
  expect(
    hasCollapsedOrDoubledEdges([
      [
        [0, 0],
        [1, 0],
        [1, 0],
        [0, 1]
      ]
    ])
  ).toBe(true);
  expect(hasCollapsedOrDoubledEdges(PADDED_CARTOGRAM_FIXTURE.rings)).toBe(false);
});

it('refuses overlapping aligned writable bindings in the same publication only', () => {
  const {graph, props, view} = makeProps();
  const storage = view('uint32', 2).buffer;
  const maxAreaError = graph.createDataView(storage, {format: 'float32', byteOffset: 0, length: 1});
  const secondWord = graph.createDataView(storage, {format: 'uint32', byteOffset: 4, length: 1});
  expect(
    () =>
      new GPUFlowCartogram({
        ...props,
        output: {
          ...props.output,
          maxAreaError,
          status: {...props.output.status, validity: secondWord}
        }
      })
  ).toThrow(/^flow-cartogram .*overlap/);
  expect(
    () =>
      new GPUFlowCartogram({
        ...props,
        output: {
          ...props.output,
          maxAreaError,
          status: {...props.output.status, approximation: secondWord}
        }
      })
  ).not.toThrow();
});

it('bounds polygon corrections and the caller float32 no-data marker independently', () => {
  const {props, band} = makeProps();
  expect(() => new GPUFlowCartogram({...props, maximumCorrections: 6})).toThrow(
    /^flow-cartogram maximumCorrections.*5/
  );
  expect(
    () => new GPUFlowCartogram({...props, maximumCorrections: 1, densityRaster: band})
  ).toThrow(/^flow-cartogram maximumCorrections must be 0 or omitted/);
  expect(
    () =>
      new GPUFlowCartogram({
        ...props,
        densityRaster: {...band, noDataValue: -3.4028234663852886e38}
      })
  ).not.toThrow();
  expect(
    () => new GPUFlowCartogram({...props, densityRaster: {...band, noDataValue: Number.MAX_VALUE}})
  ).toThrow(/^flow-cartogram densityRaster.noDataValue.*float32/);
});

it('gates the fractional polygon coverage and two-dimensional FFT in later corrections', () => {
  const {graph, props} = makeProps(4, 4, 32, undefined, 8);
  const contributor = new GPUFlowCartogram({...props, maximumCorrections: 1});
  const nodes = contributor.getCommandNodes(graph);
  const correctionNodes = nodes.filter(node => node.id.includes('correction-1'));
  expect(
    correctionNodes.some(
      node => node.id.includes('fractional-coverage-intersect') && node.condition?.source === 'gpu'
    )
  ).toBe(true);
  expect(
    correctionNodes.some(node => node.id.includes('forward') && node.condition?.source === 'gpu')
  ).toBe(true);
  const sources = getParsedKernelSources(
    correctionNodes.filter(node => node.workload?.operation === 'GPUFlowCartogram')
  );
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('advances the concentrated peak fixture on all four sides within the budget', () => {
  const width = 32;
  const height = 32;
  const fixture = {width, height, rings: [rectangle(12, 12, 19, 19)], weights: [1]};
  const density = Array(width * height).fill(0);
  density[15 * width + 15] = 1;
  const result = computeFlowCartogramReference(fixture, {density, maximumIterations: 512});
  expect(result.iterationLimitReached).toBe(0);
  expect(result.displacement[2 * (15 * width + 14)]).toBeLessThan(-3);
  expect(result.displacement[2 * (15 * width + 16)]).toBeGreaterThan(3);
  expect(result.displacement[2 * (14 * width + 15) + 1]).toBeLessThan(-3);
  expect(result.displacement[2 * (16 * width + 15) + 1]).toBeGreaterThan(3);
  const fixedEndpoint = result.integrateAtTimeOne([14.5, 15.5]);
  expect(
    Math.abs(result.displacement[2 * (15 * width + 14)] - (fixedEndpoint[0] - 14.5))
  ).toBeLessThan(0.08);
});

it('matches every armed correction dispatch with the primitive’s original direct shape', () => {
  for (const [width, height, crossingCapacity, vertices, features, maximumDimension] of [
    [2, 2, undefined, 12, 2],
    [4, 4, undefined, 128, 8],
    [8, 4, 32, 12, 2],
    [32, 16, 1024, 12, 2],
    [32, 16, 8192, 12, 2, 16]
  ] as const) {
    const device = createNullWebGPUDevice();
    if (maximumDimension !== undefined) {
      device.limits.maxComputeWorkgroupsPerDimension = maximumDimension;
    }
    const {graph, props} = makeProps(width, height, vertices, device, features);
    const nodes = new GPUFlowCartogram({
      ...props,
      crossingCapacity,
      maximumCorrections: 1,
      maximumIterations: 2
    }).getCommandNodes(graph);
    const sources = getParsedKernelSources(
      nodes.filter(
        node => node.id.endsWith('-arm-correction') || node.id === 'flow-cartogram-begin-flow'
      )
    );
    Object.defineProperty(device, 'props', {
      value: {...device.props, _cacheShaders: false, _cachePipelines: false}
    });
    Object.defineProperty(device, 'createComputePipeline', {
      value: () => ({hash: '', destroy() {}}) as unknown as ComputePipeline
    });
    let checked = 0;
    try {
      for (const node of nodes) {
        if (node.type !== 'compute' || node.condition?.source !== 'gpu') continue;
        if (
          !node.condition.buffer.id.startsWith('flow-cartogram-correction-1') &&
          node.condition.buffer.id !== 'flow-cartogram-dispatch'
        )
          continue;
        const gate = node.condition.buffer.id;
        const control = gate.endsWith('-gate')
          ? gate.replace(/-gate$/, '-arm-correction')
          : 'flow-cartogram-begin-flow';
        const source = sources.get(control)!;
        const armed = control.endsWith('-arm-correction')
          ? source.split('} else {')[0]
          : source
              .slice(source.lastIndexOf('if (valid && resolved && !stationary)'))
              .split('} else {')[0];
        const values = new Map<number, number>();
        for (const match of armed.matchAll(/dispatch\[dispatchOffset \+ (\d+)u\] = (\d+)u;/g)) {
          values.set(Number(match[1]), Number(match[2]));
        }
        const base = (node.condition.byteOffset ?? 0) / 4;
        const masked = nodes.find(
          candidate => candidate.id === gate.replace(/-gate$/, `-mask-inner-dispatch-${base / 3}`)
        );
        if (masked) {
          // It uses the original GPU-written active count in place of a static direct dispatch.
          expect(masked.resources?.length).toBe(3);
          continue;
        }
        const dispatches: number[][] = [];
        const compiled = node.compile({device});
        try {
          compiled.encode({
            computePass: {
              setPipeline() {},
              setBindings() {},
              dispatch(x: number, y = 1, z = 1) {
                dispatches.push([x, y, z]);
              }
            } as unknown as ComputePass,
            getBuffer: () => ({}) as Buffer
          } as unknown as Parameters<typeof compiled.encode>[0]);
          expect(dispatches, node.id).toEqual([
            [values.get(base), values.get(base + 1), values.get(base + 2)]
          ]);
          checked++;
        } finally {
          compiled.destroy?.();
        }
      }
    } finally {
      device.destroy();
    }
    expect(checked).toBeGreaterThan(20);
  }
});
