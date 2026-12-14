// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterFractionalZonalDistribution,
  type GPURasterFractionalZonalDistributionProps
} from '../../../src/raster-analysis/gpu-raster-fractional-zonal-distribution';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount,
  getPrivateMemoryBytes,
  CORE_PRIVATE_MEMORY_LIMIT_BYTES
} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import fixture from '../../oracles/fixtures/fractional-zonal-distribution.json';

function createProps(capacity = 8, zoneCount = 2, probabilityCount = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let identifier = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `distribution-${identifier++}`, format, length);
  const inputValues = view('float32', 8);
  const props: Omit<GPURasterFractionalZonalDistributionProps, 'output'> & {
    output: Omit<GPURasterFractionalZonalDistributionProps['output'], 'zoneStatus'>;
  } = {
    grid: {width: 8, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    input: {id: 'input', format: 'float32', storage: {kind: 'buffer', values: inputValues}},
    zoneCount,
    coverage: {
      zoneIds: view('uint32', capacity),
      cellIds: view('uint32', capacity),
      fractions: view('float32', capacity),
      zoneValidity: view('uint32', zoneCount),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1)
      }
    },
    probabilities: view('float32', probabilityCount),
    output: {
      mean: view('float32', zoneCount),
      populationVariance: view('float32', zoneCount),
      sampleVariance: view('float32', zoneCount),
      effectiveSampleSizes: view('float32', zoneCount),
      weightSum: view('float32', zoneCount),
      squaredWeightSum: view('float32', zoneCount),
      coveredArea: view('float32', zoneCount),
      validArea: view('float32', zoneCount),
      quantiles: view('float32', zoneCount * probabilityCount),
      quantileValidity: view('uint32', zoneCount * probabilityCount),
      validity: view('uint32', zoneCount),
      status: view('uint32', zoneCount)
    }
  };
  return {graph, props, view, inputValues};
}

it('validates and snapshots requested zone diagnostics at construction', () => {
  const {props, view} = createProps();
  const id = 'distribution-diagnostics';
  type ZoneStatus = NonNullable<GPURasterFractionalZonalDistributionProps['output']['zoneStatus']>;
  const create = (zoneStatus: ZoneStatus) =>
    new GPURasterFractionalZonalDistribution({id, ...props, output: {...props.output, zoneStatus}});
  const expected = view('uint32', 2);
  let destination = expected;
  let reads = 0;
  const status = Object.defineProperty({}, 'invalidInput', {
    get: () => {
      reads++;
      return destination;
    }
  });
  const contributor = create(Object.create(status) as ZoneStatus);
  destination = view('uint32', 2);
  expect(contributor.props.output.zoneStatus?.invalidInput).toBe(expected);
  expect(reads).toBe(1);
  expect(() => create({noValidSupport: view('uint32', 1)})).toThrow(
    /^distribution-diagnostics output\.zoneStatus\.noValidSupport must have 2 rows/
  );
  expect(() => create({nonFiniteResult: view('float32', 2)} as unknown as ZoneStatus)).toThrow(
    /^distribution-diagnostics output\.zoneStatus\.nonFiniteResult.*uint32/
  );
  expect(() => create({complete: view('uint32', 2)} as ZoneStatus)).toThrow(
    /^distribution-diagnostics output\.zoneStatus\.complete must be one of/
  );
  expect(() => create(null as unknown as ZoneStatus)).toThrow(
    /^distribution-diagnostics output\.zoneStatus must be a map/
  );
  expect(() => create({invalidInput: props.output.status})).toThrow(
    /^distribution-diagnostics output\.status and output\.zoneStatus\.invalidInput logical byte ranges must not overlap/
  );
});

it.each([
  8, 65536
])('builds all five diagnostic publishers within the node budget for %i tuples', capacity => {
  const {graph, props, view} = createProps(capacity);
  const observationWeights = view('float32', props.grid.width * props.grid.height);
  const zoneStatus = {
    incompleteCoverage: view('uint32', props.zoneCount),
    invalidInput: view('uint32', props.zoneCount),
    noValidSupport: view('uint32', props.zoneCount),
    insufficientSampleSupport: view('uint32', props.zoneCount),
    nonFiniteResult: view('uint32', props.zoneCount)
  };
  const baseline = new GPURasterFractionalZonalDistribution({...props, observationWeights});
  const contributor = new GPURasterFractionalZonalDistribution({
    ...props,
    observationWeights,
    output: {...props.output, zoneStatus}
  });
  const nodes = contributor.getCommandNodes(graph);
  for (const field of Object.keys(zoneStatus)) {
    const publisher = nodes.find(node => node.id === `${contributor.id}-publish-${field}`);
    expect(publisher?.type).toBe('compute');
    if (publisher?.type !== 'compute') throw new Error(`Expected a publisher for ${field}`);
    expect(publisher.kernel?.bindings.map(binding => binding.name)).toEqual([
      'summary',
      'zoneFlag'
    ]);
  }
  expect(contributor.estimatedCommandNodeCount).toBe(baseline.estimatedCommandNodeCount + 5);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
});

it('CCK-01 rejects wrong scalar formats on every named distribution port', () => {
  const {props, view} = createProps();
  for (const port of ['zoneIds', 'cellIds', 'fractions', 'zoneValidity'] as const) {
    const original = props.coverage[port];
    const wrong = view(original.format === 'uint32' ? 'float32' : 'uint32', original.length);
    expect(
      () =>
        new GPURasterFractionalZonalDistribution({
          ...props,
          coverage: {...props.coverage, [port]: wrong} as typeof props.coverage
        }),
      port
    ).toThrow();
  }
  for (const port of ['count', 'requiredCount', 'overflow', 'candidateOverflow'] as const) {
    expect(
      () =>
        new GPURasterFractionalZonalDistribution({
          ...props,
          coverage: {
            ...props.coverage,
            status: {...props.coverage.status, [port]: view('float32', 1)}
          } as typeof props.coverage
        }),
      port
    ).toThrow();
  }
  for (const [port, original] of Object.entries(props.output)) {
    const wrong = view(original.format === 'uint32' ? 'float32' : 'uint32', original.length);
    expect(
      () =>
        new GPURasterFractionalZonalDistribution({
          ...props,
          output: {...props.output, [port]: wrong} as typeof props.output
        }),
      port
    ).toThrow();
  }
  for (const port of ['observationWeights', 'cellAreas', 'parameters'] as const) {
    expect(
      () =>
        new GPURasterFractionalZonalDistribution({
          ...props,
          [port]: view('uint32', 8)
        } as unknown as GPURasterFractionalZonalDistributionProps),
      port
    ).toThrow();
  }
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        input: {...props.input, validity: view('float32', 8)}
      } as unknown as GPURasterFractionalZonalDistributionProps)
  ).toThrow();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        input: {...props.input, format: 'uint32'}
      } as GPURasterFractionalZonalDistributionProps)
  ).toThrow();
});

it('review B4 probabilities format rejection is independent of quantile output shape', () => {
  const {props, view} = createProps();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        probabilities: view('float32', props.probabilities.length)
      })
  ).not.toThrow();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        probabilities: view('uint32', props.probabilities.length)
      } as unknown as GPURasterFractionalZonalDistributionProps)
  ).toThrow(/probabilities.*float32/);
});

for (const placement of ['inherited', 'non-enumerable'] as const) {
  for (const port of ['mean', 'fractions', 'count'] as const) {
    it(`review B2 rejects a wrong-format ${placement} direct ${port} view`, () => {
      const {props, view} = createProps();
      const map =
        port === 'mean'
          ? props.output
          : port === 'fractions'
            ? props.coverage
            : props.coverage.status;
      const original = map[port as keyof typeof map] as GraphDataView;
      Reflect.deleteProperty(map, port);
      const descriptor = {
        get: () =>
          view(port === 'fractions' || port === 'mean' ? 'uint32' : 'float32', original.length),
        enumerable: false
      };
      if (placement === 'inherited')
        Object.setPrototypeOf(map, Object.defineProperty({}, port, descriptor));
      else Object.defineProperty(map, port, descriptor);
      expect(() => new GPURasterFractionalZonalDistribution(props)).toThrow(
        new RegExp(`${port}.*${port === 'count' ? 'uint32' : 'float32'}`)
      );
    });
  }
}

it('review B2 captures direct inherited output and coverage views once through dispatch', () => {
  const {graph, props, view} = createProps();
  const originalMeans = props.output.mean;
  const originalFractions = props.coverage.fractions;
  const originalCount = props.coverage.status.count;
  let means = originalMeans;
  let fractions = originalFractions;
  let count = originalCount;
  const reads = {mean: 0, fractions: 0, count: 0};
  Reflect.deleteProperty(props.output, 'mean');
  Reflect.deleteProperty(props.coverage, 'fractions');
  Reflect.deleteProperty(props.coverage.status, 'count');
  Object.setPrototypeOf(props.output, {
    get mean() {
      reads.mean++;
      return means;
    }
  });
  Object.setPrototypeOf(props.coverage, {
    get fractions() {
      reads.fractions++;
      return fractions;
    }
  });
  Object.setPrototypeOf(props.coverage.status, {
    get count() {
      reads.count++;
      return count;
    }
  });
  const contributor = new GPURasterFractionalZonalDistribution(props);
  means = view('float32', 2);
  fractions = view('float32', 8);
  count = view('uint32', 1);
  expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
  expect(contributor.props.output.mean).toBe(originalMeans);
  expect(contributor.props.coverage.fractions).toBe(originalFractions);
  expect(contributor.props.coverage.status.count).toBe(originalCount);
  expect(reads).toEqual({mean: 1, fractions: 1, count: 1});
});

it('uses the affine captured at construction when lowering fixed cell areas', () => {
  const {graph, props, inputValues} = createProps();
  const affine: [number, number, number, number, number, number] = [2, 0, 0, 0, 3, 0];
  Reflect.deleteProperty(props.grid, 'affine');
  Object.setPrototypeOf(props.grid, {affine});
  const contributor = new GPURasterFractionalZonalDistribution(props);
  affine[0] = 5;
  props.grid.width = 1;
  const kernels = getParsedKernelSources(contributor.getCommandNodes(graph));
  expect(kernels.get(`${contributor.id}-gather`)).toContain('bitcast<u32>(f32(6))');
  expect(contributor.props.grid.width).toBe(8);
  expect(
    contributor.props.input.storage.kind === 'buffer' && contributor.props.input.storage.values
  ).toBe(inputValues);
});

it('keeps ordinary fractional variance words and recovers the cancelled divisor', () => {
  const {graph, props} = createProps(2, 1, 1);
  const nodes = new GPURasterFractionalZonalDistribution(props).getCommandNodes(graph);
  const moments = nodes.find(node => node.id.endsWith('-moments'));
  if (moments?.type !== 'compute') throw new Error('Expected the distribution moments kernel');
  const getBinding = (name: string) => {
    const index = moments.kernel!.bindings.findIndex(binding => binding.name === name);
    return (moments.resources![index] as {buffer: GraphDataView}).buffer;
  };
  const summary = getBinding('summary');
  const floatWord = (value: number) => new Uint32Array(Float32Array.of(value).buffer)[0];
  for (const [secondValue, secondWeight] of [
    [5, 4],
    [5, 2 ** -12],
    [5, 5 * 2 ** -25],
    [5, 2 ** -26],
    [2 ** -18, 2 ** -120]
  ]) {
    const memory = createCPUGraphMemory();
    memory.write(
      getBinding('records'),
      Uint32Array.of(
        0,
        0,
        floatWord(0),
        floatWord(1),
        1,
        floatWord(1),
        floatWord(1),
        0,
        1,
        floatWord(secondValue),
        floatWord(1),
        1,
        floatWord(secondWeight),
        floatWord(1)
      )
    );
    memory.write(getBinding('indices'), Uint32Array.of(0, 1));
    memory.write(getBinding('offsets'), Uint32Array.of(0, 2));
    memory.write(getBinding('control'), Uint32Array.of(2, 1, 0));
    memory.write(getBinding('zoneValidity'), Uint32Array.of(1));
    memory.write(getBinding('centeredValues'), Float32Array.of(0, secondValue));
    executeCommandNodesOnCPU([moments], memory);
    const results = memory.readFloat32(summary);
    expect(results[9], `zone status for weight ${secondWeight}`).toBe(0);
    expect(results[8], `zone validity for weight ${secondWeight}`).toBe(1);
    if (secondWeight === 4) {
      // The old centered mean is 4, M2 is 20, and W and W2 are 5 and 17.
      const oldDenominator = Math.fround(5 - Math.fround(17 / 5));
      expect(memory.readUint32(summary)[2]).toBe(floatWord(20 / oldDenominator));
    } else if (secondWeight === 2 ** -120) {
      // The mean 2^-138 / (1 + 2^-120) rounds to the subnormal 2^-138.
      expect(memory.readUint32(summary)[0]).toBe(floatWord(2 ** -138));
      expect(memory.readUint32(summary)[2]).toBe(floatWord(2 ** -37));
      expect(results[1]).toBe(0);
    } else {
      expect(results[2]).toBeCloseTo(12.5, 4);
      expect(results[4]).toBe(Math.fround(1 + secondWeight));
      expect(results[5]).toBe(Math.fround(1 + secondWeight * secondWeight));
    }
  }
});

for (const [capacity, zoneCount, probabilityCount] of [
  [8, 2, 3],
  [65536, 65536, 32],
  [1, 0, 1]
]) {
  it(`RS01 parses bounded distribution kernels: ${capacity} tuples/${zoneCount} zones/${probabilityCount} quantiles`, () => {
    const {graph, props} = createProps(capacity, zoneCount, probabilityCount);
    const sources = getParsedKernelSources(
      new GPURasterFractionalZonalDistribution(props).getCommandNodes(graph)
    );
    expect(sources.size).toBeGreaterThan(5);
    for (const {id: name, source: source, constants} of sources.configurations) {
      expect(getStorageBindingCount(source), name).toBeLessThanOrEqual(8);
      expect(getPrivateMemoryBytes(source, constants), name).toBeLessThanOrEqual(
        CORE_PRIVATE_MEMORY_LIMIT_BYTES
      );
    }
  });
}

it('RS01 rejects mismatched result shapes, aliases, and unsupported bounds', () => {
  const {props, view, inputValues} = createProps();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        output: {...props.output, quantiles: view('float32', 2)}
      })
  ).toThrow();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        output: {...props.output, mean: props.output.populationVariance}
      })
  ).toThrow();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        output: {...props.output, weightSum: inputValues}
      })
  ).toThrow();
  expect(
    () => new GPURasterFractionalZonalDistribution({...props, probabilities: view('float32', 33)})
  ).toThrow();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        coverage: {...props.coverage, zoneIds: view('uint32', 65537)}
      })
  ).toThrow();
  expect(() => new GPURasterFractionalZonalDistribution({...props, zoneCount: -1})).toThrow();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        grid: {...props.grid, affine: [1, 1, 0, 1, 1, 0]}
      })
  ).toThrow();
});

it('RS01 fixture provenance distinguishes direct library calls from composed support', () => {
  expect(fixture.versions.exactextract).toBe('0.3.0');
  expect(fixture.reference.direct).toContain('exactextract.exact_extract');
  expect(fixture.reference.sampleVariance).toContain('numpy.cov');
  const equalValues = fixture.cases.find(
    entry => entry.name === 'equal-value-distinct-cell-support'
  )!;
  expect(equalValues.expected.quantiles).toEqual([3, 3, 3, 3, 3, 3, 3]);
  expect(equalValues.expected.effectiveSampleSizes).toBeGreaterThan(2);
  const missing = fixture.cases.find(entry => entry.name === 'nodata-retains-covered-area')!;
  expect(missing.expected.coveredArea).toBeGreaterThan(missing.expected.validArea);
});

it('RS01 independent weighting kernels stay within storage and memory budgets', () => {
  const {graph, props, view} = createProps();
  const contributor = new GPURasterFractionalZonalDistribution({
    ...props,
    observationWeights: view('float32', 8),
    cellAreas: view('float32', 8),
    quantileMethod: 'inverse-cdf'
  });
  const kernels = getParsedKernelSources(contributor.getCommandNodes(graph));
  for (const {id: name, source} of kernels.configurations)
    expect(getStorageBindingCount(source), name).toBeLessThanOrEqual(8);
});

it('rejects overlapping views of one imported buffer, including the per-zone status', () => {
  for (const name of ['mean', 'status'] as const) {
    const {graph, props} = createProps();
    const buffer = graph.device.createBuffer({byteLength: 256, usage: Buffer.STORAGE});
    const first = importGraphBuffer(graph, 'first-output', buffer, props.output[name].format, 2);
    const second = graph.createDataView(first.buffer, {format: 'uint32', length: 2});
    expect(
      () =>
        new GPURasterFractionalZonalDistribution({
          ...props,
          output: {...props.output, [name]: first, validity: second}
        })
    ).toThrow(/(?:logical|aligned binding).*overlap/);
    buffer.destroy();
  }
});

it('rejects writable overlap with a read-only view of the same imported buffer', () => {
  const {graph, props} = createProps();
  const buffer = graph.device.createBuffer({byteLength: 256, usage: Buffer.STORAGE});
  const means = importGraphBuffer(graph, 'output-alias', buffer, 'float32', 2);
  const probabilities = graph.createDataView(means.buffer, {format: 'float32', length: 3});
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        probabilities,
        output: {...props.output, mean: means}
      })
  ).toThrow(/(?:logical|aligned binding).*overlap/);
  buffer.destroy();
});

it('preflights aligned caller ranges before creating a resource or node', () => {
  const {graph, props} = createProps();
  const buffer = graph.createTransientBuffer({
    id: 'offset-parameters',
    byteLength: 512,
    usage: Buffer.STORAGE
  });
  const parameters = graph.createDataView(buffer, {format: 'float32', byteOffset: 252, length: 7});
  const contributor = new GPURasterFractionalZonalDistribution({...props, parameters});
  Object.defineProperty(graph.device, 'limits', {
    value: {...graph.device.limits, maxStorageBufferBindingSize: 256}
  });
  const resources = vi.spyOn(graph, 'createTransientBuffer');
  const views = vi.spyOn(graph, 'createDataView');
  expect(() => contributor.getCommandNodes(graph)).toThrow(/280 bytes/);
  expect(resources).not.toHaveBeenCalled();
  expect(views).not.toHaveBeenCalled();
});

it('preflights canonical raster scratch and maxBufferSize before declaring resources', () => {
  for (const limit of ['band', 'allocation'] as const) {
    const {graph, props, view} = createProps();
    const input =
      limit === 'band'
        ? {
            ...props.input,
            format: 'float32' as const,
            storage: {kind: 'buffer' as const, values: view('float32', 65)}
          }
        : props.input;
    const contributor = new GPURasterFractionalZonalDistribution({
      ...props,
      input,
      grid: {...props.grid, width: limit === 'band' ? 65 : 8}
    });
    Object.defineProperty(graph.device, 'limits', {
      value: {
        ...graph.device.limits,
        ...(limit === 'band' ? {maxStorageBufferBindingSize: 256} : {maxBufferSize: 128})
      }
    });
    const resources = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      limit === 'band' ? /260 bytes/ : /records.*maxBufferSize.*128/
    );
    expect(resources).not.toHaveBeenCalled();
  }
});

it('rejects mistyped scalar ports at construction', () => {
  const {props, view} = createProps();
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        probabilities: view('uint32', 3) as unknown as typeof props.probabilities
      })
  ).toThrow(/probabilities/);
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        output: {
          ...props.output,
          status: view('float32', 2) as unknown as typeof props.output.status
        }
      })
  ).toThrow(/output.status/);
});

it('validates raster calibration and nodata before canonicalization can allocate scratch', () => {
  const {props} = createProps();
  for (const value of [NaN, Infinity, 1e100]) {
    expect(
      () =>
        new GPURasterFractionalZonalDistribution({...props, input: {...props.input, offset: value}})
    ).toThrow(/^raster-fractional-zonal-distribution input.offset/);
  }
  expect(
    () =>
      new GPURasterFractionalZonalDistribution({
        ...props,
        input: {...props.input, noDataValue: Infinity}
      })
  ).toThrow(/nodata/);
});

it('rejects an uncontained empty binding before declaring resources', () => {
  const {graph, props} = createProps(1, 0, 1);
  const buffer = graph.createTransientBuffer({
    id: 'empty-at-end',
    byteLength: 256,
    usage: Buffer.STORAGE
  });
  const means = graph.createDataView(buffer, {format: 'float32', byteOffset: 256, length: 0});
  const contributor = new GPURasterFractionalZonalDistribution({
    ...props,
    output: {...props.output, mean: means}
  });
  const resources = vi.spyOn(graph, 'createTransientBuffer');
  const views = vi.spyOn(graph, 'createDataView');
  const nodes = vi.spyOn(graph, 'addComputePass');
  expect(() => contributor.getCommandNodes(graph)).toThrow(/binding.*(fit|buffer|range)/);
  expect(resources).not.toHaveBeenCalled();
  expect(views).not.toHaveBeenCalled();
  expect(nodes).not.toHaveBeenCalled();
});

it('accepts packed output columns sharing alignment prefixes only across separate dispatches', () => {
  const {graph, props} = createProps();
  const buffer = graph.createTransientBuffer({
    id: 'packed-distribution',
    byteLength: 2048,
    usage: Buffer.STORAGE
  });
  const offsets = [0, 256, 512, 768, 8, 264, 520, 776, 1024, 1280, 1536, 1792];
  const output = Object.fromEntries(
    Object.entries(props.output).map(([name, view], index) => [
      name,
      graph.createDataView(buffer, {
        format: view.format,
        length: view.length,
        byteOffset: offsets[index]
      })
    ])
  ) as typeof props.output;
  expect(() =>
    graph.add(new GPURasterFractionalZonalDistribution({...props, output}))
  ).not.toThrow();
});
