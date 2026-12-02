// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {existsSync, readFileSync} from 'node:fs';
import {dirname, join} from 'node:path';
import {runInNewContext} from 'node:vm';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {scaleLinear, scaleLog, scalePoint, scaleSqrt} from 'd3-scale';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUScalarScale} from '../../../src/dataframe-analysis/column-classification/gpu-scalar-scale';
import {
  getGPUScalarScaleParameterValues,
  prepareGPUScalarScaleControls
} from '../../../src/dataframe-analysis/column-classification/scalar-scale-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {scalarScaleFixtures} from './scalar-scale-fixtures';

it('checks scalar fixtures against the pinned d3-scale oracle', () => {
  const require = createRequire(import.meta.url);
  const requireKepler = createRequire(require.resolve('@kepler.gl/constants'));
  expect(require.resolve('d3-scale')).toBe(requireKepler.resolve('d3-scale'));
  // d3-scale does not export package.json; walk up from its resolved entry point.
  let packageDirectory = dirname(requireKepler.resolve('d3-scale'));
  while (!existsSync(join(packageDirectory, 'package.json'))) {
    packageDirectory = dirname(packageDirectory);
  }
  const packagePath = join(packageDirectory, 'package.json');
  expect(JSON.parse(readFileSync(packagePath, 'utf8')).version).toBe('4.0.3');
  for (const fixture of scalarScaleFixtures) {
    const {scale, domain, range = [0, 1], invert = false} = fixture.controls;
    const fixedRange = invert ? [...domain].reverse() : [...domain];
    const native =
      scale === 'point'
        ? scalePoint<number>()
            .domain([...domain])
            .range([...range])
        : (scale === 'sqrt' ? scaleSqrt() : scale === 'log' ? scaleLog() : scaleLinear())
            .domain([...domain])
            .range(scale === 'identity' ? fixedRange : [...range]);
    const controls = prepareGPUScalarScaleControls(fixture.controls);
    expect(controls.parameters[1]).toBe(domain.length);
    fixture.values.forEach((value, index) => {
      const mapped = value === null ? undefined : native(value);
      const valid =
        value !== null &&
        Number.isFinite(value) &&
        fixture.validity?.[index] !== 0 &&
        mapped !== undefined &&
        Number.isFinite(Math.fround(mapped));
      const expected = fixture.expected[index];
      expect(valid, `${fixture.name}: row ${index}`).toBe(expected !== null);
      if (expected !== null && mapped !== undefined) {
        expect(Math.abs(Math.fround(mapped) - expected)).toBeLessThanOrEqual(
          2e-6 * Math.max(1, Math.abs(expected))
        );
      }
    });
  }
});

it('matches the installed native fixed-height inversion accessor independently', () => {
  const require = createRequire(import.meta.url);
  const source = readFileSync(
    join(dirname(require.resolve('@kepler.gl/layers')), 'base-layer.js'),
    'utf8'
  );
  const functionSource = source.match(
    /function getVisChannelScale\(scale, domain, range, fixed, invert\) \{[\s\S]*?return applyInvert\(scaleFunc\);\s*\}/
  )?.[0];
  expect(functionSource).toBeDefined();
  // Execute the installed native method; these fixtures use plain domains, not zoom stops.
  const getNativeScale = runInNewContext(`(${functionSource})`, {
    _constants: {SCALE_FUNC: {linear: scaleLinear}},
    _utils: {isDomainQuantile: () => false, isDomainStops: () => false}
  });
  for (const fixture of scalarScaleFixtures.filter(entry => entry.controls.invert)) {
    const native = getNativeScale('sqrt', fixture.controls.domain, [1, 99], true, true);
    for (const [index, value] of fixture.values.entries()) {
      const expected = fixture.expected[index];
      if (value === null || expected === null) continue;
      expect(Math.abs(Math.fround(native(value)) - expected), fixture.name).toBeLessThanOrEqual(
        2e-6 * Math.max(1, Math.abs(expected))
      );
    }
  }
});

it('rejects lossy controls and preserves reusable parameter targets', () => {
  for (const domain of [
    [0, 100],
    [-1, 1],
    [1, 0]
  ])
    expect(() => prepareGPUScalarScaleControls({scale: 'log', domain})).toThrow();
  for (const domain of [
    [0, 0],
    [-0, 0],
    [1, 2, 1]
  ])
    expect(() => prepareGPUScalarScaleControls({scale: 'point', domain})).toThrow();
  for (const domain of [[0, 0.1], [NaN, 10], [0, Infinity], [0], [0, 1, 2]])
    expect(() => prepareGPUScalarScaleControls({scale: 'linear', domain})).toThrow();
  expect(() => getGPUScalarScaleParameterValues({scale: 'point', domainCount: 257})).toThrow();
  expect(() =>
    getGPUScalarScaleParameterValues({scale: 'linear', domainCount: 2, nullValue: Infinity})
  ).toThrow();
  expect(() =>
    getGPUScalarScaleParameterValues({scale: 'linear', domainCount: 2}, new Float32Array(3))
  ).toThrow();
  expect(() =>
    prepareGPUScalarScaleControls({scale: 'linear', domain: [0, 1], invert: true})
  ).toThrow();
  const target = new Float32Array(4);
  getGPUScalarScaleParameterValues({scale: 'identity', domainCount: 2, invert: true}, target);
  expect([...target]).toEqual([3, 2, 0, 1]);
  expect(getGPUScalarScaleParameterValues({scale: 'sqrt', domainCount: 2}, target)).toBe(target);
  expect([...target]).toEqual([1, 2, 0, 0]);
  getGPUScalarScaleParameterValues({scale: 'point', domainCount: 3, nullValue: -99}, target);
  expect([...target]).toEqual([4, 3, -99, 0]);
  for (const domain of [[], [5], [5, 3, 7]]) {
    const controls = prepareGPUScalarScaleControls({scale: 'point', domain});
    const allocatedDomain = new Float32Array(Math.max(2, domain.length));
    allocatedDomain.set(controls.domain);
    expect([...allocatedDomain.slice(0, domain.length)]).toEqual(domain);
    expect(controls.domain.length).toBe(domain.length);
  }
});

it('validates view topology and intentional separate-output-buffer restriction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const shared = createTransientView(graph, 'shared', 'float32', 32);
  const values = graph.createDataView(shared.buffer, {format: 'float32', length: 4});
  const domain = graph.createDataView(shared.buffer, {
    format: 'float32',
    length: 8,
    byteOffset: 16
  });
  const props = {
    values,
    domain,
    range: createTransientView(graph, 'range', 'float32', 2),
    parameters: createTransientView(graph, 'parameters', 'float32', 4),
    maximumDomainCount: 8,
    mask: createTransientView(graph, 'mask', 'uint32', 4),
    output: {
      values: createTransientView(graph, 'output', 'float32', 4),
      validity: createTransientView(graph, 'output-validity', 'uint32', 4)
    }
  };
  try {
    const contributor = new GPUScalarScale(props);
    expect(getParsedKernelSources(contributor.getCommandNodes(graph)).size).toBe(1);
    expect(contributor.props.values).toBe(values);
    const disjointOutput = graph.createDataView(shared.buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 64
    });
    const disjointValidity = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 4,
      byteOffset: 80
    });
    expect(() => new GPUScalarScale({...props, output: {values: disjointOutput}})).toThrow();
    const separateInputs = {
      ...props,
      values: props.output.values,
      domain: createTransientView(graph, 'separate-domain', 'float32', 8)
    };
    expect(
      () =>
        new GPUScalarScale({
          ...separateInputs,
          output: {values: disjointOutput, validity: disjointValidity}
        })
    ).toThrow();
    expect(() => new GPUScalarScale({...props, maximumDomainCount: 9})).toThrow();
    expect(
      () =>
        new GPUScalarScale({
          ...props,
          mask: createTransientView(graph, 'short-mask', 'uint32', 3)
        })
    ).toThrow();
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow();
    const empty = createTransientView(graph, 'empty', 'float32', 0);
    expect(
      new GPUScalarScale({...props, values: empty, mask: undefined}).getCommandNodes(graph)
    ).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('accepts mask as the row filter, rejects the former input validity and names failed limits', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = {
    values: createTransientView(graph, 'values', 'float32', 4),
    domain: createTransientView(graph, 'domain', 'float32', 8),
    range: createTransientView(graph, 'range', 'float32', 2),
    parameters: createTransientView(graph, 'parameters', 'float32', 4),
    maximumDomainCount: 8,
    output: {values: createTransientView(graph, 'output', 'float32', 4)}
  };
  try {
    const mask = createTransientView(graph, 'mask', 'uint32', 4);
    const fromMask = new GPUScalarScale({...props, mask});
    expect(fromMask.mask).toBe(mask);
    const legacyProps = {...props, validity: mask};
    expect(() => new GPUScalarScale(legacyProps)).toThrow(/^scalar-scale input validity .*mask/);
    expect(() => new GPUScalarScale({...legacyProps, mask, id: 'scalar-custom'})).toThrow(
      /^scalar-custom input validity .*mask/
    );
    const maskSource = getParsedKernelSources(fromMask.getCommandNodes(graph));
    expect([...maskSource.values()].join('')).toContain('sourceMask');
    expect(
      () => new GPUScalarScale({...props, mask: createTransientView(graph, 'short', 'uint32', 3)})
    ).toThrow(/^scalar-scale mask must hold exactly one entry per source row$/);
    expect(
      () =>
        new GPUScalarScale({
          ...props,
          output: {values: createTransientView(graph, 'short-output', 'float32', 3)}
        })
    ).toThrow(/^scalar-scale output.values must hold at least one value per source row$/);
    expect(() => getGPUScalarScaleParameterValues({scale: 'linear', domainCount: 3})).toThrow(
      /^GPUScalarScale domainCount must be an integer from 0 to 256/
    );
  } finally {
    device.destroy();
  }
});

function createScalarProps(graph: GPUCommandGraph, rowCount: number) {
  return {
    values: createTransientView(graph, 'values', 'float32', rowCount),
    domain: createTransientView(graph, 'domain', 'float32', 2),
    range: createTransientView(graph, 'range', 'float32', 2),
    parameters: createTransientView(graph, 'parameters', 'float32', 4),
    maximumDomainCount: 2,
    output: {
      values: createTransientView(graph, 'mapped', 'float32', rowCount),
      validity: createTransientView(graph, 'output-validity', 'uint32', rowCount)
    }
  };
}

it('binds the original scalar output views when the caller replaces them after construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createScalarProps(graph, 2);
    const {values: originalValues, validity: originalValidity} = props.output;
    const contributor = new GPUScalarScale(props);
    props.output.values = createTransientView(graph, 'shorter', 'float32', 1);
    props.output.validity = createTransientView(graph, 'shorter-validity', 'uint32', 1);
    props.maximumDomainCount = 1;
    const [node] = contributor.getCommandNodes(graph);
    const kernel = getWGSLKernelNodeRecord(graph, node.id)!;
    expect(kernel.bindings.find(binding => binding.name === 'outputValues')?.view).toBe(
      originalValues
    );
    expect(kernel.bindings.find(binding => binding.name === 'outputValidity')?.view).toBe(
      originalValidity
    );
    expect(kernel.invocationCount).toBe(2);
    expect(kernel.declarations).toContain('MAXIMUM_DOMAIN_COUNT: u32 = 2u');
    expect(contributor.props.output.values).toBe(originalValues);
    expect(contributor.props.output.validity).toBe(originalValidity);
  } finally {
    device.destroy();
  }
});

function runScalarKernel(
  values: Float32Array,
  domain: Float32Array,
  range: Float32Array,
  scale: 'linear' | 'identity' = 'linear'
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createScalarProps(graph, values.length);
    const [node] = new GPUScalarScale(props).getCommandNodes(graph);
    const kernel = getWGSLKernelNodeRecord(graph, node.id)!;
    // Replay the recorded arithmetic with launch uniforms the interpreter supports.
    const replay = createWGSLKernelNode(graph, {
      id: `${kernel.id}-arithmetic`,
      operation: kernel.operation,
      bindings: [...kernel.bindings],
      invocationCount: kernel.invocationCount,
      declarations: kernel.declarations,
      body: kernel.body
    });
    const memory = createCPUGraphMemory();
    memory.write(props.values, values);
    memory.write(props.domain, domain);
    memory.write(props.range, range);
    memory.write(
      props.parameters,
      getGPUScalarScaleParameterValues({
        scale,
        domainCount: 2,
        nullValue: -99,
        invert: scale === 'identity'
      })
    );
    executeCommandNodesOnCPU([replay], memory);
    return {
      mapped: memory.readFloat32(props.output.values),
      words: memory.readUint32(props.output.values),
      validity: memory.readUint32(props.output.validity),
      declarations: kernel.declarations,
      body: kernel.body
    };
  } finally {
    device.destroy();
  }
}

it.each([false, true])('maps adjacent large float32 endpoints (descending=%s)', descending => {
  const values = new Float32Array(Uint32Array.of(0x60ad78ed, 0x60ad78ee).buffer);
  const domain = descending ? values.slice().reverse() : values;
  const result = runScalarKernel(values, domain, Float32Array.of(2, 10));
  expect([...result.mapped]).toEqual(descending ? [10, 2] : [2, 10]);
  expect([...result.validity]).toEqual([1, 1]);
});

it('normalizes and inverts finite scalar endpoints across an overflowing span', () => {
  const edge = 2 ** 127;
  const domain = Float32Array.of(-edge, edge);
  const values = Float32Array.of(-edge, -edge / 2, 0, edge / 2, edge);
  const range = Float32Array.of(0, 4);
  const linear = runScalarKernel(values, domain, range);
  expect([...linear.mapped]).toEqual([0, 1, 2, 3, 4]);
  expect([...linear.validity]).toEqual([1, 1, 1, 1, 1]);
  const inverted = runScalarKernel(values, domain, range, 'identity');
  expect([...inverted.mapped]).toEqual([edge, edge / 2, 0, -edge / 2, -edge]);
  expect([...inverted.validity]).toEqual([1, 1, 1, 1, 1]);
  expect(inverted.declarations).toContain('bitcast<f32>(bits - (shift << 23u))');
  expect(inverted.body).toContain('scaledFirst = scaleDownFloat32(first, shift);');
  expect(inverted.body).toContain('scaledSecond = scaleDownFloat32(second, shift);');
  expect(inverted.body).toContain('scaledValue = scaleDownFloat32(transformed, shift);');
  expect(inverted.body).toContain('scalarInterpolate(scaledSecond, scaledFirst, position)');
});

it('preserves the old linear scalar output words across ordinary inputs', () => {
  const values = Float32Array.from({length: 65}, (_, index) => (index - 32) / 7);
  const domain = Float32Array.of(-3.25, 2.75);
  const range = Float32Array.of(-0.3, 2.7);
  const round = Math.fround;
  const oldMapped = Float32Array.from(values, value => {
    const position = round(round(value - domain[0]) / round(domain[1] - domain[0]));
    if (position === 0) return range[0];
    if (position === 1) return range[1];
    return round(round(range[0] * round(1 - position)) + round(range[1] * position));
  });
  const result = runScalarKernel(values, domain, range);
  expect(result.words).toEqual(new Uint32Array(oldMapped.buffer));
  expect(result.validity).toEqual(new Uint32Array(values.length).fill(1));
});

it.each([
  {domain: []},
  {domain: [42]}
])('ING-18 constructs a minimal point domain using prepared metadata: %j', ({domain}) => {
  const controls = prepareGPUScalarScaleControls({scale: 'point', domain});
  expect(controls.domain.length).toBe(domain.length);
  expect(controls.counts.domainCount).toBe(domain.length);
  expect(controls.minimumDomainCapacity).toBe(2);
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    expect(
      () =>
        new GPUScalarScale({
          values: createTransientView(graph, 'prepared-values', 'float32', 1),
          domain: createTransientView(
            graph,
            'prepared-domain',
            controls.formats.domain,
            controls.minimumDomainCapacity
          ),
          range: createTransientView(
            graph,
            'prepared-range',
            controls.formats.range,
            controls.counts.rangeCount
          ),
          parameters: createTransientView(
            graph,
            'prepared-parameters',
            controls.formats.parameters,
            controls.counts.parameterCount
          ),
          maximumDomainCount: controls.minimumDomainCapacity,
          output: {values: createTransientView(graph, 'prepared-output', 'float32', 1)}
        })
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});
