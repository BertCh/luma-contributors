// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUVolumeGradient,
  type GPUVolumeGradientProps
} from '../../../src/raster-analysis/voxelization/volume-gradient/gpu-volume-gradient';
import {
  getGPUVolumeGradientParameterValues,
  GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES
} from '../../../src/raster-analysis/voxelization/volume-gradient/volume-gradient-parameters';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateVolumeGradient,
  iterateVolumeCoordinates,
  sampleVolumeGradientField
} from './volume-gradient-reference';

function withFixture(
  run: (graph: GPUCommandGraph, props: GPUVolumeGradientProps) => void,
  dimensions: GPUVolumeGradientProps['grid']['dimensions'] = [3, 1, 5]
) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const count = dimensions[0] * dimensions[1] * dimensions[2];
  try {
    run(graph, {
      grid: {dimensions, spacing: [2, 1, 0.5]},
      boundary: 'one-sided',
      values: createTransientView(graph, 'values', 'float32', count),
      validity: createTransientView(graph, 'validity', 'uint32', count),
      parameters: createTransientView(graph, 'parameters', 'float32', 3),
      output: {
        gradient: createTransientView(graph, 'gradient', 'float32x3', count),
        validity: createTransientView(graph, 'result-validity', 'uint32', count),
        status: {complete: createTransientView(graph, 'complete', 'uint32', 1)}
      }
    });
  } finally {
    device.destroy();
  }
}

it('rejects unsupported grid shapes, spacings, boundary conventions and contexts with named limits', () => {
  withFixture((_graph, props) => {
    const check = (changes: Partial<GPUVolumeGradientProps>, description: RegExp) =>
      expect(() => new GPUVolumeGradient({...props, ...changes})).toThrow(description);
    const changeGrid = (changes: Partial<GPUVolumeGradientProps['grid']>) => ({
      grid: {...props.grid, ...changes}
    });
    check({grid: undefined!}, /^gpu-volume-gradient grid must be given/);
    check(
      changeGrid({dimensions: undefined!}),
      /^gpu-volume-gradient grid\.dimensions must contain exactly three/
    );
    check(
      changeGrid({dimensions: [0, 1, 5]}),
      /^gpu-volume-gradient grid\.dimensions\[0\] must be an integer in \[1, 8388608\]/
    );
    check(
      changeGrid({dimensions: [3, 1.5, 5]}),
      /^gpu-volume-gradient grid\.dimensions\[1\] must be an integer/
    );
    check(
      changeGrid({dimensions: [3, 1, Infinity]}),
      /^gpu-volume-gradient grid\.dimensions\[2\] must be an integer/
    );
    check(
      changeGrid({dimensions: [GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES, 2, 1]}),
      /^gpu-volume-gradient grid sample count must be at most 8388608/
    );
    check(
      changeGrid({dimensions: [1, 1, 2 ** 20]}),
      /^gpu-volume-gradient grid padded sample count must be at most 8388608/
    );
    check(
      changeGrid({spacing: undefined!}),
      /^gpu-volume-gradient grid\.spacing must contain exactly three/
    );
    check(
      changeGrid({spacing: [0, 1, 1]}),
      /^gpu-volume-gradient grid\.spacing\[0\] must be a finite number in \[/
    );
    check(
      changeGrid({spacing: [1, 2 ** -127, 1]}),
      /^gpu-volume-gradient grid\.spacing\[1\] must be a finite number in \[/
    );
    check(
      changeGrid({spacing: [1, 1, 4e38]}),
      /^gpu-volume-gradient grid\.spacing\[2\] must be a finite number in \[/
    );
    check(
      {boundary: 'clamp' as never},
      /^gpu-volume-gradient boundary must be one-sided or periodic/
    );
    check({boundary: undefined!}, /^gpu-volume-gradient boundary must be one-sided or periodic/);
    check(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^gpu-volume-gradient does not support longitude-latitude coordinates/
    );
    expect(Array.from(getGPUVolumeGradientParameterValues([2, 0.3, 4]))).toEqual([
      2,
      Math.fround(0.3),
      4
    ]);
    expect(() => getGPUVolumeGradientParameterValues([1, -2, 3])).toThrow(
      /^gpu-volume-gradient spacing\[1\] must be a finite number in \[/
    );
  });
});

it('rejects a known angular CRS with omitted units and accepts a projected linear CRS', () => {
  withFixture((_graph, props) => {
    const context = {coordinateSpace: 'planar', metric: 'native'} as const;
    expect(
      () =>
        new GPUVolumeGradient({
          ...props,
          spatialContext: {...context, frame: {id: 'wgs84-3d', kind: 'crs', crs: 'EPSG:4979'}}
        })
    ).toThrow(
      /^gpu-volume-gradient spatialContext\.frame\.crs .*must identify planar linear coordinates/
    );

    const projectedFrame = {id: 'utm-33', kind: 'crs', crs: 'EPSG:32633'} as const;
    const gradient = new GPUVolumeGradient({
      ...props,
      spatialContext: {...context, frame: projectedFrame}
    });
    expect(gradient.spatialContext.frame).toEqual(projectedFrame);
  });
});

it('checks packed formats, exact lengths, supported status and writable aliasing', () => {
  withFixture((graph, props) => {
    const {output} = props;
    const check = (changes: Partial<GPUVolumeGradientProps>, description: RegExp) =>
      expect(() => new GPUVolumeGradient({...props, ...changes})).toThrow(description);
    const checkOutput = (changes: Partial<typeof output>, description: RegExp) =>
      check({output: {...output, ...changes}}, description);
    check({values: undefined!}, /^gpu-volume-gradient values must be one packed view/);
    check(
      {values: output.validity as unknown as GraphDataView<'float32'>},
      /^gpu-volume-gradient values must be packed.*float32/
    );
    check({values: props.parameters!}, /^gpu-volume-gradient values must have 15 rows/);
    check(
      {validity: props.values as unknown as GraphDataView<'uint32'>},
      /^gpu-volume-gradient validity must be packed.*uint32/
    );
    check({validity: output.status.complete}, /^gpu-volume-gradient validity must have 15 rows/);
    check(
      {parameters: output.status.complete as unknown as GraphDataView<'float32'>},
      /^gpu-volume-gradient parameters must be packed.*float32/
    );
    check({parameters: props.values}, /^gpu-volume-gradient parameters must have 3 rows/);
    check({output: undefined!}, /^gpu-volume-gradient output must be given/);
    checkOutput(
      {gradient: props.values as unknown as GraphDataView<'float32x3'>},
      /^gpu-volume-gradient output\.gradient must be packed.*float32x3/
    );
    checkOutput(
      {gradient: createTransientView(graph, 'too-short', 'float32x3', 14)},
      /^gpu-volume-gradient output\.gradient must have 15 rows/
    );
    checkOutput(
      {validity: output.status.complete},
      /^gpu-volume-gradient output\.validity must have 15 rows/
    );
    checkOutput(
      {validity: props.values as unknown as GraphDataView<'uint32'>},
      /^gpu-volume-gradient output\.validity must be packed.*uint32/
    );
    checkOutput({status: undefined!}, /^gpu-volume-gradient output\.status must provide complete/);
    checkOutput(
      {status: {complete: undefined!}},
      /^gpu-volume-gradient output\.status\.complete must be one packed view/
    );
    checkOutput(
      {status: {complete: props.parameters as unknown as GraphDataView<'uint32'>}},
      /^gpu-volume-gradient output\.status\.complete must be packed.*uint32/
    );
    checkOutput(
      {status: {complete: output.validity}},
      /^gpu-volume-gradient output\.status\.complete must have 1 rows/
    );
    const unsupported = {...output.status, invalidCount: output.status.complete};
    checkOutput(
      {status: unsupported},
      /^gpu-volume-gradient output\.status\.invalidCount has no writer.*complete/
    );
    checkOutput(
      {validity: props.validity},
      /^gpu-volume-gradient outputs must not share buffers with inputs: output\.validity conflicts with validity/
    );
    const aliasedStatus = graph.createDataView(output.gradient.buffer, {
      format: 'uint32',
      length: 1
    });
    checkOutput(
      {status: {complete: aliasedStatus}},
      /^gpu-volume-gradient .*aligned binding byte ranges must not overlap/
    );
  });
});

it('requires one import handle for disjoint writable ranges on the same physical buffer', () => {
  withFixture(
    (graph, props) => {
      const descriptor = {byteLength: 512, usage: Buffer.STORAGE};
      const buffer = graph.device.createBuffer(descriptor);
      try {
        const handle = graph.importBuffer({id: 'validity-and-status', ...descriptor}, buffer);
        const alias = graph.importBuffer({id: 'status-alias', ...descriptor}, buffer);
        const validity = graph.createDataView(handle, {format: 'uint32', length: 1});
        const completeLayout = {format: 'uint32', length: 1, byteOffset: 256} as const;
        const output = {...props.output, validity};
        const aliasedComplete = graph.createDataView(alias, completeLayout);
        expect(
          () =>
            new GPUVolumeGradient({
              ...props,
              output: {...output, status: {complete: aliasedComplete}}
            })
        ).toThrow(
          'gpu-volume-gradient output.status.complete and output.validity must use one graph handle for the same writable physical buffer'
        );

        const complete = graph.createDataView(handle, completeLayout);
        const gradient = new GPUVolumeGradient({...props, output: {...output, status: {complete}}});
        expect(() => graph.add(gradient)).not.toThrow();
      } finally {
        buffer.destroy();
      }
    },
    [1, 1, 1]
  );
});

it('names a malformed status port with the caller-supplied contributor ID', () => {
  withFixture((_graph, props) => {
    const status = 0 as unknown as GPUVolumeGradientProps['output']['status'];
    expect(
      () =>
        new GPUVolumeGradient({
          ...props,
          id: 'custom-gradient',
          output: {...props.output, status}
        })
    ).toThrow(/^custom-gradient output\.status must provide complete in an object/);
  });
});

it.each([
  {resourceName: 'spacing', uploadId: 'g-spacing-2-upload'},
  {resourceName: 'field', uploadId: 'g-spacing-upload'},
  {resourceName: 'unit-gradient', uploadId: 'g-spacing-upload'}
])('declares a gradient when a caller owns the $resourceName resource name', ({
  resourceName,
  uploadId
}) => {
  withFixture(
    (graph, props) => {
      const occupiedId = `g-${resourceName}`;
      const callerBuffer = graph.importBuffer({
        id: occupiedId,
        byteLength: 4,
        usage: Buffer.STORAGE
      });
      graph.importBuffer({id: `${occupiedId}-1`, byteLength: 4, usage: Buffer.STORAGE});
      const contributor = new GPUVolumeGradient({...props, id: 'g', parameters: undefined});
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes).toHaveLength(4);
      expect(nodes.filter(node => node.type === 'copy').map(node => node.id)).toEqual([uploadId]);
      for (const node of nodes) graph.add(node);
      expect(graph.createDataView(callerBuffer, {format: 'uint32', length: 1}).buffer).toBe(
        callerBuffer
      );
    },
    [4, 1, 1]
  );
});

it('preflights graph ownership, the device 3D axis and the padded upstream allocation', () => {
  withFixture((graph, props) => {
    const gradient = new GPUVolumeGradient(props);
    const foreignGraph = new GPUCommandGraph(graph.device);
    expect(() => gradient.getCommandNodes(foreignGraph)).toThrow(
      /^gpu-volume-gradient views must belong to the target graph/
    );
    Object.defineProperty(graph.device.limits, 'maxTextureDimension3D', {value: 4});
    expect(() => gradient.getCommandNodes(graph)).toThrow(
      /^gpu-volume-gradient grid\.dimensions\[2\].*maximumVolumeAxis.*at most 4/
    );
  });
  withFixture((graph, props) => {
    Object.defineProperty(graph.device.limits, 'maxStorageBufferBindingSize', {value: 512});
    expect(() => new GPUVolumeGradient(props).getCommandNodes(graph)).toThrow(
      /^gpu-volume-gradient grid padded gradient must meet GPUFiniteDifference3D device limits/
    );
  });
  withFixture((graph, props) => {
    Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {value: 6});
    expect(() => new GPUVolumeGradient(props).getCommandNodes(graph)).toThrow(
      /^gpu-volume-gradient gradient publication storage binding count must be at most 6/
    );
  });
  withFixture((graph, props) => {
    Object.defineProperty(graph.device.limits, 'maxBufferSize', {value: 16});
    expect(() => new GPUVolumeGradient(props).getCommandNodes(graph)).toThrow(
      /^gpu-volume-gradient values buffer byteLength must be an integer in \[1, 16\]/
    );
  });
});

it('snapshots dimensions, options and nested output ports and reuses the upstream kernel', () => {
  const dimensions: [number, number, number] = [3, 1, 5];
  withFixture((graph, props) => {
    const contributor = new GPUVolumeGradient(props);
    const retainedComplete = props.output.status.complete;
    dimensions[0] = 2;
    props.boundary = 'periodic';
    props.validity = undefined;
    props.output.status.complete = createTransientView(graph, 'late-complete', 'uint32', 1);
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(sources.constantsById.get('gpu-volume-gradient-publish')).toMatchObject({
      WIDTH: 3,
      HEIGHT: 1,
      DEPTH: 5,
      DIFFERENCE_WIDTH: 4,
      DIFFERENCE_HEIGHT: 4,
      PERIODIC: 0
    });
    expect(sources.get('gpu-volume-gradient-publish')).toContain(
      'sourceValidity[sourceValidityOffset + row]'
    );
    expect(
      sources.configurations.some(kernel => kernel.operation === 'GPUFiniteDifference3D.gradient')
    ).toBe(true);
    const publish = nodes.find(node => node.id === 'gpu-volume-gradient-publish');
    expect(
      publish?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === retainedComplete
      )
    ).toBe(true);
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  }, dimensions);
  withFixture(
    (graph, props) => {
      const contributor = new GPUVolumeGradient({
        ...props,
        validity: undefined,
        parameters: undefined
      });
      const nodes = contributor.getCommandNodes(graph);
      const sources = getParsedKernelSources(nodes);
      expect(nodes).toHaveLength(2);
      expect([...sources.keys()]).toEqual(['gpu-volume-gradient-publish']);
      expect(sources.get('gpu-volume-gradient-publish')).not.toContain('sourceValidity');
      for (const {id, source, constants} of sources.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
    },
    [1, 2, 3]
  );
});

it('uses center-relative one-sided differences before selecting the long-axis upstream result', () => {
  withFixture(
    (graph, props) => {
      const nodes = new GPUVolumeGradient(props).getCommandNodes(graph);
      const publish = getParsedKernelSources(nodes).get('gpu-volume-gradient-publish');
      expect(publish).toMatch(
        /if \(direction != 0\.0\) \{[^}]*\(firstValue - centerValue\)[^}]*return [^}]+\}\s*if \(extent >= 4u\)/s
      );
    },
    [4, 1, 1]
  );
});

it('matches every analytic quadratic derivative in a non-cubic metric grid', () => {
  const grid = {dimensions: [5, 4, 6], spacing: [2, 3, 0.5]} as const;
  const values = sampleVolumeGradientField(
    grid,
    (horizontal, vertical, depth) =>
      2 * horizontal ** 2 +
      3 * horizontal * vertical -
      0.5 * vertical ** 2 +
      0.5 * depth ** 2 -
      2 * horizontal * depth +
      7 * depth
  );
  const result = evaluateVolumeGradient({grid, values, boundary: 'one-sided'});
  expect(result.complete).toBe(1);
  expect(result.validity.every(value => value === 1)).toBe(true);
  for (const [index, coordinate] of Array.from(
    iterateVolumeCoordinates(grid.dimensions)
  ).entries()) {
    const [horizontal, vertical, depth] = coordinate.map(
      (value, axis) => value * grid.spacing[axis]
    );
    const expected = [
      4 * horizontal + 3 * vertical - 2 * depth,
      3 * horizontal - vertical,
      depth - 2 * horizontal + 7
    ];
    for (const [axis, derivative] of expected.entries()) {
      expect(Math.abs(result.gradient[3 * index + axis] - derivative)).toBeLessThan(1e-6);
    }
  }
});

it('keeps the reference derivative exactly zero for a large constant and small spacing', () => {
  const grid = {dimensions: [3, 1, 1], spacing: [3 * 2 ** -20, 1, 1]} as const;
  const values = new Float32Array(3).fill(2 ** 20);
  const result = evaluateVolumeGradient({grid, values, boundary: 'one-sided'});
  expect(result.gradient.every(component => component === 0)).toBe(true);
  expect(Array.from(result.validity)).toEqual([1, 1, 1]);
  expect(result.complete).toBe(1);
});

it('isolates the documented float32 secant limit before applying spacing', () => {
  const grid = {dimensions: [2, 1, 1], spacing: [2, 1, 1]} as const;
  const values = Float32Array.of(-(2 ** 127), 2 ** 127);
  expect(Math.fround(values[1] - values[0])).toBe(Infinity);
  const result = evaluateVolumeGradient({grid, values, boundary: 'one-sided'});
  expect(Array.from(result.gradient)).toEqual([2 ** 127, 0, 0, 2 ** 127, 0, 0]);
  expect(Array.from(result.validity)).toEqual([1, 1]);
});

it('distinguishes one-sided and periodic edges, masked far neighbors, and singleton axes', () => {
  const grid = {dimensions: [4, 1, 1], spacing: [2, 3, 5]} as const;
  const values = Float32Array.of(0, 1, 4, 9);
  const oneSided = evaluateVolumeGradient({grid, values, boundary: 'one-sided'});
  const periodic = evaluateVolumeGradient({grid, values, boundary: 'periodic'});
  expect(Array.from(oneSided.gradient)).toEqual([0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0]);
  expect(Array.from(periodic.gradient)).toEqual([-2, 0, 0, 1, 0, 0, 2, 0, 0, -1, 0, 0]);
  const missing = evaluateVolumeGradient({
    grid,
    values,
    boundary: 'one-sided',
    validity: Uint32Array.of(3, 7, 0, 2)
  });
  expect(Array.from(missing.validity)).toEqual([0, 0, 0, 0]);
  expect(missing.gradient.every(Number.isNaN)).toBe(true);
  expect(missing.complete).toBe(1);

  const line = {dimensions: [1, 2, 1], spacing: [4, 0.5, 2]} as const;
  const lineValues = Float32Array.of(4, 1);
  expect(
    Array.from(
      evaluateVolumeGradient({grid: line, values: lineValues, boundary: 'one-sided'}).gradient
    )
  ).toEqual([0, -6, 0, 0, -6, 0]);
  expect(
    Array.from(
      evaluateVolumeGradient({grid: line, values: lineValues, boundary: 'periodic'}).gradient
    )
  ).toEqual([0, 0, 0, 0, 0, 0]);
  const singleton = {dimensions: [1, 1, 1], spacing: [4, 2, 1]} as const;
  expect(
    Array.from(
      evaluateVolumeGradient({grid: singleton, values: Float32Array.of(7), boundary: 'one-sided'})
        .gradient
    )
  ).toEqual([0, 0, 0]);
  expect(
    evaluateVolumeGradient({
      grid: singleton,
      values: Float32Array.of(Infinity),
      boundary: 'periodic'
    }).validity[0]
  ).toBe(0);
});
