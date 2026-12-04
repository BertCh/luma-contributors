// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUVolumeGradient,
  type GPUVolumeGradientBrickBoundsOutput,
  type GPUVolumeGradientProps
} from '../../../src/raster-analysis/voxelization/volume-gradient/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {evaluateVolumeBrickBounds, makeClippedBrickFixture} from './volume-brick-bounds-reference';

function withBrickFixture(
  run: (
    graph: GPUCommandGraph,
    props: GPUVolumeGradientProps,
    brickBounds: GPUVolumeGradientBrickBoundsOutput
  ) => void,
  {
    dimensions,
    brickSize,
    brickCount
  }: {
    dimensions: GPUVolumeGradientProps['grid']['dimensions'];
    brickSize: GPUVolumeGradientBrickBoundsOutput['brickSize'];
    brickCount: number;
  } = {dimensions: [5, 3, 3], brickSize: [3, 2, 2], brickCount: 8}
) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const sampleCount = dimensions[0] * dimensions[1] * dimensions[2];
  const brickBounds: GPUVolumeGradientBrickBoundsOutput = {
    brickSize,
    minimum: createTransientView(graph, 'brick-minimum', 'float32', brickCount),
    maximum: createTransientView(graph, 'brick-maximum', 'float32', brickCount),
    validity: createTransientView(graph, 'brick-validity', 'uint32', brickCount)
  };
  try {
    run(
      graph,
      {
        id: 'brick-test',
        grid: {dimensions, spacing: [2, 1, 0.5]},
        boundary: 'periodic',
        values: createTransientView(graph, 'values', 'float32', sampleCount),
        validity: createTransientView(graph, 'source-validity', 'uint32', sampleCount),
        output: {
          gradient: createTransientView(graph, 'gradient', 'float32x3', sampleCount),
          validity: createTransientView(graph, 'gradient-validity', 'uint32', sampleCount),
          status: {complete: createTransientView(graph, 'complete', 'uint32', 1)},
          brickBounds
        }
      },
      brickBounds
    );
  } finally {
    device.destroy();
  }
}

it('checks clipped x-fastest brick bounds against hand-computed extrema', () => {
  const {dimensions, brickSize, values, sourceValidity} = makeClippedBrickFixture();
  const result = evaluateVolumeBrickBounds(dimensions, brickSize, values, sourceValidity);
  expect(Array.from(result.minimum)).toEqual([-109, -106, -90, -87, 90, 93, 110, NaN]);
  expect(Array.from(result.maximum)).toEqual([1, 3, 12, 14, 102, 104, 112, NaN]);
  expect(Array.from(result.validity)).toEqual([1, 1, 1, 1, 1, 1, 1, 0]);
});

it('checks the oracle on a constant field and a mixed-sign zero brick', () => {
  const constant = evaluateVolumeBrickBounds([3, 1, 1], [2, 8, 8], Float32Array.of(-7, -7, -7));
  expect(Array.from(constant.minimum)).toEqual([-7, -7]);
  expect(Array.from(constant.maximum)).toEqual([-7, -7]);
  expect(Array.from(constant.validity)).toEqual([1, 1]);
  const zeros = evaluateVolumeBrickBounds([2, 1, 1], [2, 1, 1], Float32Array.of(0, -0));
  expect(zeros.minimum[0]).toBe(-0);
  expect(zeros.maximum[0]).toBe(0);
});

it.each([
  {label: 'two unit bricks', dimensions: [2, 1, 1], brickSize: [1, 1, 1], brickCount: 2},
  {label: 'a clipped singleton volume', dimensions: [1, 1, 1], brickSize: [8, 8, 8], brickCount: 1}
] as const)('declares two lanes per brick for $label', ({dimensions, brickSize, brickCount}) => {
  withBrickFixture(
    (graph, props) => {
      const nodes = new GPUVolumeGradient(props).getCommandNodes(graph);
      const kernels = getParsedKernelSources(nodes);
      const [kernel] = kernels.getConfigurations('brick-test-brick-bounds');
      expect(kernel.source).toContain('@workgroup_size(2)');
      expect(kernel.constants).toMatchObject({
        BRICK_COUNT: brickCount,
        INVOCATION_COUNT: 2 * brickCount
      });
    },
    {dimensions, brickSize, brickCount}
  );
});

it('rejects malformed brick options, packed output layouts and row counts at construction', () => {
  withBrickFixture((graph, props, brickBounds) => {
    const construct = (bounds: GPUVolumeGradientBrickBoundsOutput) =>
      new GPUVolumeGradient({...props, output: {...props.output, brickBounds: bounds}});
    expect(() => construct(null as never)).toThrow(/^brick-test output\.brickBounds must provide/);
    expect(() => construct({...brickBounds, brickSize: [3, 2] as never})).toThrow(
      /^brick-test output\.brickBounds\.brickSize must contain exactly three axis lengths/
    );
    for (const [axis, length] of [0, 9, 1.5].entries()) {
      const brickSize: [number, number, number] = [3, 2, 2];
      brickSize[axis] = length;
      expect(() => construct({...brickBounds, brickSize})).toThrow(
        `brick-test output.brickBounds.brickSize[${axis}] must be an integer in [1, 8]`
      );
    }
    const shortFloat = createTransientView(graph, 'short-float', 'float32', 7);
    const shortInteger = createTransientView(graph, 'short-integer', 'uint32', 7);
    for (const field of ['minimum', 'maximum', 'validity'] as const) {
      const floatOutput = field !== 'validity';
      const wrongFormat = floatOutput ? brickBounds.validity : brickBounds.minimum;
      const shortView = floatOutput ? shortFloat : shortInteger;
      const format = floatOutput ? 'float32' : 'uint32';
      const path = `^brick-test output\\.brickBounds\\.${field}`;
      expect(() => construct({...brickBounds, [field]: undefined})).toThrow(
        new RegExp(`${path} must be one packed view`)
      );
      expect(() => construct({...brickBounds, [field]: wrongFormat})).toThrow(
        new RegExp(`${path} must be packed.*${format}`)
      );
      expect(() => construct({...brickBounds, [field]: shortView})).toThrow(
        new RegExp(`${path} must have 8 rows`)
      );
    }
    const strided = graph.createDataView(props.output.gradient.buffer, {
      format: 'float32',
      length: 8,
      byteStride: 8
    });
    expect(() => construct({...brickBounds, minimum: strided})).toThrow(
      /^brick-test output\.brickBounds\.minimum must be packed.*float32/
    );
  });
});

it('preflights brick views and checks aliasing with both source and gradient bands', () => {
  withBrickFixture((graph, props, brickBounds) => {
    const construct = (bounds: GPUVolumeGradientBrickBoundsOutput) =>
      new GPUVolumeGradient({...props, output: {...props.output, brickBounds: bounds}});
    const sourceAlias = graph.createDataView(props.values.buffer, {format: 'float32', length: 8});
    expect(() => construct({...brickBounds, minimum: sourceAlias})).toThrow(
      /^brick-test outputs must not share buffers with inputs: output\.brickBounds\.minimum conflicts with values/
    );
    expect(() => construct({...brickBounds, maximum: brickBounds.minimum})).toThrow(
      /^brick-test .*aligned binding byte ranges must not overlap/
    );
    const gradientAlias = graph.createDataView(props.output.validity.buffer, {
      format: 'uint32',
      length: 8
    });
    expect(() => construct({...brickBounds, validity: gradientAlias})).toThrow(
      /^brick-test .*aligned binding byte ranges must not overlap/
    );
    const otherGraph = new GPUCommandGraph(graph.device);
    const foreign = createTransientView(otherGraph, 'foreign-minimum', 'float32', 8);
    const contributor = construct({...brickBounds, minimum: foreign});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^brick-test views must belong to the target graph/
    );

    const descriptor = {byteLength: 512, usage: Buffer.STORAGE};
    const buffer = graph.device.createBuffer(descriptor);
    try {
      const handle = graph.importBuffer({id: 'brick-bounds', ...descriptor}, buffer);
      const alias = graph.importBuffer({id: 'brick-bounds-alias', ...descriptor}, buffer);
      const minimum = graph.createDataView(handle, {format: 'float32', length: 8});
      const maximumLayout = {format: 'float32', length: 8, byteOffset: 256} as const;
      const aliasedMaximum = graph.createDataView(alias, maximumLayout);
      expect(() => construct({...brickBounds, minimum, maximum: aliasedMaximum})).toThrow(
        /^brick-test output\.brickBounds\.maximum and output\.brickBounds\.minimum must use one graph handle/
      );
      const maximum = graph.createDataView(handle, maximumLayout);
      expect(() => graph.add(construct({...brickBounds, minimum, maximum}))).not.toThrow();
    } finally {
      buffer.destroy();
    }
  });
});

it('captures the brick shape and ports and declares exactly one independent kernel when enabled', () => {
  withBrickFixture((graph, props, brickBounds) => {
    const shape: [number, number, number] = [3, 2, 2];
    brickBounds.brickSize = shape;
    const retainedMinimum = brickBounds.minimum;
    const enable = new GPUVolumeGradient(props);
    const omit = new GPUVolumeGradient({
      ...props,
      id: 'brick-test-omit',
      output: {...props.output, brickBounds: undefined}
    });
    shape[0] = 1;
    brickBounds.minimum = brickBounds.maximum;
    props.output.brickBounds = undefined;
    const nodes = enable.getCommandNodes(graph);
    const legacyNodes = omit.getCommandNodes(graph);
    expect(nodes).toHaveLength(enable.estimatedCommandNodeCount);
    expect(legacyNodes).toHaveLength(omit.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(legacyNodes.length + 1);
    expect(legacyNodes.map(node => node.id)).not.toContain('brick-test-omit-brick-bounds');
    const kernels = getParsedKernelSources(nodes);
    const [kernel] = kernels.getConfigurations('brick-test-brick-bounds');
    expect(kernel.constants).toMatchObject({
      BRICK_WIDTH: 3,
      BRICK_HEIGHT: 2,
      BRICK_DEPTH: 2,
      BRICK_COUNT: 8
    });
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
    expect(kernel.source).toContain('sourceValidity[sourceValidityOffset + sourceRow]');
    expect(kernel.source).toContain('workgroupBarrier()');
    // A float32 intermediate could flush a winning subnormal on a conforming backend.
    expect(kernel.source).not.toMatch(/\bf32\b/);
    const brickNode = nodes[nodes.length - 1];
    expect(
      brickNode.resources?.some(
        resource => 'buffer' in resource && resource.buffer === retainedMinimum
      )
    ).toBe(true);
    expect(
      brickNode.resources?.some(
        resource => 'buffer' in resource && resource.buffer === props.output.gradient
      )
    ).toBe(false);
  });
});
