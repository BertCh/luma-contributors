// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUSplatToPointCloud,
  GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS,
  GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT,
  GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED,
  GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA,
  GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH,
  getGPUSplatToPointCloudParameterValues,
  type GPUSplatToPointCloudProps
} from '@luma-contributors/analysis/splat-analysis';
import {PHILOX_PURPOSES} from '../../src/analysis-core/kernels/philox-random';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';
import {makeSampleStatus} from './gpu-splat-to-point-cloud-test-utils';

function makeFixture(rowCount = 3, samplesPerSplat = 2, capacity = rowCount * samplesPerSplat) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32' | 'unorm8x4'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `sample-fixture-${++serial}`, format, length);
  }
  const props = {
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount),
      colors: view('unorm8x4', rowCount),
      mask: view('uint32', rowCount)
    },
    parameters: view('uint32', GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH),
    output: {
      positions: view('float32x3', capacity),
      sourceRows: view('uint32', capacity),
      validity: view('uint32', capacity),
      colors: view('unorm8x4', capacity),
      weights: view('float32', capacity),
      status: makeSampleStatus(() => view('uint32', 1))
    },
    samplesPerSplat
  } satisfies GPUSplatToPointCloudProps;
  return {device, graph, view, props};
}

it('packs the uint32 seed exactly and checks every configurable numeric limit', () => {
  const values = getGPUSplatToPointCloudParameterValues({
    seed: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED,
    maximumSigma: 2.5,
    minimumOpacity: 0.25
  });
  expect(values).toHaveLength(GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH);
  expect(values[0]).toBe(0xffffffff);
  expect([...new Float32Array(values.buffer).slice(1)]).toEqual([2.5, 0.25]);
  for (const [settings, message] of [
    [{seed: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED + 1}, /seed.*4294967295/],
    [{maximumSigma: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA + 1}, /maximumSigma.*\[0, 8\]/],
    [{maximumSigma: NaN}, /maximumSigma.*finite/],
    [{minimumOpacity: 2}, /minimumOpacity.*\[0, 1\]/]
  ] as const) {
    expect(() => getGPUSplatToPointCloudParameterValues(settings)).toThrow(message);
  }
  const {device, props} = makeFixture();
  try {
    expect(
      () =>
        new GPUSplatToPointCloud({
          ...props,
          samplesPerSplat: GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT + 1
        })
    ).toThrow(/^gpu-splat-to-point-cloud samplesPerSplat .*4096/);
    expect(() => new GPUSplatToPointCloud({...props, samplesPerSplat: 0})).toThrow(
      /^gpu-splat-to-point-cloud samplesPerSplat .*\[1, 4096\]/
    );
  } finally {
    device.destroy();
  }
  const huge = makeFixture(GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS + 1, 1, 1);
  try {
    expect(() => new GPUSplatToPointCloud({...huge.props, compact: true})).toThrow(
      /^gpu-splat-to-point-cloud scene row count \* samplesPerSplat .*8388608/
    );
  } finally {
    huge.device.destroy();
  }
});

it('rejects incompatible formats, lengths, aliases and spatial contexts at construction', () => {
  const {device, props, view} = makeFixture();
  try {
    for (const [override, message] of [
      [{scene: {...props.scene, opacities: view('float32', 2)}}, /scene.opacities.*3/],
      [{scene: {...props.scene, colors: undefined}}, /scene.colors is required for output.colors/],
      [{parameters: view('float32', 3)}, /parameters.*uint32/],
      [{parameters: view('uint32', 2)}, /parameters.*3/],
      [{output: {...props.output, positions: view('float32', 6)}}, /output.positions.*float32x3/],
      [{output: {...props.output, colors: view('float32x4', 6)}}, /output.colors.*unorm8x4/],
      [{output: {...props.output, positions: view('float32x3', 5)}}, /output.positions.*6/],
      [{output: {...props.output, validity: view('uint32', 5)}}, /output.validity.*6/],
      [
        {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
        /output.status.complete.*1/
      ],
      [
        {
          output: {
            ...props.output,
            status: {...props.output.status, candidateOverflow: view('uint32', 1)}
          }
        },
        /output.status.candidateOverflow is unsupported/
      ],
      [{output: {...props.output, validity: props.output.sourceRows}}, /output.validity/],
      [
        {compact: true, output: {...props.output, positions: view('float32x3', 7)}},
        /output.positions.length.*\[0, 6\]/
      ],
      [
        {
          compact: true,
          output: {
            ...props.output,
            positions: props.scene.positions,
            sourceRows: view('uint32', 3),
            validity: view('uint32', 3),
            colors: view('unorm8x4', 3),
            weights: view('float32', 3)
          }
        },
        /output.positions conflicts with scene.positions/
      ],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /does not support longitude-latitude/
      ]
    ] as const) {
      const construct = () =>
        new GPUSplatToPointCloud({...props, ...override} as GPUSplatToPointCloudProps);
      expect(construct).toThrow(/^gpu-splat-to-point-cloud/);
      expect(construct).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('rejects inherited and non-enumerable fields without reading their unwritten status views', () => {
  const {device, props, view} = makeFixture(1, 1, 0);
  try {
    const candidateOverflow = view('uint32', 1);
    const statusWithInheritedField = Object.assign(
      Object.create({candidateOverflow}),
      props.output.status
    );
    const readUnwrittenField = vi.fn(() => candidateOverflow);
    const statusWithNonEnumerableField = Object.defineProperty(
      {...props.output.status},
      'candidateOverflow',
      {get: readUnwrittenField}
    );
    for (const status of [statusWithInheritedField, statusWithNonEnumerableField]) {
      expect(
        () => new GPUSplatToPointCloud({...props, compact: true, output: {...props.output, status}})
      ).toThrow(/^gpu-splat-to-point-cloud output.status.candidateOverflow is unsupported/);
    }
    expect(readUnwrittenField).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it.each([
  [0, 0],
  [1, 0],
  [1, 1]
])('omits the optional completion writer at %i rows and capacity %i', (rowCount, capacity) => {
  const {device, graph, props} = makeFixture(rowCount, 1, capacity);
  try {
    const {complete, approximation, ...requiredStatus} = props.output.status;
    const output = {...props.output, status: {...requiredStatus, approximation}};
    const sampler = new GPUSplatToPointCloud({...props, compact: true, output});
    const nodes = sampler.getCommandNodes(graph);
    const resources = nodes.flatMap(node => node.resources ?? []);
    expect(resources.some(resource => 'buffer' in resource && resource.buffer === complete)).toBe(
      false
    );
    expect(
      resources.some(resource => 'buffer' in resource && resource.buffer === approximation)
    ).toBe(true);
    expect(nodes.length).toBeLessThanOrEqual(sampler.estimatedCommandNodeCount);
    expect(
      () =>
        new GPUSplatToPointCloud({
          ...props,
          compact: true,
          output: {...output, status: requiredStatus as typeof output.status}
        })
    ).toThrow(/^gpu-splat-to-point-cloud output.status.approximation /);
  } finally {
    device.destroy();
  }
});

it.each([0, 1])('checks binding ranges only on dispatched views with %i scene rows', rowCount => {
  const {device, graph, props} = makeFixture(rowCount, 1, 0);
  try {
    const makeInactiveView = <Format extends 'float32x3' | 'unorm8x4' | 'uint32'>(
      name: string,
      format: Format,
      length: number,
      targetGraph = graph
    ) => {
      const buffer = targetGraph.createTransientBuffer({
        id: name,
        byteLength: 16,
        usage: Buffer.COPY_DST
      });
      return targetGraph.createDataView(buffer, {format, length});
    };
    const colors = makeInactiveView('inactive-colors', 'unorm8x4', rowCount);
    const positions = makeInactiveView('inactive-points', 'float32x3', 0);
    const pointColors = makeInactiveView('inactive-point-colors', 'unorm8x4', 0);
    const inactiveProps = {
      ...props,
      compact: true,
      parameters:
        rowCount > 0
          ? props.parameters
          : graph.createDataView(colors.buffer, {format: 'uint32', length: 3}),
      scene: {...props.scene, colors},
      output: {...props.output, positions, colors: pointColors}
    };
    expect(() => new GPUSplatToPointCloud(inactiveProps).getCommandNodes(graph)).not.toThrow();

    const foreignGraph = new GPUCommandGraph(device);
    const foreignColors = makeInactiveView('foreign-colors', 'unorm8x4', rowCount, foreignGraph);
    expect(() =>
      new GPUSplatToPointCloud({
        ...inactiveProps,
        scene: {...inactiveProps.scene, colors: foreignColors}
      }).getCommandNodes(graph)
    ).toThrow(/^gpu-splat-to-point-cloud views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it.each([false, true])('snapshots props and audits emitted kernels (compact=%s)', compact => {
  const {device, graph, props, view} = makeFixture();
  try {
    const literal = {...props, parameters: undefined, seed: 13, compact, includeCenters: true};
    const contributor = new GPUSplatToPointCloud(literal);
    const originalPositions = props.scene.positions;
    const originalCount = props.output.status.count;
    literal.samplesPerSplat = 3;
    literal.seed = 41;
    literal.includeCenters = false;
    literal.compact = !compact;
    literal.scene.positions = view('float32x3', 1);
    literal.output.status.count = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeGreaterThan(4);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const parsed = getParsedKernelSources(nodes);
    for (const {id, source, constants} of parsed.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    const draw = parsed.get(`${contributor.id}-draw`);
    const drawConfiguration = parsed.configurations.find(
      configuration => configuration.id === `${contributor.id}-draw`
    );
    expect(drawConfiguration?.constants['PHILOX_SAMPLING_PURPOSE']).toBe(
      PHILOX_PURPOSES.splatToPointCloud.id
    );
    expect(draw).toContain(
      'drawSplatNormal(row, sampleIndex, parameters[parametersOffset], sigma)'
    );
    expect(draw).toContain('let row = index / 2u;');
    expect(draw).toContain('sampleIndex != 0u');
    expect(draw?.includes('let pointIndex = rowOffsets')).toBe(compact);
    const resources = nodes.flatMap(node => node.resources ?? []);
    const resourceIds = JSON.stringify(
      resources.map(resource =>
        'buffer' in resource && resource.buffer
          ? 'id' in resource.buffer
            ? resource.buffer.id
            : resource.buffer.buffer.id
          : undefined
      )
    );
    expect(resourceIds).toContain(`"${originalPositions.buffer.id}"`);
    expect(resourceIds).toContain(`"${originalCount.buffer.id}"`);
    expect(resourceIds).not.toContain(`"${literal.scene.positions.buffer.id}"`);
    expect(resourceIds).not.toContain(`"${literal.output.status.count.buffer.id}"`);
  } finally {
    device.destroy();
  }
});

it('packs distinct literal settings without specializing the shaders', async () => {
  const kernelSuffixes = ['classify', 'draw', 'stored-support'];
  const literalSources = [];
  const {device, graph, props} = makeFixture();
  try {
    for (const settings of [
      {seed: 13, minimumOpacity: 0.25, maximumSigma: 1},
      {seed: 14, minimumOpacity: 0.5, maximumSigma: 2}
    ]) {
      const {seed} = settings;
      const id = `sample-literal-${seed}`;
      const literal = {...props, id, parameters: undefined, ...settings};
      const sampler = new GPUSplatToPointCloud(literal);
      literal.seed = 41;
      literal.minimumOpacity = 0;
      literal.maximumSigma = 3;
      const nodes = sampler.getCommandNodes(graph);
      const sources = getParsedKernelSources(nodes);
      expect(sources.get(`${id}-draw`)).toContain('parameters[parametersOffset]');
      literalSources.push(kernelSuffixes.map(suffix => sources.get(`${id}-${suffix}`)));

      const upload = nodes.find(node => node.id === `${id}-parameters-upload`);
      if (upload?.type !== 'copy') throw new Error(`Missing parameter upload for seed ${seed}`);
      const createBuffer = vi.spyOn(device, 'createBuffer');
      const executable = upload.compile({device});
      try {
        expect(createBuffer).toHaveBeenCalledTimes(1);
        const bytes = await createBuffer.mock.results[0].value.readAsync();
        const words = new Uint32Array(
          bytes.buffer,
          bytes.byteOffset,
          GPU_SPLAT_TO_POINT_CLOUD_PARAMETER_LENGTH
        );
        expect(words).toEqual(getGPUSplatToPointCloudParameterValues(settings));
      } finally {
        executable.destroy?.();
        createBuffer.mockRestore();
      }
    }
    const runtime = new GPUSplatToPointCloud(props);
    const runtimeSources = getParsedKernelSources(runtime.getCommandNodes(graph));
    const expectedSources = kernelSuffixes.map(suffix =>
      runtimeSources.get(`${runtime.id}-${suffix}`)
    );
    expect(expectedSources.every(source => source !== undefined)).toBe(true);
    expect(literalSources).toEqual([expectedSources, expectedSources]);
  } finally {
    device.destroy();
  }
});

it('keeps compact count and validity in distinct dispatches when their buffer is shared', () => {
  const {device, graph, props, view} = makeFixture(1, 1);
  try {
    const shared = view('uint32', 65);
    const count = graph.createDataView(shared.buffer, {format: 'uint32', length: 1, byteOffset: 0});
    const validity = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    const sampler = new GPUSplatToPointCloud({
      ...props,
      compact: true,
      includeCenters: true,
      output: {...props.output, validity, status: {...props.output.status, count}}
    });
    const sharedUsages = sampler
      .getCommandNodes(graph)
      .flatMap(node =>
        (node.resources ?? []).flatMap(resource =>
          'buffer' in resource && (resource.buffer === count || resource.buffer === validity)
            ? [[node.id, resource.buffer.byteOffset, resource.usage]]
            : []
        )
      );
    expect(sharedUsages).toEqual([
      [`${sampler.id}-status`, 0, 'storage-read-write'],
      [`${sampler.id}-compact-tail`, 256, 'storage-read-write']
    ]);
  } finally {
    device.destroy();
  }
});

it('declares no draw for empty or zero-capacity requests and skips Philox for centre-only draws', () => {
  for (const [rowCount, capacity] of [
    [0, 0],
    [3, 0],
    [3, 3]
  ]) {
    const {device, graph, props} = makeFixture(rowCount, 1, capacity);
    try {
      const contributor = new GPUSplatToPointCloud({...props, compact: true, includeCenters: true});
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const parsed = getParsedKernelSources(nodes);
      for (const {id, source, constants} of parsed.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
      const draw = parsed.get(`${contributor.id}-draw`);
      expect(Boolean(draw)).toBe(capacity > 0);
      if (draw) expect(draw).not.toContain('philox4x32');
    } finally {
      device.destroy();
    }
  }
});
