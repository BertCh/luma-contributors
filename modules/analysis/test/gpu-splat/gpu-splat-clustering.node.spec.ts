// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatClustering,
  GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS,
  GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS,
  GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  getGPUSplatClusteringParameterValues,
  type GPUSplatClusteringProps
} from '@luma-contributors/analysis/splat-analysis';
import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, expectTypeOf, it, vi} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../utils/gpu-contributor-test-utils';
import {makeClusteringProps} from './gpu-splat-clustering-test-utils';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32' | 'unorm8x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `clustering-fixture-${serial++}`, format, length);
  return {device, graph, view};
}

it('rejects each named cap, missing rule columns, wrong layouts, and aliased buffers', () => {
  const {device, graph, view} = makeFixture();
  try {
    const props = makeClusteringProps(view, 257, 3);
    const reject = (changes: Partial<GPUSplatClusteringProps>, message: RegExp) =>
      expect(() => new GPUSplatClustering({...props, ...changes})).toThrow(message);
    const aboveRows = GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS + 1;
    reject(
      {
        scene: {
          positions: view('float32x3', aboveRows),
          scales: view('float32x3', aboveRows),
          rotations: view('float32x4', aboveRows),
          opacities: view('float32', aboveRows)
        }
      },
      /^gpu-splat-clustering scene\.positions\.length.*524288/
    );
    reject(
      {neighbors: {...props.neighbors, capacity: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1}},
      /^gpu-splat-clustering neighbors\.capacity.*64/
    );
    reject(
      {maximumIterations: GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS + 1},
      /^gpu-splat-clustering maximumIterations.*64/
    );
    reject({minimumClusterSize: aboveRows}, /^gpu-splat-clustering minimumClusterSize.*524288/);
    reject({minimumClusterSize: 1.5}, /^gpu-splat-clustering minimumClusterSize.*integer/);
    reject(
      {useColor: true, scene: {...props.scene, colors: undefined}},
      /^gpu-splat-clustering scene\.colors.*given/
    );
    reject(
      {useSemanticIds: true, scene: {...props.scene, semanticIds: undefined}},
      /^gpu-splat-clustering scene\.semanticIds.*given/
    );
    reject(
      {scene: {...props.scene, scales: view('float32x3', 256)}},
      /^gpu-splat-clustering scene\.scales.*257/
    );
    reject(
      {neighbors: {...props.neighbors, indices: view('uint32', 770)}},
      /^gpu-splat-clustering neighbors\.indices.*771/
    );
    reject(
      {neighbors: {...props.neighbors, status: view('uint32', 256)}},
      /^gpu-splat-clustering neighbors\.status.*257/
    );
    reject(
      {
        neighbors: {
          ...props.neighbors,
          status: view('float32', 257) as unknown as GraphDataView<'uint32'>
        }
      },
      /^gpu-splat-clustering neighbors\.status.*uint32/
    );
    reject(
      {neighbors: {...props.neighbors, status: props.output.labels}},
      /^gpu-splat-clustering.*output\.labels.*neighbors\.status/
    );
    reject({overlaps: view('float32', 770)}, /^gpu-splat-clustering overlaps.*771/);
    reject(
      {useOverlap: false, overlaps: view('float32', 771)},
      /^gpu-splat-clustering overlaps requires useOverlap/
    );
    reject({parameters: view('float32', 5)}, /^gpu-splat-clustering parameters.*6/);
    reject(
      {parameters: view('uint32', 6) as unknown as GraphDataView<'float32'>},
      /^gpu-splat-clustering parameters.*float32/
    );
    reject(
      {output: {...props.output, labels: view('uint32', 256)}},
      /^gpu-splat-clustering output\.labels.*257/
    );
    reject(
      {output: {...props.output, labels: props.neighbors.counts}},
      /^gpu-splat-clustering.*output\.labels.*neighbors\.counts/
    );
    const packed = view('uint32', 1024);
    const labels = graph.createDataView(packed.buffer, {format: 'uint32', length: 257});
    const clusterSizes = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 257,
      byteOffset: 2048
    });
    reject(
      {output: {...props.output, labels, clusterSizes}},
      /^gpu-splat-clustering.*clusterSizes.*labels/
    );
    reject(
      {
        output: {...props.output, status: {...props.output.status, clusterCount: view('uint32', 2)}}
      },
      /^gpu-splat-clustering output\.status\.clusterCount.*1/
    );
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^gpu-splat-clustering.*longitude-latitude/
    );
  } finally {
    device.destroy();
  }
});

it('rejects reversed query order on a neighbor list without squared distances', () => {
  const {device, graph, view} = makeFixture();
  const queryBuffer = createInputBuffer(device, Uint32Array.of(1, 0));
  try {
    const props = makeClusteringProps(view, 2, 1);
    const queryHandle = graph.importBuffer(
      {id: 'reversed-query-rows', byteLength: queryBuffer.byteLength, usage: queryBuffer.usage},
      queryBuffer
    );
    const queryRows = graph.createDataView(queryHandle, {format: 'uint32', length: 2});
    const {indices, counts, capacity} = props.neighbors;
    const neighbors = {
      indices,
      counts,
      capacity,
      queryOrder: {kind: 'explicit', queryRows} as const
    };
    expect(() => new GPUSplatClustering({...props, neighbors})).toThrow(
      /^gpu-splat-clustering neighbors\.queryRows is unsupported/
    );
  } finally {
    queryBuffer.destroy();
    device.destroy();
  }
});

it('requires one dense label per scene row even when the neighbor capacity is one', () => {
  expectTypeOf<GPUSplatClusteringProps['output']['denseLabels']>().toEqualTypeOf<
    GraphDataView<'uint32'> | undefined
  >();
  const {device, view} = makeFixture();
  try {
    const props = makeClusteringProps(view, 3, 1);
    expect(() => new GPUSplatClustering(props)).not.toThrow();
    expect(
      () =>
        new GPUSplatClustering({
          ...props,
          output: {...props.output, denseLabels: view('uint32', 1)}
        })
    ).toThrow(/^gpu-splat-clustering output\.denseLabels must have 3 rows/);
  } finally {
    device.destroy();
  }
});

it('packs inclusive thresholds in six words and rejects invalid numeric settings', () => {
  const values = getGPUSplatClusteringParameterValues({
    linkDistance: 0,
    linkSigma: 8,
    minimumOverlap: 1,
    maximumColorDistance: 0.5,
    maximumNormalAngleDegrees: 90,
    minimumClusterSize: GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS
  });
  expect(values).toHaveLength(GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH);
  expect(Array.from(values)).toEqual([0, 8, 1, 0.5, Math.fround(Math.SQRT2), 524288]);
  expect(Array.from(getGPUSplatClusteringParameterValues({maximumNormalAngleDegrees: 0}))[4]).toBe(
    0
  );
  expect(getGPUSplatClusteringParameterValues({maximumNormalAngleDegrees: 0.001})[4]).toBeCloseTo(
    (0.001 * Math.PI) / 180,
    11
  );
  for (const [name, value] of [
    ['linkDistance', Infinity],
    ['linkSigma', -1],
    ['minimumOverlap', 1.01],
    ['maximumColorDistance', NaN],
    ['maximumNormalAngleDegrees', 91],
    ['minimumClusterSize', 0]
  ] as const) {
    expect(() => getGPUSplatClusteringParameterValues({[name]: value})).toThrow(
      new RegExp(`^gpu-splat-clustering ${name}.*\\[`)
    );
  }
});

it('rejects inherited and hidden writable completeness certificates before snapshotting', () => {
  const {device, view} = makeFixture();
  try {
    const props = makeClusteringProps(view, 2, 1);
    const complete = view('uint32', 1);
    const readComplete = vi.fn(() => complete);
    const inherited = Object.assign(
      Object.create(Object.defineProperty({}, 'complete', {get: readComplete})),
      props.output.status
    );
    const hidden = Object.defineProperty({...props.output.status}, 'complete', {value: complete});
    for (const status of [inherited, hidden]) {
      expect(
        () =>
          new GPUSplatClustering({
            ...props,
            maximumIterations: 0,
            output: {...props.output, status}
          })
      ).toThrow(/^gpu-splat-clustering output\.status\.complete is unsupported/);
    }
    expect(readComplete).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('checks ownership of inactive views and only checks binding ranges for active views', () => {
  const {device, graph, view} = makeFixture();
  try {
    const empty = makeClusteringProps(view, 0, 1);
    const storage = view('float32', 1);
    const opacities = graph.createDataView(storage.buffer, {
      format: 'float32',
      length: 0,
      byteOffset: 4
    });
    const contributor = new GPUSplatClustering({...empty, scene: {...empty.scene, opacities}});
    expect(contributor.getCommandNodes(graph)).toHaveLength(6);

    const props = makeClusteringProps(view, 2, 1);
    const inactiveBuffer = graph.createTransientBuffer({
      id: 'inactive-color',
      byteLength: 8,
      usage: Buffer.COPY_DST
    });
    const colors = graph.createDataView(inactiveBuffer, {format: 'unorm8x4', length: 2});
    const scene = {...props.scene, colors};
    expect(() => new GPUSplatClustering({...props, scene}).getCommandNodes(graph)).not.toThrow();
    expect(() =>
      new GPUSplatClustering({...props, scene, useColor: true}).getCommandNodes(graph)
    ).toThrow(/scene\.colors.*STORAGE/);

    const foreignGraph = new GPUCommandGraph(device);
    const squaredDistances = createTransientView(foreignGraph, 'foreign-distances', 'float32', 2);
    const foreign = new GPUSplatClustering({
      ...props,
      neighbors: {...props.neighbors, squaredDistances}
    });
    expect(() => foreign.getCommandNodes(graph)).toThrow(/views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it('snapshots compile-time shape and audited shader bindings, including every gated round', () => {
  const {device, graph, view} = makeFixture();
  try {
    const props: GPUSplatClusteringProps = {
      ...makeClusteringProps(view, 257, 3),
      useOverlap: true,
      useColor: true,
      useSemanticIds: true,
      useNormals: true,
      distanceMode: 'scale-aware',
      maximumIterations: 5,
      linkSigma: 0.25
    };
    const neighborStatus = view('uint32', 257);
    props.neighbors.status = neighborStatus;
    const literal = new GPUSplatClustering(props);
    const runtime = new GPUSplatClustering({
      ...props,
      id: 'clustering-runtime',
      parameters: view('float32', 6),
      overlaps: view('float32', 771),
      scene: {...props.scene, colors: view('float32x4', 257)}
    });
    props.neighbors.capacity = 9;
    props.neighbors.status = view('uint32', 9);
    props.maximumIterations = 1;
    props.distanceMode = 'absolute';
    props.linkSigma = 100;
    props.useOverlap = false;
    props.scene.colors = undefined;
    const originalOutput = props.output.labels;
    props.output.labels = view('uint32', 1);
    props.output.status.clusterCount = view('uint32', 2);
    for (const contributor of [literal, runtime]) {
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(15);
      const sources = getParsedKernelSources(nodes);
      const distance = sources.get(`${contributor.id}-distance-edges`);
      const filter = sources.get(`${contributor.id}-filter-edges`);
      for (const {id, source, constants} of sources.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
      expect(distance).toContain('NEIGHBOR_CAPACITY: u32 = 3u');
      expect(distance).toContain('readScale(other), parameters[parametersOffset + 1u]');
      expect(filter).toContain(
        contributor === literal
          ? 'getSplatBhattacharyyaCoefficient'
          : 'overlaps[overlapsOffset + index]'
      );
      expect(filter?.includes('unpack4x8unorm')).toBe(contributor === literal);
      const publish = nodes.find(node => node.id === `${contributor.id}-publish`);
      expect(publish?.resources).toContainEqual(expect.objectContaining({buffer: originalOutput}));
      const classify = nodes.find(node => node.id === `${contributor.id}-classify`);
      expect(classify?.resources).toContainEqual(expect.objectContaining({buffer: neighborStatus}));
    }
  } finally {
    device.destroy();
  }
});

it('uses identical distance kernels and distinct uploads for literal sigma settings', async () => {
  const {device, graph, view} = makeFixture();
  try {
    const props: GPUSplatClusteringProps = {
      ...makeClusteringProps(view, 2, 1),
      distanceMode: 'scale-aware',
      maximumIterations: 0,
      linkSigma: 0.25
    };
    const first = new GPUSplatClustering(props);
    const second = new GPUSplatClustering({...props, id: 'second-sigma', linkSigma: 0.5});
    props.linkSigma = 100;
    const firstNodes = first.getCommandNodes(graph);
    const secondNodes = second.getCommandNodes(graph);
    const firstKernel = getParsedKernelSources(firstNodes).get(`${first.id}-distance-edges`);
    expect(firstKernel).toContain('parameters[parametersOffset + 1u]');
    expect(getParsedKernelSources(secondNodes).get(`${second.id}-distance-edges`)).toBe(
      firstKernel
    );
    for (const [nodes, sigma] of [
      [firstNodes, 0.25],
      [secondNodes, 0.5]
    ] as const) {
      const upload = nodes.find(node => node.id.endsWith('-settings-upload'));
      if (upload?.type !== 'copy') throw new Error('Missing clustering settings upload');
      const createBuffer = vi.spyOn(device, 'createBuffer');
      const executable = upload.compile({device});
      try {
        expect(createBuffer).toHaveBeenCalledTimes(1);
        const bytes = await createBuffer.mock.results[0].value.readAsync();
        expect(Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, 6))).toEqual(
          Array.from(getGPUSplatClusteringParameterValues({linkSigma: sigma}))
        );
      } finally {
        executable.destroy?.();
        createBuffer.mockRestore();
      }
    }
  } finally {
    device.destroy();
  }
});

it('initializes all scalar status for an empty graph and accepts a zero-round budget', () => {
  const {device, graph, view} = makeFixture();
  try {
    const empty = new GPUSplatClustering({
      ...makeClusteringProps(view, 0, 1),
      maximumIterations: 0
    });
    expect(empty.getCommandNodes(graph)).toHaveLength(empty.estimatedCommandNodeCount);
    const zeroRounds = new GPUSplatClustering({
      ...makeClusteringProps(view, 2, 1),
      maximumIterations: 0
    });
    expect(zeroRounds.getCommandNodes(graph).some(node => node.condition?.source === 'gpu')).toBe(
      false
    );
  } finally {
    device.destroy();
  }
});
