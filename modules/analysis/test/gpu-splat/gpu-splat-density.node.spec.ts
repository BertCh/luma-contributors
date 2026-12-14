// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUPointCloudNeighborhoods,
  GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY,
  GPU_POINT_CLOUD_NEIGHBORHOODS_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatDensity,
  GPU_SPLAT_DENSITY_MAXIMUM_ROWS,
  GPU_SPLAT_DENSITY_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  getGPUSplatDensityParameterValues,
  type GPUSplatDensityProps
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it, vi} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeDensityFixture(rowCount = 257) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `density-fixture-${serial++}`, format, length);
  const capacity = 6;
  const props = {
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount),
      mask: view('uint32', rowCount)
    },
    neighbors: {
      capacity,
      indices: view('uint32', rowCount * capacity),
      counts: view('uint32', rowCount),
      status: view('uint32', rowCount),
      squaredDistances: view('float32', rowCount * capacity)
    },
    parameters: view('float32', GPU_SPLAT_DENSITY_PARAMETER_LENGTH),
    output: {
      fieldDensities: view('float32', rowCount),
      neighborDensities: view('float32', rowCount),
      supportCounts: view('uint32', rowCount),
      kthDistances: view('float32', rowCount),
      kthDensities: view('float32', rowCount),
      rowStatus: view('uint32', rowCount),
      status: {candidateOverflow: view('uint32', 1), invalidCount: view('uint32', 1)}
    }
  };
  return {device, graph, view, props};
}

it('rejects named cap departures, bad formats and lengths, and buffer aliases', () => {
  const {device, graph, view, props} = makeDensityFixture();
  try {
    function reject(changes: Partial<GPUSplatDensityProps>, message: RegExp) {
      expect(() => new GPUSplatDensity({...props, ...changes})).toThrow(message);
    }
    reject(
      {scene: {...props.scene, positions: view('float32x3', GPU_SPLAT_DENSITY_MAXIMUM_ROWS + 1)}},
      /^gpu-splat-density scene\.positions\.length must be an integer in \[0, 524288\]/
    );
    reject(
      {neighbors: {...props.neighbors, capacity: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1}},
      /^gpu-splat-density neighbors\.capacity must be an integer in \[1, 64\]/
    );
    reject(
      {neighbors: {...props.neighbors, indices: view('uint32', 257 * 6 + 1)}},
      /^gpu-splat-density neighbors\.indices.*1542/
    );
    reject(
      {neighbors: {...props.neighbors, squaredDistances: undefined}},
      /^gpu-splat-density neighbors\.squaredDistances must be given/
    );
    reject(
      {neighbors: {...props.neighbors, status: view('uint32', 256)}},
      /^gpu-splat-density neighbors\.status.*257/
    );
    const reordered = {...props.neighbors, queryRows: view('uint32', 257)};
    reject({neighbors: reordered}, /^gpu-splat-density neighbors\.queryRows is unsupported/);
    reject(
      {
        neighbors: {
          ...props.neighbors,
          status: view('float32', 257) as unknown as GraphDataView<'uint32'>
        }
      },
      /^gpu-splat-density neighbors\.status.*uint32/
    );
    reject(
      {
        output: {
          ...props.output,
          kthDistances: view('uint32', 257) as unknown as GraphDataView<'float32'>
        }
      },
      /^gpu-splat-density output\.kthDistances.*float32/
    );
    reject(
      {output: {...props.output, fieldDensities: view('float32', 256)}},
      /^gpu-splat-density output\.fieldDensities.*257/
    );
    reject(
      {output: {...props.output, eligibleNeighborDensities: view('float32', 256)}},
      /^gpu-splat-density output\.eligibleNeighborDensities.*257/
    );
    reject(
      {
        output: {...props.output, status: {...props.output.status, invalidCount: view('uint32', 2)}}
      },
      /^gpu-splat-density output\.status\.invalidCount.*1/
    );
    reject(
      {parameters: view('float32', GPU_SPLAT_DENSITY_PARAMETER_LENGTH + 1)},
      /^gpu-splat-density parameters.*4/
    );
    reject(
      {output: {...props.output, fieldDensities: props.scene.opacities}},
      /^gpu-splat-density.*output\.fieldDensities conflicts with scene\.opacities/
    );
    reject(
      {output: {...props.output, supportCounts: props.neighbors.counts}},
      /^gpu-splat-density.*output\.supportCounts conflicts with neighbors\.counts/
    );
    reject(
      {output: {...props.output, rowStatus: props.neighbors.status}},
      /^gpu-splat-density.*output\.rowStatus conflicts with neighbors\.status/
    );
    const sharedView = view('float32', 514);
    const [first, second] = [0, 257 * 4].map(byteOffset =>
      graph.createDataView(sharedView.buffer, {format: 'float32', length: 257, byteOffset})
    );
    reject(
      {output: {...props.output, fieldDensities: first, neighborDensities: second}},
      /^gpu-splat-density output\.neighborDensities must not share a buffer with output\.fieldDensities/
    );
    const extraStatus = {...props.output.status, overflow: view('uint32', 1)};
    reject(
      {output: {...props.output, status: extraStatus}},
      /^gpu-splat-density output\.status\.overflow is unsupported/
    );
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^gpu-splat-density.*longitude-latitude/
    );
    expect(
      () => new GPUSplatDensity({...props, parameters: undefined, radius: 1, neighborCount: 7})
    ).toThrow(/^gpu-splat-density neighborCount must be an integer in \[1, 6\]/);
  } finally {
    device.destroy();
  }
});

it('rejects completeness outputs supplied through hidden and inherited properties', () => {
  const {device, props, view} = makeDensityFixture();
  try {
    const complete = view('uint32', 1);
    const hidden = Object.defineProperty({...props.output.status}, 'complete', {value: complete});
    const inherited = Object.assign(
      Object.create({
        get complete() {
          return complete;
        }
      }),
      props.output.status
    ) as typeof props.output.status;
    for (const status of [hidden, inherited]) {
      expect(() => new GPUSplatDensity({...props, output: {...props.output, status}})).toThrow(
        /^gpu-splat-density output\.status\.complete is unsupported/
      );
    }
  } finally {
    device.destroy();
  }
});

it('packs valid settings and rejects invalid radius, threshold, and rank', () => {
  expect(
    Array.from(
      getGPUSplatDensityParameterValues(
        {
          radius: 2,
          neighborCount: 4,
          includeSelf: true,
          minimumAlpha: 0.25
        },
        6
      )
    )
  ).toEqual([2, 4, 0.25, 1]);
  expect(Array.from(getGPUSplatDensityParameterValues({radius: 1}, 1))).toEqual([
    1,
    1,
    Math.fround(1 / 255),
    0
  ]);
  expect(
    Array.from(
      getGPUSplatDensityParameterValues(
        {radius: 'neighbors', neighborCount: 2, includeSelf: true},
        6
      )
    )
  ).toEqual([0, 2, Math.fround(1 / 255), 1]);
  for (const radius of [0, 2 ** -76, 2 ** 64]) {
    expect(() => getGPUSplatDensityParameterValues({radius}, 6)).toThrow(
      /^gpu-splat-density radius must be positive with a finite nonzero float32 square/
    );
  }
  expect(() => getGPUSplatDensityParameterValues({radius: 1, minimumAlpha: 2}, 6)).toThrow(
    /^gpu-splat-density minimumAlpha must be a finite number in \[0, 1\]/
  );
  expect(() => getGPUSplatDensityParameterValues({radius: 1, neighborCount: 1.5}, 6)).toThrow(
    /^gpu-splat-density neighborCount must be an integer in \[1, 6\]/
  );
});

it('uses the producer radius binding and rejects an explicit query order at construction', () => {
  const {device, graph, props, view} = makeDensityFixture(2);
  try {
    expect(GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY).toBe(GPU_POINT_CLOUD_MAXIMUM_NEIGHBOR_CAPACITY);
    const searchParameters = view('float32', GPU_POINT_CLOUD_NEIGHBORHOODS_PARAMETER_LENGTH);
    const searchProps = {
      positions: props.scene.positions,
      radius: 1,
      parameters: searchParameters,
      output: props.neighbors
    };
    const queryRows = view('uint32', 2);
    const explicit = new GPUPointCloudNeighborhoods({...searchProps, queryRows}).outputNeighbors;
    expect(explicit.queryOrder).toEqual({kind: 'explicit', queryRows});
    expect(() => new GPUSplatDensity({...props, neighbors: explicit})).toThrow(
      /^gpu-splat-density neighbors\.queryRows is unsupported/
    );
    const neighbors = new GPUPointCloudNeighborhoods(searchProps).outputNeighbors;
    const density = new GPUSplatDensity({...props, parameters: undefined, neighbors});
    const nodes = density.getCommandNodes(graph);
    const resolveRadius = nodes.find(node => node.id === 'gpu-splat-density-resolve-radius');
    expect(resolveRadius).toBeDefined();
    expect(resolveRadius?.resources).toEqual(
      expect.arrayContaining([
        expect.objectContaining({buffer: searchParameters, usage: 'storage-read'})
      ])
    );
    expect(getParsedKernelSources(nodes).get(resolveRadius!.id)).toContain(
      'neighborhood[neighborhoodOffset + 0u]'
    );
    expect(density.estimatedCommandNodeCount).toBeGreaterThanOrEqual(nodes.length);
  } finally {
    device.destroy();
  }
});

it('requires producer lists to use the scene positions range', () => {
  const {device, graph, props, view} = makeDensityFixture(2);
  try {
    const positions = view('float32x3', 3);
    const neighborhood = new GPUPointCloudNeighborhoods({
      positions: graph.createDataView(positions.buffer, {format: 'float32x3', length: 2}),
      radius: 1,
      output: props.neighbors
    });
    const neighbors = neighborhood.outputNeighbors;
    expect(() => new GPUSplatDensity({...props, neighbors})).toThrow(
      /^gpu-splat-density neighbors\.positions must match .*scene\.positions/
    );
    const shifted = graph.createDataView(positions.buffer, {
      format: 'float32x3',
      length: 2,
      byteOffset: 12
    });
    expect(
      () => new GPUSplatDensity({...props, scene: {...props.scene, positions: shifted}, neighbors})
    ).toThrow(/^gpu-splat-density neighbors\.positions must match .*scene\.positions/);
    const sameRange = graph.createDataView(positions.buffer, {format: 'float32x3', length: 2});
    expect(sameRange).not.toBe(neighbors.positions);
    expect(
      () =>
        new GPUSplatDensity({...props, scene: {...props.scene, positions: sameRange}, neighbors})
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('keeps external density parameters for incomplete producer metadata', () => {
  const {device, graph, props, view} = makeDensityFixture(2);
  try {
    const radius = view('float32', GPU_POINT_CLOUD_NEIGHBORHOODS_PARAMETER_LENGTH);
    const neighbors = {...props.neighbors, radius, queryOrder: {kind: 'identity'} as const};
    const nodes = new GPUSplatDensity({...props, neighbors}).getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(nodes.some(node => node.id === 'gpu-splat-density-resolve-radius')).toBe(false);
    expect(sources.get('gpu-splat-density-walk')).toContain(
      'let radius = parameters[parametersOffset]'
    );
    const walk = nodes.find(node => node.id === 'gpu-splat-density-walk');
    expect(walk?.resources).toEqual(
      expect.arrayContaining([
        expect.objectContaining({buffer: props.parameters, usage: 'storage-read'})
      ])
    );
  } finally {
    device.destroy();
  }
});

it('snapshots nested ports and literal settings and audits both shader routes', async () => {
  const {device, graph, props, view} = makeDensityFixture();
  try {
    const literalProps = {
      ...props,
      id: 'literal-density',
      parameters: undefined,
      radius: 2.125,
      neighborCount: 4,
      neighbors: {...props.neighbors, squaredDistances: undefined},
      output: {...props.output, kthDistances: undefined, kthDensities: undefined}
    };
    const runtime = new GPUSplatDensity(props);
    const literal = new GPUSplatDensity(literalProps);
    const otherLiteral = new GPUSplatDensity({
      ...literalProps,
      id: 'other-literal-density',
      radius: 1
    });
    const originalCounts = props.neighbors.counts;
    const originalNeighborhoodStatus = props.neighbors.status;
    const originalRowStatus = props.output.rowStatus;
    const originalInvalidCount = props.output.status.invalidCount;
    const originalParameters = props.parameters;
    props.scene.positions = view('float32x3', 1);
    props.neighbors.capacity = 20;
    props.neighbors.counts = view('uint32', 1);
    props.neighbors.status = view('uint32', 1);
    props.output.rowStatus = view('uint32', 1);
    props.output.status.invalidCount = view('uint32', 2);
    props.parameters = view('float32', 7);
    literalProps.radius = 8.75;
    literalProps.neighbors.capacity = 30;
    const literalWalks = [];
    for (const contributor of [runtime, literal, otherLiteral]) {
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeGreaterThan(3);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const sources = getParsedKernelSources(nodes);
      expect(sources.configurations.length).toBeGreaterThanOrEqual(3);
      for (const {id, source, constants} of sources.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
      const walk = sources.get(`${contributor.id}-walk`);
      expect(walk).toContain('NEIGHBOR_CAPACITY = 6u');
      expect(walk).toContain('let radius = parameters[parametersOffset]');
      const resources = nodes.flatMap(
        node =>
          node.resources?.flatMap(resource => ('buffer' in resource ? [resource.buffer] : [])) ?? []
      );
      expect(resources).toContain(originalCounts);
      expect(resources).toContain(originalNeighborhoodStatus);
      expect(resources).toContain(originalRowStatus);
      expect(resources).toContain(originalInvalidCount);
      if (contributor === runtime) {
        expect(resources).toContain(originalParameters);
        expect(walk).toContain('squaredDistances[squaredDistancesOffset');
      } else {
        const upload = nodes.find(
          node => node.id === `${contributor.id}-initial-parameters-upload`
        );
        if (upload?.type !== 'copy') throw new Error(`No parameter upload for ${contributor.id}`);
        const createBuffer = vi.spyOn(device, 'createBuffer');
        const executable = upload.compile({device});
        try {
          expect(createBuffer).toHaveBeenCalledTimes(1);
          const bytes = await createBuffer.mock.results[0].value.readAsync();
          const words = new Float32Array(
            bytes.buffer,
            bytes.byteOffset,
            GPU_SPLAT_DENSITY_PARAMETER_LENGTH
          );
          expect(Array.from(words)).toEqual([
            contributor === literal ? 2.125 : 1,
            4,
            Math.fround(1 / 255),
            0
          ]);
        } finally {
          executable.destroy?.();
          createBuffer.mockRestore();
        }
        expect(walk).not.toContain('squaredDistances');
        literalWalks.push(walk);
      }
    }
    expect(literalWalks[0], 'literal settings produce the same walk source').toEqual(
      literalWalks[1]
    );
  } finally {
    device.destroy();
  }
});

it('declares only scalar clears for a zero-row scene with inactive end-of-buffer views', () => {
  const {device, graph, props, view} = makeDensityFixture(0);
  try {
    const storage = view('float32', 1);
    const opacities = graph.createDataView(storage.buffer, {
      format: 'float32',
      length: 0,
      byteOffset: 4
    });
    const contributor = new GPUSplatDensity({...props, scene: {...props.scene, opacities}});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toEqual([
      'gpu-splat-density-clear-candidateOverflow',
      'gpu-splat-density-clear-invalidCount'
    ]);
    const foreignGraph = new GPUCommandGraph(device);
    const foreignOpacities = createTransientView(foreignGraph, 'foreign-opacities', 'float32', 0);
    const foreign = new GPUSplatDensity({
      ...props,
      scene: {...props.scene, opacities: foreignOpacities}
    });
    expect(() => foreign.getCommandNodes(graph)).toThrow(/views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it('checks squared-distance binding ranges only when a kth output is requested', () => {
  const {device, graph, props} = makeDensityFixture(1);
  try {
    const byteLength = props.neighbors.capacity * 4;
    const handle = graph.createTransientBuffer({
      id: 'inactive-distances',
      byteLength,
      usage: Buffer.COPY_DST
    });
    const squaredDistances = graph.createDataView(handle, {
      format: 'float32',
      length: props.neighbors.capacity
    });
    const neighbors = {...props.neighbors, squaredDistances};
    const withoutKth = new GPUSplatDensity({
      ...props,
      neighbors,
      output: {...props.output, kthDistances: undefined, kthDensities: undefined}
    });
    expect(() => withoutKth.getCommandNodes(graph)).not.toThrow();
    const withKth = new GPUSplatDensity({...props, neighbors});
    expect(() => withKth.getCommandNodes(graph)).toThrow(/neighbors\.squaredDistances.*STORAGE/);
  } finally {
    device.destroy();
  }
});
