// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatOutlierDetection,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS,
  GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH,
  getGPUSplatOutlierDetectionParameterValues,
  getGPUSplatOutlierOverlapParameterValues,
  type GPUSplatOutlierDetectionProps
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeFixture(rows = 257) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `outlier-fixture-${serial++}`, format, length);
  const capacity = 8;
  const props = {
    scene: {
      positions: view('float32x3', rows),
      scales: view('float32x3', rows),
      rotations: view('float32x4', rows),
      opacities: view('float32', rows),
      mask: view('uint32', rows)
    },
    neighbors: {
      capacity,
      counts: view('uint32', rows),
      indices: view('uint32', rows * capacity),
      squaredDistances: view('float32', rows * capacity),
      status: view('uint32', rows)
    },
    criteria: {
      isolated: true,
      sparse: true,
      unsupported: true,
      oversized: true,
      faint: true,
      needle: true,
      noOverlap: true
    },
    maximumOverlaps: view('float32', rows),
    parameters: view('float32', GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH),
    output: {
      reasons: view('uint32', rows),
      mask: view('uint32', rows),
      scores: view('float32', rows),
      rowStatus: view('uint32', rows),
      status: {
        flaggedCount: view('uint32', 1),
        invalidCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1)
      }
    }
  };
  return {device, graph, view, props};
}

function auditContributor(contributor: GPUSplatOutlierDetection, graph: GPUCommandGraph) {
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.configurations.length).toBeGreaterThan(0);
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  return {nodes, sources};
}

it('refuses out-of-range shapes, incompatible views and aliased buffers at construction', () => {
  const {device, view, props} = makeFixture();
  try {
    function reject(changes: Partial<GPUSplatOutlierDetectionProps>, message: RegExp) {
      expect(() => new GPUSplatOutlierDetection({...props, ...changes})).toThrow(message);
    }
    const tooManyRows = GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS + 1;
    reject(
      {
        scene: {
          positions: view('float32x3', tooManyRows),
          scales: view('float32x3', tooManyRows),
          rotations: view('float32x4', tooManyRows),
          opacities: view('float32', tooManyRows)
        }
      },
      /^gpu-splat-outlier-detection scene\.positions\.length.*524288/
    );
    reject(
      {neighbors: {...props.neighbors, capacity: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1}},
      /^gpu-splat-outlier-detection neighbors\.capacity.*64/
    );
    reject(
      {neighbors: {...props.neighbors, squaredDistances: undefined}},
      /^gpu-splat-outlier-detection neighbors\.squaredDistances must be given/
    );
    reject(
      {neighbors: {...props.neighbors, indices: view('uint32', 2055)}},
      /^gpu-splat-outlier-detection neighbors\.indices.*2056/
    );
    reject(
      {parameters: view('float32', GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH + 1)},
      /^gpu-splat-outlier-detection parameters.*8/
    );
    reject(
      {fieldDensities: view('float32', 256)},
      /^gpu-splat-outlier-detection fieldDensities.*257/
    );
    reject(
      {neighbors: {...props.neighbors, status: view('uint32', 256)}},
      /^gpu-splat-outlier-detection neighbors\.status.*257/
    );
    reject(
      {maximumOverlaps: undefined},
      /^gpu-splat-outlier-detection maximumOverlaps must be given/
    );
    reject(
      {overlapParameters: view('float32', 2)},
      /^gpu-splat-outlier-detection overlapParameters.*1/
    );
    reject({minimumOverlap: 2}, /^gpu-splat-outlier-detection minimumOverlap.*\[0, 1\]/);
    reject(
      {neighbors: {...props.neighbors, status: props.output.rowStatus}},
      /^gpu-splat-outlier-detection.*output\.rowStatus conflicts with neighbors\.status/
    );
    reject(
      {
        output: {
          ...props.output,
          reasons: view('float32', 257) as unknown as GraphDataView<'uint32'>
        }
      },
      /^gpu-splat-outlier-detection output\.reasons.*uint32/
    );
    reject(
      {output: {...props.output, rowStatus: view('uint32', 1)}},
      /^gpu-splat-outlier-detection output\.rowStatus.*257/
    );
    reject(
      {
        output: {...props.output, status: {...props.output.status, flaggedCount: view('uint32', 2)}}
      },
      /^gpu-splat-outlier-detection output\.status\.flaggedCount.*1/
    );
    const unexpectedStatus = {...props.output.status, overflow: view('uint32', 1)};
    reject(
      {output: {...props.output, status: unexpectedStatus}},
      /^gpu-splat-outlier-detection output\.status\.overflow.*unsupported/
    );
    const complete = vi.fn(() => view('uint32', 1));
    const inherited = Object.setPrototypeOf(
      {...props.output.status},
      Object.defineProperty({}, 'complete', {get: complete})
    );
    for (const status of [
      inherited,
      Object.defineProperty({...props.output.status}, 'complete', {value: view('uint32', 1)})
    ]) {
      reject(
        {output: {...props.output, status}},
        /^gpu-splat-outlier-detection output\.status\.complete is unsupported/
      );
    }
    expect(complete).not.toHaveBeenCalled();
    reject(
      {density: {fieldDensities: view('float32', 257), rowStatus: view('uint32', 256)}},
      /^gpu-splat-outlier-detection density\.rowStatus.*257/
    );
    const queryMap = {...props.neighbors, queryRows: view('uint32', 257)};
    reject(
      {neighbors: queryMap},
      /^gpu-splat-outlier-detection neighbors\.queryRows is unsupported/
    );
    reject(
      {output: {...props.output, scores: props.scene.opacities}},
      /^gpu-splat-outlier-detection.*output\.scores conflicts with scene\.opacities/
    );
    reject(
      {output: {...props.output, mask: props.output.reasons}},
      /^gpu-splat-outlier-detection.*output\.mask conflicts with output\.reasons/
    );
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^gpu-splat-outlier-detection.*longitude-latitude/
    );
  } finally {
    device.destroy();
  }
});

it('rejects producer lists from a different source scene', () => {
  const {device, props, view} = makeFixture(2);
  try {
    const neighbors = new GPUPointCloudNeighborhoods({
      positions: view('float32x3', 2),
      radius: 1,
      output: props.neighbors
    }).outputNeighbors;
    expect(() => new GPUSplatOutlierDetection({...props, neighbors})).toThrow(
      /^gpu-splat-outlier-detection neighbors\.positions must match .*scene\.positions/
    );
  } finally {
    device.destroy();
  }
});

it('packs the exact layout and checks the domains of parameters before upload', () => {
  expect(
    Array.from(
      getGPUSplatOutlierDetectionParameterValues({
        minimumNeighbors: 11,
        neighborCount: 5,
        multiplier: 3,
        minimumFieldDensity: 0.25,
        maximumScale: 12,
        scaleMultiplier: 8,
        minimumOpacity: 0.125,
        minimumAxisRatio: 0.5
      })
    )
  ).toEqual([11, 5, 3, 0.25, 12, 8, 0.125, 0.5]);
  expect(() =>
    getGPUSplatOutlierDetectionParameterValues({
      neighborCount: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1
    })
  ).toThrow(/^gpu-splat-outlier-detection neighborCount.*64/);
  expect(() =>
    getGPUSplatOutlierDetectionParameterValues({
      minimumNeighbors: GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS + 1
    })
  ).toThrow(/^gpu-splat-outlier-detection minimumNeighbors.*524288/);
  expect(() => getGPUSplatOutlierDetectionParameterValues({minimumOpacity: 1.1})).toThrow(
    /^gpu-splat-outlier-detection minimumOpacity.*\[0, 1\]/
  );
  expect(() => getGPUSplatOutlierDetectionParameterValues({minimumAxisRatio: -0.1})).toThrow(
    /^gpu-splat-outlier-detection minimumAxisRatio.*\[0, 1\]/
  );
  expect(() => getGPUSplatOutlierDetectionParameterValues({maximumScale: Infinity})).toThrow(
    /^gpu-splat-outlier-detection maximumScale.*finite number/
  );
});

it('snapshots nested ports, literal parameters and all compile-time criteria', () => {
  const {device, graph, view, props} = makeFixture();
  try {
    const literalProps = {...props, parameters: undefined, multiplier: 9.125};
    const originalCounts = props.neighbors.counts;
    const originalStatus = props.neighbors.status;
    const originalCount = props.output.status.flaggedCount;
    const literal = new GPUSplatOutlierDetection(literalProps);
    const runtime = new GPUSplatOutlierDetection({...props, id: 'outlier-runtime'});
    props.scene.positions = view('float32x3', 1);
    props.criteria.sparse = false;
    props.neighbors.capacity = 1;
    props.neighbors.counts = view('uint32', 1);
    props.neighbors.status = view('uint32', 1);
    props.output.status.flaggedCount = view('uint32', 1);
    literalProps.multiplier = 99.125;
    for (const contributor of [literal, runtime]) {
      const {nodes, sources} = auditContributor(contributor, graph);
      const nearby = sources.get(`${contributor.id}-neighbor-evidence`);
      expect(nearby).toContain('min(found, 8u)');
      const sparse = sources.get(`${contributor.id}-sparse-score`);
      expect(sparse).toContain('parametersOffset + 2u');
      expect(sparse).not.toContain('99.125');
      const resources = JSON.stringify(
        nodes.flatMap(node =>
          (node.resources ?? []).flatMap(resource =>
            'buffer' in resource && resource.buffer
              ? ['id' in resource.buffer ? resource.buffer.id : resource.buffer.buffer.id]
              : []
          )
        )
      );
      for (const original of [originalCounts, originalStatus, originalCount]) {
        expect(resources).toContain(`"${original.buffer.id}"`);
      }
    }
  } finally {
    device.destroy();
  }
});

it('uses identical shaders and distinct uploaded words for literal thresholds', async () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const configurationKeys = [];
    const uploaded = [];
    for (const minimumOpacity of [0.1, 0.2, undefined]) {
      const literal = minimumOpacity !== undefined;
      const contributor = new GPUSplatOutlierDetection({
        ...props,
        id: `outlier-threshold-${minimumOpacity}`,
        criteria: {faint: true, noOverlap: true},
        parameters: literal ? undefined : props.parameters,
        overlapParameters: literal ? undefined : view('float32', 1),
        minimumOpacity
      });
      const {nodes, sources} = auditContributor(contributor, graph);
      const sceneSource = sources.get(`${contributor.id}-scene-evidence`);
      expect(sceneSource).toContain('let opacityWord = bitcast<u32>(opacity) & 0x7fffffffu;');
      expect(sceneSource).toContain(
        'let minimumOpacityWord = bitcast<u32>(parameters[parametersOffset + 6u]) & 0x7fffffffu;'
      );
      expect(sceneSource).toContain('if (opacityWord < minimumOpacityWord)');
      configurationKeys.push(
        ['scene-evidence', 'overlap-evidence'].map(
          suffix => sources.getConfigurations(`${contributor.id}-${suffix}`)[0].configurationKey
        )
      );
      const uploads = nodes.filter(node => node.type === 'copy');
      expect(uploads).toHaveLength(literal ? 2 : 0);
      for (const upload of uploads) {
        if (upload.type !== 'copy') throw new Error('Expected a parameter upload');
        const executable = upload.compile({device});
        const destination = device.createBuffer({byteLength: 32});
        const copyBufferToBuffer = vi.fn<(options: {sourceBuffer: Buffer}) => void>();
        try {
          executable.encode({
            commandEncoder: {copyBufferToBuffer},
            getBuffer: () => destination
          } as unknown as Parameters<typeof executable.encode>[0]);
          const bytes = await copyBufferToBuffer.mock.calls[0][0].sourceBuffer.readAsync();
          uploaded.push(
            Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4))
          );
        } finally {
          executable.destroy?.();
          destination.destroy();
        }
      }
    }
    expect(configurationKeys).toEqual(Array(3).fill(configurationKeys[0]));
    expect(uploaded).toEqual([
      Array.from(getGPUSplatOutlierDetectionParameterValues({minimumOpacity: 0.1})),
      [Math.fround(0.01)],
      Array.from(getGPUSplatOutlierDetectionParameterValues({minimumOpacity: 0.2})),
      [Math.fround(0.01)]
    ]);
    expect(Array.from(getGPUSplatOutlierOverlapParameterValues())).toEqual([Math.fround(0.01)]);
  } finally {
    device.destroy();
  }
});

it('specializes disabled criteria and the supplied-field route out of the kernels', () => {
  const {device, graph, view, props} = makeFixture();
  try {
    const withoutSparse = new GPUSplatOutlierDetection({
      ...props,
      id: 'outlier-specialized',
      criteria: {unsupported: true, needle: true},
      fieldDensities: view('float32', props.scene.positions.length)
    });
    const withAll = new GPUSplatOutlierDetection({...props, id: 'outlier-all'});
    const [specialized, full] = [withoutSparse, withAll].map(contributor =>
      auditContributor(contributor, graph)
    );
    const source = [...specialized.sources.values()].join('\n');
    expect(source).toContain('minimumFieldDensity');
    expect(source).toContain('minimumAxisRatio');
    for (const name of [
      'minimumNeighbors',
      'multiplier',
      'nearestCount',
      'maximumScale',
      'scaleMultiplier',
      'minimumOpacity',
      'minimumOverlap',
      'maximumOverlaps',
      'squaredDistances',
      'surrounding-field',
      'sparse-score'
    ])
      expect(source).not.toContain(name);
    expect(specialized.nodes.length).toBeLessThan(full.nodes.length);
  } finally {
    device.destroy();
  }
});

it('declares only the three status resets for an empty scene', () => {
  const {device, graph, props} = makeFixture(0);
  try {
    const inactive = graph.createTransientBuffer({
      id: 'outlier-inactive',
      byteLength: 32,
      usage: Buffer.COPY_SRC
    });
    const input = {
      ...props,
      parameters: graph.createDataView(inactive, {format: 'float32', length: 8})
    };
    const contributor = new GPUSplatOutlierDetection(input);
    const {nodes, sources} = auditContributor(contributor, graph);
    expect(nodes.length).toBe(3);
    expect([...sources.keys()]).toEqual([
      `${contributor.id}-clear-flaggedCount`,
      `${contributor.id}-clear-invalidCount`,
      `${contributor.id}-clear-candidateOverflow`
    ]);
    const foreignGraph = new GPUCommandGraph(device);
    const parameters = createTransientView(foreignGraph, 'foreign-parameters', 'float32', 8);
    expect(() =>
      new GPUSplatOutlierDetection({...input, parameters}).getCommandNodes(graph)
    ).toThrow(/views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});
