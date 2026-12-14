// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUSplatOverlap,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  GPU_SPLAT_OVERLAP_MAXIMUM_ROWS,
  getGPUSplatOverlapParameterValues,
  type GPUSplatOverlapProps
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it, vi} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeOverlapFixture(rowCount = 257, capacity = 3) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `overlap-fixture-${serial++}`, format, length);
  const props = {
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount),
      mask: view('uint32', rowCount)
    },
    neighbors: {
      indices: view('uint32', rowCount * capacity),
      counts: view('uint32', rowCount),
      squaredDistances: view('float32', rowCount * capacity),
      status: view('uint32', rowCount),
      capacity
    },
    output: {
      overlaps: view('float32', rowCount * capacity),
      maximumOverlaps: view('float32', rowCount),
      maximumOverlapRows: view('uint32', rowCount),
      overlapSums: view('float32', rowCount),
      overlapCounts: view('uint32', rowCount),
      rowStatus: view('uint32', rowCount),
      status: {candidateOverflow: view('uint32', 1), invalidCount: view('uint32', 1)}
    }
  };
  return {device, graph, view, props};
}

it('rejects limits, malformed layouts, and aliased inputs or outputs', () => {
  const {device, graph, view, props} = makeOverlapFixture();
  try {
    function reject(changes: Partial<GPUSplatOverlapProps>, message: RegExp) {
      expect(() => new GPUSplatOverlap({...props, ...changes})).toThrow(message);
    }
    const aboveRows = GPU_SPLAT_OVERLAP_MAXIMUM_ROWS + 1;
    reject(
      {
        scene: {
          positions: view('float32x3', aboveRows),
          scales: view('float32x3', aboveRows),
          rotations: view('float32x4', aboveRows),
          opacities: view('float32', aboveRows)
        }
      },
      /^gpu-splat-overlap scene\.positions\.length.*524288/
    );
    reject(
      {neighbors: {...props.neighbors, capacity: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1}},
      /^gpu-splat-overlap neighbors\.capacity.*64/
    );
    reject(
      {neighbors: {...props.neighbors, indices: view('uint32', 770)}},
      /^gpu-splat-overlap neighbors\.indices.*771/
    );
    reject(
      {neighbors: {...props.neighbors, status: view('uint32', 256)}},
      /^gpu-splat-overlap neighbors\.status.*257/
    );
    reject(
      {
        neighbors: {
          ...props.neighbors,
          status: view('float32', 257) as unknown as GraphDataView<'uint32'>
        }
      },
      /^gpu-splat-overlap neighbors\.status.*uint32/
    );
    reject(
      {scene: {...props.scene, scales: view('float32x3', 256)}},
      /^gpu-splat-overlap scene\.scales.*257/
    );
    reject(
      {
        output: {
          ...props.output,
          overlaps: view('uint32', 771) as unknown as GraphDataView<'float32'>
        }
      },
      /^gpu-splat-overlap output\.overlaps.*float32/
    );
    reject(
      {output: {...props.output, overlapCounts: view('uint32', 256)}},
      /^gpu-splat-overlap output\.overlapCounts.*257/
    );
    reject(
      {
        output: {
          ...props.output,
          status: {...props.output.status, invalidCount: view('uint32', 2)}
        }
      },
      /^gpu-splat-overlap output\.status\.invalidCount.*1/
    );
    const complete = view('uint32', 1);
    const readComplete = vi.fn(() => complete);
    const inherited = Object.assign(
      Object.create(Object.defineProperty({}, 'complete', {get: readComplete})),
      props.output.status
    ) as GPUSplatOverlapProps['output']['status'];
    const hidden = Object.defineProperty({...props.output.status}, 'complete', {value: complete});
    for (const status of [{...props.output.status, complete}, inherited, hidden]) {
      reject(
        {output: {...props.output, status}},
        /^gpu-splat-overlap output\.status\.complete.*unsupported/
      );
    }
    expect(readComplete).not.toHaveBeenCalled();
    reject(
      {output: {...props.output, maximumOverlapRows: props.neighbors.counts}},
      /^gpu-splat-overlap.*output\.maximumOverlapRows conflicts with neighbors\.counts/
    );
    reject(
      {output: {...props.output, rowStatus: props.neighbors.status}},
      /^gpu-splat-overlap.*output\.rowStatus conflicts with neighbors\.status/
    );
    reject(
      {output: {...props.output, overlapCounts: props.output.rowStatus}},
      /^gpu-splat-overlap.*output\.overlapCounts.*output\.rowStatus.*overlap/
    );
    const packed = view('float32', 1024 + 257);
    const overlaps = graph.createDataView(packed.buffer, {format: 'float32', length: 771});
    const maximumOverlaps = graph.createDataView(packed.buffer, {
      format: 'float32',
      length: 257,
      byteOffset: 1024 * 4
    });
    reject(
      {output: {...props.output, overlaps, maximumOverlaps}},
      /^gpu-splat-overlap.*output\.maximumOverlaps conflicts with output\.overlaps/
    );
    const coBound = view('float32', 514);
    reject(
      {
        output: {
          ...props.output,
          maximumOverlaps: graph.createDataView(coBound.buffer, {format: 'float32', length: 257}),
          overlapSums: graph.createDataView(coBound.buffer, {
            format: 'float32',
            length: 257,
            byteOffset: 257 * 4
          })
        }
      },
      /^gpu-splat-overlap.*maximumOverlaps.*overlapSums.*aligned binding/
    );
    reject({parameters: view('float32', 2)}, /^gpu-splat-overlap parameters.*1/);
    reject({minimumOverlap: 1.01}, /^gpu-splat-overlap minimumOverlap.*\[0, 1\]/);
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^gpu-splat-overlap.*longitude-latitude/
    );
  } finally {
    device.destroy();
  }
});

it('packs the float32 threshold and accepts both inclusive endpoints', () => {
  expect(Array.from(getGPUSplatOverlapParameterValues())).toEqual([0.5]);
  for (const minimumOverlap of [0, 0.1234, 1]) {
    expect(Array.from(getGPUSplatOverlapParameterValues({minimumOverlap}))).toEqual([
      Math.fround(minimumOverlap)
    ]);
  }
  for (const minimumOverlap of [NaN, Infinity, -0.01, 1.01]) {
    expect(() => getGPUSplatOverlapParameterValues({minimumOverlap})).toThrow(
      /^gpu-splat-overlap minimumOverlap.*\[0, 1\]/
    );
  }
});

it('snapshots bindings and settings and audits runtime and literal kernels', () => {
  const {device, graph, props, view} = makeOverlapFixture();
  try {
    const settings: GPUSplatOverlapProps = {...props, minimumOverlap: 0.25, weightedBy: 'opacity'};
    const literal = new GPUSplatOverlap(settings);
    const runtime = new GPUSplatOverlap({
      ...settings,
      id: 'test-overlap-runtime',
      parameters: view('float32', 1),
      weightedBy: 'none'
    });
    const original = {
      positions: props.scene.positions,
      indices: props.neighbors.indices,
      neighborStatus: props.neighbors.status,
      overlaps: props.output.overlaps,
      overflow: props.output.status.candidateOverflow
    };
    props.scene.positions = view('float32x3', 1);
    props.neighbors.capacity = 1;
    props.neighbors.indices = view('uint32', 1);
    props.neighbors.status = view('uint32', 1);
    props.output.overlaps = view('float32', 1);
    props.output.status.candidateOverflow = view('uint32', 2);
    settings.minimumOverlap = 0.75;
    settings.weightedBy = 'none';
    for (const contributor of [literal, runtime]) {
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeGreaterThan(4);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const sources = getParsedKernelSources(nodes);
      for (const {id, source, constants} of sources.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
      const pairSource = sources.get(`${contributor.id}-pairs`);
      expect(pairSource).toContain('NEIGHBOR_CAPACITY: u32 = 3u');
      expect(pairSource?.includes('overlap *=')).toBe(contributor === literal);
      expect(sources.get(`${contributor.id}-classify`)).toContain(
        'producerFlags = neighborStatus[neighborStatusOffset + index]'
      );
      const thresholdSource = sources.get(`${contributor.id}-threshold-and-flags`);
      expect(thresholdSource).toContain('minimumOverlap = parameters[parametersOffset]');
      expect(nodes.some(node => node.id === `${contributor.id}-parameters-upload`)).toBe(
        contributor === literal
      );
      const resources = nodes.flatMap(node =>
        (node.resources ?? []).flatMap(resource =>
          'buffer' in resource && resource.buffer
            ? ['id' in resource.buffer ? resource.buffer.id : resource.buffer.buffer.id]
            : []
        )
      );
      for (const binding of Object.values(original)) {
        expect(resources).toContain(binding.buffer.id);
      }
      for (const binding of [
        props.scene.positions,
        props.neighbors.indices,
        props.neighbors.status,
        props.output.overlaps,
        props.output.status.candidateOverflow
      ]) {
        expect(resources).not.toContain(binding.buffer.id);
      }
    }
  } finally {
    device.destroy();
  }
});

it('uses identical threshold WGSL and pipeline constants for .1, .2 and a caller-owned view', () => {
  const {device, graph, props, view} = makeOverlapFixture();
  try {
    const settings = [
      {id: 'threshold-one', minimumOverlap: 0.1},
      {id: 'threshold-two', minimumOverlap: 0.2},
      {id: 'threshold-runtime', parameters: view('float32', 1)}
    ];
    const configurations = settings.map(settings => {
      const contributor = new GPUSplatOverlap({...props, ...settings});
      const nodes = contributor.getCommandNodes(graph);
      const threshold = getParsedKernelSources(nodes).getConfigurations(
        `${settings.id}-threshold-and-flags`
      )[0];
      return {source: threshold.source, constants: threshold.constants};
    });
    expect(configurations[0]).toEqual(configurations[1]);
    expect(configurations[0]).toEqual(configurations[2]);
  } finally {
    device.destroy();
  }
});

it('checks inactive view ownership without checking its storage binding range', () => {
  const {device, graph, props} = makeOverlapFixture(0);
  const foreign = makeOverlapFixture(0);
  try {
    expect(() =>
      new GPUSplatOverlap({
        ...props,
        scene: {...props.scene, mask: foreign.props.scene.mask}
      }).getCommandNodes(graph)
    ).toThrow(/^gpu-splat-overlap views must belong to the target graph/);

    const buffer = graph.createTransientBuffer({
      id: 'inactive-non-storage-distance',
      byteLength: 4,
      usage: Buffer.COPY_DST
    });
    const inactive = graph.createDataView(buffer, {format: 'float32', length: 0});
    expect(() =>
      new GPUSplatOverlap({
        ...props,
        neighbors: {...props.neighbors, squaredDistances: inactive}
      }).getCommandNodes(graph)
    ).not.toThrow();
  } finally {
    foreign.device.destroy();
    device.destroy();
  }
});

it('accepts separate scalar writers using adjacent words of one storage buffer', () => {
  for (const rowCount of [0, 257]) {
    const {device, graph, props, view} = makeOverlapFixture(rowCount);
    try {
      const {buffer} = view('uint32', 2);
      const candidateOverflow = graph.createDataView(buffer, {format: 'uint32', length: 1});
      const invalidCount = graph.createDataView(buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: 4
      });
      const input = {
        ...props,
        output: {...props.output, status: {candidateOverflow, invalidCount}}
      };
      expect(() => new GPUSplatOverlap(input).getCommandNodes(graph)).not.toThrow();
      expect(
        () =>
          new GPUSplatOverlap({
            ...input,
            output: {
              ...input.output,
              status: {
                candidateOverflow,
                invalidCount: candidateOverflow
              }
            }
          })
      ).toThrow(/^gpu-splat-overlap.*candidateOverflow.*invalidCount.*logical byte ranges/);
    } finally {
      device.destroy();
    }
  }
});

it('declares only the scalar clears for an empty scene', () => {
  const {device, graph, props} = makeOverlapFixture(0);
  try {
    const contributor = new GPUSplatOverlap(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      'gpu-splat-overlap-empty-0',
      'gpu-splat-overlap-empty-1'
    ]);
    expect(contributor.estimatedCommandNodeCount).toBe(nodes.length);
  } finally {
    device.destroy();
  }
});
