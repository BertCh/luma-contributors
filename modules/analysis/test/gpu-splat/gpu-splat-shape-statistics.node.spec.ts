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
import {
  GPUSplatShapeStatistics,
  GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS,
  GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH,
  getGPUSplatShapeStatisticsParameterValues,
  type GPUSplatShapeStatisticsProps
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeShapeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `shape-fixture-${serial++}`, format, length);
  const props = {
    scene: {
      positions: view('float32x3', 257),
      scales: view('float32x3', 257),
      rotations: view('float32x4', 257),
      opacities: view('float32', 257),
      mask: view('uint32', 257)
    },
    output: {
      normals: view('float32x3', 257),
      sortedScales: view('float32x3', 257),
      shapes: view('float32x3', 257),
      measures: view('float32x3', 257),
      rowStatus: view('uint32', 257),
      status: {flaggedCount: view('uint32', 1), invalidCount: view('uint32', 1)}
    },
    parameters: view('float32', GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH)
  };
  return {device, graph, view, props};
}

it('validates row and status layouts, spatial context, and aliased inputs and outputs', () => {
  const {device, view, props} = makeShapeFixture();
  try {
    function reject(changes: Partial<GPUSplatShapeStatisticsProps>, message: RegExp) {
      expect(() => new GPUSplatShapeStatistics({...props, ...changes})).toThrow(message);
    }
    reject(
      {
        scene: {
          ...props.scene,
          positions: view('float32x3', GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS + 1)
        }
      },
      /^gpu-splat-shape-statistics scene\.positions\.length must be an integer in \[0, 8388608\]/
    );
    reject(
      {scene: {...props.scene, scales: view('float32x3', 256)}},
      /^gpu-splat-shape-statistics scene\.scales.*257/
    );
    reject(
      {
        output: {
          ...props.output,
          normals: view('uint32', 257) as unknown as GraphDataView<'float32x3'>
        }
      },
      /^gpu-splat-shape-statistics output\.normals.*float32x3/
    );
    reject(
      {output: {...props.output, rowStatus: view('uint32', 256)}},
      /^gpu-splat-shape-statistics output\.rowStatus.*257/
    );
    reject(
      {parameters: view('float32', GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH + 1)},
      /^gpu-splat-shape-statistics parameters.*8/
    );
    reject(
      {output: {...props.output, status: {flaggedCount: view('uint32', 2)}}},
      /^gpu-splat-shape-statistics output\.status\.flaggedCount.*1/
    );
    const status = {flaggedCount: props.output.status.flaggedCount, overflow: view('uint32', 1)};
    reject(
      {output: {...props.output, status}},
      /^gpu-splat-shape-statistics output\.status\.overflow.*accepted fields are flaggedCount, invalidCount/
    );
    class SummaryWithCertificate {
      get flaggedCount() {
        return props.output.status.flaggedCount;
      }
      get complete() {
        return props.output.status.invalidCount;
      }
    }
    reject(
      {output: {...props.output, status: new SummaryWithCertificate()}},
      /^gpu-splat-shape-statistics output\.status\.complete.*accepted fields are flaggedCount, invalidCount/
    );
    const statusWithOldCount = Object.defineProperty({...props.output.status}, 'count', {
      value: props.output.status.flaggedCount
    });
    reject(
      {output: {...props.output, status: statusWithOldCount}},
      /^gpu-splat-shape-statistics output\.status\.count is unsupported/
    );
    reject(
      {output: {...props.output, normals: props.scene.scales}},
      /^gpu-splat-shape-statistics.*output\.normals conflicts with scene\.scales/
    );
    reject(
      {output: {...props.output, shapes: props.output.normals}},
      /^gpu-splat-shape-statistics.*output\.normals.*output\.shapes.*overlap/
    );
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^gpu-splat-shape-statistics.*longitude-latitude/
    );
    reject(
      {parameters: undefined, orientation: 'viewpoint'},
      /^gpu-splat-shape-statistics viewpoint must have three coordinates/
    );
  } finally {
    device.destroy();
  }
});

it('checks ownership and format for inactive ports without requiring storage usage', () => {
  const {device, graph, view} = makeShapeFixture();
  try {
    const inactive = graph.createTransientBuffer({
      id: 'inactive-shape-buffer',
      byteLength: 32,
      usage: Buffer.COPY_SRC
    });
    const positions = graph.createDataView(inactive, {format: 'float32x3', length: 0});
    const scene = {
      positions,
      scales: view('float32x3', 0),
      rotations: view('float32x4', 0),
      opacities: view('float32', 0)
    };
    const inactiveOutput = graph.createTransientBuffer({
      id: 'inactive-shape-output',
      byteLength: 4,
      usage: Buffer.COPY_SRC
    });
    const props = {
      scene,
      parameters: graph.createDataView(inactive, {format: 'float32', length: 8}),
      output: {
        rowStatus: graph.createDataView(inactiveOutput, {format: 'uint32', length: 0}),
        status: {flaggedCount: view('uint32', 1)}
      }
    };
    expect(new GPUSplatShapeStatistics(props).getCommandNodes(graph).map(node => node.id)).toEqual([
      'gpu-splat-shape-statistics-clear-flaggedCount'
    ]);
    expect(
      () =>
        new GPUSplatShapeStatistics({
          ...props,
          scene: {
            ...scene,
            positions: props.output.rowStatus as unknown as GraphDataView<'float32x3'>
          }
        })
    ).toThrow(/scene\.positions.*float32x3/);
    const otherGraph = new GPUCommandGraph(device);
    const foreignPositions = createTransientView(otherGraph, 'foreign-positions', 'float32x3', 0);
    const foreign = new GPUSplatShapeStatistics({
      ...props,
      scene: {...scene, positions: foreignPositions}
    });
    expect(() => foreign.getCommandNodes(graph)).toThrow(
      /^gpu-splat-shape-statistics views must belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});

it('accepts adjacent status words in separate dispatches and still rejects aliased words', () => {
  const {device, graph, props, view} = makeShapeFixture();
  try {
    const backing = view('uint32', 2);
    const flaggedCount = graph.createDataView(backing.buffer, {format: 'uint32', length: 1});
    const invalidCount = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const contributor = new GPUSplatShapeStatistics({
      ...props,
      output: {...props.output, status: {flaggedCount, invalidCount}}
    });
    const nodeIds = contributor.getCommandNodes(graph).map(node => node.id);
    expect(nodeIds).toContain('gpu-splat-shape-statistics-flaggedCount-finalize');
    expect(nodeIds).toContain('gpu-splat-shape-statistics-invalidCount-finalize');
    expect(
      () =>
        new GPUSplatShapeStatistics({
          ...props,
          output: {...props.output, status: {flaggedCount, invalidCount: flaggedCount}}
        })
    ).toThrow(
      /^gpu-splat-shape-statistics.*status\.flaggedCount.*status\.invalidCount.*logical.*overlap/
    );
  } finally {
    device.destroy();
  }
});

it('packs the runtime layout and rejects thresholds above their ranges', () => {
  expect(
    Array.from(
      getGPUSplatShapeStatisticsParameterValues({
        needleThreshold: 0.25,
        oversizedThreshold: 12,
        nearTransparentThreshold: 0.125,
        ambiguousNormalThreshold: 0.5,
        orientation: 'viewpoint',
        viewpoint: [1, 2, 3]
      })
    )
  ).toEqual([0.25, 12, 0.125, 0.5, 1, 1, 2, 3]);
  for (const parameter of [
    'needleThreshold',
    'nearTransparentThreshold',
    'ambiguousNormalThreshold'
  ] as const) {
    expect(() => getGPUSplatShapeStatisticsParameterValues({[parameter]: 2})).toThrow(
      `gpu-splat-shape-statistics ${parameter} must be a finite number in [0, 1]`
    );
  }
  expect(() => getGPUSplatShapeStatisticsParameterValues({oversizedThreshold: 4e38})).toThrow(
    /^gpu-splat-shape-statistics oversizedThreshold must be a finite number in \[0,/
  );
  expect(() => getGPUSplatShapeStatisticsParameterValues({viewpoint: [0, Infinity, 0]})).toThrow(
    /^gpu-splat-shape-statistics viewpoint\[1\] must be a finite number/
  );
});

it('snapshots nested ports and literal orientation and audits the declared GPU nodes', async () => {
  const {device, graph, props, view} = makeShapeFixture();
  try {
    const viewpoint: [number, number, number] = [4, 19.125, -20];
    const literalProps = {
      ...props,
      parameters: undefined,
      orientation: 'viewpoint' as const,
      viewpoint
    };
    const originalPositions = props.scene.positions;
    const originalStatus = props.output.rowStatus;
    const originalFlaggedCount = props.output.status.flaggedCount;
    const literal = new GPUSplatShapeStatistics({...literalProps, needleThreshold: 0.1});
    const alternative = new GPUSplatShapeStatistics({
      ...literalProps,
      id: 'test-shape-alternative',
      needleThreshold: 0.2
    });
    const runtime = new GPUSplatShapeStatistics({...props, id: 'test-shape-runtime'});
    props.scene.positions = view('float32x3', 1);
    props.output.rowStatus = view('uint32', 1);
    props.output.status.flaggedCount = view('uint32', 2);
    viewpoint[1] = 99.5;
    const rowPipelines = [];
    const uploadedValues = [];
    for (const contributor of [literal, alternative, runtime]) {
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeGreaterThan(4);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const sources = getParsedKernelSources(nodes);
      expect(sources.configurations.length).toBeGreaterThan(0);
      for (const {id, source, constants} of sources.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
      rowPipelines.push(
        ['classify', 'normals'].map(
          suffix => sources.getConfigurations(`${contributor.id}-${suffix}`)[0].configurationKey
        )
      );
      if (contributor !== runtime) {
        const upload = nodes[0];
        if (upload.type !== 'copy') throw new Error('Expected a graph-owned parameter upload');
        const executable = upload.compile({device});
        const destination = device.createBuffer({byteLength: 32});
        const copyBufferToBuffer = vi.fn<(options: {sourceBuffer: Buffer}) => void>();
        try {
          executable.encode({
            commandEncoder: {copyBufferToBuffer},
            getBuffer: () => destination
          } as unknown as Parameters<typeof executable.encode>[0]);
          expect(copyBufferToBuffer).toHaveBeenCalledExactlyOnceWith(
            expect.objectContaining({
              sourceOffset: 0,
              destinationOffset: 0,
              size: 32
            })
          );
          const bytes = await copyBufferToBuffer.mock.calls[0][0].sourceBuffer.readAsync();
          uploadedValues.push(Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, 8)));
        } finally {
          executable.destroy?.();
          destination.destroy();
        }
      } else {
        expect(nodes.some(node => node.type === 'copy')).toBe(false);
      }
      const resources = JSON.stringify(
        nodes.flatMap(node =>
          (node.resources ?? []).flatMap(resource =>
            'buffer' in resource && resource.buffer
              ? ['id' in resource.buffer ? resource.buffer.id : resource.buffer.buffer.id]
              : []
          )
        )
      );
      for (const output of [originalPositions, originalStatus, originalFlaggedCount]) {
        expect(resources).toContain(`"${output.buffer.id}"`);
      }
      expect(resources).not.toContain(`"${props.scene.positions.buffer.id}"`);
      expect(resources).not.toContain(`"${props.output.rowStatus.buffer.id}"`);
      expect(resources).not.toContain(`"${props.output.status.flaggedCount.buffer.id}"`);
    }
    expect(rowPipelines).toEqual([rowPipelines[0], rowPipelines[0], rowPipelines[0]]);
    expect(uploadedValues).toEqual(
      [0.1, 0.2].map(needleThreshold =>
        Array.from(
          getGPUSplatShapeStatisticsParameterValues({
            needleThreshold,
            orientation: 'viewpoint',
            viewpoint: [4, 19.125, -20]
          })
        )
      )
    );
  } finally {
    device.destroy();
  }
});

it('declares only the classification pass for a nonempty flags-only request', () => {
  const {device, graph, props} = makeShapeFixture();
  try {
    const contributor = new GPUSplatShapeStatistics({
      ...props,
      output: {rowStatus: props.output.rowStatus}
    });
    expect(contributor.estimatedCommandNodeCount).toBe(1);
    expect(contributor.getCommandNodes(graph).map(node => node.id)).toEqual([
      'gpu-splat-shape-statistics-classify'
    ]);
  } finally {
    device.destroy();
  }
});
