// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  GPUSplatFrame,
  getGPUSplatFrameParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {
  createSplatFrameAuditProps,
  SPLAT_FRAME_CASES
} from '../analysis-core/kernel-audit/cases-splat-frame';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {SPLAT_FRAME_REJECTIONS} from '../analysis-core/kernel-audit/rejections-splat-frame';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';
import {GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT} from '../../src/splat-analysis/operations/splat-frame-nodes';

function makeTestFrame() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view: Parameters<typeof createSplatFrameAuditProps>[0]['view'] = (format, length) =>
    createTransientView(graph, `fixture-${nextView++}`, format as never, length) as never;
  const props = createSplatFrameAuditProps(
    {view},
    {rowCount: 17, pairCapacity: 300, width: 48, height: 47, tileSize: 8}
  );
  return {device, graph, view, props};
}

it('keeps the frame scan workload and accepts dependencies on its high-word clear', () => {
  const context = createKernelAuditContext('f');
  const {graph, device} = context;
  try {
    const props = createSplatFrameAuditProps(context, {
      rowCount: 257,
      width: 1,
      height: 1,
      tileSize: 1,
      pairCapacity: 0
    });
    const nodes = new GPUSplatFrame({...props, id: 'f'}).getCommandNodes(graph);
    expect(nodes.find(node => node.id === 'f-scan-saturate')?.workload).toMatchObject({
      maximumInvocationCount: 257,
      writeByteLength: 1032
    });
    const compile = () => ({encode() {}, destroy() {}});
    for (const node of nodes) graph.add(node.type === 'compute' ? {...node, compile} : node);
    graph.addComputePass({id: 'readout', dependsOn: ['f-scan-clear-high'], resources: [], compile});
    const compiled = graph.compile();
    try {
      const order = compiled.stats.nodeOrder;
      expect(order).toContain('f-scan-clear-high');
      expect(order.indexOf('f-scan-clear-high')).toBeLessThan(order.indexOf('readout'));
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('keeps the wide frame scan within the node budget at zero output capacity', () => {
  const namespace = 'frame-scan-proof';
  for (const [rowCount, width, height, expectedScanNodes] of [
    [65_537, 1, 1, 13],
    [65_537, 255, 257, 13], // 65,537 * 65,535 = 0xffffffff
    [65_536, 256, 256, 9], // 65,536 * 65,536 = 2^32
    [65_537, 256, 256, 13],
    [GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT, 1, 1, 13]
  ]) {
    const context = createKernelAuditContext(namespace);
    const {graph, device} = context;
    try {
      const props = createSplatFrameAuditProps(context, {
        rowCount,
        width,
        height,
        tileSize: 1,
        pairCapacity: 0
      });
      createTransientView(graph, `${namespace}-scan-level-0-block-sums`, 'uint32', 1);
      const frame = new GPUSplatFrame({...props, id: namespace});
      const nodes = frame.getCommandNodes(graph);
      const nodeIds = nodes.map(node => node.id);
      expect(nodeIds).toContain(`${namespace}-scan-saturate`);
      expect(nodeIds).toContain(`${namespace}-scan-clear-high`);
      expect(nodeIds.filter(id => id.startsWith(`${namespace}-scan-`))).toHaveLength(
        expectedScanNodes
      );
      expect(nodes.length).toBeLessThanOrEqual(frame.estimatedCommandNodeCount);
    } finally {
      device.destroy();
    }
  }
});

it('validates each above-limit frame shape at construction', () => {
  for (const rejection of SPLAT_FRAME_REJECTIONS) {
    const context = createKernelAuditContext(rejection.name);
    try {
      const auditCase = SPLAT_FRAME_CASES.find(candidate => candidate.name === rejection.name);
      expect(auditCase, rejection.name).toBeDefined();
      const message = new RegExp(rejection.rejects.source.replace('^Error: ', '^'));
      expect(() => auditCase?.build(context), rejection.name).toThrow(message);
    } finally {
      context.device.destroy();
    }
  }
});

it('validates view format, lengths, status and disjoint physical buffers', () => {
  const {device, graph, view, props} = makeTestFrame();
  try {
    expect(
      () =>
        new GPUSplatFrame({
          ...props,
          cameraParameters: view('uint32', 24) as unknown as GraphDataView<'float32'>
        })
    ).toThrow(/^gpu-splat-frame frame\.cameraParameters .*float32/);
    expect(() => new GPUSplatFrame({...props, parameters: view('float32', 3)})).toThrow(
      /^gpu-splat-frame parameters must have 2 rows/
    );
    expect(
      () => new GPUSplatFrame({...props, scene: {...props.scene, rotations: view('float32x4', 16)}})
    ).toThrow(/^gpu-splat-frame scene\.rotations must have 17 rows/);
    expect(
      () => new GPUSplatFrame({...props, output: {...props.output, records: view('float32', 7)}})
    ).toThrow(/^gpu-splat-frame frame\.records must have 136 rows/);
    expect(
      () =>
        new GPUSplatFrame({...props, output: {...props.output, tileOffsets: view('uint32', 36)}})
    ).toThrow(/^gpu-splat-frame frame\.tileOffsets must have 37 rows/);
    expect(
      () =>
        new GPUSplatFrame({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, invalidCount: view('uint32', 2)}
          }
        })
    ).toThrow(/^gpu-splat-frame frame\.status\.invalidCount must have 1 rows/);
    const complete = view('uint32', 1);
    const inherited = Object.assign(
      Object.create({
        get complete() {
          return complete;
        }
      }),
      props.output.status
    ) as typeof props.output.status;
    const hidden = Object.defineProperty({...props.output.status}, 'complete', {value: complete});
    for (const unsupported of [{...props.output.status, complete}, inherited, hidden]) {
      expect(
        () => new GPUSplatFrame({...props, output: {...props.output, status: unsupported}})
      ).toThrow(/^gpu-splat-frame output\.status\.complete is unsupported/);
    }
    for (const field of ['candidateOverflow', 'unresolvedCount']) {
      const unsupported = Object.assign(Object.create({[field]: complete}), props.output.status);
      expect(
        () => new GPUSplatFrame({...props, output: {...props.output, status: unsupported}})
      ).toThrow(new RegExp(`^gpu-splat-frame output\\.status\\.${field} is unsupported`));
    }
    const unresolvedGetter = vi.fn(() => undefined);
    const hiddenUndefined = Object.defineProperty({...props.output.status}, 'unresolvedCount', {
      get: unresolvedGetter
    });
    expect(
      () => new GPUSplatFrame({...props, output: {...props.output, status: hiddenUndefined}})
    ).toThrow(/^gpu-splat-frame output\.status\.unresolvedCount is unsupported/);
    expect(unresolvedGetter).not.toHaveBeenCalled();
    const unknown = {...props.output.status, customStatus: complete};
    expect(() => new GPUSplatFrame({...props, output: {...props.output, status: unknown}})).toThrow(
      /^gpu-splat-frame output\.status\.customStatus is unsupported/
    );

    const {buffer} = props.output.records;
    const aliasedInput = graph.createDataView(buffer, {
      format: 'float32',
      length: 17,
      byteOffset: 4
    });
    expect(
      () => new GPUSplatFrame({...props, scene: {...props.scene, opacities: aliasedInput}})
    ).toThrow(
      /^gpu-splat-frame outputs must not share buffers with inputs.*output\.records.*scene\.opacities/
    );
    const aliasedStatus = graph.createDataView(buffer, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPUSplatFrame({
          ...props,
          output: {...props.output, status: {...props.output.status, count: aliasedStatus}}
        })
    ).toThrow(
      /^gpu-splat-frame output\.status\.count must use a separate output buffer from output\.records/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots shape and uploads literal settings without specializing the projection pipeline', async () => {
  const {device, graph, view, props} = makeTestFrame();
  try {
    const opacity = props.scene.opacities;
    const {records, status} = props.output;
    const count = status.count;
    props.parameters = undefined;
    props.supportSigma = 2.5;
    const frame = new GPUSplatFrame(props);
    const alternate = new GPUSplatFrame({...props, supportSigma: 3, id: 'alternate-settings'});
    props.cameraKind = 'slice';
    props.width = 32;
    props.tileSize = 16;
    props.supportSigma = 1;
    props.scene.opacities = view('float32', 1);
    props.output.records = view('float32', 1);
    status.count = view('uint32', 1);
    const nodes = frame.getCommandNodes(graph);
    const parsed = getParsedKernelSources(nodes);
    expect(frame.port).toMatchObject({
      width: 48,
      tileSize: 8,
      cameraKind: 'perspective',
      rowCount: 17
    });
    expect(frame.port.records).toBe(records);
    expect(frame.port.status.count).toBe(count);
    const projection = nodes.find(node => node.id.endsWith('-project'));
    expect(
      projection?.resources?.some(resource => 'buffer' in resource && resource.buffer === opacity)
    ).toBe(true);
    expect(nodes.length).toBeLessThanOrEqual(frame.estimatedCommandNodeCount);
    expect(parsed.configurations.length).toBeGreaterThan(8);
    const projectionKernel = parsed.configurations.find(kernel => kernel.id.includes('-project'));
    const alternateNodes = alternate.getCommandNodes(graph);
    const alternateKernel = getParsedKernelSources(alternateNodes).configurations.find(kernel =>
      kernel.id.includes('-project')
    );
    expect(projectionKernel?.constants).toMatchObject({FRAME_CAMERA_KIND: 0, INVOCATION_COUNT: 17});
    expect(projectionKernel?.constants).not.toHaveProperty('FRAME_SUPPORT_SIGMA');
    expect(alternateKernel?.configurationKey).toBe(projectionKernel?.configurationKey);
    for (const [configuration, expectedSigma] of [
      [nodes, 2.5],
      [alternateNodes, 3]
    ] as const) {
      const upload = configuration.find(node => node.id.endsWith('-settings-upload'));
      if (upload?.type !== 'copy') throw new Error('Missing literal frame settings upload');
      const createBuffer = vi.spyOn(device, 'createBuffer');
      const executable = upload.compile({device});
      try {
        expect(createBuffer).toHaveBeenCalledTimes(1);
        const bytes = await createBuffer.mock.results[0].value.readAsync();
        expect([...new Float32Array(bytes.buffer, bytes.byteOffset, 2)]).toEqual([
          Math.fround(0.3),
          expectedSigma
        ]);
      } finally {
        executable.destroy?.();
        createBuffer.mockRestore();
      }
    }
    expect(
      parsed.configurations.find(kernel => kernel.id.includes('-tile-count'))?.constants
    ).toMatchObject({FRAME_WIDTH: 48, FRAME_TILE_SIZE: 8});
    for (const {id, source, constants} of parsed.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('accepts a zero-capacity pair view at the end of its storage buffer', () => {
  const {device, graph, view} = makeTestFrame();
  try {
    const inputs = createSplatFrameAuditProps(
      {view},
      {width: 1, height: 1, tileSize: 1, rowCount: 1, pairCapacity: 0}
    );
    const sceneRows = graph.createDataView(view('uint32', 1).buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: 0
    });
    const frame = new GPUSplatFrame({...inputs, output: {...inputs.output, sceneRows}});
    const nodes = frame.getCommandNodes(graph);
    expect(frame.port.sceneRows).toBe(sceneRows);
    expect(nodes.some(node => node.id.endsWith('-clear-tile-offsets'))).toBe(true);
    expect(nodes.some(node => node.id.endsWith('-publish-pairs'))).toBe(false);
    const foreignView = createTransientView(
      new GPUCommandGraph(device),
      'foreign-pairs',
      'uint32',
      0
    );
    const foreign = new GPUSplatFrame({
      ...inputs,
      output: {...inputs.output, sceneRows: foreignView}
    });
    expect(() => foreign.getCommandNodes(graph)).toThrow(
      /^gpu-splat-frame views must belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});

it('preflights pair scratch before declaring resources or commands', () => {
  const context = createKernelAuditContext('pair-preflight');
  const {device, graph} = context;
  try {
    const props = createSplatFrameAuditProps(context, {
      width: 48,
      height: 47,
      tileSize: 8,
      rowCount: 17,
      pairCapacity: 300
    });
    const frame = new GPUSplatFrame(props);
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 1024}
    });
    const counts = getAuditResourceCounts(context);
    expect(() => frame.getCommandNodes(graph)).toThrow(
      /^gpu-splat-frame pair scratch needs 1200 bytes in one binding \(limit 1024\)/
    );
    expect(getAuditResourceCounts(context)).toEqual(counts);
  } finally {
    device.destroy();
  }
});

it('packs default settings and rejects unrepresentable or invalid inputs', () => {
  expect([...getGPUSplatFrameParameterValues()]).toEqual([Math.fround(0.3), 3]);
  expect([...getGPUSplatFrameParameterValues({lowPassVariance: 0, supportSigma: 2})]).toEqual([
    0, 2
  ]);
  expect(() => getGPUSplatFrameParameterValues({supportSigma: Number.MIN_VALUE})).toThrow(
    /^gpu-splat-frame supportSigma must be positive in float32/
  );
  expect(() => getGPUSplatFrameParameterValues({lowPassVariance: -1})).toThrow(
    /^gpu-splat-frame lowPassVariance must be a finite number in \[0, Infinity\]/
  );
});

it('publishes precision culls with a caller destination or a graph-owned scalar', () => {
  const {device, graph, view, props} = makeTestFrame();
  try {
    const makeFrame = (id: string, precisionCullCount?: GraphDataView<'uint32'>) =>
      new GPUSplatFrame({
        ...props,
        id,
        output: {...props.output, status: {...props.output.status, precisionCullCount}}
      });
    const supplied = view('uint32', 1);
    expect(() => makeFrame('wide', view('uint32', 2))).toThrow(
      /frame\.status\.precisionCullCount must have 1 rows/
    );
    expect(() => makeFrame('alias', props.output.status.overflow)).toThrow(
      /output\.status\.precisionCullCount must use a separate output buffer/
    );
    createTransientView(graph, 'default-precision-precision-cull-count', 'uint32', 1);
    createTransientView(graph, 'default-precision-precision-cull-count-1', 'uint32', 1);
    for (const [id, destination] of [
      ['default-precision', undefined],
      ['supplied-precision', supplied]
    ] as const) {
      const frame = makeFrame(id, destination);
      const precision = frame.port.status.precisionCullCount;
      expect(precision).toMatchObject({
        format: 'uint32',
        length: 1,
        buffer: {graph, transient: true}
      });
      if (destination) {
        expect(precision).toBe(destination);
      } else {
        expect(precision.buffer.id).toBe('default-precision-precision-cull-count-2');
      }
      const nodes = frame.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(frame.estimatedCommandNodeCount);
      expect(
        nodes.find(
          node =>
            node.id.includes('-precision-culls') &&
            node.resources?.some(resource => 'buffer' in resource && resource.buffer === precision)
        )
      ).toBeDefined();
      const source = getParsedKernelSources(nodes).configurations.find(
        ({id: nodeId}) => nodeId === `${id}-status`
      )?.source;
      expect(source).toContain('required > FRAME_PAIR_CAPACITY);');
      expect(source).not.toContain('projectionLoss');
    }
  } finally {
    device.destroy();
  }
});
