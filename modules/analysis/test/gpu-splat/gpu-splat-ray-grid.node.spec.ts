// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatRaycast,
  GPUSplatRayGrid,
  validateSplatRayGridQueryCompatibility,
  type GPUSplatRayGridOutput,
  type GPUSplatRayGridPort,
  type GPUSplatRayGridProps
} from '@luma-contributors/analysis/splat-analysis';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, expectTypeOf, it} from 'vitest';
import {snapshotSplatRayGridStatus} from '../../src/splat-analysis/operations/splat-ray-grid-nodes';
import {validateSplatRayGridPort} from '../../src/splat-analysis/operations/splat-ray-grid-port';
import {GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT} from '../../src/splat-analysis/operations/gpu-splat-ray-grid';
import {createSplatRayGridAuditProps} from '../analysis-core/kernel-audit/cases-splat-raygrid';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../utils/gpu-contributor-test-utils';

function makeProps(
  context: Pick<KernelAuditContext, 'view'>,
  overrides: Partial<Parameters<typeof createSplatRayGridAuditProps>[1]> = {}
) {
  return createSplatRayGridAuditProps(context, {
    dimensions: [8, 4, 6],
    rowCount: 17,
    pairCapacity: 300,
    maximumRowCells: 64,
    ...overrides
  });
}

it('keeps the wide ray-grid scan within the node budget at zero output capacity', () => {
  const namespace = 'grid-scan-proof';
  for (const [rowCount, dimensions, maximumRowCells, expectedScanNodes] of [
    [65_537, [1, 1, 1], 65_536, 13],
    [65_537, [256, 256, 1], 65_535, 13],
    [65_536, [256, 256, 1], 65_536, 9],
    [65_537, [256, 256, 1], 65_536, 13],
    [GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT, [1, 1, 1], 65_536, 13]
  ] as const) {
    const context = createKernelAuditContext(namespace);
    const {graph, device} = context;
    try {
      createTransientView(graph, `${namespace}-scan-level-0-block-sums`, 'uint32', 1);
      const grid = new GPUSplatRayGrid({
        ...makeProps(context, {rowCount, dimensions, maximumRowCells, pairCapacity: 0}),
        id: namespace
      });
      const nodes = grid.getCommandNodes(graph);
      const nodeIds = nodes.map(node => node.id);
      expect(nodeIds).toContain(`${namespace}-scan-saturate`);
      expect(nodeIds).toContain(`${namespace}-scan-clear-high`);
      expect(nodeIds.filter(id => id.startsWith(`${namespace}-scan-`))).toHaveLength(
        expectedScanNodes
      );
      expect(nodes.length).toBeLessThanOrEqual(grid.estimatedCommandNodeCount);
    } finally {
      device.destroy();
    }
  }
});

it('preflights the public query row limit on a real grid without imposing it on the builder', () => {
  const context = createKernelAuditContext('ray-grid-query-compatibility');
  const {device, graph, view} = context;
  try {
    const ray = {
      origins: view('float32x3', 1),
      directions: view('float32x3', 1),
      output: {transmittances: view('float32', 1)}
    };
    const maximumQueryRows = 2097152;
    const shape = {dimensions: [1, 1, 1] as const, pairCapacity: 1};
    const oversized = makeProps(context, {...shape, rowCount: maximumQueryRows + 1});
    const maskValues = new Uint32Array(maximumQueryRows + 1);
    maskValues[0] = 1;
    const maskBuffer = createInputBuffer(device, maskValues);
    const maskHandle = graph.importBuffer(
      {id: 'one-kept-row', byteLength: maskBuffer.byteLength, usage: maskBuffer.usage},
      maskBuffer
    );
    oversized.scene.mask = graph.createDataView(maskHandle, {
      format: 'uint32',
      length: maskValues.length
    });
    const grid = new GPUSplatRayGrid(oversized);
    graph.add(grid);
    expect(grid.port.rowCount).toBe(2097153);
    expect(() => validateSplatRayGridQueryCompatibility(grid.port.rowCount)).toThrow(
      /^gpu-splat-ray-grid scene row count for ray queries must be an integer in \[0, 2097152\]/
    );
    expect(() => new GPUSplatRaycast({...ray, scene: oversized.scene, rayGrid: grid.port})).toThrow(
      /^gpu-splat-raycast scene row count must be an integer in \[0, 2097152\]/
    );

    const atLimit = makeProps(context, {...shape, rowCount: maximumQueryRows});
    const atLimitGrid = new GPUSplatRayGrid(atLimit);
    expect(() => validateSplatRayGridQueryCompatibility(atLimitGrid.port.rowCount)).not.toThrow();
    expect(
      () => new GPUSplatRaycast({...ray, scene: atLimit.scene, rayGrid: atLimitGrid.port})
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('passes the named writable output to the builder and reads loss from the named port', () => {
  const context = createKernelAuditContext('ray-grid-public-port');
  try {
    const props = makeProps(context);
    const output: GPUSplatRayGridOutput = props.output;
    expectTypeOf(output.status.candidateOverflow).toEqualTypeOf<typeof output.status.count>();
    const port: GPUSplatRayGridPort = new GPUSplatRayGrid({...props, output}).port;
    expect(port.status.candidateOverflow).toBe(output.status.candidateOverflow);
    expect(port.status.unresolvedCount).toBe(output.status.unresolvedCount);
    expect(port.status.complete).toBe(output.status.complete);
    expect(validateSplatRayGridPort('ray-consumer', port)).toBe(192);

    const {count, requiredCount, overflow} = output.status;
    const externalPort: GPUSplatRayGridPort = {...port, status: {count, requiredCount, overflow}};
    expect(validateSplatRayGridPort('ray-consumer', externalPort)).toBe(192);
  } finally {
    context.device.destroy();
  }
});

it.each([
  'count',
  'requiredCount',
  'candidateOverflow',
  'unresolvedCount',
  'complete',
  'invalidCount'
] as const)('validates the format and length of supplied ray-grid %s evidence', name => {
  const context = createKernelAuditContext('ray-grid-status-shape');
  const {device, view} = context;
  try {
    const port = new GPUSplatRayGrid(makeProps(context)).port;
    expect(() =>
      validateSplatRayGridPort('ray-consumer', {
        ...port,
        status: {...port.status, [name]: view('float32', 1)}
      })
    ).toThrow(new RegExp(`^ray-consumer rayGrid\\.status\\.${name} must be packed.*uint32`));
    expect(() =>
      validateSplatRayGridPort('ray-consumer', {
        ...port,
        status: {...port.status, [name]: view('uint32', 2)}
      })
    ).toThrow(new RegExp(`^ray-consumer rayGrid\\.status\\.${name} must have 1 rows`));
  } finally {
    device.destroy();
  }
});

it('refuses unsupported evidence on the original readable status map', () => {
  const context = createKernelAuditContext('ray-grid-unsupported-evidence');
  const {device, view} = context;
  try {
    const port = new GPUSplatRayGrid(makeProps(context)).port;
    const unsupportedFlag = view('uint32', 1);
    const status: GPUSplatRayGridPort['status'] = Object.assign(
      Object.create({
        get iterationLimitReached() {
          return unsupportedFlag;
        }
      }),
      port.status
    );
    expect(() => validateSplatRayGridPort('ray-consumer', {...port, status})).toThrow(
      /^ray-consumer rayGrid\.status\.iterationLimitReached is unsupported/
    );
    const undefinedCertificate = Object.defineProperty({...port.status}, 'converged', {
      value: undefined
    });
    expect(() =>
      validateSplatRayGridPort('ray-consumer', {...port, status: undefinedCertificate})
    ).toThrow(/^ray-consumer rayGrid\.status\.converged is unsupported/);
  } finally {
    device.destroy();
  }
});

it('retains a one-shot incomplete certificate and binds that view for ray queries', () => {
  const context = createKernelAuditContext('ray-grid-one-shot-status');
  const {device, graph, view} = context;
  try {
    const props = makeProps(context, {rowCount: 1, dimensions: [1, 1, 1], pairCapacity: 1});
    const grid = new GPUSplatRayGrid(props);
    graph.add(grid);
    const completeBuffer = createInputBuffer(device, new Uint32Array([0]));
    const completeHandle = graph.importBuffer(
      {
        id: 'incomplete-certificate',
        byteLength: completeBuffer.byteLength,
        usage: completeBuffer.usage
      },
      completeBuffer
    );
    const complete = graph.createDataView(completeHandle, {format: 'uint32', length: 1});
    const {count, requiredCount, overflow, invalidCount} = grid.port.status;
    let certificateReads = 0;
    const original = Object.defineProperty(
      {count, requiredCount, overflow, invalidCount},
      'complete',
      {get: () => (++certificateReads === 1 ? complete : undefined)}
    );
    const status = snapshotSplatRayGridStatus('ray-query', original);
    expect(status.complete).toBe(complete);
    expect(status.invalidCount).toBe(invalidCount);
    const query = new GPUSplatRaycast({
      id: 'ray-query',
      scene: props.scene,
      rayGrid: {...grid.port, status},
      origins: view('float32x3', 1),
      directions: view('float32x3', 1),
      output: {transmittances: view('float32', 1), status: {candidateOverflow: view('uint32', 1)}}
    });
    const nodes = query.getCommandNodes(graph);
    expect(certificateReads).toBe(1);
    const packGrid = nodes.find(node => node.id === 'ray-query-pack-grid');
    expect(
      packGrid?.resources?.some(resource => 'buffer' in resource && resource.buffer === complete)
    ).toBe(true);
    expect(getParsedKernelSources(nodes).get('ray-query-pack-grid')).toContain(
      'gridCompleteIn[gridCompleteInOffset] == 0u'
    );
  } finally {
    device.destroy();
  }
});

it('rejects unsupported grid loss before an overflow getter can erase it', () => {
  const context = createKernelAuditContext('ray-grid-deleting-status-getter');
  const {device, graph, view} = context;
  try {
    const props = makeProps(context, {rowCount: 1, dimensions: [1, 1, 1], pairCapacity: 1});
    const grid = new GPUSplatRayGrid(props);
    const lossBuffer = createInputBuffer(device, new Uint32Array([0, 1]));
    const lossHandle = graph.importBuffer(
      {id: 'original-loss', byteLength: lossBuffer.byteLength, usage: lossBuffer.usage},
      lossBuffer
    );
    const overflow = graph.createDataView(lossHandle, {format: 'uint32', length: 1});
    let overflowReads = 0;
    const status = {
      count: grid.port.status.count,
      requiredCount: grid.port.status.requiredCount,
      get overflow() {
        overflowReads++;
        Reflect.deleteProperty(this, 'approximation');
        return overflow;
      },
      approximation: graph.createDataView(lossHandle, {
        format: 'uint32',
        length: 1,
        byteOffset: Uint32Array.BYTES_PER_ELEMENT
      })
    };
    const rayGrid = {...grid.port, status};

    expect(() => validateSplatRayGridPort('ray-query', rayGrid)).toThrow(
      /^ray-query rayGrid\.status\.approximation is unsupported/
    );
    expect(
      () =>
        new GPUSplatRaycast({
          id: 'ray-query',
          scene: props.scene,
          rayGrid,
          origins: view('float32x3', 1),
          directions: view('float32x3', 1),
          output: {transmittances: view('float32', 1)}
        })
    ).toThrow(/^ray-query rayGrid\.status\.approximation is unsupported/);
    expect(overflowReads).toBe(0);
    expect(status).toHaveProperty('approximation');
  } finally {
    device.destroy();
  }
});

it('rejects unsupported writable status declarations without invoking their accessors', () => {
  const context = createKernelAuditContext('ray-grid-writable-status');
  try {
    const props = makeProps(context);
    const inheritedStatus: GPUSplatRayGridOutput['status'] = Object.assign(
      Object.create({
        get approximation() {
          throw new Error('unsupported accessor was called');
        }
      }),
      props.output.status
    );
    expect(
      () => new GPUSplatRayGrid({...props, output: {...props.output, status: inheritedStatus}})
    ).toThrow(/^gpu-splat-ray-grid output\.status\.approximation is unsupported/);

    const nonEnumerableStatus = Object.defineProperty({...props.output.status}, 'converged', {
      value: undefined
    });
    expect(
      () => new GPUSplatRayGrid({...props, output: {...props.output, status: nonEnumerableStatus}})
    ).toThrow(/^gpu-splat-ray-grid output\.status\.converged is unsupported/);
  } finally {
    context.device.destroy();
  }
});

it('validates packed formats, list lengths, and every output status scalar', () => {
  const context = createKernelAuditContext('ray-grid-construction');
  const {device, view} = context;
  try {
    const props = makeProps(context);
    expect(
      () =>
        new GPUSplatRayGrid({
          ...props,
          parameters: view('uint32', 8) as unknown as GPUSplatRayGridProps['parameters']
        })
    ).toThrow(/^gpu-splat-ray-grid rayGrid\.parameters must be packed.*float32/);
    expect(() => new GPUSplatRayGrid({...props, parameters: view('float32', 7)})).toThrow(
      /^gpu-splat-ray-grid rayGrid\.parameters must have 8 rows/
    );
    expect(
      () => new GPUSplatRayGrid({...props, scene: {...props.scene, scales: view('float32x3', 16)}})
    ).toThrow(/^gpu-splat-ray-grid scene\.scales must have 17 rows/);
    expect(
      () =>
        new GPUSplatRayGrid({...props, output: {...props.output, cellOffsets: view('uint32', 192)}})
    ).toThrow(/^gpu-splat-ray-grid rayGrid\.cellOffsets must have 193 rows/);
    expect(
      () =>
        new GPUSplatRayGrid({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, candidateOverflow: view('uint32', 2)}
          }
        })
    ).toThrow(/^gpu-splat-ray-grid rayGrid\.status\.candidateOverflow must have 1 rows/);
    expect(
      () =>
        new GPUSplatRayGrid({
          ...props,
          output: {...props.output, status: {...props.output.status, candidateOverflow: undefined!}}
        })
    ).toThrow(/^gpu-splat-ray-grid output\.status\.candidateOverflow must be given/);
    const unsupported = {...props.output.status, approximation: view('uint32', 1)};
    expect(
      () => new GPUSplatRayGrid({...props, output: {...props.output, status: unsupported}})
    ).toThrow(/^gpu-splat-ray-grid output\.status\.approximation is unsupported/);
    const inheritedApproximation: GPUSplatRayGridProps['output']['status'] = Object.assign(
      Object.create({
        get approximation() {
          return unsupported.approximation;
        }
      }),
      props.output.status
    );
    expect(
      () =>
        new GPUSplatRayGrid({...props, output: {...props.output, status: inheritedApproximation}})
    ).toThrow(/^gpu-splat-ray-grid output\.status\.approximation is unsupported/);
  } finally {
    device.destroy();
  }
});

it('rejects outputs sharing inputs or other output buffers, even at disjoint offsets', () => {
  const context = createKernelAuditContext('ray-grid-alias');
  const {device, graph, buffer} = context;
  try {
    const props = makeProps(context);
    const sharedInput = buffer(1024);
    const mask = graph.createDataView(sharedInput, {format: 'uint32', length: 17});
    const count = graph.createDataView(sharedInput, {format: 'uint32', length: 1, byteOffset: 256});
    expect(
      () =>
        new GPUSplatRayGrid({
          ...props,
          scene: {...props.scene, mask},
          output: {...props.output, status: {...props.output.status, count}}
        })
    ).toThrow(
      /^gpu-splat-ray-grid outputs must not share buffers with inputs: output\.status\.count conflicts with scene\.mask/
    );
    const sameOutputBuffer = graph.createDataView(props.output.sceneRows.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUSplatRayGrid({
          ...props,
          output: {...props.output, status: {...props.output.status, complete: sameOutputBuffer}}
        })
    ).toThrow(
      /^gpu-splat-ray-grid output\.status\.complete must use a separate output buffer from output\.sceneRows/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots dimensions and nested views and declares bounded, auditable WGSL', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewIndex = 0;
  const view: KernelAuditContext['view'] = (format, length) =>
    createTransientView(graph, `view-${viewIndex++}`, format as never, length);
  try {
    const dimensions: [number, number, number] = [8, 4, 6];
    const props = makeProps({view}, {dimensions});
    const positions = props.scene.positions;
    const parameters = props.parameters;
    const {cellOffsets, status} = props.output;
    const overflow = status.candidateOverflow;
    const grid = new GPUSplatRayGrid(props);
    dimensions[0] = 2;
    props.maximumRowCells = 3;
    props.scene.positions = view('float32x3', 1);
    props.parameters = view('float32', 8);
    props.output.cellOffsets = view('uint32', 1);
    status.candidateOverflow = view('uint32', 1);
    const nodes = grid.getCommandNodes(graph);
    expect(grid.port.dimensions).toEqual([8, 4, 6]);
    expect(grid.port.cellOffsets).toBe(cellOffsets);
    expect(grid.port.status.candidateOverflow).toBe(overflow);
    const countCells = nodes.find(node => node.id.endsWith('-count-cells'));
    for (const view of [positions, parameters]) {
      expect(
        countCells?.resources?.some(resource => 'buffer' in resource && resource.buffer === view)
      ).toBe(true);
    }
    expect(nodes.length).toBeLessThanOrEqual(grid.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(
      sources.configurations.find(kernel => kernel.id.endsWith('-count-cells'))?.constants
    ).toMatchObject({
      GRID_COLUMNS: 8,
      GRID_ROWS: 4,
      GRID_LAYERS: 6,
      MAXIMUM_ROW_CELLS: 64,
      INVOCATION_COUNT: 17
    });
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('preflights scratch before registering any resources and handles empty or zero pair shapes', () => {
  const context = createKernelAuditContext('ray-grid-preflight');
  const {device, graph} = context;
  try {
    const grid = new GPUSplatRayGrid(makeProps(context));
    for (const [index, shape] of [
      {rowCount: 0},
      {pairCapacity: 0},
      {maximumRowCells: 0}
    ].entries()) {
      const contributor = new GPUSplatRayGrid({
        ...makeProps(context, shape),
        id: `ray-grid-zero-${index}`
      });
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.map(node => node.id)).toContain(`${contributor.id}-clear-cell-offsets`);
      expect(nodes.some(node => node.id.endsWith('-expand-pairs'))).toBe(false);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    }
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 1024}
    });
    const resources = getAuditResourceCounts(context);
    expect(() => grid.getCommandNodes(graph)).toThrow(
      /^gpu-splat-ray-grid pair scratch needs 1200 bytes in one binding \(limit 1024\)/
    );
    expect(getAuditResourceCounts(context)).toEqual(resources);
  } finally {
    device.destroy();
  }
});

it('checks ownership and format for an unused pair buffer without binding it', () => {
  const context = createKernelAuditContext('ray-grid-unbound-pairs');
  const foreignContext = createKernelAuditContext('foreign-ray-grid-unbound-pairs');
  const {device, graph, view} = context;
  try {
    const props = makeProps(context, {maximumRowCells: 0});
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 1024}
    });
    expect(
      () =>
        new GPUSplatRayGrid({
          ...props,
          output: {
            ...props.output,
            sceneRows: view('float32', 300) as unknown as typeof props.output.sceneRows
          }
        })
    ).toThrow(/^gpu-splat-ray-grid rayGrid\.sceneRows must be packed.*uint32/);

    const foreignPairs = new GPUSplatRayGrid({
      ...props,
      output: {...props.output, sceneRows: foreignContext.view('uint32', 300)}
    });
    expect(() => foreignPairs.getCommandNodes(graph)).toThrow(
      /^gpu-splat-ray-grid views must belong to the target graph/
    );

    // The 1200-byte pair view exceeds the device's binding limit but no kernel binds it.
    const grid = new GPUSplatRayGrid(props);
    const nodes = grid.getCommandNodes(graph);
    expect(nodes.some(node => node.id.endsWith('-clear-cell-offsets'))).toBe(true);
    expect(
      nodes.some(node =>
        node.resources?.some(
          resource => 'buffer' in resource && resource.buffer === grid.port.sceneRows
        )
      )
    ).toBe(false);
  } finally {
    foreignContext.device.destroy();
    device.destroy();
  }
});

it('leaves empty scene views unbound and still checks ownership of optional columns', () => {
  const context = createKernelAuditContext('ray-grid-unbound-scene');
  const foreignContext = createKernelAuditContext('foreign-ray-grid-unbound-scene');
  const {device, graph} = context;
  try {
    const props = makeProps(context, {rowCount: 0});
    const placeholder = graph.createTransientBuffer({
      id: 'scene-placeholder',
      byteLength: 16,
      usage: Buffer.COPY_DST
    });
    const scene: GPUSplatRayGridProps['scene'] = {
      positions: graph.createDataView(placeholder, {format: 'float32x3', length: 0}),
      scales: graph.createDataView(placeholder, {format: 'float32x3', length: 0}),
      rotations: graph.createDataView(placeholder, {format: 'float32x4', length: 0}),
      opacities: graph.createDataView(placeholder, {format: 'float32', length: 0}),
      mask: graph.createDataView(placeholder, {format: 'uint32', length: 0})
    };
    const foreignColor = new GPUSplatRayGrid({
      ...props,
      scene: {...scene, colors: foreignContext.view('float32x4', 0)}
    });
    expect(() => foreignColor.getCommandNodes(graph)).toThrow(
      /^gpu-splat-ray-grid views must belong to the target graph/
    );
    const nodes = new GPUSplatRayGrid({...props, scene}).getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      'gpu-splat-ray-grid-status',
      'gpu-splat-ray-grid-clear-cell-offsets'
    ]);
  } finally {
    foreignContext.device.destroy();
    device.destroy();
  }
});

it('rejects a masked eight-binding stage before allocating scratch, including on retry', () => {
  const context = createKernelAuditContext('ray-grid-binding-count-preflight');
  const {device, graph} = context;
  try {
    const props = makeProps(context, {rowCount: 1, dimensions: [1, 1, 1], pairCapacity: 1});
    const {count, requiredCount, overflow, candidateOverflow} = props.output.status;
    const grid = new GPUSplatRayGrid({
      ...props,
      output: {...props.output, status: {count, requiredCount, overflow, candidateOverflow}}
    });
    const limits = device.limits;
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBuffersPerShaderStage: 7}
    });
    const originalResources = getAuditResourceCounts(context);
    for (const attempt of [1, 2]) {
      expect(() => grid.getCommandNodes(graph), `declaration attempt ${attempt}`).toThrow(
        /^gpu-splat-ray-grid count-cells storage bindings must be at most 7/
      );
      expect(getAuditResourceCounts(context), `resources after attempt ${attempt}`).toEqual(
        originalResources
      );
    }
    Object.defineProperty(device, 'limits', {value: limits});
    expect(
      grid.getCommandNodes(graph).length,
      'same contributor can declare after restoring the limit'
    ).toBeGreaterThan(0);
  } finally {
    device.destroy();
  }
});
