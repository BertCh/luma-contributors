// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPULabelSurfaceNets,
  type GPULabelSurfaceNetsGrid,
  type GPULabelSurfaceNetsOutput,
  type GPULabelSurfaceNetsProps,
  GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS
} from '../../../src/raster-analysis/label-surface-nets';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  getLabelPairTopology,
  makeLabelBall,
  makeLabelCheckerboardFace,
  makeLabelClampCase,
  makeLabelJunction,
  makeLabelScanCarryCase,
  makeMaskedLabelPlane,
  sampleLabelVolume,
  traceLabelSurfaceNets
} from './label-surface-nets-oracle';

const SMALL_GRID = {nx: 3, ny: 3, nz: 3};

function withFixture(
  run: (props: GPULabelSurfaceNetsProps, graph: GPUCommandGraph) => void,
  grid: GPULabelSurfaceNetsGrid = SMALL_GRID
) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const statusWord = (name: string) => createTransientView(graph, name, 'uint32', 1);
  try {
    run(
      {
        grid: {...grid},
        labels: createTransientView(graph, 'labels', 'uint32', grid.nx * grid.ny * grid.nz),
        output: {
          positions: createTransientView(graph, 'positions', 'float32x3', 8),
          triangles: createTransientView(graph, 'triangles', 'uint32x3', 12),
          labelPairs: createTransientView(graph, 'pairs', 'uint32x2', 12),
          sourceCellRows: createTransientView(graph, 'source-cells', 'uint32', 12),
          status: {
            count: statusWord('count'),
            requiredCount: statusWord('required-count'),
            vertexCount: statusWord('vertex-count'),
            requiredVertexCount: statusWord('required-vertex-count'),
            overflow: statusWord('overflow'),
            complete: statusWord('complete'),
            iterationCount: statusWord('iteration-count'),
            converged: statusWord('converged'),
            iterationLimitReached: statusWord('iteration-limit-reached')
          }
        }
      },
      graph
    );
  } finally {
    device.destroy();
  }
}

it('names invalid grid dimensions, metrics, label layouts, and the sweep budget', () => {
  withFixture((props, graph) => {
    function reject(changes: Partial<GPULabelSurfaceNetsProps>, message: RegExp) {
      expect(() => new GPULabelSurfaceNets({...props, ...changes})).toThrow(message);
    }
    reject({grid: undefined!}, /^gpu-label-surface-nets grid must be given/);
    reject({grid: {...SMALL_GRID, nx: 1}}, /^gpu-label-surface-nets grid\.nx.*\[2, 1024\]/);
    reject({grid: {...SMALL_GRID, ny: 2.5}}, /^gpu-label-surface-nets grid\.ny.*\[2, 1024\]/);
    reject({grid: {...SMALL_GRID, nz: 1025}}, /^gpu-label-surface-nets grid\.nz.*\[2, 1024\]/);
    reject(
      {grid: {nx: 128, ny: 128, nz: 129}},
      /^gpu-label-surface-nets grid\.nx \* grid\.ny \* grid\.nz must be at most 2097152/
    );
    reject({maximumIterations: -1}, /^gpu-label-surface-nets maximumIterations.*\[0, 32\]/);
    reject({maximumIterations: 33}, /^gpu-label-surface-nets maximumIterations.*\[0, 32\]/);
    reject(
      {
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      },
      /^gpu-label-surface-nets does not support longitude-latitude/
    );
    reject(
      {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      /^gpu-label-surface-nets does not support the none metric/
    );
    reject({labels: undefined!}, /^gpu-label-surface-nets labels must be one packed view/);
    reject(
      {
        labels: createTransientView(
          graph,
          'wrong-format',
          'float32',
          27
        ) as unknown as GraphDataView<'uint32'>
      },
      /^gpu-label-surface-nets labels must be packed.*uint32/
    );
    reject({labels: props.output.status.count}, /^gpu-label-surface-nets labels must have 27 rows/);
    reject(
      {
        validity: createTransientView(
          graph,
          'wrong-validity-format',
          'float32',
          27
        ) as unknown as GraphDataView<'uint32'>
      },
      /^gpu-label-surface-nets validity must be packed.*uint32/
    );
    reject(
      {validity: props.output.status.count},
      /^gpu-label-surface-nets validity must have 27 rows/
    );
    const validity = createTransientView(graph, 'sample-validity', 'uint32', 27);
    expect(
      () =>
        new GPULabelSurfaceNets({
          ...props,
          validity,
          output: {
            ...props.output,
            sourceCellRows: graph.createDataView(validity.buffer, {format: 'uint32', length: 12})
          }
        })
    ).toThrow(
      /^gpu-label-surface-nets outputs must not share buffers with inputs: output\.sourceCellRows conflicts with validity/
    );
    reject({output: undefined!}, /^gpu-label-surface-nets output must be given/);
  });
});

it('names malformed mesh and status destinations, and rejects aliases', () => {
  withFixture((props, graph) => {
    const {output} = props;
    const {status} = output;
    const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 12);
    function reject(changes: Partial<GPULabelSurfaceNetsOutput>, message: RegExp) {
      expect(() => new GPULabelSurfaceNets({...props, output: {...output, ...changes}})).toThrow(
        message
      );
    }
    reject(
      {positions: wrongFormat as unknown as GraphDataView<'float32x3'>},
      /^gpu-label-surface-nets output\.positions must be packed.*float32x3/
    );
    reject(
      {triangles: wrongFormat as unknown as GraphDataView<'uint32x3'>},
      /^gpu-label-surface-nets output\.triangles must be packed.*uint32x3/
    );
    reject(
      {labelPairs: wrongFormat as unknown as GraphDataView<'uint32x2'>},
      /^gpu-label-surface-nets output\.labelPairs must be packed.*uint32x2/
    );
    reject(
      {sourceCellRows: wrongFormat as unknown as GraphDataView<'uint32'>},
      /^gpu-label-surface-nets output\.sourceCellRows must be packed.*uint32/
    );
    reject(
      {positions: createTransientView(graph, 'oversize-positions', 'float32x3', 11_184_811)},
      /^gpu-label-surface-nets output\.positions\.length.*\[0, 11184810\]/
    );
    reject(
      {triangles: createTransientView(graph, 'oversize-triangles', 'uint32x3', 11_184_811)},
      /^gpu-label-surface-nets output\.triangles\.length.*\[0, 11184810\]/
    );
    reject(
      {labelPairs: createTransientView(graph, 'short-pairs', 'uint32x2', 11)},
      /^gpu-label-surface-nets output\.labelPairs must have 12 rows/
    );
    reject(
      {sourceCellRows: status.count},
      /^gpu-label-surface-nets output\.sourceCellRows must have 12 rows/
    );
    reject({status: undefined!}, /^gpu-label-surface-nets output\.status must provide all nine/);
    reject(
      {status: {...status, converged: undefined!}},
      /^gpu-label-surface-nets output\.status\.converged must be one packed view/
    );
    reject(
      {status: {...status, iterationCount: output.sourceCellRows}},
      /^gpu-label-surface-nets output\.status\.iterationCount must have 1 rows/
    );
    reject(
      {status: {...status, overflow: wrongFormat as unknown as GraphDataView<'uint32'>}},
      /^gpu-label-surface-nets output\.status\.overflow must be packed.*uint32/
    );
    const unsupportedStatus = {...status, unresolvedCount: status.count};
    reject(
      {status: unsupportedStatus},
      /^gpu-label-surface-nets output\.status\.unresolvedCount must be one of/
    );
    reject(
      {sourceCellRows: graph.createDataView(props.labels.buffer, {format: 'uint32', length: 12})},
      /^gpu-label-surface-nets outputs must not share buffers with inputs: output\.sourceCellRows conflicts with labels/
    );
    reject(
      {status: {...status, iterationCount: status.count}},
      /^gpu-label-surface-nets.*output\.status\..*output\.status\..*logical/
    );
    // Different logical ranges still overlap after storage binding alignment in the status node.
    const shared = createTransientView(graph, 'shared-status-buffer', 'uint32', 2);
    reject(
      {
        status: {
          ...status,
          count: graph.createDataView(shared.buffer, {format: 'uint32', length: 1}),
          requiredCount: graph.createDataView(shared.buffer, {
            format: 'uint32',
            length: 1,
            byteOffset: 4
          })
        }
      },
      /^gpu-label-surface-nets.*output\.status\..*output\.status\..*aligned binding/
    );

    expect(() =>
      new GPULabelSurfaceNets(props).getCommandNodes(new GPUCommandGraph(graph.device))
    ).toThrow(/^gpu-label-surface-nets views must belong to the target graph/);
  });
});

it.each([
  'non-enumerable own',
  'inherited'
] as const)('rejects an unsupported %s status without reading accessors', location => {
  withFixture(props => {
    const {output} = props;
    const status = {...output.status};
    const readSupportedStatus = vi.fn(() => output.status.count);
    const readUnsupportedStatus = vi.fn(() => output.status.requiredCount);
    const propertyOwner = location === 'non-enumerable own' ? status : {};
    Object.defineProperty(propertyOwner, 'unresolvedCount', {
      get: readUnsupportedStatus,
      enumerable: location === 'inherited'
    });
    Object.defineProperty(status, 'count', {get: readSupportedStatus});
    if (location === 'inherited') {
      Object.setPrototypeOf(status, propertyOwner);
    }
    expect(() => new GPULabelSurfaceNets({...props, output: {...output, status}})).toThrow(
      /^gpu-label-surface-nets output\.status\.unresolvedCount must be one of/
    );
    expect(readUnsupportedStatus).not.toHaveBeenCalled();
    expect(readSupportedStatus).not.toHaveBeenCalled();
  });
});

it('snapshots shapes and ports and declares bounded, gated WGSL', () => {
  withFixture((props, graph) => {
    props.maximumIterations = 2;
    props.validity = createTransientView(graph, 'sample-validity', 'uint32', 27);
    const originalValidity = props.validity;
    const contributor = new GPULabelSurfaceNets(props);
    props.grid.nx = 100;
    props.maximumIterations = 0;
    props.labels = props.output.status.count;
    props.validity = undefined;
    props.output.triangles = createTransientView(graph, 'ignored-triangles', 'uint32x3', 0);
    props.output.status.complete = props.output.status.overflow;
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    expect(sources.constantsById.get('gpu-label-surface-nets-classify')).toMatchObject({
      LABEL_COLUMNS: 3
    });
    expect(sources.get('gpu-label-surface-nets-classify')).toContain('twiceMidpointSum');
    expect(sources.get('gpu-label-surface-nets-classify')).toContain(
      'validity[validityOffset + row] == 0u'
    );
    expect(
      nodes.find(node => node.id === 'gpu-label-surface-nets-classify')?.resources
    ).toContainEqual(expect.objectContaining({buffer: originalValidity}));
    expect(sources.get('gpu-label-surface-nets-triangle-status')).toContain(
      'upperBoundVertexPrefix'
    );
    expect(sources.has('gpu-label-surface-nets-emit-triangles')).toBe(true);
    expect(
      nodes.find(node => node.id === 'gpu-label-surface-nets-smooth-1-propose')?.condition?.source
    ).toBe('gpu');
    expect(
      nodes.find(node => node.id === 'gpu-label-surface-nets-smooth-1')?.condition?.source
    ).toBe('gpu');
    expect(
      nodes.find(node => node.id === 'gpu-label-surface-nets-smooth-1-check-change-finalize')
        ?.condition?.source
    ).toBe('gpu');
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    // Keep graph scheduling and resource validation while replacing device pipeline creation.
    for (const node of nodes) {
      graph.add({...node, compile: () => ({encode() {}})});
    }
    const compiled = graph.compile();
    try {
      expect(compiled.preflight.conditionalNodeCount).toBe(8);
    } finally {
      compiled.destroy();
    }
  });
});

it('refuses oversized scratch before allocating any graph work', () => {
  const grid = {nx: 4, ny: 4, nz: 4};
  withFixture((props, graph) => {
    const contributor = new GPULabelSurfaceNets(props);
    Object.assign(graph.device.limits, {maxBufferSize: 300});
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^gpu-label-surface-nets grid position scratch byteLength must be at most 300/
    );
    expect(allocate).not.toHaveBeenCalled();
  }, grid);
  withFixture((props, graph) => {
    const contributor = new GPULabelSurfaceNets(props);
    Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 300});
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^gpu-label-surface-nets grid position scratch needs 324 bytes in one binding \(limit 300\)/
    );
    expect(allocate).not.toHaveBeenCalled();
  }, grid);
});

it('supports zero capacities and bounds the node estimate at maximum grid and sweep sizes', () => {
  withFixture((props, graph) => {
    props.output = {
      ...props.output,
      positions: createTransientView(graph, 'no-vertices', 'float32x3', 0),
      triangles: createTransientView(graph, 'no-triangles', 'uint32x3', 0),
      labelPairs: createTransientView(graph, 'no-pairs', 'uint32x2', 0),
      sourceCellRows: createTransientView(graph, 'no-source-cells', 'uint32', 0)
    };
    const sources = getParsedKernelSources(new GPULabelSurfaceNets(props).getCommandNodes(graph));
    expect(sources.has('gpu-label-surface-nets-emit-vertices')).toBe(false);
    expect(sources.has('gpu-label-surface-nets-emit-triangles')).toBe(false);
    expect(sources.has('gpu-label-surface-nets-triangle-status')).toBe(true);
  });
  withFixture(
    (props, graph) => {
      props.maximumIterations = GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS;
      const contributor = new GPULabelSurfaceNets(props);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(
        6 * props.maximumIterations
      );
    },
    {nx: 128, ny: 128, nz: 128}
  );
});

it('places the eight vertices of an isolated label at the analytic midpoint means', () => {
  const isolated = sampleLabelVolume(SMALL_GRID, (x, y, z) =>
    x === 1 && y === 1 && z === 1 ? 7 : 0
  );
  const result = traceLabelSurfaceNets(isolated);
  expect(result.positions).toHaveLength(8);
  expect(result.triangles).toHaveLength(12);
  expect(result.positions[0]).toEqual(Array(3).fill(Math.fround(5 / 6)));
  expect(result.positions[7]).toEqual(Array(3).fill(Math.fround(7 / 6)));
  expect(result.triangles.slice(-2)).toEqual([
    [7, 5, 4],
    [7, 4, 6]
  ]);
  expect(result.labelPairs).toEqual(Array.from({length: 12}, () => [0, 7]));
  const validity = new Uint32Array(isolated.labels.length).fill(2);
  expect(traceLabelSurfaceNets({...isolated, validity}).triangles).toEqual(result.triangles);
  validity[13] = 0;
  const missingCenter = traceLabelSurfaceNets({...isolated, validity});
  expect(missingCenter.positions).toEqual([]);
  expect(missingCenter.triangles).toEqual([]);
  // Removing a single corner removes its cell and all three quads incident to that vertex.
  isolated.labels[0] = 0xffffffff;
  const masked = traceLabelSurfaceNets(isolated);
  expect(masked.positions).toHaveLength(7);
  expect(masked.triangles).toHaveLength(6);
});

it('has opposite directed edge incidences and Euler characteristic two on a closed ball', () => {
  const result = traceLabelSurfaceNets(makeLabelBall());
  const topology = getLabelPairTopology(result.triangles, result.labelPairs);
  expect(Array.from(topology.keys())).toEqual(['0,7']);
  const pair = topology.get('0,7')!;
  expect(pair.edges.size).toBeGreaterThan(0);
  expect(
    Array.from(pair.edges.values()).every(edge => edge.count === 2 && edge.direction === 0)
  ).toBe(true);
  expect(pair.euler).toBe(2);
});

it('keeps positive signed normals after four WGSL smoothing sweeps on a masked plane', () => {
  const volume = makeMaskedLabelPlane();
  const initial = traceLabelSurfaceNets(volume);
  withFixture((props, graph) => {
    const validity = createTransientView(
      graph,
      'sample-validity',
      'uint32',
      volume.validity.length
    );
    recordWGSLKernelNodes(graph);
    const contributor = new GPULabelSurfaceNets({...props, validity, maximumIterations: 4});
    contributor.getCommandNodes(graph);
    const storage = new Map<GraphDataView['buffer'], Float32Array | Uint32Array>([
      [props.labels.buffer, volume.labels],
      [validity.buffer, volume.validity]
    ]);
    const dispatch = (suffix: string) => {
      const kernel = getWGSLKernelNodeRecord(graph, `${contributor.id}-${suffix}`)!;
      const buffers = kernel.bindings.map(({view, type}) => {
        const {buffer} = view;
        const data =
          storage.get(buffer) ??
          (type === 'f32'
            ? new Float32Array(buffer.byteLength / 4)
            : new Uint32Array(buffer.byteLength / 4));
        storage.set(buffer, data);
        return data;
      });
      // The interpreter needs explicit workgroup dimensions and a value for early entry returns.
      const source = kernel.source
        .replace(/^\s*_ = [^;]+;$/gm, '')
        .replace(/@workgroup_size\((\d+)\)/, '@workgroup_size($1, 1, 1)')
        .replace(/(fn main\([\s\S]*?\n\)) \{/, '$1 -> u32 {')
        .replace(/\breturn;/g, 'return 0u;');
      new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
        kernel.entryPoint,
        [...kernel.workgroups],
        {0: Object.fromEntries(buffers.entries())},
        {constants: kernel.constants}
      );
      return new Map(kernel.bindings.map(({name}, index) => [name, buffers[index]]));
    };
    dispatch('classify');
    dispatch('count-quads');
    const smooth = (sweep: number) => {
      dispatch(`smooth-${sweep}-propose`);
      return dispatch(`smooth-${sweep}`).get('nextPositions')!;
    };
    for (let sweep = 0; sweep < 3; sweep++) {
      smooth(sweep);
    }
    const dense = smooth(3);
    const positions = initial.vertexCellRows.map(row =>
      Array.from(dense.slice(3 * row, 3 * row + 3))
    );
    expect(positions).not.toEqual(initial.positions);
    expect(initial.triangles).toHaveLength(2);
    for (const [first, second, third] of initial.triangles) {
      const [, firstY, firstZ] = positions[first];
      const [, secondY, secondZ] = positions[second];
      const [, thirdY, thirdZ] = positions[third];
      expect(
        (secondY - firstY) * (thirdZ - firstZ) - (secondZ - firstZ) * (thirdY - firstY)
      ).toBeGreaterThan(0);
    }
  }, volume.grid);
});

it('keeps the four incident faces at an unresolved checkerboard edge', () => {
  const result = traceLabelSurfaceNets(makeLabelCheckerboardFace());
  const pair = getLabelPairTopology(result.triangles, result.labelPairs).get('0,7')!;
  expect(Array.from(pair.edges.values()).filter(edge => edge.count > 2)).toEqual([
    {count: 4, direction: 0}
  ]);
});

it('places all late component motion past the first 256-cell block', () => {
  const late = makeLabelScanCarryCase();
  const before = traceLabelSurfaceNets(late);
  const after = traceLabelSurfaceNets(late, 1);
  expect(before.vertexCellRows).toEqual([277, 278, 281, 282, 293, 294, 297, 298]);
  expect(after.positions[0][0]).toBeGreaterThan(before.positions[0][0]);
  expect(after.iterationLimitReached).toBe(1);
  const both = traceLabelSurfaceNets(makeLabelScanCarryCase(true), 1);
  expect(both.positions).toHaveLength(16);
  expect(both.triangles).toHaveLength(24);
  expect(both.triangles.slice(12)).toEqual(
    after.triangles.map(triangle => triangle.map(index => index + 8))
  );
});

it('shares junction vertices between all three interfaces and clamps smoothing to the cell', () => {
  const result = traceLabelSurfaceNets(makeLabelJunction());
  const topology = getLabelPairTopology(result.triangles, result.labelPairs);
  const boundaryPairs = ['0,4294967294', '0,7', '7,4294967294'];
  expect(Array.from(topology.keys()).sort()).toEqual(boundaryPairs);
  expect(
    Array.from(topology.get(boundaryPairs[0])!.vertices).some(vertex =>
      boundaryPairs.every(pair => topology.get(pair)!.vertices.has(vertex))
    )
  ).toBe(true);

  const volume = makeLabelClampCase();
  const unsmoothed = traceLabelSurfaceNets(volume);
  expect(unsmoothed.positions[0][0]).toBe(Math.fround(5 / 6));
  expect(unsmoothed.positions[1][0]).toBe(Math.fround(1.3));
  const smoothed = traceLabelSurfaceNets(volume, 1);
  expect(smoothed.positions[0][0]).toBe(1);
  expect(smoothed.positions[1][0]).toBeCloseTo(16 / 15, 6);
  expect(smoothed.iterationCount).toBe(1);
  expect(smoothed.iterationLimitReached).toBe(1);
});
