// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUSplatToMesh,
  getGPUSplatToMeshParameterValues,
  GPU_SPLAT_TO_MESH_PARAMETER_LENGTH,
  type GPUSplatToMeshProps
} from '@luma-contributors/analysis/splat-analysis';
import {expect, expectTypeOf, it} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {makeSpatialFixture} from '../spatial-test-utils';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  readFloat32
} from '../utils/gpu-contributor-test-utils';
import {CLASSIC_MARCHING_CUBES_CASES} from './fixtures/gpu-splat-to-mesh-classic-table';
import {makeMeshOutput} from './gpu-splat-to-mesh-fixture';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const origin: [number, number, number] = [0, 1, 2];
  const dimensions: [number, number, number] = [2, 3, 4];
  const field = createTransientView(graph, 'field', 'float32', 24);
  const positions = createTransientView(graph, 'positions', 'float32x3', 6);
  const normals = createTransientView(graph, 'normals', 'float32x3', 6);
  const extractionCellIndices = createTransientView(graph, 'cells', 'uint32', 2);
  const weights = createTransientView(graph, 'weights', 'float32', 24);
  const parameters = createTransientView(
    graph,
    'parameters',
    'float32',
    GPU_SPLAT_TO_MESH_PARAMETER_LENGTH
  );
  const count = createTransientView(graph, 'count', 'uint32', 1);
  const requiredCount = createTransientView(graph, 'required', 'uint32', 1);
  const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
  const props: GPUSplatToMeshProps = {
    id: 'mesh-validation',
    grid: {origin, dimensions, cellSize: 1},
    field,
    weights,
    parameters,
    output: {positions, normals, extractionCellIndices, status: {count, requiredCount, overflow}}
  };
  return {device, graph, props, origin, dimensions};
}

async function readParameterUpload(device: Device, nodes: readonly GPUCommandNode[]) {
  const upload = nodes.find(node => node.type === 'copy');
  if (upload?.type !== 'copy') throw new Error('expected a copy node for default mesh parameters');
  const destination = device.createBuffer({
    byteLength: GPU_SPLAT_TO_MESH_PARAMETER_LENGTH * Float32Array.BYTES_PER_ELEMENT
  });
  const encoder = device.createCommandEncoder();
  const executable = upload.compile({device});
  try {
    executable.encode({commandEncoder: encoder, getBuffer: () => destination} as never);
    return await readFloat32(destination);
  } finally {
    executable.destroy?.();
    encoder.destroy();
    destination.destroy();
  }
}

it('validates packed formats, exact lengths, scalars and the native Cartesian frame', () => {
  const {graph, props, device} = makeFixture();
  try {
    const {output} = props;
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          field: output.extractionCellIndices as unknown as GraphDataView<'float32'>
        })
    ).toThrow(/^mesh-validation field must be packed, uint32-aligned float32/);
    expect(() => new GPUSplatToMesh({...props, field: props.parameters!})).toThrow(
      /^mesh-validation field must have 24 rows$/
    );
    expect(() => new GPUSplatToMesh({...props, weights: props.parameters!})).toThrow(
      /^mesh-validation weights must have 24 rows$/
    );
    expect(() => new GPUSplatToMesh({...props, parameters: props.field})).toThrow(
      /^mesh-validation parameters must have 6 rows$/
    );
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          output: {...output, positions: createTransientView(graph, 'partial', 'float32x3', 4)}
        })
    ).toThrow(
      /^mesh-validation output\.positions\.length \/ 3 \(triangle capacity\) must be an integer/
    );
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          output: {...output, normals: createTransientView(graph, 'short-normals', 'float32x3', 3)}
        })
    ).toThrow(/^mesh-validation output\.normals must have 6 rows$/);
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          output: {...output, extractionCellIndices: output.status.count}
        })
    ).toThrow(/^mesh-validation output\.extractionCellIndices must have 2 rows$/);
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          output: {...output, status: {...output.status, count: output.extractionCellIndices!}}
        })
    ).toThrow(/^mesh-validation output\.status\.count must have 1 rows$/);
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          output: {
            ...output,
            status: {...output.status, complete: output.status.count}
          }
        })
    ).toThrow(/output\.status\.(?:count|complete).*output\.status\.(?:count|complete).*logical/);
    expect(() => new GPUSplatToMesh({...props, isovalue: Infinity})).toThrow(
      /^mesh-validation isovalue must be a finite number/
    );
    expect(() => new GPUSplatToMesh({...props, minimumWeight: -1})).toThrow(
      /^mesh-validation minimumWeight must be a finite number in \[0, Infinity\]/
    );
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          grid: {...props.grid, cellSize: 3e38}
        })
    ).toThrow(
      /^mesh-validation grid\.origin\[0\] and grid\.cellSize must give finite float32 voxel centres$/
    );
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
        })
    ).toThrow(/mesh-validation.*coordinate/);
    expect(
      Array.from(
        getGPUSplatToMeshParameterValues(
          {
            isovalue: -1,
            minimumWeight: 0.25
          },
          props.grid
        )
      )
    ).toEqual([0, 1, 2, 1, -1, 0.25]);
  } finally {
    device.destroy();
  }
});

it('rejects inherited and hidden unwritten convergence status on a zero-capacity mesh', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  try {
    const converged = fixture.view('uint32', new Uint32Array([1])).view;
    const field = fixture.view('float32', new Float32Array([-1, 1, 1, 1, 1, 1, 1, 1])).view;
    const {output} = makeMeshOutput(fixture, 0);
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const inherited = Object.assign(
      Object.create({converged}),
      output.status
    ) as typeof output.status;
    const hidden = Object.defineProperty({...output.status}, 'converged', {
      get() {
        throw new Error('unsupported status getter was invoked');
      }
    });
    for (const status of [inherited, hidden]) {
      expect(
        () =>
          new GPUSplatToMesh({
            id: 'mesh-validation',
            grid,
            field,
            output: {...output, status}
          })
      ).toThrow(/^mesh-validation output\.status\.converged is unsupported;/);
    }
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('validates field evidence and its downstream writer before snapshotting the bindings', () => {
  type Diagnostics = 'candidateOverflow' | 'approximation' | 'unresolvedCount' | 'complete';
  expectTypeOf<Pick<GPUSplatToMeshProps['output']['status'], Diagnostics>>().toEqualTypeOf<
    Partial<Record<Diagnostics, GraphDataView<'uint32'>>>
  >();
  const {graph, props, device} = makeFixture();
  try {
    const complete = createTransientView(graph, 'field-complete', 'uint32', 1);
    const candidateOverflow = createTransientView(graph, 'mesh-candidate-overflow', 'uint32', 1);
    const output = {
      ...props.output,
      status: {
        ...props.output.status,
        candidateOverflow,
        complete: createTransientView(graph, 'mesh-complete', 'uint32', 1)
      }
    };
    for (const name of ['approximation', 'unresolvedCount', 'complete'] as const) {
      expect(() => new GPUSplatToMesh({...props, fieldStatus: {[name]: complete}})).toThrow(
        `mesh-validation output.status.${name} must be given`
      );
    }
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          fieldStatus: {complete},
          output: {
            ...props.output,
            status: {...props.output.status, complete: output.status.complete}
          }
        })
    ).not.toThrow();
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          fieldStatus: {complete: props.output.extractionCellIndices!},
          output
        })
    ).toThrow(/^mesh-validation fieldStatus\.complete must have 1 rows$/);
    expect(() => new GPUSplatToMesh({...props, fieldStatus: {candidateOverflow}, output})).toThrow(
      /output\.status\.candidateOverflow conflicts with fieldStatus\.candidateOverflow$/
    );
    for (const name of ['invalidCount', 'nonfiniteDepthCount']) {
      const aliasedTally = {complete, [name]: props.output.status.count};
      expect(() => new GPUSplatToMesh({...props, fieldStatus: aliasedTally, output})).toThrow(
        `output.status.count conflicts with fieldStatus.${name}`
      );
    }
    const unsupported = Object.assign(Object.create({converged: undefined}), {complete});
    expect(() => new GPUSplatToMesh({...props, fieldStatus: unsupported, output})).toThrow(
      /^mesh-validation fieldStatus\.converged is unsupported$/
    );
    const tally = createTransientView(graph, 'field-invalid-count', 'uint32', 1);
    let certificate = complete;
    let reads = 0;
    let nonfiniteDepthCountReads = 0;
    const fieldStatus = {
      invalidCount: tally,
      get complete() {
        reads++;
        return certificate;
      },
      get nonfiniteDepthCount() {
        nonfiniteDepthCountReads++;
        return undefined;
      }
    };
    const mesh = new GPUSplatToMesh({...props, fieldStatus, output});
    certificate = props.output.status.count;
    const status = mesh.getCommandNodes(graph).find(node => node.id.endsWith('-complete'));
    expect(reads).toBe(1);
    expect(nonfiniteDepthCountReads).toBe(1);
    expect(status?.resources).toContainEqual({buffer: complete, usage: 'storage-read'});
    expect(status?.resources).not.toContainEqual({buffer: tally, usage: 'storage-read'});
  } finally {
    device.destroy();
  }
});

it('rejects output buffer aliasing with an input and with another output', () => {
  const {graph, props, device} = makeFixture();
  try {
    const positions = graph.createDataView(props.field.buffer, {format: 'float32x3', length: 6});
    expect(() => new GPUSplatToMesh({...props, output: {...props.output, positions}})).toThrow(
      /^mesh-validation outputs must not share buffers with inputs: output\.positions conflicts with field$/
    );
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          output: {...props.output, normals: props.output.positions}
        })
    ).toThrow(/^mesh-validation .*output\.(positions|normals).*output\.(positions|normals)/);
  } finally {
    device.destroy();
  }
});

it('snapshots mutable grid, options and bindings and uploads defaults without changing WGSL', async () => {
  const {graph, props, origin, dimensions, device} = makeFixture();
  const alternate = makeFixture();
  try {
    props.parameters = undefined;
    const contributor = new GPUSplatToMesh(props);
    const expectedPositions = props.output.positions;
    const expectedCount = props.output.status.count;
    dimensions[0] = 90;
    origin[1] = 17;
    props.grid.cellSize = 50;
    props.isovalue = 9;
    props.orientation = 'increasing';
    props.output.positions = props.output.normals!;
    props.output.status.count = props.output.status.requiredCount;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(
      nodes
        .find(node => node.id.endsWith('-emit'))
        ?.resources?.some(resource => 'buffer' in resource && resource.buffer === expectedPositions)
    ).toBe(true);
    expect(
      nodes
        .find(node => node.id.endsWith('-status'))
        ?.resources?.some(resource => 'buffer' in resource && resource.buffer === expectedCount)
    ).toBe(true);
    const modules = getParsedKernelSources(nodes).configurations;
    const emit = modules.find(module => module.id.includes('-emit'));
    expect(emit?.constants['VOXEL_COLUMNS']).toBe(2);
    expect(emit?.constants['TRIANGLE_CAPACITY']).toBe(2);
    expect(emit?.source).toContain('let direction = -1.0;');
    const alternateNodes = new GPUSplatToMesh({
      ...alternate.props,
      parameters: undefined,
      isovalue: 0.5
    }).getCommandNodes(alternate.graph);
    expect(modules.map(module => module.source)).toEqual(
      getParsedKernelSources(alternateNodes).configurations.map(module => module.source)
    );
    expect(await readParameterUpload(device, nodes)).toEqual([0, 1, 2, 1, 0, 0]);
    expect(await readParameterUpload(alternate.device, alternateNodes)).toEqual([
      0, 1, 2, 1, 0.5, 0
    ]);
    for (const {id, source, constants} of modules) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    alternate.device.destroy();
    device.destroy();
  }
});

it('declares only status publication when a grid is one voxel thick', () => {
  const {graph, props, dimensions, device} = makeFixture();
  try {
    dimensions[0] = 1;
    props.field = createTransientView(graph, 'thin-field', 'float32', 12);
    props.weights = undefined;
    const contributor = new GPUSplatToMesh(props);
    expect(contributor.estimatedCommandNodeCount).toBe(1);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual(['mesh-validation-status']);
    for (const {source, constants} of getParsedKernelSources(nodes).configurations) {
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('validates inactive view ownership and format without requiring storage bindings', () => {
  const {graph, props, device} = makeFixture();
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 3, 4]} as const;
    const fieldBuffer = graph.createTransientBuffer({
      id: 'inactive-field',
      byteLength: 48,
      usage: Buffer.COPY_SRC
    });
    const field = graph.createDataView(fieldBuffer, {format: 'float32', length: 12});
    const thin = new GPUSplatToMesh({...props, grid, field, weights: undefined});
    expect(thin.getCommandNodes(graph).map(node => node.id)).toEqual(['mesh-validation-status']);
    expect(
      () =>
        new GPUSplatToMesh({
          ...props,
          grid,
          field: props.output.extractionCellIndices as unknown as GraphDataView<'float32'>,
          weights: undefined
        })
    ).toThrow(/^mesh-validation field must be packed/);
    const foreignGraph = new GPUCommandGraph(device);
    const foreignField = createTransientView(foreignGraph, 'foreign-field', 'float32', 12);
    const foreign = new GPUSplatToMesh({...props, grid, field: foreignField, weights: undefined});
    expect(() => foreign.getCommandNodes(graph)).toThrow(/views must belong to the target graph/);

    const geometryBuffer = graph.createTransientBuffer({
      id: 'inactive-geometry',
      byteLength: 12,
      usage: Buffer.COPY_SRC
    });
    const positions = graph.createDataView(geometryBuffer, {format: 'float32x3', length: 0});
    const countOnly = new GPUSplatToMesh({
      ...props,
      output: {positions, status: props.output.status}
    });
    expect(countOnly.getCommandNodes(graph).map(node => node.id)).not.toContain(
      'mesh-validation-emit'
    );
  } finally {
    device.destroy();
  }
});

it('verifies every classic table entry names a valid edge between opposite signs', () => {
  const edges = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7]
  ];
  expect(CLASSIC_MARCHING_CUBES_CASES).toHaveLength(256);
  for (const [caseIndex, row] of CLASSIC_MARCHING_CUBES_CASES.entries()) {
    expect(row.length % 3, `case ${caseIndex} triangle alignment`).toBe(0);
    expect(row.length, `case ${caseIndex} maximum triangle count`).toBeLessThanOrEqual(15);
    for (const edge of row) {
      expect(edges[edge], `case ${caseIndex} edge ${edge}`).toBeDefined();
      const [first, second] = edges[edge];
      expect((caseIndex >>> first) & 1, `case ${caseIndex} edge ${edge} signs`).not.toBe(
        (caseIndex >>> second) & 1
      );
    }
  }
});

it('forwards the field precision count and clears the extraction certificate independently', () => {
  const {device, graph, props} = makeFixture();
  try {
    const scalar = (id: string, length = 1) => createTransientView(graph, id, 'uint32', length);
    const fieldStatus = {
      overflow: scalar('field-overflow'),
      candidateOverflow: scalar('field-candidate-overflow'),
      approximation: scalar('field-approximation'),
      unresolvedCount: scalar('field-unresolved'),
      precisionCullCount: scalar('field-precision'),
      complete: scalar('field-complete')
    };
    const status = {
      ...props.output.status,
      candidateOverflow: scalar('mesh-candidate-overflow'),
      approximation: scalar('mesh-approximation'),
      unresolvedCount: scalar('mesh-unresolved'),
      complete: scalar('mesh-complete')
    };
    const makeMesh = (precisionCullCount?: GraphDataView<'uint32'>) =>
      new GPUSplatToMesh({
        ...props,
        fieldStatus,
        output: {...props.output, status: {...status, precisionCullCount}}
      });
    expect(() => makeMesh()).toThrow(/output\.status\.precisionCullCount must be given/);
    expect(() => makeMesh(scalar('wide-precision', 2))).toThrow(
      /output\.status\.precisionCullCount must have 1 rows/
    );
    const mesh = makeMesh(scalar('mesh-precision'));
    const nodes = mesh.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(mesh.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes).configurations;
    expect(sources.find(({id}) => id.endsWith('-projection-precision'))?.source).toContain(
      'precisionCullCount[precisionCullCountOffset] = fieldPrecisionCullCount[fieldPrecisionCullCountOffset];'
    );
    expect(sources.find(({id}) => id.endsWith('-complete'))?.source).toContain(
      'fieldPrecisionCullCount[fieldPrecisionCullCountOffset] != 0u'
    );
    expect(sources.find(({id}) => id.endsWith('-field-loss'))?.source).not.toContain('Precision');
    for (const {source, constants} of sources)
      expect(auditWGSLModule(source, constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});
