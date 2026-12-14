// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUIndexedMeshStatus} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPURepresentationFrame} from '../../../src/analysis-core/representation-contract/representation-descriptor';
import type {
  GPUMeshExpansionOutput,
  GPUMeshExpansionStatus
} from '../../../src/splat-analysis/mesh-weld/gpu-mesh-expansion';
import type {
  GPUMeshWeldOutput,
  GPUMeshWeldStatus
} from '../../../src/splat-analysis/mesh-weld/gpu-mesh-weld';
import type {makeSpatialFixture} from '../../spatial-test-utils';
import {readIntegers} from '../../spatial-test-utils';

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;

export type BufferView<Format extends GraphDataView['format']> = {
  buffer: Buffer;
  view: GraphDataView<Format>;
};

export const MESH_FRAME = {
  id: 'mesh-weld-fixture',
  axes: ['x', 'y', 'z'],
  units: ['native', 'native', 'native']
} as const satisfies GPURepresentationFrame;

export const INDEXED_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'vertexCount',
  'requiredVertexCount'
] as const;
export const WELD_STATUS_FIELDS = [
  ...INDEXED_STATUS_FIELDS,
  'invalidCount',
  'approximation'
] as const;
export const EXPANSION_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'invalidCount'
] as const;

export function makeStatusStorage<Name extends string>(
  fixture: SpatialFixture,
  names: readonly Name[],
  initial?: Partial<Record<Name, number>>
): Record<Name, BufferView<'uint32'>> {
  return Object.fromEntries(
    names.map(name => [name, fixture.view('uint32', Uint32Array.of(initial?.[name] ?? 99), 16)])
  ) as Record<Name, BufferView<'uint32'>>;
}

export function getStatusViews<Name extends string>(
  storage: Record<Name, BufferView<'uint32'>>
): Record<Name, GraphDataView<'uint32'>> {
  return Object.fromEntries(
    Object.entries<BufferView<'uint32'>>(storage).map(([name, {view}]) => [name, view])
  ) as Record<Name, GraphDataView<'uint32'>>;
}

export async function readStatus<Name extends string>(
  storage: Record<Name, BufferView<'uint32'>>
): Promise<Record<Name, number>> {
  const entries = await Promise.all(
    Object.entries<BufferView<'uint32'>>(storage).map(
      async ([name, {view, buffer}]) =>
        [name, (await readIntegers(buffer, view.byteOffset))[0]] as const
    )
  );
  return Object.fromEntries(entries) as Record<Name, number>;
}

export function setStatusWord({buffer, view}: BufferView<'uint32'>, value: number): void {
  buffer.write(Uint32Array.of(value), view.byteOffset);
}

export function makePackedCompactStatusPair(fixture: SpatialFixture) {
  const {buffer, view} = fixture.view('uint32', Uint32Array.of(99, 99));
  return {
    count: {buffer, view: fixture.graph.createDataView(view.buffer, {format: 'uint32', length: 1})},
    overflow: {
      buffer,
      view: fixture.graph.createDataView(view.buffer, {format: 'uint32', length: 1, byteOffset: 4})
    }
  };
}

export function makeTriangles(
  fixture: SpatialFixture,
  indices: Uint32Array
): BufferView<'uint32x3'> {
  const storage = indices.length ? indices : new Uint32Array(3).fill(0xffffffff);
  const {buffer, view} = fixture.view('uint32', storage, 28);
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {
      format: 'uint32x3',
      byteOffset: view.byteOffset,
      length: indices.length / 3
    })
  };
}

function makePositionOutput(fixture: SpatialFixture, capacity: number, offset: number) {
  const {buffer, view} = fixture.view(
    'float32x3',
    new Float32Array(3 * Math.max(1, capacity)).fill(-99),
    offset
  );
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {
      format: view.format,
      byteOffset: offset,
      length: capacity
    })
  };
}

function makeSourceRowOutput(fixture: SpatialFixture, capacity: number) {
  const {buffer, view} = fixture.view(
    'uint32',
    new Uint32Array(Math.max(1, capacity)).fill(0xffffffff),
    12
  );
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {
      format: view.format,
      byteOffset: 12,
      length: capacity
    })
  };
}

export function makeWeldOutput(
  fixture: SpatialFixture,
  vertexCapacity: number,
  triangleCapacity: number
) {
  const positions = makePositionOutput(fixture, vertexCapacity, 20);
  const triangles = makeTriangles(fixture, new Uint32Array(3 * triangleCapacity).fill(0xffffffff));
  const vertexSourceRows = makeSourceRowOutput(fixture, vertexCapacity);
  const triangleSourceRows = makeSourceRowOutput(fixture, triangleCapacity);
  const status = makeStatusStorage(fixture, WELD_STATUS_FIELDS);
  const output: GPUMeshWeldOutput = {
    positions: positions.view,
    triangles: triangles.view,
    vertexSourceRows: vertexSourceRows.view,
    triangleSourceRows: triangleSourceRows.view,
    status: getStatusViews(status) satisfies GPUMeshWeldStatus
  };
  return {positions, triangles, vertexSourceRows, triangleSourceRows, status, output};
}

export function makeExpansionOutput(fixture: SpatialFixture, triangleCapacity: number) {
  const positions = makePositionOutput(fixture, 3 * triangleCapacity, 24);
  const triangleSourceRows = makeSourceRowOutput(fixture, triangleCapacity);
  const status = makeStatusStorage(fixture, EXPANSION_STATUS_FIELDS);
  const output: GPUMeshExpansionOutput = {
    positions: positions.view,
    triangleSourceRows: triangleSourceRows.view,
    status: getStatusViews(status) satisfies GPUMeshExpansionStatus
  };
  return {positions, triangleSourceRows, status, output};
}

export function importMeshBuffer<Format extends GraphDataView['format']>(
  graph: GPUCommandGraph,
  name: string,
  {buffer, view}: BufferView<Format>
): GraphDataView<Format> {
  const handle = graph.importBuffer(
    {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  return graph.createDataView(handle, {
    format: view.format,
    length: view.length,
    byteOffset: view.byteOffset
  });
}

export function importIndexedMeshStatus(
  graph: GPUCommandGraph,
  status: Record<(typeof INDEXED_STATUS_FIELDS)[number], BufferView<'uint32'>>
): GPUIndexedMeshStatus {
  return Object.fromEntries(
    INDEXED_STATUS_FIELDS.map(name => [name, importMeshBuffer(graph, name, status[name])])
  ) as GPUIndexedMeshStatus;
}
