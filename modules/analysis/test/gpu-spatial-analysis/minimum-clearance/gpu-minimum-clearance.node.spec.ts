// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUMinimumClearance} from '../../../src/gpu-spatial-analysis/minimum-clearance/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';

let serial = 0;
function view<Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
  graph: GPUCommandGraph,
  format: Format,
  length: number
) {
  return createTransientView(graph, `view-${serial++}`, format, length);
}

function getKernels(kind: 'lines' | 'polygons'): Map<string, string> {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: `minimum-clearance-${kind}`});
  const geometry =
    kind === 'lines'
      ? {
          kind: 'lines' as const,
          positions: view(graph, 'float32x2', 12),
          lineOffsets: view(graph, 'uint32', 4)
        }
      : {
          kind: 'polygons' as const,
          positions: view(graph, 'float32x2', 12),
          featureOffsets: view(graph, 'uint32', 3),
          polygonOffsets: view(graph, 'uint32', 3),
          ringOffsets: view(graph, 'uint32', 4)
        };
  const featureCount = kind === 'lines' ? 3 : 2;
  const clearance = new GPUMinimumClearance({
    geometry,
    output: {
      clearances: view(graph, 'float32', featureCount),
      lines: view(graph, 'float32x4', featureCount),
      vertexIds: view(graph, 'uint32', featureCount)
    }
  });
  return getParsedKernelSources(clearance.getCommandNodes(graph));
}

// Library rule 14: the per-feature minimum is a workgroup reduction over each feature's vertex
// range, not per-vertex atomics onto two words per feature.
it('GPUMinimumClearance reduces each feature with one workgroup and no atomics', () => {
  for (const kind of ['lines', 'polygons'] as const) {
    const kernels = getKernels(kind);
    for (const [id, source] of kernels) {
      expect(source, id).not.toMatch(/atomic/);
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
    const reduction = [...kernels].find(([id]) => id.includes('feature-minimum'));
    expect(reduction, kind).toBeDefined();
    expect(reduction![1]).toMatch(/var<workgroup> laneBits/);
    expect(reduction![1]).toMatch(/workgroupBarrier\(\)/);
    expect([...kernels.keys()].some(id => /minimum-distance|minimum-row/.test(id))).toBe(false);
  }
});

it('GPUMinimumClearance groups multiline parts into one feature reduction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const contributor = new GPUMinimumClearance({
      geometry: {
        kind: 'lines',
        positions: view(graph, 'float32x2', 4),
        lineOffsets: view(graph, 'uint32', 3),
        featureOffsets: view(graph, 'uint32', 2)
      },
      output: {clearances: view(graph, 'float32', 1)}
    });
    expect(contributor.featureCount).toBe(1);
    const kernels = getParsedKernelSources(contributor.getCommandNodes(graph));
    const reduction = [...kernels].find(([id]) => id.includes('feature-minimum'))![1];
    expect(reduction).toContain('featureOffsets');
  } finally {
    device.destroy();
  }
});

it('GPUMinimumClearance rejects an unwritten status destination and preserves candidateOverflow', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const complete = view(graph, 'uint32', 1);
    const candidateOverflow = view(graph, 'uint32', 1);
    const status = {candidateOverflow, label: 'trial'};
    const props = {
      id: 'clearance-status',
      geometry: {
        kind: 'lines' as const,
        positions: view(graph, 'float32x2', 4),
        lineOffsets: view(graph, 'uint32', 2)
      },
      output: {clearances: view(graph, 'float32', 1), status}
    };
    const invalid = {...status, complete};
    expect(
      () => new GPUMinimumClearance({...props, output: {...props.output, status: invalid}})
    ).toThrow('clearance-status output.status.complete has no writer');
    const contributor = new GPUMinimumClearance(props);
    expect(contributor.props.output.status?.candidateOverflow).toBe(candidateOverflow);
    expect(() => contributor.getCommandNodes(graph)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it.each([
  ['uint32', 0],
  ['uint32', 2],
  ['float32', 1]
] as const)('rejects a %s clearance candidateOverflow with %i rows at construction', (format, length) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    expect(
      () =>
        new GPUMinimumClearance({
          id: 'clearance-scalar',
          geometry: {
            kind: 'lines',
            positions: view(graph, 'float32x2', 4),
            lineOffsets: view(graph, 'uint32', 2)
          },
          output: {
            clearances: view(graph, 'float32', 1),
            status: {candidateOverflow: view(graph, format, length) as never}
          }
        })
    ).toThrow(
      'clearance-scalar output.status.candidateOverflow must contain exactly one uint32 row'
    );
  } finally {
    device.destroy();
  }
});

it('rejects final clearance writes sharing the positions buffer at construction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const packed = view(graph, 'float32', 65);
    const positions = graph.createDataView(packed.buffer, {format: 'float32x2', length: 4});
    const geometry = {kind: 'lines' as const, positions, lineOffsets: view(graph, 'uint32', 2)};
    const clearances = graph.createDataView(packed.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 256
    });
    expect(
      () => new GPUMinimumClearance({id: 'clearance-alias', geometry, output: {clearances}})
    ).toThrow(
      'clearance-alias output.clearances must not share a buffer with read-only geometry.positions in one dispatch'
    );

    const candidateOverflow = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 32
    });
    const contributor = new GPUMinimumClearance({
      geometry,
      output: {clearances: view(graph, 'float32', 1), status: {candidateOverflow}}
    });
    expect(() => contributor.getCommandNodes(graph)).not.toThrow();
  } finally {
    device.destroy();
  }
});
