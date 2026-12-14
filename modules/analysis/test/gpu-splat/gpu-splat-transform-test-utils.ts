// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect} from 'vitest';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import type {makeSpatialFixture} from '../spatial-test-utils';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

/** The pre-integration host quaternion encoding used by Transform. */
export function packBaselineSplatTransformRotation(rotation: readonly number[]): Float32Array {
  const largest = Math.max(...rotation.map(Math.abs));
  const scaled = rotation.map(component => component / largest);
  const length = Math.hypot(...scaled);
  return new Float32Array(scaled.map(component => component / length));
}

/** Creates a Node-only graph with storage views that do not allocate on the device. */
export function makeSplatTransformNodeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  function view<Format extends 'float32x3' | 'float32x4' | 'float32' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `column-${viewCount++}`, format, length);
  }
  function scene(rows: number): GPUSplatScene {
    return {
      positions: view('float32x3', rows),
      scales: view('float32x3', rows),
      rotations: view('float32x4', rows),
      opacities: view('float32', rows),
      semanticIds: view('uint32', rows),
      mask: view('uint32', rows)
    };
  }
  return {graph, view, scene, destroy: () => device.destroy()};
}

/** Parses and audits every generated kernel with its actual pipeline constants. */
export function auditSplatTransformNodeSources(nodes: readonly unknown[]) {
  const parsed = getParsedKernelSources(nodes);
  expect(parsed.size, 'generated WGSL modules').toBeGreaterThan(0);
  for (const {id, source, constants} of parsed.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  return parsed;
}

/** Creates an offset packed float32x4 upload through the existing spatial fixture. */
export function makeSplatTransformRotationView(
  fixture: ReturnType<typeof makeSpatialFixture>,
  data: readonly number[],
  byteOffset = 0
): {view: GraphDataView<'float32x4'>; buffer: ReturnType<typeof fixture.view>['buffer']} {
  const column = fixture.view('float32', new Float32Array(data), byteOffset);
  return {
    buffer: column.buffer,
    view: fixture.graph.createDataView(column.view.buffer, {
      format: 'float32x4',
      byteOffset,
      length: data.length / 4
    })
  };
}
