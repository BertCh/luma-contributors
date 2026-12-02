// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUKeyLookup,
  type GPUKeyLookupProps
} from '../../src/dataframe-analysis/key-join/gpu-key-lookup';
import {
  GPUGeometryMeasures,
  type GPUGeometryMeasuresProps
} from '../../src/gpu-spatial-analysis/geometry-measures/gpu-geometry-measures';
import {GPULineSimplification} from '../../src/gpu-spatial-analysis/line-simplification/gpu-line-simplification';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

it('GPUKeyLookup accepts foreign status objects and still checks caller-owned fields', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const leftKeys = createTransientView(graph, 'left-keys', 'uint32', 1);
    const rightKeys = createTransientView(graph, 'right-keys', 'uint32', 1);
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    const unsupported = createTransientView(graph, 'unsupported', 'uint32', 1);
    type Status = NonNullable<GPUKeyLookupProps['output']['status']>;
    const constructLookup = (status: Status) =>
      new GPUKeyLookup({leftKeys, rightKeys, output: {status}});

    const status = runInNewContext('({complete})', {complete}) as Status;
    expect(constructLookup(status).props.output.status?.complete).toBe(complete);

    const foreignStatus = runInNewContext('({complete, unsupported})', {
      complete,
      unsupported
    }) as Status;
    expect(() => constructLookup(foreignStatus)).toThrow(/output\.status\.unsupported/);

    const nullPrototypeStatus = Object.assign(Object.create(null), {complete, unsupported});
    expect(() => constructLookup(nullPrototypeStatus)).toThrow(/output\.status\.unsupported/);
  } finally {
    device.destroy();
  }
});

it('GPUGeometryMeasures accepts a foreign output descriptor', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const positions = createTransientView(graph, 'positions', 'float32x2', 1);
    const bounds = createTransientView(graph, 'bounds', 'float32x4', 1);
    const props = runInNewContext('({geometryType: "points", positions, output: {bounds}})', {
      positions,
      bounds
    }) as GPUGeometryMeasuresProps;

    expect(new GPUGeometryMeasures(props).props.output?.bounds).toBe(bounds);
  } finally {
    device.destroy();
  }
});

it('GPULineSimplification accepts a foreign status descriptor with an inherited port', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const converged = createTransientView(graph, 'converged', 'uint32', 1);
    const status = runInNewContext('Object.create({get converged() { return converged; }})', {
      converged
    }) as {converged: typeof converged};
    const contributor = new GPULineSimplification({
      positions: createTransientView(graph, 'positions', 'float32x2', 3),
      lineOffsets: createTransientView(graph, 'line-offsets', 'uint32', 2),
      importance: createTransientView(graph, 'importance', 'float32', 3),
      output: {status}
    });

    expect(contributor.props.output?.status?.converged).toBe(converged);
  } finally {
    device.destroy();
  }
});
