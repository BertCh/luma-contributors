// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUSpatialMarkov} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-spatial-markov';
import {GPUTransitionMatrix} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-transition-matrix';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('rejects invalid period lag and incomplete weights before reserving the Markov ID', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `preflight-${serial++}`, format, length);
  const props = {
    id: 'retry',
    values: view('float32', 24),
    classes: view('uint32', 24),
    classCount: 2,
    weights: {
      offsets: view('uint32', 9),
      neighbors: view('uint32', 6),
      weights: view('float32', 6)
    },
    periodCount: 3,
    periodLag: 1,
    maximumLagClassCount: 2,
    lagParameters: view('float32', 11),
    output: {
      counts: view('uint32', 8),
      lagBreaks: view('float32', 3),
      lagClassCount: view('uint32', 1)
    }
  };
  try {
    const requiredCount = view('uint32', 1);
    expect(() => new GPUSpatialMarkov({...props, periodLag: -1})).toThrow(/periodLag/);
    expect(
      () => new GPUSpatialMarkov({...props, weights: {...props.weights, status: {requiredCount}}})
    ).toThrow(/^retry weights\.status\.requiredCount.*overflow/);
    const weights = {...props.weights, status: {requiredCount, overflow: view('uint32', 1)}};
    const complete = view('uint32', 1);
    expect(
      () =>
        new GPUSpatialMarkov({
          ...props,
          weights: {...weights, status: {...weights.status, complete}}
        })
    ).toThrow(/weights\.status\.complete requires a completeness-aware consumer/);
    expect(
      () =>
        new GPUSpatialMarkov({
          ...props,
          weights,
          output: {...props.output, lagClassCount: requiredCount}
        })
    ).toThrow(/^retry outputs must not share buffers with inputs/);
    const foreignGraph = new GPUCommandGraph(device);
    const foreignRequiredCount = createTransientView(foreignGraph, 'required-count', 'uint32', 1);
    expect
      .soft(() =>
        graph.add(
          new GPUSpatialMarkov({
            ...props,
            weights: {...weights, status: {...weights.status, requiredCount: foreignRequiredCount}}
          })
        )
      )
      .toThrow(/^retry views must belong to the target graph/);
    expect(() => graph.add(new GPUSpatialMarkov({...props, weights}))).not.toThrow();
  } finally {
    device.destroy();
  }
});

it.each([
  ['spatial-markov', true],
  ['transition-matrix', false]
] as const)('%s rejects unwritten status and carries inherited convergence', (id, spatial) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `${id}-status-${serial++}`, format, length);
  const converged = view('uint32', 1);
  let reads = 0;
  class Status {
    get converged() {
      reads++;
      return converged;
    }
  }
  const props = {
    classes: view('uint32', 16),
    periodCount: 2,
    classCount: 2
  };
  const output = {
    counts: view('uint32', spatial ? 8 : 4),
    steadyStates: view('float32', spatial ? 6 : 2)
  };
  const spatialProps = {
    ...props,
    id,
    values: view('float32', 16),
    maximumLagClassCount: 2,
    lagParameters: view('float32', 11),
    weights: {
      offsets: view('uint32', 9),
      neighbors: view('uint32', 6),
      weights: view('float32', 6)
    }
  };
  const spatialOutput = {
    ...output,
    lagBreaks: view('float32', 3),
    lagClassCount: view('uint32', 1)
  };
  const construct = (status: {converged: typeof converged}) =>
    spatial
      ? new GPUSpatialMarkov({...spatialProps, output: {...spatialOutput, status}})
      : new GPUTransitionMatrix({...props, id, output: {...output, status}});
  try {
    const unsupported = {converged, complete: view('uint32', 1)};
    expect(() => construct(unsupported)).toThrow(
      new RegExp(`^${id} output\\.status\\.complete has no writer`)
    );
    const contributor = construct(new Status());
    expect(contributor.props.output.status?.converged).toBe(converged);
    const writers = contributor
      .getCommandNodes(graph)
      .filter(node =>
        node.resources?.some(
          resource =>
            'buffer' in resource &&
            ('buffer' in resource.buffer ? resource.buffer.buffer : resource.buffer) ===
              converged.buffer &&
            resource.usage === 'storage-read-write'
        )
      );
    expect(writers.map(node => node.id)).toEqual(
      expect.arrayContaining([
        expect.stringMatching(/diagnostics-reset-converged$/),
        expect.stringMatching(/diagnostics-steady-states$/)
      ])
    );
    expect(reads).toBe(1);
  } finally {
    device.destroy();
  }
});

it('B7 rejects optional strided lag outputs before graph.add reserves resources', () => {
  for (const field of ['lagClasses', 'lagValues'] as const) {
    const device = createNullWebGPUDevice();
    const graph = new GPUCommandGraph(device);
    let serial = 0;
    const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
      createTransientView(graph, `strided-input-${serial++}`, format, length);
    const props = {
      id: 'strided',
      values: view('float32', 15),
      classes: view('uint32', 15),
      classCount: 2,
      periodCount: 3,
      maximumLagClassCount: 2,
      lagParameters: view('float32', 11),
      weights: {
        offsets: view('uint32', 6),
        neighbors: view('uint32', 8),
        weights: view('float32', 8)
      },
      output: {
        counts: view('uint32', 8),
        lagBreaks: view('float32', 3),
        lagClassCount: view('uint32', 1)
      }
    };
    const badOutput =
      field === 'lagClasses'
        ? {
            ...props.output,
            lagClasses: {...view('uint32', 30), length: 15, stride: 2, byteStride: 8}
          }
        : {
            ...props.output,
            lagValues: {...view('float32', 30), length: 15, stride: 2, byteStride: 8}
          };
    expect(() => graph.add(new GPUSpatialMarkov({...props, output: badOutput}))).toThrow();
    const corrected =
      field === 'lagClasses'
        ? {...props.output, lagClasses: view('uint32', 15)}
        : {...props.output, lagValues: view('float32', 15)};
    expect(() => graph.add(new GPUSpatialMarkov({...props, output: corrected}))).not.toThrow();
    device.destroy();
  }
});
