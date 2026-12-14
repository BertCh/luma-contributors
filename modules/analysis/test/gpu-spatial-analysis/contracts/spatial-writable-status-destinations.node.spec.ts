// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {afterAll, expect, it} from 'vitest';
import {GPULineSegmentize} from '../../../src/gpu-spatial-analysis/line-segmentize/gpu-line-segmentize';
import {GPULineSmooth} from '../../../src/gpu-spatial-analysis/line-segmentize/gpu-line-smooth';
import {CPUSinkhornDivergenceOperation} from '../../../src/gpu-spatial-analysis/optimal-transport/cpu-sinkhorn-divergence-operation';
import {GPUSinkhornDivergence} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence';
import {GPUSinkhornDivergenceOperation} from '../../../src/gpu-spatial-analysis/optimal-transport/gpu-sinkhorn-divergence-operation';
import {GPUEmpiricalBayesRates} from '../../../src/gpu-spatial-analysis/rate-smoothing/gpu-empirical-bayes-rates';
import {GPURectangleClip} from '../../../src/gpu-spatial-analysis/rectangle-clip/gpu-rectangle-clip';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

// Contract section 9: a requested status destination without a writer is rejected before the
// construction snapshot, whether it is own or inherited, so a caller never reads a
// stale certificate. A prefilled one-row `complete` must be rejected, not only a malformed one.

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

type StatusShape = 'own' | 'inherited';

function addComplete<Status extends object>(
  status: Status,
  complete: unknown,
  shape: StatusShape
): Status {
  if (shape === 'own') return {...status, complete};
  return Object.assign(Object.create({complete}), status);
}

// Lead rule of 2026-12-02 (round 5): an unsupported accessor is ignored without being read, as at
// bed78b077 ("Accessor-mutating callers" roadmap row); only data-valued destinations are rejected.
const SHAPES = ['own', 'inherited'] as const;

function createSinkhornGrid() {
  return {
    width: 1,
    height: 1,
    pixelInterpretation: 'area' as const,
    affine: [1, 0, 0, 0, 1, 0] as [number, number, number, number, number, number]
  };
}

it.each(SHAPES)('Sinkhorn direct, named GPU and CPU forms reject a %s status.complete', shape => {
  const graph = new GPUCommandGraph(device);
  const view = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const status = (name: string) => createTransientView(graph, name, 'uint32', 1);
  const complete = status('complete');
  expect(
    () =>
      new GPUSinkhornDivergence({
        id: 'sinkhorn-status',
        grid: createSinkhornGrid(),
        source: view('source', 1),
        target: view('target', 1),
        parameters: view('parameters', 6),
        maximumIterations: 1,
        output: {
          divergence: view('divergence', 1),
          status: addComplete({converged: status('converged')}, complete, shape)
        }
      })
  ).toThrow(/^sinkhorn-status output\.status\.complete has no writer/);
  const namedProps = {
    id: 'sinkhorn-named',
    grid: createSinkhornGrid(),
    source: 'source',
    target: 'target',
    parameters: 'parameters',
    maximumIterations: 1,
    output: {
      divergence: 'divergence',
      status: addComplete({converged: 'converged'}, 'complete', shape)
    }
  };
  expect(() => new GPUSinkhornDivergenceOperation(namedProps)).toThrow(
    /^sinkhorn-named output\.status\.complete has no writer/
  );
  expect(() => new CPUSinkhornDivergenceOperation(namedProps)).toThrow(
    /^sinkhorn-named output\.status\.complete has no writer/
  );
});

function createLineOutput(graph: GPUCommandGraph) {
  return {
    positions: createTransientView(graph, 'line-positions', 'float32x2', 16),
    lineOffsets: createTransientView(graph, 'line-offsets-out', 'uint32', 3),
    status: {
      count: createTransientView(graph, 'line-count', 'uint32', 1),
      overflow: createTransientView(graph, 'line-overflow', 'uint32', 1)
    }
  };
}

function createSegmentizeProps(graph: GPUCommandGraph) {
  return {
    id: 'segmentize-status',
    positions: createTransientView(graph, 'line-input', 'float32x2', 10),
    lineOffsets: createTransientView(graph, 'line-input-offsets', 'uint32', 3),
    parameters: createTransientView(graph, 'line-parameters', 'float32', 4),
    output: createLineOutput(graph)
  };
}

it.each(SHAPES)('GPULineSegmentize rejects a %s status.complete', shape => {
  const graph = new GPUCommandGraph(device);
  const props = createSegmentizeProps(graph);
  const complete = createTransientView(graph, 'line-complete', 'uint32', 1);
  expect(
    () =>
      new GPULineSegmentize({
        ...props,
        output: {...props.output, status: addComplete(props.output.status, complete, shape)}
      })
  ).toThrow(/^segmentize-status output\.status\.complete has no writer/);
});

it('GPULineSegmentize requires exactly one row in every status scalar', () => {
  const graph = new GPUCommandGraph(device);
  const props = createSegmentizeProps(graph);
  const count = createTransientView(graph, 'two-row-count', 'uint32', 2);
  expect(
    () =>
      new GPULineSegmentize({
        ...props,
        output: {...props.output, status: {...props.output.status, count}}
      })
  ).toThrow(/^segmentize-status output\.status\.count must contain one uint32 row/);
  expect(() => new GPULineSegmentize(props)).not.toThrow();
});

it.each(SHAPES)('GPUEmpiricalBayesRates rejects a %s status.complete', shape => {
  const graph = new GPUCommandGraph(device);
  const events = createTransientView(graph, 'events', 'float32', 4);
  const populations = createTransientView(graph, 'populations', 'float32', 4);
  const invalidCount = createTransientView(graph, 'invalid-count', 'uint32', 1);
  const complete = createTransientView(graph, 'rates-complete', 'uint32', 1);
  expect(
    () =>
      new GPUEmpiricalBayesRates({
        id: 'rates-status',
        events,
        populations,
        output: {
          rawRates: createTransientView(graph, 'raw', 'float32', 4),
          status: addComplete({invalidCount}, complete, shape)
        }
      })
  ).toThrow(/^rates-status output\.status\.complete has no writer/);
});

function createClipProps(graph: GPUCommandGraph) {
  return {
    id: 'clip-status',
    geometryType: 'polygons' as const,
    positions: createTransientView(graph, 'clip-positions', 'float32x2', 7),
    ringOffsets: createTransientView(graph, 'clip-rings', 'uint32', 3),
    polygonOffsets: createTransientView(graph, 'clip-polygons', 'uint32', 3),
    featureOffsets: createTransientView(graph, 'clip-features', 'uint32', 2),
    parameters: createTransientView(graph, 'clip-parameters', 'float32', 4),
    output: {
      positions: createTransientView(graph, 'clip-result', 'float32x2', 16),
      lineOffsets: createTransientView(graph, 'clip-offsets', 'uint32', 3),
      status: {
        count: createTransientView(graph, 'clip-count', 'uint32', 1),
        overflow: createTransientView(graph, 'clip-overflow', 'uint32', 1)
      },
      polygonFeatures: {
        sourceRows: createTransientView(graph, 'clip-sources', 'uint32', 1),
        status: {count: createTransientView(graph, 'clip-feature-count', 'uint32', 1)}
      }
    }
  };
}

it.each(SHAPES)('GPURectangleClip rejects a %s complete on both status objects', shape => {
  const graph = new GPUCommandGraph(device);
  const props = createClipProps(graph);
  const complete: GraphDataView<'uint32'> = createTransientView(
    graph,
    'clip-complete',
    'uint32',
    1
  );
  expect(
    () =>
      new GPURectangleClip({
        ...props,
        output: {...props.output, status: addComplete(props.output.status, complete, shape)}
      })
  ).toThrow(/^clip-status output\.status\.complete has no writer/);
  expect(
    () =>
      new GPURectangleClip({
        ...props,
        output: {
          ...props.output,
          polygonFeatures: {
            ...props.output.polygonFeatures,
            status: addComplete(props.output.polygonFeatures.status, complete, shape)
          }
        }
      })
  ).toThrow(/^clip-status output\.polygonFeatures\.status\.complete has no writer/);
  expect(() => new GPURectangleClip(props)).not.toThrow();
});

it('rectangle clip and line smooth ignore, without reading, an approximation getter they do not write', () => {
  const graph = new GPUCommandGraph(device);
  const props = createClipProps(graph);
  const throwingApproximation = <Status extends object>(status: Status): Status =>
    Object.assign(
      Object.create({
        get approximation() {
          throw new Error('approximation getter must not be read');
        }
      }),
      status
    );
  expect(
    () =>
      new GPURectangleClip({
        ...props,
        output: {...props.output, status: throwingApproximation(props.output.status)}
      })
  ).not.toThrow();
  const lineProps = createSegmentizeProps(graph);
  expect(
    () =>
      new GPULineSmooth({
        id: 'smooth-status',
        positions: lineProps.positions,
        lineOffsets: lineProps.lineOffsets,
        parameters: lineProps.parameters,
        iterationCount: 1,
        output: {...lineProps.output, status: throwingApproximation(lineProps.output.status)}
      })
  ).not.toThrow();
});
