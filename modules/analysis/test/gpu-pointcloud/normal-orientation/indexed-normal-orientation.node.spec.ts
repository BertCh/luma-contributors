// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUPointCloudNormalOrientation,
  type GPUPointCloudAutomaticNormalOrientationProps,
  type GPUPointCloudNormalOrientationProps
} from '../../../src/pointcloud-analysis/normal-orientation/gpu-pointcloud-normal-orientation';
import {GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_POINT_COUNT} from '../../../src/pointcloud-analysis/normal-orientation/normal-orientation-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {orientAutomaticNormalsOnCPU} from './automatic-normal-forest-reference';
import {
  makeIndexedAxisSelectionInput,
  makeIndexedEndpointTieInput,
  makeIndexedRadiusBudgetInput,
  makeSparseIndexedOrientationInput
} from './indexed-normal-orientation-reference';

const ID = 'gpu-pointcloud-normal-orientation';
type AutomaticProps = GPUPointCloudAutomaticNormalOrientationProps;

function withIndexedProps(
  pointCount: number,
  run: (graph: GPUCommandGraph, props: AutomaticProps) => void
): void {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const scalar = (id: string) => createTransientView(graph, id, 'uint32', 1);
    run(graph, {
      positions: createTransientView(graph, 'positions', 'float32x3', pointCount),
      normals: createTransientView(graph, 'normals', 'float32x3', pointCount),
      parameters: createTransientView(graph, 'parameters', 'float32', 1),
      candidateCapacity: 1,
      output: {
        normals: createTransientView(graph, 'result-normals', 'float32x3', pointCount),
        validity: createTransientView(graph, 'validity', 'uint32', pointCount),
        componentRows: createTransientView(graph, 'component-rows', 'uint32', pointCount),
        status: {
          complete: scalar('complete'),
          converged: scalar('converged'),
          iterationCount: scalar('iteration-count'),
          iterationLimitReached: scalar('iteration-limit'),
          candidateOverflow: scalar('candidate-overflow'),
          inputIncomplete: scalar('input-incomplete')
        }
      }
    });
  } finally {
    device.destroy();
  }
}

it('uses original endpoint ties when sorting by X reverses the order of the bridges', () => {
  const input = makeIndexedEndpointTieInput();
  const expected = orientAutomaticNormalsOnCPU(input);
  expect(expected.selectedEdges).toEqual([
    [0, 1],
    [2, 3],
    [0, 3]
  ]);
  expect(expected.normals).toEqual(input.normals);
  expect(expected.componentRows).toEqual(Uint32Array.of(0, 0, 0, 0));
});

it('admits a radius-length edge behind a false slab candidate and preserves isolated rows', () => {
  const input = makeIndexedRadiusBudgetInput();
  const expected = orientAutomaticNormalsOnCPU(input);
  expect(expected.selectedEdges).toEqual([
    [0, 2],
    [3, 4]
  ]);
  expect(expected.componentRows).toEqual(Uint32Array.of(0, 1, 0, 3, 3));
  expect(expected.normals).toEqual(
    Float32Array.of(1, -0, 0, 1, 0, 0, 1, -0, 0, -1, 0, 0, -1, -0, 0)
  );
  expect(orientAutomaticNormalsOnCPU({...input, radius: 0.5}).selectedEdges).toEqual([]);
});

it('uses exact coincidence at zero radius when the Y span is slightly wider than X', () => {
  const expected = orientAutomaticNormalsOnCPU(makeIndexedAxisSelectionInput());
  expect(expected.selectedEdges).toEqual([[0, 2]]);
  expect(expected.componentRows).toEqual(Uint32Array.of(0, 1, 0, 3));
  expect(expected.normals.subarray(6, 9)).toEqual(Float32Array.of(1, -0, 0));
});

it('checks the separated-endpoint closed form against Kruskal on two pairs and an isolated row', () => {
  const {positions, normals, radius, expected} = makeSparseIndexedOrientationInput(2);
  const reference = orientAutomaticNormalsOnCPU({positions, normals, radius});
  expect(reference.selectedEdges).toEqual([
    [0, 2],
    [1, 3]
  ]);
  expect(reference.componentRows).toEqual(expected.componentRows);
  expect(reference.normals).toEqual(expected.normals);
});

it('validates the index capacity, indexed row ceiling, slot product and supplied-graph conflict', () => {
  withIndexedProps(4, (graph, props) => {
    for (const candidateCapacity of [0, -1, 1.5, 1025, NaN, Infinity]) {
      expect(() => new GPUPointCloudNormalOrientation({...props, candidateCapacity})).toThrow(
        /^gpu-pointcloud-normal-orientation candidateCapacity must be an integer in \[1, 1024\]/
      );
    }
    const makeLargerProps = (length: number) => ({
      ...props,
      normals: {...props.normals, length},
      positions: {...props.positions, length}
    });
    expect(
      () =>
        new GPUPointCloudNormalOrientation(
          makeLargerProps(GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_INDEXED_POINT_COUNT + 1)
        )
    ).toThrow(/^gpu-pointcloud-normal-orientation positions row count.*\[0, 32768\]/);
    expect(
      () =>
        new GPUPointCloudNormalOrientation({...makeLargerProps(16_385), candidateCapacity: 1024})
    ).toThrow(
      /^gpu-pointcloud-normal-orientation positions row count times effective candidateCapacity must be at most 16777216/
    );
    const supplied = {
      normals: props.normals,
      neighbors: {
        counts: createTransientView(graph, 'counts', 'uint32', 4),
        indices: createTransientView(graph, 'indices', 'uint32', 4),
        capacity: 1
      },
      output: props.output
    } satisfies GPUPointCloudNormalOrientationProps;
    const mixed = {...supplied, candidateCapacity: 1};
    expect(
      // @ts-expect-error The public API forbids candidateCapacity with supplied neighbors.
      () => new GPUPointCloudNormalOrientation(mixed)
    ).toThrow(
      /^gpu-pointcloud-normal-orientation candidateCapacity must be omitted with supplied neighbors/
    );
  });
});

it('declares a bounded slot dispatch and accounts for multi-pass upstream sort and extents', () => {
  withIndexedProps(1025, (graph, props) => {
    recordWGSLKernelNodes(graph);
    props.maximumIterations = 1;
    const contributor = new GPUPointCloudNormalOrientation(props);
    // The exhaustive cap still applies when capacity is omitted.
    props.candidateCapacity = undefined;
    expect(() => new GPUPointCloudNormalOrientation(props)).toThrow(
      /^gpu-pointcloud-normal-orientation positions row count.*\[0, 1024\]/
    );
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.props.candidateCapacity).toBe(1);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const lookup = (name: string) => getWGSLKernelNodeRecord(graph, `${ID}-${name}`);
    const chooseAxis = lookup('internal-index-choose-axis');
    expect(chooseAxis?.source).toContain(
      'addForestSquaredAxis(&squared, getOrientationAxisWord(lower), getOrientationAxisWord(upper))'
    );
    expect(chooseAxis?.body).toContain('compareForestSquaredDistances(&squaredY, &squaredX) > 0i');
    const windows = lookup('internal-index-find-windows');
    expect(windows?.body).toContain('first + INDEX_CAPACITY + 1u');
    expect(windows?.body).toContain(
      'compareForestSquaredDistances(&squared, &squaredRadius) <= 0i'
    );
    expect(windows?.body).toContain('atomicOr(&state[stateOffset + INDEX_CANDIDATE_OVERFLOW], 1u)');
    const build = lookup('build-edges');
    expect(build?.invocationCount).toBe(1025);
    expect(build?.body).toContain('secondRank >= indexRows[indexRowsOffset + firstRank]');
    expect(build?.body).toContain('getSquaredDistance3D');
    expect(lookup('round-0-choose-slot')?.body).toContain(
      'endpoints.x * POINT_COUNT + endpoints.y'
    );
    expect(lookup('round-0-link')?.body).toContain('getIndexedEdgeSlot(edgeOrder)');
    expect(lookup('check-cut')?.indirect).toBe(true);
  });
});
