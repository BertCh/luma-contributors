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
  type GPUPointCloudNormalOrientationProps,
  type GPUPointCloudNormalOrientationStatus
} from '../../../src/pointcloud-analysis/normal-orientation/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  makeEuclideanBridgeInput,
  makeNormalSignInput,
  makeOrientationInput,
  makeTiedOrientationInput,
  makeWeightedOrientationInput,
  orientNormalsOnCPU
} from './normal-orientation-reference';

const ID = 'gpu-pointcloud-normal-orientation';

function withProps(
  run: (graph: GPUCommandGraph, props: GPUPointCloudNormalOrientationProps) => void
): void {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const status = (name: string) => createTransientView(graph, name, 'uint32', 1);
    run(graph, {
      normals: createTransientView(graph, 'normals', 'float32x3', 4),
      neighbors: {
        counts: createTransientView(graph, 'counts', 'uint32', 4),
        indices: createTransientView(graph, 'indices', 'uint32', 8),
        status: createTransientView(graph, 'neighbor-status', 'uint32', 4),
        capacity: 2,
        queryOrder: {kind: 'identity'}
      },
      featureStatus: createTransientView(graph, 'feature-status', 'uint32', 4),
      output: {
        normals: createTransientView(graph, 'result-normals', 'float32x3', 4),
        validity: createTransientView(graph, 'validity', 'uint32', 4),
        componentRows: createTransientView(graph, 'component-rows', 'uint32', 4),
        status: {
          complete: status('complete'),
          converged: status('converged'),
          iterationCount: status('iteration-count'),
          iterationLimitReached: status('iteration-limit-reached'),
          candidateOverflow: status('candidate-overflow'),
          inputIncomplete: status('input-incomplete')
        }
      }
    });
  } finally {
    device.destroy();
  }
}

it('the CPU forest follows angular affinity, propagates through a flipped bridge and preserves isolated signs', () => {
  const result = orientNormalsOnCPU(makeWeightedOrientationInput());
  // 0–2 has lower absolute dot than 0–1 and 1–2, despite the raw dot magnitude 30.
  // Row 2 therefore retains its input sign even though it disagrees with row 0 directly.
  // The second tree is anchored at row 3, with two flips along 3–4–5 and another at 5–6.
  expect(Array.from(result.normals, value => (value === 0 ? 0 : value))).toEqual([
    10, 0, 0, 3, 4, 0, -3, 7, 0, 3, 4, 0, 2, 0, 0, 4, 0, 0, 6, 8, 0, 3, 4, 0, 0, 0, -1, 0, 0, 0
  ]);
  expect(Array.from(result.componentRows)).toEqual([0, 0, 0, 3, 3, 3, 3, 3, 8, 0xffffffff]);
  expect(Array.from(result.validity)).toEqual([1, 1, 1, 1, 1, 1, 1, 1, 1, 0]);
  expect([result.candidateOverflow, result.inputIncomplete]).toEqual([0, 0]);
});

it('the CPU forest breaks equal-cost cycles by directed slot and reports malformed live entries', () => {
  const tied = orientNormalsOnCPU(makeTiedOrientationInput());
  // Slots 0 and 2 win, so the two negative links cancel for row 1.
  expect(Array.from(tied.normals, value => (value === 0 ? 0 : value))).toEqual([
    1, 1, 0, 0, -1, 1, 1, 0, 1
  ]);
  const input = makeOrientationInput(
    [
      [1, 0, 0],
      [NaN, 0, 0]
    ],
    [[1, 9], []]
  );
  input.counts[0] = 3;
  const malformed = orientNormalsOnCPU(input);
  expect(Array.from(malformed.componentRows)).toEqual([0, 0xffffffff]);
  expect([malformed.candidateOverflow, malformed.inputIncomplete]).toEqual([1, 1]);
});

it('the CPU forest adds the Euclidean bridge and follows exact input dot signs', () => {
  const bridge = makeEuclideanBridgeInput();
  expect(
    Array.from(orientNormalsOnCPU({...bridge, euclideanTreeEdges: undefined}).componentRows)
  ).toEqual([0, 0, 2, 2]);
  const bridged = orientNormalsOnCPU(bridge);
  expect(Array.from(bridged.componentRows)).toEqual([0, 0, 0, 0]);
  expect(Array.from(bridged.normals.filter((_, lane) => lane % 3 === 2))).toEqual([1, 1, 1, 1]);

  const {input, expected} = makeNormalSignInput();
  expect(orientNormalsOnCPU(input)).toEqual(expected);
});

it('validates packed views, lengths, budgets, row order and disjoint output ranges at construction', () => {
  withProps((graph, props) => {
    const shortWords = createTransientView(graph, 'short-words', 'uint32', 3);
    const shortNormals = createTransientView(graph, 'short-normals', 'float32x3', 3);
    const shortEdges = createTransientView(graph, 'short-euclidean-edges', 'uint32x2', 2);
    const {neighbors, output} = props;
    const refusals: [Partial<GPUPointCloudNormalOrientationProps>, RegExp][] = [
      [{neighbors: undefined}, /neighbors must provide counts, indices and capacity/],
      [{output: undefined}, /output must provide normals, validity, componentRows and status/],
      [{output: {...output, status: undefined!}}, /output\.status must provide six uint32 scalars/],
      [
        {
          output: {
            ...output,
            status: {
              ...output.status,
              overflow: output.status.complete
            } as GPUPointCloudNormalOrientationStatus
          }
        },
        /output\.status\.overflow is unsupported/
      ],
      [
        {normals: shortWords as unknown as typeof props.normals},
        /normals must be packed.*float32x3/
      ],
      [{normals: {...props.normals, length: 2 ** 30}}, /normals row count.*\[0, 1073741823\]/],
      [{neighbors: {...neighbors, capacity: 0}}, /neighbors\.capacity.*\[1, 64\]/],
      [{neighbors: {...neighbors, capacity: 65}}, /neighbors\.capacity.*\[1, 64\]/],
      [
        {
          normals: {...props.normals, length: 2 ** 26},
          neighbors: {...neighbors, capacity: 64}
        },
        /neighbors\.indices and euclideanTreeEdges slot count.*\[0, 2147483647\]/
      ],
      [{euclideanTreeEdges: shortEdges}, /euclideanTreeEdges must have 3 rows/],
      [
        {
          euclideanTreeEdges: shortWords as unknown as typeof shortEdges
        },
        /euclideanTreeEdges must be packed.*uint32x2/
      ],
      [
        {
          neighbors: {...neighbors, queryOrder: {kind: 'explicit', queryRows: neighbors.counts}}
        },
        /neighbors\.queryOrder must be identity/
      ],
      [{neighbors: {...neighbors, counts: shortWords}}, /neighbors\.counts must have 4 rows/],
      [{neighbors: {...neighbors, indices: shortWords}}, /neighbors\.indices must have 8 rows/],
      [
        {
          neighbors: {...neighbors, counts: shortNormals as unknown as typeof neighbors.counts}
        },
        /neighbors\.counts must be packed.*uint32/
      ],
      [
        {
          neighbors: {...neighbors, indices: shortNormals as unknown as typeof neighbors.indices}
        },
        /neighbors\.indices must be packed.*uint32/
      ],
      [{neighbors: {...neighbors, status: shortWords}}, /neighbors\.status must have 4 rows/],
      [{featureStatus: shortWords}, /featureStatus must have 4 rows/],
      [
        {
          featureStatus: shortNormals as unknown as typeof neighbors.counts
        },
        /featureStatus must be packed.*uint32/
      ],
      [{output: {...output, normals: shortNormals}}, /output\.normals must have 4 rows/],
      [{output: {...output, validity: shortWords}}, /output\.validity must have 4 rows/],
      [{output: {...output, componentRows: shortWords}}, /output\.componentRows must have 4 rows/],
      [
        {
          output: {...output, validity: shortNormals as unknown as typeof output.validity}
        },
        /output\.validity must be packed.*uint32/
      ],
      [
        {
          output: {...output, normals: shortWords as unknown as typeof output.normals}
        },
        /output\.normals must be packed.*float32x3/
      ],
      [
        {
          output: {...output, componentRows: shortNormals as unknown as typeof output.componentRows}
        },
        /output\.componentRows must be packed.*uint32/
      ],
      [
        {
          output: {...output, status: {...output.status, converged: shortWords}}
        },
        /output\.status\.converged must have 1 rows/
      ],
      [
        {
          output: {...output, status: {...output.status, complete: undefined!}}
        },
        /output\.status\.complete must be one packed view/
      ],
      [
        {
          output: {
            ...output,
            status: {
              ...output.status,
              inputIncomplete: shortNormals as unknown as typeof output.validity
            }
          }
        },
        /output\.status\.inputIncomplete must be packed.*uint32/
      ],
      [
        {output: {...output, normals: props.normals}},
        /outputs must not share buffers with inputs: output\.normals conflicts with normals/
      ],
      [
        {output: {...output, componentRows: output.validity}},
        /output\.validity.*output\.componentRows.*byte ranges must not overlap/
      ],
      [{maximumIterations: -1}, /maximumIterations.*\[0, 30\]/],
      [{maximumIterations: 31}, /maximumIterations.*\[0, 30\]/],
      [{maximumIterations: 1.5}, /maximumIterations.*\[0, 30\]/]
    ];
    for (const [changes, message] of refusals) {
      expect(() => new GPUPointCloudNormalOrientation({...props, ...changes})).toThrow(
        new RegExp(`^${ID} ${message.source}`)
      );
    }
    expect(new GPUPointCloudNormalOrientation(props).props.neighbors.capacity).toBe(2);
  });
});

it('refuses a writable status field installed while reading a supported getter', () => {
  withProps((_graph, props) => {
    const originalComplete = props.output.status.complete;
    const status = {
      ...props.output.status,
      get complete() {
        Object.defineProperty(this, 'overflow', {value: originalComplete});
        return originalComplete;
      }
    };
    expect(
      () => new GPUPointCloudNormalOrientation({...props, output: {...props.output, status}})
    ).toThrow(/^gpu-pointcloud-normal-orientation output\.status\.overflow was added or removed/);
  });
});

it('snapshots ports, bounds dispatches and declares two-endpoint selection with GPU round gates', () => {
  withProps((graph, props) => {
    recordWGSLKernelNodes(graph);
    const originalComplete = props.output.status.complete;
    const euclideanTreeEdges = createTransientView(graph, 'euclidean-edges', 'uint32x2', 3);
    const input = {...props, euclideanTreeEdges};
    const contributor = new GPUPointCloudNormalOrientation(input);
    props.neighbors.capacity = 1;
    input.maximumIterations = 0;
    props.output.status.complete = props.output.status.converged;
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.estimatedCommandNodeCount).toBe(22);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const lookup = (name: string) => getWGSLKernelNodeRecord(graph, `${ID}-${name}`);
    expect(lookup('initialize-rows')?.bindings).toHaveLength(8);
    const edgeBuild = lookup('build-edges');
    expect(edgeBuild?.source).toContain('NEIGHBOR_CAPACITY: u32 = 2u');
    expect(edgeBuild?.source).toContain('NEIGHBOR_SLOT_COUNT: u32 = 8u');
    // WGSL template discovery can pair opposing comparisons inside one argument list.
    expect(edgeBuild?.source).toContain(
      'return select(opposingTermsDominate, loneTermDominates, loneCode == 2u);'
    );
    expect(edgeBuild?.bindings.find(binding => binding.name === 'normalWords')?.type).toBe('u32');
    expect(edgeBuild?.bindings.find(binding => binding.name === 'euclideanTreeEdges')?.view).toBe(
      euclideanTreeEdges
    );
    expect(lookup('round-0-choose-cost')?.source).toMatch(
      /atomicMin.*firstRoot.*\natomicMin.*secondRoot/
    );
    expect(lookup('round-1-jump-0')?.indirect).toBe(true);
    expect(lookup('round-1-jump-1')).toBeUndefined();
    expect(lookup('round-1-update-gate')?.indirect).toBe(false);
    expect(lookup('check-cut')?.indirect).toBe(true);
    expect(
      lookup('publish-status')?.bindings.find(binding => binding.name === 'complete')?.view
    ).toBe(originalComplete);
  });
});
