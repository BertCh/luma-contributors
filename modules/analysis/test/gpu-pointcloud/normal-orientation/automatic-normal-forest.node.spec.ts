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
import {
  getGPUPointCloudNormalOrientationParameterValues,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_AUTOMATIC_POINT_COUNT
} from '../../../src/pointcloud-analysis/normal-orientation/normal-orientation-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  makeAutomaticForestInput,
  makeEndpointOrderInput,
  makeRoundedDistanceTieInput,
  orientAutomaticNormalsOnCPU
} from './automatic-normal-forest-reference';

const ID = 'gpu-pointcloud-normal-orientation';
type AutomaticProps = GPUPointCloudAutomaticNormalOrientationProps;

function withAutomaticProps(run: (graph: GPUCommandGraph, props: AutomaticProps) => void): void {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const scalar = (id: string) => createTransientView(graph, id, 'uint32', 1);
    run(graph, {
      positions: createTransientView(graph, 'positions', 'float32x3', 4),
      normals: createTransientView(graph, 'normals', 'float32x3', 4),
      mask: createTransientView(graph, 'mask', 'uint32', 4),
      featureStatus: createTransientView(graph, 'feature-status', 'uint32', 4),
      parameters: createTransientView(graph, 'parameters', 'float32', 1),
      spatialContext: {coordinateSpace: 'planar', metric: 'native'},
      output: {
        normals: createTransientView(graph, 'result-normals', 'float32x3', 4),
        validity: createTransientView(graph, 'validity', 'uint32', 4),
        componentRows: createTransientView(graph, 'component-rows', 'uint32', 4),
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

it('sorts 3D edges, resolves an equilateral tie and excludes a bridge row', () => {
  const input = makeAutomaticForestInput();
  const result = orientAutomaticNormalsOnCPU(input);
  // The vertical chain takes 1–2 (1) then 0–1 (4), ahead of 0–2 (9).
  // The equilateral triangle takes 3–4 and 3–5 before 4–5 (all squared distances 2).
  expect(result.selectedEdges).toEqual([
    [1, 2],
    [3, 4],
    [3, 5],
    [0, 1]
  ]);
  expect(Array.from(result.componentRows)).toEqual([0, 0, 0, 3, 3, 3, 0xffffffff, 7]);
  expect(Array.from(result.validity)).toEqual([1, 1, 1, 1, 1, 1, 0, 1]);
  expect(Array.from(result.normals.subarray(6, 9))).toEqual([-1, 2, -0]);
  expect(Array.from(result.normals.subarray(15, 18))).toEqual([1, -2, -0]);
  expect(Array.from(result.normals.subarray(21))).toEqual([-1, -0, 0]);
  expect(result.inputIncomplete).toBe(0);

  input.mask[6] = 1;
  expect(Array.from(orientAutomaticNormalsOnCPU(input).componentRows)).toEqual([
    0, 0, 0, 0, 0, 0, 0, 7
  ]);
  expect(Array.from(orientAutomaticNormalsOnCPU({...input, radius: 2.99}).componentRows)).toEqual([
    0, 0, 0, 3, 3, 3, 6, 7
  ]);
});

it('uses the lower endpoint first when equal bridges impose different signs', () => {
  const input = makeEndpointOrderInput();
  const result = orientAutomaticNormalsOnCPU(input);
  expect(result.selectedEdges).toEqual([
    [0, 1],
    [2, 3],
    [0, 3]
  ]);
  expect(result.normals).toEqual(input.normals);
  expect(Array.from(result.componentRows)).toEqual([0, 0, 0, 0]);
});

it('ranks rounded distances before the endpoint tie-break and rounds an exact midpoint to even', () => {
  const input = makeRoundedDistanceTieInput();
  const expectedNormals = [1, 0, 0, 1, 2, 0, -1, 2, 0];
  // 1–2 wins first. Then 0–1 at 1 + 2^-26 and 0–2 at 1 tie after rounding.
  const tied = orientAutomaticNormalsOnCPU(input);
  expect(tied.selectedEdges).toEqual([
    [1, 2],
    [0, 1]
  ]);
  expect(Array.from(tied.normals)).toEqual(expectedNormals);
  expect(Array.from(tied.componentRows)).toEqual([0, 0, 0]);

  // The midpoint 1 + 2^-24 still rounds to 1. Adding 2^-60 moves it past
  // the midpoint, even though binary64 would lose that last term.
  input.positions[4] = 2 ** -12;
  const midpoint = orientAutomaticNormalsOnCPU(input);
  expect(midpoint.selectedEdges).toEqual([
    [1, 2],
    [0, 1]
  ]);
  expect(Array.from(midpoint.normals)).toEqual(expectedNormals);

  input.positions[5] = 2 ** -30;
  const aboveMidpoint = orientAutomaticNormalsOnCPU(input);
  expect(aboveMidpoint.selectedEdges).toEqual([
    [1, 2],
    [0, 2]
  ]);
  expect(Array.from(aboveMidpoint.normals)).toEqual([1, 0, 0, -1, -2, -0, 1, -2, -0]);
});

it('compares exact 3D radius cuts and signs even when float64 would lose a term', () => {
  const normals = Float32Array.of(1, -(2 ** -27), -1, 1, 2 ** -27, 1);
  for (const [positions, radius] of [
    [Float32Array.of(0, 0, 0, 4096, 1, 1), 4096],
    [Float32Array.of(0, 0, 0, 1, 2 ** -27, 0), 1]
  ] as const) {
    const result = orientAutomaticNormalsOnCPU({positions, normals, radius});
    expect(result.selectedEdges).toEqual([]);
    expect(Array.from(result.componentRows)).toEqual([0, 1]);
    expect(result.normals).toEqual(normals);
  }
  for (const offset of [0, 2 ** -40]) {
    const positions = Float32Array.of(0, offset, 0, 1, offset, 0);
    const result = orientAutomaticNormalsOnCPU({positions, normals, radius: 1});
    expect(Array.from(result.validity)).toEqual([1, 1]);
    expect(Array.from(result.componentRows)).toEqual([0, 0]);
    // The sum is exactly -2^-54, despite cancellation of the first and last products.
    expect(Array.from(result.normals)).toEqual([1, -(2 ** -27), -1, -1, -(2 ** -27), -1]);
  }
});

it('refuses malformed automatic views, mixed support modes and unsupported coordinate spaces', () => {
  withAutomaticProps((graph, props) => {
    const wrongLengthPositions = createTransientView(graph, 'short-positions', 'float32x3', 3);
    const shortMask = createTransientView(graph, 'short-mask', 'uint32', 3);
    const longParameters = createTransientView(graph, 'long-parameters', 'float32', 2);
    const countAboveCap = GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_AUTOMATIC_POINT_COUNT + 1;
    const suppliedNeighbors = {counts: props.mask!, indices: props.mask!, capacity: 1};
    const supplied = {normals: props.normals, output: props.output, neighbors: suppliedNeighbors};
    const refusals: [object, RegExp][] = [
      [{...props, positions: shortMask}, /positions must be packed.*float32x3/],
      [{...props, positions: wrongLengthPositions}, /positions must have 4 rows/],
      [
        {
          ...props,
          normals: {...props.normals, length: countAboveCap},
          positions: {...props.positions, length: countAboveCap}
        },
        /positions row count.*\[0, 1024\]/
      ],
      [{...props, mask: props.positions}, /mask must be packed.*uint32/],
      [{...props, mask: shortMask}, /mask must have 4 rows/],
      [{...props, parameters: shortMask}, /parameters must be packed.*float32/],
      [{...props, parameters: longParameters}, /parameters must have 1 rows/],
      [
        {...props, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /spatialContext does not support longitude-latitude coordinates/
      ],
      [
        {...props, spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
        /spatialContext does not support the none metric/
      ],
      [
        {...props, euclideanTreeEdges: createTransientView(graph, 'tree-edges', 'uint32x2', 3)},
        /euclideanTreeEdges requires supplied neighbors/
      ],
      [
        {...supplied, positions: props.positions},
        /positions must be omitted with supplied neighbors/
      ],
      [{...supplied, mask: props.mask}, /mask must be omitted with supplied neighbors/],
      [
        {...supplied, parameters: props.parameters},
        /parameters must be omitted with supplied neighbors/
      ],
      [
        {...supplied, spatialContext: props.spatialContext},
        /spatialContext must be omitted with supplied neighbors/
      ],
      [
        {...props, output: {...props.output, validity: props.mask}},
        /outputs must not share buffers with inputs: output\.validity conflicts with mask/
      ]
    ];
    for (const [invalid, message] of refusals) {
      expect(
        () =>
          new GPUPointCloudNormalOrientation(
            invalid as
              | GPUPointCloudNormalOrientationProps
              | GPUPointCloudAutomaticNormalOrientationProps
          )
      ).toThrow(new RegExp(`^${ID} ${message.source}`));
    }
  });
});

it('packs a radius without squaring it and refuses invalid settings', () => {
  expect(getGPUPointCloudNormalOrientationParameterValues()).toEqual(Float32Array.of(Infinity));
  for (const radius of [0, 2 ** -62, 3, 2 ** 63]) {
    expect(getGPUPointCloudNormalOrientationParameterValues({radius})).toEqual(
      Float32Array.of(radius)
    );
  }
  for (const radius of [-1, -Infinity, NaN, 2 ** -63, 2 ** 64]) {
    expect(() => getGPUPointCloudNormalOrientationParameterValues({radius})).toThrow(
      /^gpu-pointcloud-normal-orientation radius must be zero, in \[2\^-62, 2\^63\], or \+Infinity/
    );
  }
});

it('declares one invocation per slot, checks the undirected cut and gates signed rounds', () => {
  withAutomaticProps((graph, props) => {
    recordWGSLKernelNodes(graph);
    const savedParameters = props.parameters;
    const contributor = new GPUPointCloudNormalOrientation(props);
    props.parameters = undefined;
    props.spatialContext!.metric = 'none';
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.props.spatialContext?.metric).toBe('native');
    expect(nodes).toHaveLength(22);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const lookup = (name: string) => getWGSLKernelNodeRecord(graph, `${ID}-${name}`);
    expect(lookup('start')?.bindings.find(binding => binding.name === 'parameters')?.view).toBe(
      savedParameters
    );
    expect(lookup('initialize-rows')?.bindings).toHaveLength(8);
    const build = lookup('build-edges');
    expect(build?.invocationCount).toBe(16);
    expect(build?.source).toContain('vec2u(slot / POINT_COUNT, slot % POINT_COUNT)');
    expect(build?.body).toContain('endpoints.x >= endpoints.y');
    expect(build?.bindings.find(binding => binding.name === 'positions')?.type).toBe('u32');
    expect(build?.body).toContain('compareForestSquaredDistances(&squared, &squaredRadius) > 0i');
    expect(build?.body).toContain('getRoundedDistanceKey(&squared)');
    expect(build?.source).toContain('addForestSquaredAxis(&squared, first.z, second.z)');
    const chooseSlot = lookup('round-0-choose-slot');
    expect(chooseSlot?.body).toContain('atomicMin(&bestSlots[bestSlotsOffset + firstRoot], index)');
    expect(chooseSlot?.body).toContain(
      'atomicMin(&bestSlots[bestSlotsOffset + secondRoot], index)'
    );
    expect(chooseSlot?.indirect).toBe(true);
    expect(lookup('check-cut')?.indirect).toBe(true);
  });
});
