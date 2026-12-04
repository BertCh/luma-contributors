// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUIndexedMeshStatus} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import {
  GPUMeshSimplification,
  MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS,
  MESH_SIMPLIFICATION_STATUS_FIELDS,
  type GPUMeshSimplificationProps,
  type GPUMeshSimplificationStatus
} from '../../../src/gpu-spatial-analysis/mesh-simplification/gpu-mesh-simplification';
import {GPUMeshSimplificationOperation} from '../../../src/gpu-spatial-analysis/mesh-simplification/gpu-mesh-simplification-operation';
import {
  getGPUMeshSimplificationParameterValues,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT
} from '../../../src/gpu-spatial-analysis/mesh-simplification/mesh-simplification-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  BOW_TIE,
  CONDITIONING_PATCH,
  DOUBLE_PATCH,
  enumerateLegalChoices,
  FOLDED_PATCH,
  INVERSION_PATCH,
  isOrientedManifold,
  MESH_FRAME,
  NON_MANIFOLD_EDGE,
  PLANAR_FAN,
  PLANAR_PATCH,
  pointToTriangleDistance,
  referenceRound,
  REVERSED_DOUBLE_PATCH,
  ROTATED_CONDITIONING_PATCH,
  sampledSurfaceDeviation,
  TETRAHEDRON,
  TILTED_FOLD
} from './mesh-simplification-reference';

const ID = 'collapse-test';

function withProps(run: (graph: GPUCommandGraph, props: GPUMeshSimplificationProps) => void): void {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const inputStatus = Object.fromEntries(
      MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS.map(name => [
        name,
        createTransientView(graph, `input-${name}`, 'uint32', 1)
      ])
    ) as GPUIndexedMeshStatus;
    const outputStatus = Object.fromEntries(
      MESH_SIMPLIFICATION_STATUS_FIELDS.map(name => [
        name,
        createTransientView(graph, `output-${name}`, 'uint32', 1)
      ])
    ) as GPUMeshSimplificationStatus;
    run(graph, {
      id: ID,
      input: {
        frame: MESH_FRAME,
        positions: createTransientView(graph, 'input-positions', 'float32x3', 8),
        triangles: createTransientView(graph, 'input-triangles', 'uint32x3', 4),
        status: inputStatus
      },
      parameters: createTransientView(graph, 'parameters', 'float32', 1),
      output: {
        positions: createTransientView(graph, 'output-positions', 'float32x3', 9),
        triangles: createTransientView(graph, 'output-triangles', 'uint32x3', 5),
        vertexSourceRows: createTransientView(graph, 'vertex-sources', 'uint32', 9),
        triangleSourceRows: createTransientView(graph, 'triangle-sources', 'uint32', 5),
        remap: createTransientView(graph, 'remap', 'uint32', 8),
        maximumDisplacement: createTransientView(graph, 'maximum-displacement', 'float32', 1),
        status: outputStatus
      }
    });
  } finally {
    device.destroy();
  }
}

it('enumerates planar choices, ranks ties, and certifies the compact remap against closed-form distances', () => {
  const choices = enumerateLegalChoices(PLANAR_PATCH, 1.1);
  expect(choices.map(choice => choice.edge)).toEqual([
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 3]
  ]);
  expect(choices.map(choice => choice.cost)).toEqual([0, 0, 0, 0]);
  const result = referenceRound(PLANAR_PATCH, 1.1);
  expect(result.selected.map(choice => choice.edge)).toEqual([[0, 1]]);
  expect(result.positions).toEqual([
    [1, 0, 0],
    [0, 2, 0],
    [2, 2, 0]
  ]);
  expect(result.remap).toEqual([0, 0, 1, 2]);
  expect(result.triangles).toEqual([[0, 2, 1]]);
  expect(result.triangleSourceRows).toEqual([1]);
  expect(sampledSurfaceDeviation(PLANAR_PATCH, result)).toBeCloseTo(2 / Math.sqrt(5), 12);
  expect(enumerateLegalChoices(PLANAR_PATCH, 0.99)).toEqual([]);

  const fan = referenceRound(PLANAR_FAN, 1.5);
  expect(fan.selected.map(choice => choice.edge)).toEqual([[0, 4]]);
  expect(fan.positions).toEqual(PLANAR_PATCH.positions);
  expect(fan.triangleSourceRows).toEqual([1, 2]);
  expect(sampledSurfaceDeviation(PLANAR_FAN, fan)).toBeCloseTo(0, 12);
});

it('distinguishes the lower quadric score on a fold from the earliest legal face corner', () => {
  const choices = enumerateLegalChoices(FOLDED_PATCH, 1.1);
  expect(choices.map(choice => choice.edge)).toEqual([
    [3, 4],
    [0, 1],
    [1, 3],
    [2, 4]
  ]);
  expect(choices.map(choice => choice.cost)).toEqual([0, 1, 1, 1]);
  const result = referenceRound(FOLDED_PATCH, 1.1);
  expect(result.selected.map(choice => choice.edge)).toEqual([[3, 4]]);
  expect(result.positions[3]).toEqual([0, 1, 2]);
  expect(result.remap).toEqual([0, 1, 2, 3, 3]);
  expect(result.triangleSourceRows).toEqual([0, 1]);
  expect(sampledSurfaceDeviation(FOLDED_PATCH, result)).toBeCloseTo(2 / Math.sqrt(5), 12);
  expect(pointToTriangleDistance([1, 0.25, 0.25], [0, 0, 0], [0, 2, 0], [0, 0, 2])).toBe(1);
});

it('rejects an inversion, a duplicate-face collapse and invalid vertex links', () => {
  expect(enumerateLegalChoices(INVERSION_PATCH, 1.1)).toEqual([]);
  expect(isOrientedManifold(TETRAHEDRON)).toBe(true);
  expect(enumerateLegalChoices(TETRAHEDRON, 2)).toEqual([]);
  expect(isOrientedManifold(NON_MANIFOLD_EDGE)).toBe(false);
  expect(isOrientedManifold(BOW_TIE)).toBe(false);
});

it('distinguishes exact choices from the published displacement and face-conditioning guards', () => {
  expect(
    referenceRound(PLANAR_PATCH, 1, {admission: 'exact'}).selected.map(choice => choice.edge)
  ).toEqual([[0, 1]]);
  expect(referenceRound(PLANAR_PATCH, 1).selected).toEqual([]);
  expect(referenceRound(PLANAR_PATCH, 1.00002).selected.map(choice => choice.edge)).toEqual([
    [0, 1]
  ]);
  for (const patch of [CONDITIONING_PATCH, ROTATED_CONDITIONING_PATCH]) {
    expect(
      enumerateLegalChoices(patch, 0.0002, {admission: 'exact'}).map(choice => choice.edge)
    ).toEqual([[2, 3]]);
    const guarded = referenceRound(patch, 0.0002);
    expect(guarded.selected).toEqual([]);
    expect(sampledSurfaceDeviation(patch, guarded)).toBeLessThanOrEqual(1e-12);
  }
});

it('changes the winning tilted-fold edge when the mixed quadric products are dropped', () => {
  const result = referenceRound(TILTED_FOLD, 5.2);
  expect(result.selected.map(({edge, placement}) => [edge, placement])).toEqual([
    [
      [3, 4],
      [-3.5, 2.625, 10]
    ]
  ]);
  expect(result.selected[0].cost).toBeCloseTo(0, 12);
  const diagonalOnly = referenceRound(TILTED_FOLD, 5.2, {quadric: 'diagonal'});
  expect(diagonalOnly.selected.map(({edge, placement}) => [edge, placement])).toEqual([
    [
      [0, 1],
      [3, 4, 0]
    ]
  ]);
});

it('produces unequal movements in either independent patch order', () => {
  for (const [mesh, movements] of [
    [DOUBLE_PATCH, [1, 2]],
    [REVERSED_DOUBLE_PATCH, [2, 1]]
  ] as const) {
    const result = referenceRound(mesh, 2.1);
    expect(result.selected.map(choice => choice.edge)).toEqual([
      [0, 1],
      [4, 5]
    ]);
    expect(result.selected.map(choice => choice.displacement)).toEqual(movements);
    expect(result.displacement).toBe(2);
  }
});

it('packs the geometrical limit without rounding it upward', () => {
  expect(getGPUMeshSimplificationParameterValues(0)).toEqual(Float32Array.of(0));
  expect(getGPUMeshSimplificationParameterValues(1 - 2 ** -26)[0]).toBe(1 - 2 ** -24);
  for (const invalid of [
    -1,
    -Number.MIN_VALUE,
    NaN,
    Infinity,
    GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR + 1
  ]) {
    expect(() => getGPUMeshSimplificationParameterValues(invalid)).toThrow(
      /mesh-simplification maximumError must be/
    );
  }
});

it('validates caps, frame, packing, destination dimensions and aliasing at construction', () => {
  withProps((graph, props) => {
    const {input, output} = props;
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          input: {
            ...input,
            positions: createTransientView(
              graph,
              'too-many-vertices',
              'float32x3',
              GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT + 1
            )
          }
        })
    ).toThrow(/collapse-test input.positions.length must be an integer in/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          input: {
            ...input,
            triangles: createTransientView(
              graph,
              'too-many-triangles',
              'uint32x3',
              GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT + 1
            )
          }
        })
    ).toThrow(/collapse-test input.triangles.length must be an integer in/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          input: {...input, frame: {...MESH_FRAME, axes: ['longitude', 'latitude', 'z']}}
        })
    ).toThrow(/collapse-test frame.axes must describe Cartesian coordinates/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          input: {...input, frame: {...MESH_FRAME, units: ['meters', 'kilometers', 'meters']}}
        })
    ).toThrow(/collapse-test frame.units must share one linear scale/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          parameters: input.status.count as unknown as GPUMeshSimplificationProps['parameters']
        })
    ).toThrow(/collapse-test parameters must be packed, uint32-aligned float32 GPU data/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          parameters: createTransientView(graph, 'long-parameters', 'float32', 2)
        })
    ).toThrow(/collapse-test parameters must have 1 rows/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          output: {
            ...output,
            positions: createTransientView(graph, 'short-positions', 'float32x3', 7),
            vertexSourceRows: createTransientView(graph, 'short-vertex-sources', 'uint32', 7)
          }
        })
    ).toThrow(/collapse-test output.positions.length must be an integer in \[8,/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          output: {
            ...output,
            triangles: createTransientView(graph, 'short-triangles', 'uint32x3', 3),
            triangleSourceRows: createTransientView(graph, 'short-triangle-sources', 'uint32', 3)
          }
        })
    ).toThrow(/collapse-test output.triangles.length must be an integer in \[4,/);
    expect(
      () =>
        new GPUMeshSimplification({...props, output: {...output, remap: output.triangleSourceRows}})
    ).toThrow(/collapse-test output.remap must have 8 rows/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          output: {...output, maximumDisplacement: props.parameters}
        })
    ).toThrow(
      /collapse-test outputs must not share buffers with inputs: output.maximumDisplacement conflicts with parameters/
    );
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          output: {...output, status: {...output.status, collapseCount: output.status.complete}}
        })
    ).toThrow(/collapse-test.*output.status.(complete|collapseCount)/);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          output: {
            ...output,
            status: {...output.status, iterationCount: output.status.complete}
          } as GPUMeshSimplificationProps['output']
        })
    ).toThrow(/collapse-test output.status.iterationCount is unsupported/);
  });
});

it('refuses reusing borrowed triangle provenance for the output source rows', () => {
  withProps((graph, props) => {
    const triangleSourceRows = createTransientView(graph, 'borrowed-source-rows', 'uint32', 4);
    const triangles = createTransientView(graph, 'matching-output-triangles', 'uint32x3', 4);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          input: {...props.input, triangleSourceRows},
          output: {...props.output, triangles, triangleSourceRows}
        })
    ).toThrow(
      /collapse-test outputs must not share buffers with inputs: output.triangleSourceRows conflicts with input.triangleSourceRows/
    );

    const otherGraph = new GPUCommandGraph(graph.device);
    const normals = createTransientView(otherGraph, 'foreign-normals', 'float32x3', 8);
    const contributor = new GPUMeshSimplification({...props, input: {...props.input, normals}});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /collapse-test views must belong to the target graph/
    );
  });
});

it('allows disjoint words across publication dispatches and refuses overlap within a dispatch', () => {
  withProps((graph, props) => {
    const shared = createTransientView(graph, 'packed-result-status', 'uint32', 2);
    const complete = graph.createDataView(shared.buffer, {
      format: 'uint32',
      byteOffset: 0,
      length: 1
    });
    const collapseCount = graph.createDataView(shared.buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: 1
    });
    const status = {...props.output.status, complete, collapseCount};
    const contributor = new GPUMeshSimplification({...props, output: {...props.output, status}});
    expect(contributor.mesh.status.complete).toBe(complete);
    expect(
      () =>
        new GPUMeshSimplification({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, complete, overflow: collapseCount}
          }
        })
    ).toThrow(/collapse-test.*aligned binding/);
  });
});

it('declares separate priority passes before writes and fits the command estimate', () => {
  withProps((graph, props) => {
    recordWGSLKernelNodes(graph);
    const producer = new GPUMeshSimplification(props);
    const nodes = producer.getCommandNodes(graph);
    const variants = nodes.map(node => node.id);
    const cost = variants.indexOf(`${ID}-claim-costs`);
    const ties = variants.indexOf(`${ID}-break-ties`);
    const select = variants.indexOf(`${ID}-select-independent-edges`);
    expect(cost).toBeGreaterThan(0);
    expect(ties).toBe(cost + 1);
    expect(select).toBe(ties + 1);
    const selection = getWGSLKernelNodeRecord(graph, nodes[select].id);
    expect(selection?.bindings.map(binding => binding.name)).toContain('representatives');
    expect(selection?.body).toContain('atomicMax(&state[stateOffset + MAXIMUM_DISPLACEMENT]');
    expect(
      getWGSLKernelNodeRecord(graph, nodes[cost].id)?.bindings.map(binding => binding.name)
    ).not.toContain('representatives');
    expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
    expect(producer.mesh.status.complete).toBe(props.output.status.complete);
  });
});

it('declares a complete publication route for zero-capacity mesh views', () => {
  withProps((graph, props) => {
    const {input, output} = props;
    const empty = new GPUMeshSimplification({
      ...props,
      input: {
        ...input,
        positions: createTransientView(graph, 'empty-input-positions', 'float32x3', 0),
        triangles: createTransientView(graph, 'empty-input-triangles', 'uint32x3', 0)
      },
      output: {
        ...output,
        positions: createTransientView(graph, 'empty-output-positions', 'float32x3', 0),
        triangles: createTransientView(graph, 'empty-output-triangles', 'uint32x3', 0),
        vertexSourceRows: createTransientView(graph, 'empty-vertex-sources', 'uint32', 0),
        triangleSourceRows: createTransientView(graph, 'empty-triangle-sources', 'uint32', 0),
        remap: createTransientView(graph, 'empty-remap', 'uint32', 0)
      }
    });
    const names = empty.getCommandNodes(graph).map(node => node.id);
    expect(names).not.toContain(`${ID}-emit-vertices`);
    expect(names).not.toContain(`${ID}-emit-triangles`);
    expect(names).toContain(`${ID}-publish-geometry`);
    expect(names).toContain(`${ID}-publish-diagnostics`);
  });
});

it('declares named graph ports and rejects a graph output that reuses an input value', () => {
  const inputStatus = Object.fromEntries(
    MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS.map(name => [name, `input-${name}`])
  ) as Record<(typeof MESH_SIMPLIFICATION_GEOMETRY_STATUS_FIELDS)[number], string>;
  const outputStatus = Object.fromEntries(
    MESH_SIMPLIFICATION_STATUS_FIELDS.map(name => [name, `output-${name}`])
  ) as Record<(typeof MESH_SIMPLIFICATION_STATUS_FIELDS)[number], string>;
  const props = {
    id: ID,
    input: {
      frame: MESH_FRAME,
      positions: 'input-positions',
      triangles: 'input-triangles',
      vertexCapacity: 8,
      triangleCapacity: 4,
      status: inputStatus
    },
    parameters: 'parameters',
    output: {
      positions: 'output-positions',
      triangles: 'output-triangles',
      vertexSourceRows: 'vertex-sources',
      triangleSourceRows: 'triangle-sources',
      remap: 'remap',
      maximumDisplacement: 'bound',
      status: outputStatus
    }
  };
  const operation = new GPUMeshSimplificationOperation(props);
  expect(operation.outputs['remap']).toMatchObject({value: 'remap', format: 'uint32', length: 8});
  expect(operation.outputs['triangles']).toMatchObject({
    value: 'output-triangles',
    format: 'uint32x3',
    length: 4
  });
  expect(operation.outputs['errorLimitReached']).toMatchObject({format: 'uint32', length: 1});
  expect(
    () =>
      new GPUMeshSimplificationOperation({
        ...props,
        output: {...props.output, maximumDisplacement: 'parameters'}
      })
  ).toThrow(/collapse-test outputs.maximumDisplacement must name a graph value/);
});
