// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUSplatMeasurement,
  getGPUSplatMeasurementParameterValues,
  type GPUSplatMeasurementProps
} from '../../../src/splat-analysis/measurement/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  GRID,
  PRIMARY_OPACITIES,
  referenceArea,
  referenceComparison,
  referenceCornerTriangleDistance,
  referencePlaneDistance,
  referencePointDistance,
  referenceRectangle,
  referenceSegmentDistance,
  referenceSignedField,
  SECONDARY_OPACITIES
} from './splat-measurement-reference';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const scene = {
    positions: createTransientView(graph, 'positions', 'float32x3', 2),
    scales: createTransientView(graph, 'scales', 'float32x3', 2),
    rotations: createTransientView(graph, 'rotations', 'float32x4', 2),
    opacities: createTransientView(graph, 'opacities', 'float32', 2)
  };
  const word = (name: string) => createTransientView(graph, name, 'uint32', 1);
  const scalar = (name: string) => createTransientView(graph, name, 'float32', 1);
  const status = {
    invalidCount: word('invalid'),
    candidateOverflow: word('overflow'),
    unresolvedCount: word('unresolved'),
    approximation: word('approximation'),
    complete: word('complete')
  };
  const props = {
    scene,
    grid: {...GRID, dimensions: [2, 2, 2] as [number, number, number]},
    output: {surfaceArea: scalar('area'), status}
  };
  return {device, graph, word, scalar, props};
}

it('checks the analytic oracle against hand-derived geometry and field values', () => {
  // Half-opacity-to-peak contrast induces a crossing exactly halfway along the x axis.
  const opacity = 0.75;
  const level = (opacity * (Math.exp(-0.25) + Math.exp(-2.25))) / 2;
  const rectangle = referenceRectangle(0, [opacity], level)!;
  expect(rectangle).toEqual({axis: 0, minimum: [9, -3, 12], maximum: [9, -1, 14]});
  expect(referenceArea(rectangle)).toBe(4);
  expect(referencePointDistance([10, -4, 15], rectangle)).toBeCloseTo(Math.sqrt(3), 14);
  expect(referenceSegmentDistance([8, -2, 13], [10, -2, 13], rectangle)).toBe(0);
  expect(referenceSegmentDistance([10, -6, 11], [10, 0, 11], rectangle)).toBeCloseTo(
    Math.sqrt(2),
    14
  );
  expect(referencePlaneDistance([11, 0, 0], [-7, 0, 0], rectangle)).toBe(2);
  expect(referencePlaneDistance([0, -2, 0], [0, 3, 0], rectangle)).toBe(0);
  expect(referencePlaneDistance([0, 0, 0], [0, 0, 0], rectangle)).toBeNaN();
  expect(referenceSignedField(rectangle)).toEqual([-1, 1, -1, 1, -1, 1, -1, 1]);
  const perpendicular = referenceRectangle(1, [opacity], level)!;
  expect(referenceComparison(rectangle, perpendicular)).toBe(0);
  expect(
    referenceComparison(rectangle, {...rectangle, minimum: [12, -3, 12], maximum: [12, -1, 14]})
  ).toBe(3);

  const overlapping = referenceRectangle(0, PRIMARY_OPACITIES)!;
  const lowerOpacity = referenceRectangle(0, SECONDARY_OPACITIES)!;
  expect(referenceRectangle(0, PRIMARY_OPACITIES.slice(0, 1))).toBeUndefined();
  expect(referenceComparison(overlapping, lowerOpacity)).toBeGreaterThan(0.45);
  expect(referenceComparison(overlapping, lowerOpacity)).toBeLessThan(0.6);
  expect(referenceCornerTriangleDistance([0, 0, 0], [0, 0, 0], 1, 0.5)).toBeCloseTo(
    0.5 / Math.sqrt(3),
    14
  );
  expect(referenceCornerTriangleDistance([2, 0, 0], [0, 0, 0], 1, 0.5)).toBe(1.5);
  expect(referenceCornerTriangleDistance([0.25, 0.25, 0], [0, 0, 0], 1, 0.5)).toBe(0);
});

it('refuses unsupported spatial context, grid, frame and work budgets', () => {
  const {device, props, scalar} = makeFixture();
  try {
    const construct = (overrides: Partial<GPUSplatMeasurementProps>) =>
      new GPUSplatMeasurement({...props, ...overrides});
    expect(() =>
      construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}})
    ).toThrow(/^gpu-splat-measurement .*coordinate/);
    expect(() => construct({grid: undefined})).toThrow(/^gpu-splat-measurement grid must be given/);
    expect(() => construct({grid: {...GRID, dimensions: [1, 2, 2]}})).toThrow(
      /^gpu-splat-measurement grid\.dimensions must have at least 2 samples/
    );
    expect(() => construct({grid: {...GRID, dimensions: [128, 64, 64]}})).toThrow(
      /^gpu-splat-measurement grid cell count must be at most 262144/
    );
    expect(() => construct({grid: {...GRID, dimensions: [8193, 2, 2]}})).toThrow(
      /^gpu-splat-measurement grid\.dimensions\[0\] must be an integer in \[1, 8192\]/
    );
    expect(() => construct({grid: {...GRID, cellSize: 2 ** -30}})).toThrow(
      /^gpu-splat-measurement grid\.cellSize must be a finite number in/
    );
    expect(() => construct({grid: {...GRID, origin: [2 ** 20, 0, 0]}})).toThrow(
      /^gpu-splat-measurement grid\.origin\[0\] and grid\.cellSize must bound grid corners/
    );
    expect(() => construct({grid: {...GRID, origin: [1e6, 0, 0], cellSize: 0.125}})).toThrow(
      /keep cells distinguishable in float32/
    );
    expect(() => construct({supportSigma: Infinity})).toThrow(
      /^gpu-splat-measurement supportSigma must be a finite number/
    );
    expect(() => construct({supportSigma: '3' as unknown as number})).toThrow(
      /^gpu-splat-measurement supportSigma must be a finite number/
    );
    expect(() => construct({supportSigma: true as unknown as number})).toThrow(
      /^gpu-splat-measurement supportSigma must be a finite number/
    );
    expect(() => construct({supportSigma: 0})).toThrow(
      /^gpu-splat-measurement supportSigma must be positive with a finite normal float32 square/
    );
    expect(() => construct({isovalue: 0})).toThrow(
      /^gpu-splat-measurement isovalue must be a finite number in/
    );
    expect(() => construct({isovalue: 2 ** -101})).toThrow(
      /^gpu-splat-measurement isovalue must be a finite number in/
    );
    // For two terms, the accumulator unit is 2^-92 and the guarded floor is twice that.
    expect(construct({isovalue: 2 ** -91}).minimumIsovalue).toBe(2 ** -91);
    expect(() => construct({isovalue: 2 ** -92})).toThrow(/isovalue must be a finite number/);
    expect(() => getGPUSplatMeasurementParameterValues({isovalue: 2 ** -101}, GRID)).toThrow(
      /isovalue must be a finite number/
    );
    expect(() => construct({parameters: scalar('short-parameters')})).toThrow(
      /^gpu-splat-measurement parameters must have 6 rows/
    );
    expect(() => construct({maximumTriangles: 0})).toThrow(
      /^gpu-splat-measurement maximumTriangles must be an integer in \[1, 65536\]/
    );
    expect(() => construct({maximumVisitedNodes: 131072})).toThrow(
      /^gpu-splat-measurement maximumVisitedNodes must be an integer in \[1, 131071\]/
    );
    expect(() => construct({maximumReachCells: 9})).toThrow(
      /^gpu-splat-measurement maximumReachCells must be an integer in \[1, 8\]/
    );
    expect(() => construct({scene: undefined})).toThrow(
      /^gpu-splat-measurement scene must be given/
    );
    expect(() =>
      construct({scene: {...props.scene, opacities: scalar('short-opacities')}})
    ).toThrow(/^gpu-splat-measurement scene\.opacities must have 2 rows/);
    expect(
      Array.from(getGPUSplatMeasurementParameterValues({supportSigma: 2, isovalue: 0.25}, GRID))
    ).toEqual([7, -4, 11, 2, 2, 0.25]);
  } finally {
    device.destroy();
  }
});

it('refuses malformed query and output ports, unsupported status and aliasing', () => {
  const {device, graph, props, word, scalar} = makeFixture();
  try {
    const construct = (overrides: Partial<GPUSplatMeasurementProps>) =>
      new GPUSplatMeasurement({...props, ...overrides});
    const missingGeometry = {kind: 'point', positions: props.scene.positions} as const;
    expect(() => construct({queries: missingGeometry})).toThrow(
      /^gpu-splat-measurement queries and output\.queries must be supplied together/
    );
    expect(() => construct({comparisonScene: props.scene})).toThrow(
      /^gpu-splat-measurement comparisonScene and output\.comparison must be supplied together/
    );
    expect(() =>
      construct({queries: {kind: 'line'} as unknown as GPUSplatMeasurementProps['queries']})
    ).toThrow(/^gpu-splat-measurement queries\.kind must be 'point', 'segment' or 'plane'/);
    const short = createTransientView(graph, 'short', 'float32x3', 1);
    expect(() =>
      construct({queries: {kind: 'segment', starts: props.scene.positions, ends: short}})
    ).toThrow(/^gpu-splat-measurement queries\.ends must have 2 rows/);
    expect(() =>
      construct({queries: {kind: 'plane', origins: props.scene.positions, normals: short}})
    ).toThrow(/^gpu-splat-measurement queries\.normals must have 2 rows/);
    const tooMany = createTransientView(graph, 'large-queries', 'float32x3', 262145);
    expect(() => construct({queries: {kind: 'point', positions: tooMany}})).toThrow(
      /^gpu-splat-measurement queries row count must be at most 262144/
    );
    expect(() => construct({output: undefined})).toThrow(
      /^gpu-splat-measurement output must be given/
    );
    expect(() => construct({output: {status: props.output.status}})).toThrow(
      /^gpu-splat-measurement output must give at least one of surfaceArea/
    );
    expect(() =>
      construct({output: {...props.output, surfaceArea: props.scene.opacities}})
    ).toThrow(/^gpu-splat-measurement output\.surfaceArea must have 1 rows/);
    expect(() =>
      construct({
        output: {
          ...props.output,
          surfaceArea: word('wrong-area') as unknown as GraphDataView<'float32'>
        }
      })
    ).toThrow(/^gpu-splat-measurement output\.surfaceArea must be packed, uint32-aligned float32/);
    expect(() =>
      construct({
        output: {
          ...props.output,
          signedDistanceField: {
            distance: scalar('short-distance'),
            validity: word('short-validity')
          }
        }
      })
    ).toThrow(/^gpu-splat-measurement output\.signedDistanceField\.distance must have 8 rows/);
    expect(() =>
      construct({output: {...props.output, status: {...props.output.status, complete: undefined!}}})
    ).toThrow(/^gpu-splat-measurement output\.status\.complete must be given/);
    const unsupported = {...props.output.status, iterationLimitReached: word('unused')};
    expect(() => construct({output: {...props.output, status: unsupported}})).toThrow(
      /^gpu-splat-measurement output\.status\.iterationLimitReached is unsupported/
    );
    expect(() =>
      construct({
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.output.status.invalidCount}
        }
      })
    ).toThrow(/^gpu-splat-measurement .*output\.status/);

    const singleOpacity = graph.createDataView(props.scene.opacities.buffer, {
      format: 'float32',
      length: 1
    });
    expect(() => construct({output: {...props.output, surfaceArea: singleOpacity}})).toThrow(
      /^gpu-splat-measurement outputs must not share buffers with inputs: output\.surfaceArea conflicts with scene\.opacities/
    );
  } finally {
    device.destroy();
  }
});

it('accepts vertex-only optional colors and lets separate dispatches share disjoint output words', () => {
  const {device, graph, props, word} = makeFixture();
  try {
    const colorBuffer = graph.createTransientBuffer({
      id: 'vertex-colors',
      byteLength: 32,
      usage: Buffer.VERTEX
    });
    const colors = graph.createDataView(colorBuffer, {format: 'float32x4', length: 2});
    const resultBuffer = graph.createTransientBuffer({
      id: 'packed-results',
      byteLength: 12,
      usage: Buffer.STORAGE
    });
    const surfaceArea = graph.createDataView(resultBuffer, {
      format: 'float32',
      length: 1,
      byteOffset: 0
    });
    const distance = graph.createDataView(resultBuffer, {
      format: 'float32',
      length: 1,
      byteOffset: 4
    });
    const validity = word('comparison-valid');
    const packed = {
      ...props,
      scene: {...props.scene, colors},
      comparisonScene: props.scene,
      output: {surfaceArea, comparison: {distance, validity}, status: props.output.status}
    };

    expect(new GPUSplatMeasurement(packed).getCommandNodes(graph).length).toBeGreaterThan(0);
    const coBoundValidity = graph.createDataView(resultBuffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 8
    });
    expect(
      () =>
        new GPUSplatMeasurement({
          ...packed,
          output: {...packed.output, comparison: {distance, validity: coBoundValidity}}
        })
    ).toThrow(/output\.comparison\.(?:distance|validity).*aligned binding/);
    expect(
      () =>
        new GPUSplatMeasurement({
          ...packed,
          output: {...packed.output, surfaceArea: distance}
        })
    ).toThrow(/output\.(?:comparison\.distance|surfaceArea).*logical/);

    const foreignGraph = new GPUCommandGraph(device);
    const foreignColors = createTransientView(foreignGraph, 'foreign-color', 'float32x4', 2);
    const foreign = new GPUSplatMeasurement({
      ...packed,
      scene: {...props.scene, colors: foreignColors}
    });
    expect(() => foreign.getCommandNodes(graph)).toThrow(/views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it('captures nested bindings and bounds all declared nodes and BVH stacks', () => {
  const {device, graph, props, word, scalar} = makeFixture();
  try {
    const queries = {
      kind: 'plane',
      origins: props.scene.positions,
      normals: props.scene.scales
    } as const;
    const comparison = {distance: scalar('comparison'), validity: word('comparison-valid')};
    const signedDistanceField = {
      distance: createTransientView(graph, 'field', 'float32', 8),
      validity: createTransientView(graph, 'field-valid', 'uint32', 8)
    };
    const status = {...props.output.status, invalidParameters: word('invalid-parameters')};
    const originalComplete = status.complete;
    const contributor = new GPUSplatMeasurement({
      ...props,
      scene: {...props.scene, mask: createTransientView(graph, 'scene-mask', 'uint32', 2)},
      comparisonScene: {...props.scene},
      queries,
      output: {
        ...props.output,
        status,
        comparison,
        signedDistanceField,
        queries: {
          distance: createTransientView(graph, 'plane-distance', 'float32', 2),
          validity: createTransientView(graph, 'plane-valid', 'uint32', 2)
        }
      }
    });
    props.grid.dimensions[0] = 7;
    status.complete = word('replacement');
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const {configurations} = getParsedKernelSources(nodes);
    const traversal = configurations.filter(kernel => kernel.id.endsWith('-nearest'));
    expect(traversal).toHaveLength(3);
    for (const {source, constants} of traversal) {
      // Five possible triangles round up to eight leaves and a four-entry stack.
      expect(source).toContain('MEASUREMENT_STACK_LENGTH: u32 = 4u');
      expect(source).toContain('MEASUREMENT_VISIT_LIMIT: u32 = 15u');
      expect(source).toContain('row * 9u');
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
    expect(traversal.find(kernel => kernel.id.endsWith('-field-nearest'))?.source).toContain(
      'fma(vec3f(vec3u(column, row, layer)) + vec3f(0.5), vec3f(cellSize), origin)'
    );
    for (const {source, constants} of configurations.filter(
      kernel => kernel.id.endsWith('-localize') || kernel.id.endsWith('-publish-status')
    )) {
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
    const publish = nodes.find(node => node.id === 'gpu-splat-measurement-publish-status');
    expect(
      publish?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === originalComplete
      )
    ).toBe(true);
  } finally {
    device.destroy();
  }
});
