// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {createGPULocalSpatialFrame} from '../../../src/analysis-core/contracts/spatial-frame';
import {
  GPUMapGeneralization,
  type GPUMapGeneralizationProps
} from '../../../src/gpu-spatial-analysis/map-generalization/gpu-map-generalization';
import {
  getGPUMapGeneralizationParameterValues,
  GPU_MAP_GENERALIZATION_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/map-generalization/map-generalization-parameters';
import {
  findUndeclaredCalls,
  stripWGSLComments,
  WGSL_RESERVED_WORDS
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  BUILDING_GROUPS,
  CANCELLATION_TRIANGLE,
  CENTROID_TRAPEZOID,
  CHAIN,
  COLLAPSE_FEATURES,
  GREEDY_SHORTFALL,
  INTERIOR_NEIGHBOUR,
  SHARED_EDGE,
  footprintGap,
  generalizeOnCPU,
  rectangle
} from './map-generalization-oracle';

function unusedComputeStorageBindings(code: string): string[] {
  // The builder takes each binding's address solely to keep it in the pipeline layout.
  const reflection = new WgslReflect(code.replace(/^\s*_\s*=\s*&\s*\w+\s*;/gm, ''));
  const reachable = new Set(
    reflection.entry.compute.flatMap(entry => entry.resources.map(resource => resource.name))
  );
  return reflection.storage.map(binding => binding.name).filter(name => !reachable.has(name));
}

function makeProps(featureCount = 4, vertexCount = 4 * featureCount) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let nextView = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${nextView++}`, format, length);
  const scalar = () => view('uint32', 1);
  const props: GPUMapGeneralizationProps = {
    mode: 'typification',
    positions: view('float32x2', vertexCount),
    ringOffsets: view('uint32', featureCount + 1),
    parameters: view('float32', GPU_MAP_GENERALIZATION_PARAMETER_LENGTH),
    output: {
      positions: view('float32x2', vertexCount),
      geometryOffsets: view('uint32', featureCount + 1),
      geometryTypes: view('uint32', featureCount),
      sourceFeatureRows: view('uint32', featureCount),
      representativeRows: view('uint32', featureCount),
      status: {
        count: scalar(),
        requiredCount: scalar(),
        overflow: scalar(),
        invalidCount: scalar(),
        unresolvedCount: scalar(),
        approximation: scalar(),
        complete: scalar()
      }
    }
  };
  return {graph, props, view};
}

it('refuses unknown modes, incompatible coordinate metrics and feature or vertex budgets', () => {
  const {props} = makeProps();
  expect(() => new GPUMapGeneralization({...props, mode: 'buffer' as typeof props.mode})).toThrow(
    /^map-generalization mode must be typification, aggregation or collapse/
  );
  expect(
    () =>
      new GPUMapGeneralization({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow(/^map-generalization spatialContext does not support longitude-latitude coordinates/);
  expect(
    () =>
      new GPUMapGeneralization({
        ...props,
        spatialContext: {coordinateSpace: 'planar', metric: 'none'}
      })
  ).toThrow(/^map-generalization spatialContext planar positions need the native metric/);
  for (const count of [0, 33]) {
    expect(() => new GPUMapGeneralization(makeProps(count, 3).props)).toThrow(
      /^map-generalization ringOffsets feature count must be an integer in \[1, 32\]/
    );
  }
  for (const count of [2, 69]) {
    expect(() => new GPUMapGeneralization(makeProps(4, count).props)).toThrow(
      /^map-generalization positions rows must be an integer in \[3, 68\]/
    );
  }
});

it('accepts both named local projections for collapse and keeps the distance-only frame checks', () => {
  const {props} = makeProps();
  for (const kind of ['azimuthal-equidistant', 'lambert-equal-area'] as const) {
    const frame = createGPULocalSpatialFrame({kind, origin: [10, 20]});
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters',
      frame
    } as const;
    expect(
      new GPUMapGeneralization({...props, mode: 'collapse', spatialContext}).spatialContext.frame
    ).toEqual(frame);
    for (const mode of ['typification', 'aggregation'] as const) {
      const construct = () => new GPUMapGeneralization({...props, mode, spatialContext});
      if (kind === 'lambert-equal-area') {
        expect(construct).toThrow(/^map-generalization spatialContext measures distance/);
      } else {
        expect(construct().spatialContext.frame).toEqual(frame);
      }
    }
  }
  expect(
    () =>
      new GPUMapGeneralization({
        ...props,
        mode: 'collapse',
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {kind: 'crs', id: 'angular-frame', crs: 'EPSG:4326'}
        }
      })
  ).toThrow(/^map-generalization spatialContext frame units degrees are angular/);
  expect(
    () =>
      new GPUMapGeneralization({
        ...props,
        mode: 'collapse',
        spatialContext: {coordinateSpace: 'planar', metric: 'none'}
      })
  ).toThrow(/^map-generalization spatialContext planar positions need the native metric/);
});

it('validates packed input and exact output layouts, including every named scalar', () => {
  const {props, view} = makeProps();
  const {output} = props;
  for (const field of ['positions', 'ringOffsets', 'parameters'] as const) {
    const wrongFormat = field === 'ringOffsets' ? 'float32' : 'uint32';
    expect(
      () =>
        new GPUMapGeneralization({
          ...props,
          [field]: view(wrongFormat, props[field].length)
        })
    ).toThrow(new RegExp(`^map-generalization ${field} must be packed, uint32-aligned`));
  }
  expect(() => new GPUMapGeneralization({...props, parameters: view('float32', 4)})).toThrow(
    /^map-generalization parameters must have 5 rows/
  );
  expect(() => new GPUMapGeneralization({...props, output: undefined!})).toThrow(
    /^map-generalization output must be a port map/
  );
  expect(
    () => new GPUMapGeneralization({...props, output: {...output, status: undefined!}})
  ).toThrow(/^map-generalization output\.status must contain the supported one-row uint32 ports/);
  const unsupported = {...output.status, candidateOverflow: view('uint32', 1)};
  expect(
    () => new GPUMapGeneralization({...props, output: {...output, status: unsupported}})
  ).toThrow(/^map-generalization output\.status\.candidateOverflow is unsupported/);
  for (const field of [
    'positions',
    'geometryOffsets',
    'geometryTypes',
    'sourceFeatureRows',
    'representativeRows'
  ] as const) {
    const wrongFormat = field === 'positions' ? 'uint32' : 'float32';
    expect(
      () =>
        new GPUMapGeneralization({
          ...props,
          output: {...output, [field]: view(wrongFormat, output[field].length)}
        })
    ).toThrow(new RegExp(`^map-generalization output\\.${field} must be packed, uint32-aligned`));
    expect(
      () =>
        new GPUMapGeneralization({
          ...props,
          output: {...output, [field]: view(output[field].format, 1)}
        })
    ).toThrow(
      new RegExp(`^map-generalization output\\.${field} must have ${output[field].length} rows`)
    );
  }
  for (const field of Object.keys(output.status)) {
    expect(
      () =>
        new GPUMapGeneralization({
          ...props,
          output: {...output, status: {...output.status, [field]: undefined}}
        })
    ).toThrow(new RegExp(`^map-generalization output\\.status\\.${field} must be one packed view`));
    expect(
      () =>
        new GPUMapGeneralization({
          ...props,
          output: {...output, status: {...output.status, [field]: view('float32', 1)}}
        })
    ).toThrow(
      new RegExp(
        `^map-generalization output\\.status\\.${field} must be packed, uint32-aligned uint32`
      )
    );
    expect(
      () =>
        new GPUMapGeneralization({
          ...props,
          output: {...output, status: {...output.status, [field]: view('uint32', 2)}}
        })
    ).toThrow(new RegExp(`^map-generalization output\\.status\\.${field} must have 1 rows`));
  }
});

it('refuses aliasing, wrong-graph inputs, and oversized device scratch before allocation', () => {
  const {props, graph} = makeProps();
  expect(
    () =>
      new GPUMapGeneralization({
        ...props,
        output: {...props.output, positions: props.positions}
      })
  ).toThrow(
    /^map-generalization outputs must not share buffers with inputs: output\.positions conflicts with positions/
  );
  expect(
    () =>
      new GPUMapGeneralization({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.output.status.invalidCount}
        }
      })
  ).toThrow(
    /^map-generalization output\.status\.invalidCount and output\.status\.complete must not overlap/
  );
  expect(() => new GPUMapGeneralization(props).getCommandNodes(makeProps().graph)).toThrow(
    /^map-generalization views must belong to the target graph/
  );
  const contributor = new GPUMapGeneralization({...props, mode: 'collapse'});
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 1024});
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  try {
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^map-generalization map generalization scratch needs 2048 bytes in one binding \(limit 1024\)/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
  }
});

it('packs scale linearly for lengths and quadratically for area, and rejects invalid values', () => {
  expect(
    Array.from(
      getGPUMapGeneralizationParameterValues({
        targetScale: 10,
        minimumArea: 2,
        minimumSeparation: 3,
        minimumWidth: 4,
        aggregationDistance: 5,
        targetFeatureCount: 6
      })
    )
  ).toEqual([200, 30, 40, 50, 6]);
  expect(Array.from(getGPUMapGeneralizationParameterValues({targetScale: 1}))).toEqual([
    0, 0, 0, 0, 1
  ]);
  const halfway = 1 + 2 ** -24;
  expect(
    getGPUMapGeneralizationParameterValues({
      targetScale: halfway,
      minimumSeparation: halfway
    })[1]
  ).toBe(1 + 2 ** -23);
  for (const [field, value] of [
    ['targetScale', 0],
    ['minimumArea', -1],
    ['minimumSeparation', NaN],
    ['minimumWidth', Infinity],
    ['aggregationDistance', -1],
    ['targetFeatureCount', 2.5]
  ] as const) {
    expect(() => getGPUMapGeneralizationParameterValues({targetScale: 1, [field]: value})).toThrow(
      new RegExp(`^map-generalization ${field} must be`)
    );
  }
  for (const field of [
    'minimumArea',
    'minimumSeparation',
    'minimumWidth',
    'aggregationDistance'
  ] as const) {
    expect(() =>
      getGPUMapGeneralizationParameterValues({targetScale: 1024, [field]: 2 ** 49})
    ).toThrow(new RegExp(`^map-generalization ${field} in native units must be`));
  }
});

it.each([
  'typification',
  'aggregation',
  'collapse'
] as const)('declares bounded %s kernels and snapshots the view maps', mode => {
  const {props, graph} = makeProps(32, 32 * 17);
  props.mode = mode;
  const contributor = new GPUMapGeneralization(props);
  props.mode = 'typification';
  props.output.status.complete = undefined!;
  props.output.positions = undefined!;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const kernels = getParsedKernelSources(nodes).configurations;
  const variants = kernels.map(kernel => kernel.id);
  expect(variants).toContain('map-generalization-publish-features');
  const classify = kernels.find(kernel => kernel.id === 'map-generalization-classify-rings');
  expect(classify?.source).toContain('orientExactDeterminant(start, ending, position)');
  expect(classify?.source).toContain('orientExactDeterminant(origin, start, ending)');
  if (mode === 'aggregation') {
    expect(variants).toContain('map-generalization-weak-components-initialize');
    expect(variants).toContain('map-generalization-component-edges');
    expect(variants).toContain('map-generalization-hull-vertex-positions');
    expect(variants).toContain('map-generalization-screen-aggregation');
    const hook = nodes.find(
      node => node.id === 'map-generalization-weak-components-iteration-32-hook'
    );
    expect(hook?.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
  } else if (mode === 'collapse') {
    expect(variants).toContain('map-generalization-skeleton-events');
    expect(variants).toContain('map-generalization-screen-collapse');
  } else {
    expect(variants).toContain('map-generalization-grid-priorities');
    expect(variants).toContain('map-generalization-select-grid-features');
  }
  for (const {id, source} of kernels.filter(
    kernel => kernel.operation === 'GPUMapGeneralization'
  )) {
    const code = stripWGSLComments(source);
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    expect(findUndeclaredCalls(code), id).toEqual([]);
    expect(unusedComputeStorageBindings(code), id).toEqual([]);
    for (const match of code.matchAll(/\b(?:var(?:\s*<[^>]+>)?|let|fn|struct|const)\s+(\w+)/g)) {
      expect(WGSL_RESERVED_WORDS.has(match[1]), `${id} uses reserved word ${match[1]}`).toBe(false);
    }
  }
});

it('ignores explanatory calls and detects a binding referenced only by layout code and a dead helper', () => {
  const code = stripWGSLComments(`
// Adds (values from the buffer).
@group(0) @binding(0) var<storage, read> inputValues: array<u32>;
@group(0) @binding(1) var<storage, read_write> resultValues: array<u32>;
fn loadValue() -> u32 { return inputValues[0u]; }
@compute @workgroup_size(1) fn main() {
  _ = &inputValues;
  resultValues[0u] = 7u;
}
`);
  expect(findUndeclaredCalls(code)).toEqual([]);
  expect(unusedComputeStorageBindings(code)).toEqual(['inputValues']);
  expect(unusedComputeStorageBindings(code.replace('7u', 'loadValue()'))).toEqual([]);
});

it('selects across cells first and reports a separation-limited target', () => {
  const balanced = generalizeOnCPU(BUILDING_GROUPS, 'typification', {
    targetScale: 1,
    targetFeatureCount: 2
  });
  expect(balanced.sourceFeatureRows).toEqual([1, 2]);
  expect(balanced.representativeRows).toEqual([0xffffffff, 0, 1, 0xffffffff]);
  const constrained = generalizeOnCPU(BUILDING_GROUPS, 'typification', {
    targetScale: 1,
    targetFeatureCount: 4,
    minimumSeparation: 1
  });
  expect(constrained.sourceFeatureRows).toEqual([1, 2, 3]);
  expect(constrained.status).toMatchObject({complete: 0, unresolvedCount: 1});
});

it('reports a greedy shortfall even when the two outer buildings form a feasible selection', () => {
  const [left, middle, right] = GREEDY_SHORTFALL;
  expect([
    footprintGap(left, middle),
    footprintGap(middle, right),
    footprintGap(left, right)
  ]).toEqual([2, 4, 8]);
  const result = generalizeOnCPU(GREEDY_SHORTFALL, 'typification', {
    targetScale: 1,
    targetFeatureCount: 2,
    minimumSeparation: 4
  });
  expect(result.sourceFeatureRows).toEqual([1]);
  expect(result.status).toMatchObject({complete: 0, unresolvedCount: 1});
});

it('aggregates transitively across exact thresholds and rejects a hull containing a nonmember', () => {
  const settings = {targetScale: 2, aggregationDistance: 0.5};
  const chain = generalizeOnCPU(CHAIN, 'aggregation', settings);
  expect(chain.sourceFeatureRows).toEqual([0, 3]);
  expect(chain.representativeRows).toEqual([0, 0, 0, 1]);
  expect(chain.geometryOffsets).toEqual([0, 4, 8]);
  expect(chain.positions.slice(0, 8)).toEqual([0, 0, 8, 0, 8, 2, 0, 2]);

  const blocked = generalizeOnCPU(INTERIOR_NEIGHBOUR, 'aggregation', settings);
  expect(blocked.sourceFeatureRows).toEqual([0, 1, 2]);
  expect(blocked.status).toMatchObject({complete: 0, unresolvedCount: 1});
});

it('uses the area centroid before the width rule and tests the terminal ridge against neighbours', () => {
  const settings = {targetScale: 2, minimumArea: 1, minimumWidth: 1.5};
  const free = generalizeOnCPU(COLLAPSE_FEATURES, 'collapse', settings);
  expect(free.geometryTypes).toEqual([1, 2, 3, 3]);
  expect(free.geometryOffsets).toEqual([0, 1, 3, 7, 11]);
  expect(free.positions.slice(0, 6)).toEqual([1, 2 / 3, 11, 1, 19, 1]);
  const blocked = generalizeOnCPU(COLLAPSE_FEATURES, 'collapse', {
    ...settings,
    minimumSeparation: 1
  });
  expect(blocked.geometryTypes).toEqual([1, 3, 3, 3]);
  expect(blocked.status).toMatchObject({complete: 0, unresolvedCount: 1});
});

it('derives distinct area centroids for a cancellation-prone triangle and a trapezoid', () => {
  const settings = {targetScale: 1, minimumArea: 10};
  const triangle = generalizeOnCPU([CANCELLATION_TRIANGLE], 'collapse', settings);
  expect(triangle.geometryTypes).toEqual([1]);
  expect(triangle.positions).toEqual([16389, 16387]);
  const trapezoid = generalizeOnCPU([CENTROID_TRAPEZOID], 'collapse', settings);
  expect(trapezoid.geometryTypes).toEqual([1]);
  expect(trapezoid.positions).toEqual([14 / 9, 8 / 9]);
});

it('protects a shared edge when only one polygon meets the collapse threshold', () => {
  const result = generalizeOnCPU(SHARED_EDGE, 'collapse', {targetScale: 1, minimumArea: 2});
  expect(result.geometryTypes).toEqual([3, 3]);
  expect(result.positions).toEqual([0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 3, 0, 3, 2, 1, 2]);
  expect(result.status).toMatchObject({count: 2, invalidCount: 0, complete: 0, unresolvedCount: 1});
});

it('uses the lexicographically first corner-to-centre arc for a square', () => {
  const square = rectangle(0, 0, 2, 2);
  const result = generalizeOnCPU([[...square.slice(1), square[0]].reverse()], 'collapse', {
    targetScale: 1,
    minimumWidth: 3
  });
  expect(result.geometryTypes).toEqual([2]);
  expect(result.positions).toEqual([0, 0, 1, 1]);
});
