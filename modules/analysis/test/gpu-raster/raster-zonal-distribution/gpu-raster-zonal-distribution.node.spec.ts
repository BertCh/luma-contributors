// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getGPURasterZonalDistributionParameterValues,
  GPURasterZonalDistribution,
  type GPURasterZonalDistributionProps
} from '../../../src/raster-analysis/raster-zonal-distribution/index';
import {
  createNullWebGPUDevice,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {
  computeDistributionOnCPU,
  METADATA_ROUNDING_SCENES,
  NO_ZONE,
  SMALL_DISTRIBUTION_SCENE
} from './raster-zonal-distribution-oracle';

const ID = 'raster-zonal-distribution';

function createFixture(width = 3, height = 2, zoneCapacity = 2, device = createNullWebGPUDevice()) {
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `distribution-fixture-${nextView++}`, format, length);
  const cellCount = width * height;
  const props: GPURasterZonalDistributionProps = {
    grid: {width, height, affine: [1, 2, 10, 2, -1, 20], pixelInterpretation: 'area'},
    zones: view('uint32', cellCount),
    values: {
      id: 'data',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    },
    zoneCapacity,
    parameters: view('uint32', 1),
    histogramEdges: view('float32', 3),
    output: {
      histogram: view('uint32', 2 * zoneCapacity),
      median: view('float32', zoneCapacity),
      majority: view('float32', zoneCapacity),
      validity: view('uint32', zoneCapacity),
      validCount: view('uint32', zoneCapacity),
      status: {
        complete: view('uint32', 1),
        overflow: view('uint32', 1),
        invalidInput: view('uint32', 1),
        inputIncomplete: view('uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

it('refuses invalid layouts, output selections, and aliases at construction', () => {
  const {props, view} = createFixture();
  const {grid, output} = props;
  const cases: [object, string][] = [
    [{grid: {...grid, width: 0}}, 'grid dimensions must be positive integers'],
    [{grid: {...grid, width: 2 ** 26, height: 1}}, 'grid cell count'],
    [{grid: {...grid, affine: [1, 0, 0, 0, 0, 0]}}, 'values affine must be invertible'],
    [{zoneCapacity: 0}, 'zoneCapacity'],
    [{zoneCapacity: 2 ** 25}, 'zoneCapacity'],
    [{parameters: view('uint32', 2)}, 'parameters must have 1 rows'],
    [{parameters: view('float32', 1)}, 'parameters must be packed, uint32-aligned uint32'],
    [{zones: view('uint32', 5)}, 'zones must have 6 rows'],
    [{zones: view('float32', 6)}, 'zones must be packed, uint32-aligned uint32'],
    [{values: {...props.values, validity: view('uint32', 4)}}, 'data validity'],
    [{values: {...props.values, scale: 1e100}}, 'values.scale must fit in finite float32'],
    [{output: {}}, 'output must select at least one'],
    [{histogramEdges: undefined}, 'histogramEdges and output.histogram must be supplied together'],
    [{output: {...output, status: {}}}, 'output.status.invalidInput is required'],
    [{histogramEdges: view('float32', 1)}, 'histogramEdges bin count'],
    [{histogramEdges: view('uint32', 3)}, 'histogramEdges must be packed, uint32-aligned float32'],
    [{zoneCapacity: 2 ** 24, histogramEdges: view('float32', 4)}, 'output.histogram row count'],
    [{output: {...output, histogram: view('uint32', 3)}}, 'output.histogram must have 4 rows'],
    [{output: {...output, histogram: view('float32', 4)}}, 'output.histogram must be packed'],
    [{output: {...output, median: view('uint32', 2)}}, 'output.median must be packed'],
    [{output: {...output, majority: view('float32', 1)}}, 'output.majority must have 2 rows'],
    [{output: {...output, validity: view('uint32', 1)}}, 'output.validity must have 2 rows'],
    [{output: {...output, validCount: view('float32', 2)}}, 'output.validCount must be packed'],
    [
      {output: {...output, status: {...output.status, overflow: view('uint32', 2)}}},
      'output.status.overflow must have 1 rows'
    ],
    [
      {output: {...output, status: {...output.status, approximation: view('uint32', 1)}}},
      'output.status.approximation'
    ],
    [{producerOverflow: view('uint32', 2)}, 'producerOverflow must contain one uint32 row'],
    [
      {
        incompleteSources: [view('uint32', 1)],
        output: {...output, status: {invalidInput: output.status!.invalidInput}}
      },
      'requires the incomplete output'
    ],
    [{output: {...output, majority: output.median}}, 'logical byte ranges must not overlap']
  ];
  for (const [overrides, message] of cases) {
    expect(() => new GPURasterZonalDistribution({...props, ...overrides}), message).toThrow(
      new RegExp(`^${ID} .*?${message.replace(/[.*+?^\${}()|[\]\\]/g, '\\$&')}`)
    );
  }
  expect(getGPURasterZonalDistributionParameterValues()).toEqual(Uint32Array.of(NO_ZONE));
  expect(getGPURasterZonalDistributionParameterValues(0)).toEqual(Uint32Array.of(0));
  expect(() => getGPURasterZonalDistributionParameterValues(-1)).toThrow(
    /^raster-zonal-distribution ignoredZone must be an integer/
  );
});

it('matches hand-derived edge counts, exact medians, and tied modes in the independent oracle', () => {
  const ordinary = computeDistributionOnCPU(SMALL_DISTRIBUTION_SCENE);
  expect(ordinary.histogram).toEqual([2, 3, 1, 0, 2, 3, 1, 0, 1, 0, 0, 0]);
  expect(ordinary.median).toEqual([0, 8, 1, NaN]);
  expect(ordinary.majority).toEqual([0, 2, -2, NaN]);
  expect(ordinary.validCount).toEqual([7, 5, 2, 0]);
  expect(ordinary.validity).toEqual([1, 1, 1, 0]);
  expect(ordinary.overflow).toBe(1);
  expect(ordinary.complete).toBe(0);

  const invalid = computeDistributionOnCPU({
    ...SMALL_DISTRIBUTION_SCENE,
    edges: Float32Array.of(-8, -0, 0, 10)
  });
  expect(invalid.invalidInput).toBe(1);
  expect(invalid.histogram).toEqual(new Array(12).fill(0xffffffff));
  expect(invalid.median).toEqual(ordinary.median);

  const incomplete = computeDistributionOnCPU(SMALL_DISTRIBUTION_SCENE, 1);
  expect(incomplete.inputIncomplete).toBe(1);
  expect(incomplete.validCount).toEqual(new Array(4).fill(0xffffffff));
  expect(incomplete.validity).toEqual([0, 0, 0, 0]);
  expect(incomplete.majority).toEqual(new Array(4).fill(NaN));
});

it('counts the all-ones zone as overflow when another background ID is configured', () => {
  const result = computeDistributionOnCPU({
    width: 2,
    height: 1,
    zoneCapacity: 2,
    zones: Uint32Array.of(1, NO_ZONE),
    values: Float32Array.of(4, 6),
    mask: Uint32Array.of(1, 1),
    edges: Float32Array.of(0, 7),
    ignoredZone: 0
  });
  expect([result.overflow, result.complete]).toEqual([1, 0]);
  expect(result.validCount).toEqual([0, 1]);
});

it('rounds float32 no-data and calibration metadata before the CPU oracle uses it', () => {
  const noData = computeDistributionOnCPU(METADATA_ROUNDING_SCENES[0]);
  expect(noData.validCount).toEqual([0]);
  expect(noData.median).toEqual([NaN]);
  for (const scene of METADATA_ROUNDING_SCENES.slice(1)) {
    const calibrated = computeDistributionOnCPU(scene);
    expect(calibrated.validCount).toEqual([1]);
    expect(calibrated.median).toEqual([0]);
  }
});

it('snapshots ports and shapes, validates authored WGSL, and stays within the node budget', () => {
  const {graph, props, view} = createFixture();
  const contributor = new GPURasterZonalDistribution(props);
  const originalMedian = props.output.median;
  const originalParameters = props.parameters;
  props.zoneCapacity = 9;
  props.parameters = view('uint32', 2);
  props.output.median = view('float32', 9);
  props.output.status!.invalidInput = view('uint32', 2);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const summary = nodes.find(node => node.id === `${ID}-summary`);
  const destination = summary?.resources?.find(
    resource => 'buffer' in resource && resource.buffer === originalMedian
  );
  expect(destination?.usage).toBe('storage-read-write');
  const prepare = nodes.find(node => node.id === `${ID}-prepare`);
  expect(
    prepare?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === originalParameters
    )
  ).toBe(true);
  const pipelines = recordComputePipelines(nodes);
  const ownPipelines = pipelines.filter(
    pipeline => nodes.find(node => node.id === pipeline.id)?.workload?.operation === ID
  );
  expect(ownPipelines.length).toBeGreaterThan(0);
  for (const pipeline of ownPipelines) {
    expect(() => new WgslReflect(pipeline.source), pipeline.id).not.toThrow();
  }
  expect(pipelines.find(pipeline => pipeline.id === `${ID}-prepare`)?.source).toContain(
    'const ZONE_COUNT: u32 = 2u;'
  );
  expect(pipelines.find(pipeline => pipeline.id === `${ID}-bin-keys`)?.source).toContain(
    'upperBoundEdgeKeys(1u, BIN_COUNT + 1u, key)'
  );
  expect(nodes.find(node => node.id === `${ID}-grouped-c0-finish-modes`)?.workload?.operation).toBe(
    'GPUGroupStatistics'
  );
});

it('plans histogram-only and majority-only results without a separate raster order sort', () => {
  const histogramFixture = createFixture();
  const histogram = new GPURasterZonalDistribution({
    ...histogramFixture.props,
    output: {
      histogram: histogramFixture.props.output.histogram,
      status: {invalidInput: histogramFixture.props.output.status!.invalidInput}
    }
  });
  const histogramNodes = histogram.getCommandNodes(histogramFixture.graph);
  expect(histogramNodes.some(node => node.id.startsWith(`${ID}-histogram-counts-`))).toBe(true);
  expect(histogramNodes.some(node => node.id.includes('-sort-'))).toBe(false);

  const majorityFixture = createFixture();
  const majority = new GPURasterZonalDistribution({
    ...majorityFixture.props,
    histogramEdges: undefined,
    output: {majority: majorityFixture.props.output.majority}
  });
  const majorityNodes = majority.getCommandNodes(majorityFixture.graph);
  expect(majorityNodes.some(node => node.id === `${ID}-grouped-c0-finish-modes`)).toBe(true);
  expect(majorityNodes.some(node => node.id.startsWith(`${ID}-sort-`))).toBe(false);
});

it('falls back to local run reduction when the grouped capacity is too small', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'limits', {
    value: {...device.limits, maxStorageBufferBindingSize: 512}
  });
  const {graph, props} = createFixture(3, 2, 33, device);
  const contributor = new GPURasterZonalDistribution(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.some(node => node.id.startsWith(`${ID}-grouped-`))).toBe(false);
  expect(nodes.find(node => node.id === `${ID}-majority-tie-break`)?.workload?.operation).toBe(
    'GPUSegmentedReduction'
  );
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
});

it('leaves the graph reusable after a calibrated raster exceeds the conversion dispatch limit', () => {
  const {graph, props, view} = createFixture(524_281, 1);
  const rejected = new GPURasterZonalDistribution({
    ...props,
    values: {...props.values, scale: 1}
  });
  expect(() => graph.add(rejected)).toThrow(
    /^raster-zonal-distribution grid.width for raster band conversion must be at most 524280/
  );
  const corrected = new GPURasterZonalDistribution({
    ...props,
    grid: {...props.grid, width: 6},
    zones: view('uint32', 6),
    values: {
      id: 'data',
      format: 'float32',
      scale: 1,
      storage: {kind: 'buffer', values: view('float32', 6)}
    }
  });
  expect(() => graph.add(corrected)).not.toThrow();
});

it('plans a fixed radix-sized graph within the declared command budget', () => {
  const {graph, props} = createFixture(30, 20);
  const contributor = new GPURasterZonalDistribution(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.some(node => node.id.includes('sort-value-radix'))).toBe(true);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
});
