// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPURasterWatershedSegmentation,
  type GPURasterWatershedSegmentationProps
} from '../../../src/raster-analysis/gpu-raster-watershed-segmentation';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  CPURasterWatershedSegmentationOperation,
  computeRasterWatershedSegmentationOnCPU
} from '../../../src/raster-analysis/raster-watershed/cpu-raster-watershed-segmentation-operation';
import {
  GPURasterWatershedSegmentationOperation,
  type RasterWatershedSegmentationOperationProps
} from '../../../src/raster-analysis/raster-watershed/gpu-raster-watershed-segmentation-operation';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  EQUAL_SEEDS_SCENE,
  WATERSHED_SCENES,
  calculateScikitImageWatershed,
  type WatershedScene
} from './scikit-image-watershed-reference';

function computeWatershedTwin(
  scene: WatershedScene,
  method?: GPURasterWatershedSegmentationProps['method']
) {
  return computeRasterWatershedSegmentationOnCPU(
    {
      id: 'elevations',
      format: 'float32',
      values: Float32Array.from(scene.values),
      validity: scene.validity && Uint32Array.from(scene.validity),
      noDataValue: scene.noDataValue,
      scale: scene.scale,
      offset: scene.offset
    },
    Uint32Array.from(scene.markers),
    {
      grid: makeGPURasterMetadata({width: scene.width, height: scene.height}),
      connectivity: scene.connectivity,
      maximumSteps: scene.maximumSteps,
      method
    }
  );
}

function makeContributorProps(
  graph: GPUCommandGraph,
  cellCount = 4
): GPURasterWatershedSegmentationProps {
  return {
    grid: makeGPURasterMetadata({width: cellCount, height: 1}),
    input: {
      id: 'elevations',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'values', 'float32', cellCount)}
    },
    markers: createTransientView(graph, 'markers', 'uint32', cellCount),
    method: 'scikit-image',
    output: {
      labels: createTransientView(graph, 'labels', 'uint32', cellCount),
      status: {
        converged: createTransientView(graph, 'converged', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'iteration-limit', 'uint32', 1)
      }
    }
  };
}

const OPERATION_PROPS: RasterWatershedSegmentationOperationProps = {
  grid: makeGPURasterMetadata({width: 4, height: 1}),
  input: {id: 'elevations', format: 'float32', storage: {kind: 'buffer', values: 'values'}},
  markers: 'markers',
  method: 'scikit-image',
  output: {labels: 'labels', status: {converged: 'converged'}}
};

for (const {name, scene, labels} of WATERSHED_SCENES) {
  it(`matches the reference and hand-computed labels when ${name}`, () => {
    expect(calculateScikitImageWatershed(scene)).toEqual({
      labels,
      converged: [1],
      iterationLimitReached: [0]
    });
    const result = computeWatershedTwin(scene, 'scikit-image');
    expect(result.labels).toEqual(Uint32Array.from(labels));
    expect(result.converged).toEqual(Uint32Array.of(1));
    expect(result.iterationLimitReached).toEqual(Uint32Array.of(0));
  });
}

it('rounds halfway sums to nearest even in CPU calibration', () => {
  const scene = {...EQUAL_SEEDS_SCENE, values: [0, 0, 0, 1], offset: 2 ** 24};
  expect(computeWatershedTwin(scene, 'scikit-image').labels).toEqual(Uint32Array.of(90, 3, 70, 70));
});

it('rounds the CPU calibration multiply before adding', () => {
  // Both products round to 1 in float32. A fused multiply-add would leave the last
  // seed slightly higher and give the central pixel to seed 3.
  const lower = 1 - 2 ** -23;
  const higher = 1 - 2 ** -24;
  const scene = {
    ...EQUAL_SEEDS_SCENE,
    values: [lower, lower, lower, higher],
    scale: 1 + 2 ** -23,
    offset: -1
  };
  expect(computeWatershedTwin(scene, 'scikit-image').labels).toEqual(Uint32Array.of(90, 3, 70, 70));
});

it('keeps default FIFO seed ages and the explicit FIFO result', () => {
  const expected = Uint32Array.of(90, 3, 3, 70);
  expect(computeWatershedTwin(EQUAL_SEEDS_SCENE).labels).toEqual(expected);
  expect(computeWatershedTwin(EQUAL_SEEDS_SCENE, 'fifo').labels).toEqual(expected);
});

it('reports exhaustion one pop before the equal-seed flood finishes', () => {
  const scene = {...EQUAL_SEEDS_SCENE, maximumSteps: 3};
  const expected = {labels: [90, 3, 0xfffffffe, 70], converged: [0], iterationLimitReached: [1]};
  expect(calculateScikitImageWatershed(scene)).toEqual(expected);
  const result = computeWatershedTwin(scene, 'scikit-image');
  expect(result.labels).toEqual(Uint32Array.from(expected.labels));
  expect(result.converged).toEqual(Uint32Array.of(0));
  expect(result.iterationLimitReached).toEqual(Uint32Array.of(1));
  const completed = computeWatershedTwin({...scene, maximumSteps: 4}, 'scikit-image');
  expect(completed.labels).toEqual(Uint32Array.of(90, 3, 70, 70));
  expect(completed.converged).toEqual(Uint32Array.of(1));
  expect(completed.iterationLimitReached).toEqual(Uint32Array.of(0));
});

it('validates the new method, its grid cap, connectivity and flood budget at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const props = makeContributorProps(new GPUCommandGraph(device));
    expect(
      () =>
        new GPURasterWatershedSegmentation({
          ...props,
          method: 'unknown' as GPURasterWatershedSegmentationProps['method']
        })
    ).toThrow(
      "raster-watershed-segmentation method must be 'fifo', 'scikit-image' or 'minimum-spanning-forest'"
    );
    expect(() => new GPURasterWatershedSegmentation({...props, connectivity: 6 as 4})).toThrow(
      'raster-watershed-segmentation connectivity must be 4 or 8'
    );
    expect(() => new GPURasterWatershedSegmentation({...props, maximumIterations: 1})).toThrow(
      'raster-watershed-segmentation maximumIterations applies to the minimum-spanning-forest method only'
    );
    for (const maximumSteps of [0, 1.5]) {
      expect(() => new GPURasterWatershedSegmentation({...props, maximumSteps})).toThrow(
        'raster-watershed-segmentation maximumSteps must be a positive integer'
      );
    }
    expect(
      () =>
        new GPURasterWatershedSegmentation({
          ...props,
          method: 'minimum-spanning-forest',
          maximumSteps: 1
        })
    ).toThrow(
      'raster-watershed-segmentation maximumSteps applies to the fifo and scikit-image methods only'
    );
    expect(
      () =>
        new GPURasterWatershedSegmentation(makeContributorProps(new GPUCommandGraph(device), 16385))
    ).toThrow('raster-watershed-segmentation scikit-image grid cells must be at most 16384');
    expect(
      () =>
        new GPURasterWatershedSegmentation(makeContributorProps(new GPUCommandGraph(device), 16384))
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('validates GPU operation method and budgets before lowering', () => {
  expect(
    () =>
      new GPURasterWatershedSegmentationOperation({
        ...OPERATION_PROPS,
        method: 'unknown' as RasterWatershedSegmentationOperationProps['method']
      })
  ).toThrow(
    "raster-watershed-segmentation method must be 'fifo', 'scikit-image' or 'minimum-spanning-forest'"
  );
  expect(
    () => new GPURasterWatershedSegmentationOperation({...OPERATION_PROPS, maximumIterations: 1})
  ).toThrow(
    'raster-watershed-segmentation maximumIterations applies to the minimum-spanning-forest method only'
  );
  expect(
    () => new GPURasterWatershedSegmentationOperation({...OPERATION_PROPS, maximumSteps: 0})
  ).toThrow('raster-watershed-segmentation maximumSteps must be a positive integer');
  expect(
    () =>
      new GPURasterWatershedSegmentationOperation({
        ...OPERATION_PROPS,
        method: 'minimum-spanning-forest',
        maximumIterations: 33
      })
  ).toThrow('raster-watershed-segmentation maximumIterations must be an integer in [1, 32]');
});

it('requires exactly one buffer sample and validity flag per cell at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeContributorProps(graph);
    for (const length of [3, 5]) {
      const values = createTransientView(graph, `values-${length}`, 'float32', length);
      const validity = createTransientView(graph, `validity-${length}`, 'uint32', length);
      expect(
        () =>
          new GPURasterWatershedSegmentation({
            ...props,
            input: {...props.input, format: 'float32', storage: {kind: 'buffer', values}}
          })
      ).toThrow(
        'raster-watershed-segmentation input.storage.values must contain exactly one sample per pixel (4 rows)'
      );
      expect(
        () => new GPURasterWatershedSegmentation({...props, input: {...props.input, validity}})
      ).toThrow(
        'raster-watershed-segmentation input.validity must contain exactly one flag per pixel (4 rows)'
      );
    }
  } finally {
    device.destroy();
  }
});

const UNSUPPORTED_STATUS =
  'raster-watershed-segmentation output.status.complete has no writer; supported fields: converged, iterationLimitReached';

it('rejects a writable complete view before snapshotting the direct status', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeContributorProps(graph);
    const status = {
      ...props.output.status,
      complete: createTransientView(graph, 'complete', 'uint32', 1)
    };
    expect(
      () => new GPURasterWatershedSegmentation({...props, output: {...props.output, status}})
    ).toThrow(UNSUPPORTED_STATUS);
  } finally {
    device.destroy();
  }
});

for (const Operation of [
  GPURasterWatershedSegmentationOperation,
  CPURasterWatershedSegmentationOperation
]) {
  it(`${Operation.name} rejects an unsupported status resource name`, () => {
    const status = {...OPERATION_PROPS.output.status, complete: 'complete'};
    expect(
      () => new Operation({...OPERATION_PROPS, output: {...OPERATION_PROPS.output, status}})
    ).toThrow(UNSUPPORTED_STATUS);
  });
}

it('preflights storage-backed queue bytes before making command nodes', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPURasterWatershedSegmentation(makeContributorProps(graph, 64));
    Object.assign(device.limits, {
      maxComputeWorkgroupStorageSize: 0,
      maxStorageBufferBindingSize: 256
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /raster-watershed-segmentation scikit-image queue scratch needs 768 bytes/
    );
  } finally {
    device.destroy();
  }
});

for (const cellCount of [4, 1025]) {
  it(`captures method and connectivity for the ${cellCount}-cell heap shader`, () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const props: GPURasterWatershedSegmentationProps = {
        ...makeContributorProps(graph, cellCount),
        connectivity: 8
      };
      const contributor = new GPURasterWatershedSegmentation(props);
      props.method = 'fifo';
      props.connectivity = 4;
      const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      const source = kernels.find(kernel => kernel.id === contributor.id)?.source;
      expect(source).toMatch(/AGE_START \+ cell\] = age;\s*insertCell\(cell\);/);
      expect(source).toContain('age = 2u;');
      expect(source).toContain('abs(columnOffset) + abs(rowOffset) != distance');
      expect(source).toContain('max(bestCost, elevation[elevationOffset + neighbor])');
      expect(source).toContain('queueState[queueStateOffset + neighbor] = 1u;');
      expect(source).not.toContain('0x7f800000');
      expect(source).toContain(
        cellCount === 4 ? 'var<workgroup> queueState' : 'var<storage, read_write> queueState'
      );
    } finally {
      device.destroy();
    }
  });
}
