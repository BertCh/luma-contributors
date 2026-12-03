// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUContourBoxplotParameterValues,
  GPUContourBoxplot,
  type GPUContourBoxplotProps
} from '../../../src/raster-analysis/contour-boxplot/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  calibrationBoundaryScene,
  computeContourBoxplot,
  contourGrid,
  contourOutput,
  epsilonBoundaryScene,
  nestedScene,
  topologyScene
} from './contour-boxplot-oracle';

const ID = 'contour-boxplot-validation';

function fixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${serial++}`, format, length);
  const props = {
    id: ID,
    grid: contourGrid(3, 2),
    members: Array.from({length: 4}, (_, index) => ({
      id: `member-${index}`,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view('float32', 6)},
      validity: view('uint32', 6)
    })),
    parameters: view('float32', 2),
    maximumIterations: 3,
    output: contourOutput(view, 4, 6)
  } satisfies GPUContourBoxplotProps;
  const reject = (changes: Partial<GPUContourBoxplotProps>, message: RegExp) =>
    expect(() => new GPUContourBoxplot({...props, ...changes})).toThrow(message);
  return {device, graph, view, props, reject};
}

it('validates the raster, ensemble, round budget and band layout at construction', () => {
  const {device, view, props, reject} = fixture();
  try {
    const [first, ...others] = props.members;
    const rejectBand = (band: GPUContourBoxplotProps['members'][number], message: RegExp) =>
      reject({members: [band, ...others]}, message);
    reject(
      {grid: null as never},
      /^contour-boxplot-validation grid must describe a raster lattice/
    );
    reject(
      {grid: {...props.grid, width: 0}},
      /^contour-boxplot-validation grid dimensions must be positive integers/
    );
    reject(
      {grid: {...props.grid, width: 65537, height: 1}},
      /^contour-boxplot-validation grid cell count must be at most 65536/
    );
    reject(
      {grid: {...props.grid, affine: [1, 0, NaN, 0, 1, 0]}},
      /^contour-boxplot-validation grid affine must be six finite values/
    );
    reject(
      {grid: {...props.grid, affine: [0, 0, 0, 0, 0, 0]}},
      /^contour-boxplot-validation members\[0\] affine must be invertible/
    );
    reject({members: null as never}, /^contour-boxplot-validation members must be an array/);
    for (const count of [2, 17]) {
      reject(
        {members: Array.from({length: count}, () => first)},
        /^contour-boxplot-validation members length must be an integer in \[3, 16\]/
      );
    }
    for (const maximumIterations of [0, 1.5, 65]) {
      reject(
        {maximumIterations},
        /^contour-boxplot-validation maximumIterations must be an integer in \[1, 64\]/
      );
    }
    rejectBand(
      undefined as never,
      /^contour-boxplot-validation members\[0\] must be a buffer-backed band/
    );
    rejectBand(
      {...first, storage: {kind: 'texture'} as never},
      /^contour-boxplot-validation members\[0\].storage.kind must be buffer/
    );
    rejectBand(
      {...first, format: 'uint32'} as never,
      /^contour-boxplot-validation members\[0\].format must be float32/
    );
    rejectBand(
      {...first, storage: {...first.storage, values: view('uint32', 6) as never}},
      /^contour-boxplot-validation members\[0\].storage.values must be packed, uint32-aligned float32/
    );
    rejectBand(
      {...first, storage: {...first.storage, values: view('float32', 5)}},
      /^contour-boxplot-validation members\[0\].storage.values must have 6 rows/
    );
    rejectBand(
      {...first, validity: view('float32', 6) as never},
      /^contour-boxplot-validation members\[0\].validity must be packed, uint32-aligned uint32/
    );
    rejectBand(
      {...first, validity: view('uint32', 5)},
      /^contour-boxplot-validation members\[0\].validity must have 6 rows/
    );
    for (const name of ['scale', 'offset', 'noDataValue'] as const) {
      rejectBand(
        {...first, [name]: Number.MAX_VALUE},
        new RegExp(`^${ID} members\\[0\\].${name} must be a finite number`)
      );
    }
    for (const scale of [2 ** -130, -(2 ** -130), 2 ** -150]) {
      rejectBand(
        {...first, scale},
        /^contour-boxplot-validation members\[0\].scale must be zero or a normal float32 value after packing/
      );
    }
  } finally {
    device.destroy();
  }
});

it('validates packed parameters and exact output sizes, formats, and alias boundaries', () => {
  const {device, view, props, reject} = fixture();
  const {output} = props;
  try {
    reject(
      {parameters: view('uint32', 2) as never},
      /^contour-boxplot-validation parameters must be packed, uint32-aligned float32/
    );
    reject(
      {parameters: view('float32', 1)},
      /^contour-boxplot-validation parameters must have 2 rows/
    );
    reject({output: null as never}, /^contour-boxplot-validation output must contain/);
    reject(
      {output: {...output, topology: null as never}},
      /^contour-boxplot-validation output.topology must contain/
    );
    reject(
      {output: {...output, status: null as never}},
      /^contour-boxplot-validation output.status must contain/
    );
    reject(
      {output: {...output, median: view('uint32', 5)}},
      /^contour-boxplot-validation output.median must have 6 rows/
    );
    reject(
      {output: {...output, depth: view('uint32', 4) as never}},
      /^contour-boxplot-validation output.depth must be packed, uint32-aligned float32/
    );
    reject(
      {output: {...output, depth: view('float32', 3)}},
      /^contour-boxplot-validation output.depth must have 4 rows/
    );
    reject(
      {output: {...output, topology: {...output.topology, holeCounts: view('uint32', 3)}}},
      /^contour-boxplot-validation output.topology.holeCounts must have 4 rows/
    );
    reject(
      {output: {...output, status: {...output.status, validCount: view('uint32', 2)}}},
      /^contour-boxplot-validation output.status.validCount must have 1 rows/
    );
    const unsupported = {...output.status, overflow: view('uint32', 1)};
    reject(
      {output: {...output, status: unsupported}},
      /^contour-boxplot-validation output.status.overflow has no writer/
    );
    reject(
      {output: {...output, validity: props.members[0].validity}},
      /^contour-boxplot-validation outputs must not share buffers with inputs: output.validity conflicts with members\[0\].validity/
    );
    reject(
      {output: {...output, centralLower: output.median}},
      /^contour-boxplot-validation output.median .* and output.centralLower .* aligned binding byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it('packs the per-frame settings and rejects invalid parameter values', () => {
  const pack = getGPUContourBoxplotParameterValues;
  const destination = Float32Array.of(0, 0, 19);
  expect(pack({isovalue: -4, epsilon: 0.25}, destination)).toBe(destination);
  expect([...destination]).toEqual([-4, 0.25, 19]);
  expect([...pack({isovalue: 3})]).toEqual([3, 0]);
  expect(() => pack({isovalue: Infinity})).toThrow(
    /^getGPUContourBoxplotParameterValues isovalue must be a finite number/
  );
  for (const epsilon of [-0.25, 1.25, NaN]) {
    expect(() => pack({isovalue: 0, epsilon})).toThrow(
      /^getGPUContourBoxplotParameterValues epsilon must be a finite number in \[0, 1\]/
    );
  }
  expect(() => pack({isovalue: 0}, new Float32Array(1))).toThrow(
    /^getGPUContourBoxplotParameterValues target must hold 2 values/
  );
  expect(() => pack({isovalue: 0}, new Uint32Array(2) as never)).toThrow(
    /^getGPUContourBoxplotParameterValues destination must be a Float32Array/
  );
});

it('snapshots member, grid and output maps and bounds graph declarations', () => {
  const {device, graph, props, view} = fixture();
  try {
    const contributor = new GPUContourBoxplot(props);
    const originalComplete = props.output.status.complete;
    props.members.splice(1);
    props.grid.width = 800;
    const replacementComplete = view('uint32', 2);
    props.output.status.complete = replacementComplete;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const publication = nodes.find(node => node.id === `${ID}-publish-status`);
    expect(
      publication?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalComplete &&
          resource.usage === 'storage-read-write'
      )
    ).toBe(true);
    expect(
      publication?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === replacementComplete
      )
    ).toBe(false);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-threshold-3`)).toContain('1u << 3u');
    expect(sources.get(`${ID}-count-overlaps-0`)).toContain('tileStart < 6u');
    expect(sources.get(`${ID}-compare-with-pairs`)).toContain(
      'member != pair.x && member != pair.y'
    );
    expect(sources.get(`${ID}-member-3-background-mark-exterior`)).toContain('atomicOr');
    expect(sources.get(`${ID}-publish-status`)).toContain('hasDomain && !allConverged');
  } finally {
    device.destroy();
  }
});

it('captures three member references before a band getter shortens the source array', () => {
  const {device, graph, props, view} = fixture();
  try {
    props.members.pop();
    props.output = contourOutput(view, 3, 6);
    const first = props.members[0];
    const storage = first.storage;
    let storageReads = 0;
    Object.defineProperty(first, 'storage', {
      get() {
        storageReads++;
        props.members.pop();
        return storage;
      }
    });
    const contributor = new GPUContourBoxplot(props);
    expect(storageReads).toBe(1);
    expect(props.members).toHaveLength(2);
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    expect(sources.has(`${ID}-threshold-2`)).toBe(true);
    expect(sources.constantsById.get(`${ID}-rank-members`)?.['INVOCATION_COUNT']).toBe(3);
    expect(sources.get(`${ID}-rank-members`)).toContain('score / 1.0');
  } finally {
    device.destroy();
  }
});

it('gives nested shapes the closed-form pair counts and stable depth ties', () => {
  const result = computeContourBoxplot(nestedScene(), {isovalue: 0});
  expect(result.depth).toEqual([0, 0.4, 0.6, 0.6, 0.4, 0]);
  expect(result.rank).toEqual([4, 2, 0, 1, 3, 5]);
  expect(result.outliers).toEqual([1, 0, 0, 0, 0, 1]);
  expect(result.medianMember).toBe(2);
  expect(result.median.slice(0, 7)).toEqual([1, 1, 1, 0, 0, 0, 0]);
  expect(result.centralLower.slice(0, 7)).toEqual([1, 1, 1, 0, 0, 0, 0]);
  expect(result.centralUpper.slice(0, 7)).toEqual([1, 1, 1, 1, 0, 0, 0]);
  expect(result.nonOutlierUpper.slice(0, 7)).toEqual([1, 1, 1, 1, 1, 0, 0]);
});

it('compares one tenth against the exact value of packed float32 epsilon', () => {
  const result = computeContourBoxplot(epsilonBoundaryScene(), {
    isovalue: 0,
    epsilon: Float32Array.of(0.1)[0]
  });
  expect(result.depth).toEqual([1, 1, 1]);
  expect(result.outliers).toEqual([0, 0, 0]);
  expect(result.medianMember).toBe(0);
});

it('retains the unit residual from the calibrated affine product', () => {
  const scene = calibrationBoundaryScene();
  const result = computeContourBoxplot(scene, {isovalue: 0});
  expect(result.median).toEqual([1]);
  expect(result.componentCounts).toEqual([1, 1, 1]);
  expect(computeContourBoxplot(scene, {isovalue: 1}).median).toEqual([0]);
});

it('distinguishes two directional mismatch denominators and a strict epsilon', () => {
  const outside = {
    width: 6,
    height: 1,
    members: [
      {values: Float32Array.of(1, 1, 1, 1, 0, 0)},
      {values: Float32Array.of(1, 1, 1, 0, 1, 0)},
      {values: Float32Array.of(1, 1, 1, 0, 0, 1)}
    ]
  };
  expect(computeContourBoxplot(outside, {isovalue: 0, epsilon: 0.2}).depth).toEqual([0, 0, 0]);
  expect(computeContourBoxplot(outside, {isovalue: 0, epsilon: 0.25}).depth).toEqual([0, 0, 0]);
  expect(computeContourBoxplot(outside, {isovalue: 0, epsilon: 0.3}).depth).toEqual([1, 1, 1]);
  const inside = {
    ...outside,
    members: [outside.members[0], outside.members[0], {values: Float32Array.of(1, 1, 1, 0, 0, 0)}]
  };
  expect(computeContourBoxplot(inside, {isovalue: 0, epsilon: 0.25}).depth).toEqual([1, 1, 0]);
  expect(computeContourBoxplot(inside, {isovalue: 0, epsilon: 0.3}).depth).toEqual([1, 1, 1]);
});

it('counts four-connected foreground and opens eight-connected background through diagonal and nodata gaps', () => {
  const scene = topologyScene();
  const result = computeContourBoxplot(scene, {isovalue: 0});
  expect(result.validCount).toBe(33);
  expect(result.componentCounts).toEqual([2, 2, 1, 1]);
  expect(result.holeCounts).toEqual([1, 0, 0, 1]);
  scene.members[3].validity![2 + 2 * scene.width] = 0;
  const reopened = computeContourBoxplot(scene, {isovalue: 0});
  expect(reopened.validCount).toBe(32);
  expect(reopened.componentCounts).toEqual([2, 2, 1, 1]);
  expect(reopened.holeCounts).toEqual([0, 0, 0, 0]);
});
