// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPURasterSuperpixels,
  type GPURasterSuperpixelsProps
} from '../../../src/raster-analysis/superpixels/gpu-raster-superpixels';
import {GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH} from '../../../src/raster-analysis/superpixels/superpixels-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  enumerateRefinement,
  makeConnectivityBudgetScene,
  makeLastClassRefinementScene,
  makeMulticellRefinementScene,
  makeSeparatedRefinementScene,
  makeSingleFaceRefinementScene,
  MISSING_CLASS
} from './superpixel-refinement-reference';
import {makeRefinementOutput} from './superpixel-refinement-test-utils';
import {makeGrid, makeOutput} from './superpixels-test-utils';

const ID = 'superpixel-refinement-check';
const CELL_COUNT = 16;

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `test-view-${viewCount++}`, format, length);
  const refinement = {
    seeds: view('uint32', CELL_COUNT),
    weights: view('float32x2', CELL_COUNT),
    classCount: 2,
    maximumIterations: 3
  };
  const classes = makeRefinementOutput(length => view('uint32', length), CELL_COUNT);
  const output = {...makeOutput(length => view('uint32', length), CELL_COUNT), refinement: classes};
  const props = {
    id: ID,
    grid: makeGrid(8, 2),
    bands: [
      {
        id: 'feature',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: view('float32', CELL_COUNT)
        }
      }
    ],
    seedSpacing: 1,
    maximumIterations: 2,
    parameters: view('float32', GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH),
    refinement,
    output
  } satisfies GPURasterSuperpixelsProps;
  return {device, graph, props, refinement, classes, view};
}

it('enumerates bottleneck paths, preserves right-edge wrap isolation and distinguishes bounded ties', () => {
  const scene = makeSeparatedRefinementScene();
  const first = enumerateRefinement(scene, 1);
  expect(first.status).toEqual({
    iterationCount: 1,
    converged: 0,
    iterationLimitReached: 1,
    complete: 0,
    unresolvedCount: 6,
    invalidCount: 0
  });
  expect(first.classLabels.slice(0, 9)).toEqual([
    0,
    0,
    MISSING_CLASS,
    1,
    1,
    MISSING_CLASS,
    MISSING_CLASS,
    MISSING_CLASS,
    0
  ]);
  expect(first.diagnostics[2]).toBe(2);
  expect(enumerateRefinement(scene, 2).diagnostics[2]).toBe(3);
  expect(enumerateRefinement(scene, 2).diagnostics[10]).toBe(2);
  const stable = enumerateRefinement(scene, 8);
  expect(stable.status).toEqual({
    iterationCount: 4,
    converged: 1,
    iterationLimitReached: 0,
    complete: 0,
    unresolvedCount: 6,
    invalidCount: 0
  });
  expect(stable.diagnostics).toEqual([1, 1, 3, 1, 1, 0, 2, 2, 1, 0, 3, 0, 0, 0, 2, 2]);
  expect(
    enumerateRefinement(scene, 0).classLabels.filter(label => label !== MISSING_CLASS)
  ).toEqual([0, 1]);
  const resolved = enumerateRefinement(makeSeparatedRefinementScene('resolved'), 8);
  expect(resolved.classLabels).toEqual([
    0,
    0,
    0,
    1,
    1,
    MISSING_CLASS,
    1,
    1,
    0,
    MISSING_CLASS,
    0,
    MISSING_CLASS,
    MISSING_CLASS,
    MISSING_CLASS,
    1,
    1
  ]);
  expect(resolved.status.complete).toBe(1);
  const disabled = enumerateRefinement(makeSeparatedRefinementScene('disabled'), 8);
  expect(disabled.diagnostics[8]).toBe(2);
  expect(disabled.status.invalidCount).toBe(0);
});

it('uses the strongest region contact and holds clamped and conflicting seeds', () => {
  const result = enumerateRefinement(makeMulticellRefinementScene(), 8);
  expect(result.classLabels).toEqual([0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]);
  const conflict = enumerateRefinement(makeMulticellRefinementScene(true), 8);
  expect(conflict.diagnostics).toEqual([4, 4, 1, 1, 1, 1, 4, 4, 1, 1, 1, 1]);
  expect(conflict.status.unresolvedCount).toBe(1);
  expect(conflict.status.invalidCount).toBe(0);
  const rejected = enumerateRefinement(makeSeparatedRefinementScene('invalid'), 8);
  expect(rejected.diagnostics[1]).toBe(5);
  // Row 1 contains both a bad seed and a NaN face. Row 14 has only a negative face.
  expect(rejected.status.invalidCount).toBe(2);
});

it('enumerates class 7 support through a single hop and excludes rejected faces from all paths', () => {
  const lastClass = makeLastClassRefinementScene();
  expect(enumerateRefinement(lastClass, 0).classLabels.slice(14)).toEqual([7, MISSING_CLASS]);
  const oneHop = enumerateRefinement(lastClass, 1);
  expect(oneHop.classLabels).toEqual([...Array(14).fill(MISSING_CLASS), 7, 7]);
  expect(oneHop.status.iterationLimitReached).toBe(1);
  for (const weight of [NaN, -1]) {
    const rejected = enumerateRefinement(makeSingleFaceRefinementScene(weight), 4);
    expect(rejected.classLabels).toEqual([0, MISSING_CLASS]);
    expect(rejected.status.invalidCount).toBe(1);
    expect(rejected.status.unresolvedCount).toBe(1);
  }
  expect(enumerateRefinement(makeSingleFaceRefinementScene(1), 4).classLabels).toEqual([0, 0]);
});

it('distinguishes clamped provisional regions from a joined region with conflicting seeds', () => {
  const partial = enumerateRefinement(makeConnectivityBudgetScene(false), 4, false);
  expect(partial.classLabels).toEqual([0, MISSING_CLASS, 1, 0, 0, 1]);
  expect(partial.status).toMatchObject({converged: 1, complete: 0, unresolvedCount: 0});
  const joined = enumerateRefinement(makeConnectivityBudgetScene(true), 4);
  expect(joined.classLabels).toEqual(Array(6).fill(MISSING_CLASS));
  expect(joined.diagnostics).toEqual([4, 0, 4, 4, 4, 4]);
  expect(joined.status.unresolvedCount).toBe(1);
});

it('validates refinement configuration and input layouts by port', () => {
  const {device, props, refinement, view} = makeFixture();
  try {
    const invalid = (patch: Partial<GPURasterSuperpixelsProps>, message: string) =>
      expect(() => new GPURasterSuperpixels({...props, ...patch})).toThrow(`${ID} ${message}`);
    const invalidRefinement = (patch: Partial<typeof refinement>, message: string) =>
      invalid({refinement: {...refinement, ...patch}}, message);
    invalid({connectivity: 'none'}, 'refinement requires connectivity 4');
    invalid({refinement: undefined}, 'output.refinement requires refinement');
    invalid(
      {output: {...props.output, refinement: undefined}},
      'output.refinement must be an object with classLabels, validity, diagnostics and status'
    );
    for (const classCount of [0, 1.5, 9]) {
      invalidRefinement({classCount}, 'refinement.classCount must be an integer in [1, 8]');
    }
    for (const maximumIterations of [-1, 1.5, 65]) {
      invalidRefinement(
        {maximumIterations},
        'refinement.maximumIterations must be an integer in [0, 64]'
      );
    }
    invalidRefinement({seeds: undefined}, 'refinement.seeds must be one packed view');
    invalidRefinement({seeds: view('uint32', 15)}, 'refinement.seeds must have 16 rows');
    invalidRefinement(
      {seeds: view('float32', CELL_COUNT) as unknown as typeof refinement.seeds},
      'refinement.seeds must be packed, uint32-aligned uint32 GPU data'
    );
    invalidRefinement({weights: undefined}, 'refinement.weights must be one packed view');
    invalidRefinement({weights: view('float32x2', 15)}, 'refinement.weights must have 16 rows');
    invalidRefinement(
      {weights: view('float32', CELL_COUNT) as unknown as typeof refinement.weights},
      'refinement.weights must be packed, uint32-aligned float32x2 GPU data'
    );
  } finally {
    device.destroy();
  }
});

it('identifies malformed input, output and status records before capturing fields', () => {
  const {device, props, refinement, classes} = makeFixture();
  try {
    for (const value of [null, false]) {
      expect(
        () =>
          new GPURasterSuperpixels({
            ...props,
            refinement: value as unknown as typeof refinement
          })
      ).toThrow(
        /^superpixel-refinement-check refinement must be an object with seeds, weights and classCount$/
      );
      expect(
        () =>
          new GPURasterSuperpixels({
            ...props,
            output: {...props.output, refinement: value as unknown as typeof classes}
          })
      ).toThrow(
        /^superpixel-refinement-check output\.refinement must be an object with classLabels, validity, diagnostics and status$/
      );
      expect(
        () =>
          new GPURasterSuperpixels({
            ...props,
            output: {
              ...props.output,
              refinement: {...classes, status: value as unknown as typeof classes.status}
            }
          })
      ).toThrow(
        /^superpixel-refinement-check output\.refinement\.status must be an object with one-row uint32 views$/
      );
    }
  } finally {
    device.destroy();
  }
});

it('validates refinement rasters, named status destinations, and output aliases', () => {
  const {device, props, classes, view} = makeFixture();
  try {
    const invalid = (patch: Partial<typeof classes>, message: string | RegExp) =>
      expect(
        () =>
          new GPURasterSuperpixels({
            ...props,
            output: {...props.output, refinement: {...classes, ...patch}}
          })
      ).toThrow(message);
    for (const field of ['classLabels', 'validity', 'diagnostics'] as const) {
      invalid({[field]: view('uint32', 15)}, `${ID} output.refinement.${field} must have 16 rows`);
    }
    invalid(
      {status: undefined},
      `${ID} output.refinement.status must be an object with one-row uint32 views`
    );
    for (const field of Object.keys(classes.status) as (keyof typeof classes.status)[]) {
      invalid(
        {status: {...classes.status, [field]: view('uint32', 2)}},
        `${ID} output.refinement.status.${field} must have 1 rows`
      );
    }
    const unsupported = {...classes.status, approximation: view('uint32', 1)};
    invalid(
      {status: unsupported},
      /^superpixel-refinement-check .*output\.refinement\.status\.approximation/
    );
    invalid(
      {classLabels: props.refinement.seeds},
      `${ID} outputs must not share buffers with inputs: output.refinement.classLabels conflicts with refinement.seeds`
    );
    invalid(
      {validity: props.output.validity},
      /^superpixel-refinement-check .*output\.validity.*output\.refinement\.validity/
    );
    invalid(
      {diagnostics: classes.classLabels},
      /^superpixel-refinement-check .*output\.refinement\.classLabels.*output\.refinement\.diagnostics/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots the refinement schema and gates the two data-sized passes in each round', () => {
  const {device, graph, props, refinement, classes, view} = makeFixture();
  try {
    const originalSeeds = refinement.seeds;
    const originalComplete = classes.status.complete;
    const contributor = new GPURasterSuperpixels(props);
    const base = new GPURasterSuperpixels({
      ...props,
      refinement: undefined,
      output: {...props.output, refinement: undefined}
    });
    refinement.classCount = 8;
    refinement.maximumIterations = 64;
    refinement.seeds = view('uint32', 1);
    classes.status.complete = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    // At this size each of the two scalar reductions has one level and one publication.
    expect(nodes.length - base.estimatedCommandNodeCount).toBe(7 + 3 * 3 + 4);
    const gated = nodes.filter(node => /-refinement-(offer|commit)-/.test(node.id));
    expect(gated).toHaveLength(6);
    for (const node of gated) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    expect(nodes.find(node => node.id === `${ID}-refinement-offer-0`)?.condition).toMatchObject({
      byteOffset: 0
    });
    expect(nodes.find(node => node.id === `${ID}-refinement-commit-0`)?.condition).toMatchObject({
      byteOffset: 12
    });
    const gather = nodes.find(node => node.id === `${ID}-refinement-gather-inputs`);
    expect(
      gather?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalSeeds &&
          resource.usage === 'storage-read'
      )
    ).toBe(true);
    const publish = nodes.find(node => node.id === `${ID}-refinement-publish-status`);
    expect(
      publish?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === originalComplete &&
          resource.usage === 'storage-read-write'
      )
    ).toBe(true);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-refinement-offer-0`)).toContain('const CLASS_COUNT: u32 = 2u;');
    expect(sources.get(`${ID}-refinement-offer-0`)).toContain('weightsOffset + 2u * index + face');
    expect(sources.get(`${ID}-refinement-offer-0`)).toContain('atomicMax(&proposals[');
    expect(sources.get(`${ID}-refinement-commit-0`)).toContain('if (proposed > previous)');
  } finally {
    device.destroy();
  }
});

it('preflights refinement scratch and reduction limits and bounds maximum-round declarations', () => {
  const {device, graph, props, refinement} = makeFixture();
  const limits = device.limits;
  try {
    const contributor = new GPURasterSuperpixels({
      ...props,
      refinement: {...refinement, classCount: 8, maximumIterations: 64}
    });
    Object.defineProperty(device, 'limits', {value: {...limits, maxStorageBufferBindingSize: 480}});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^superpixel-refinement-check refinement score or proposal plane scratch.*512.*480/
    );
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxComputeWorkgroupStorageSize: 2500}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^superpixel-refinement-check refinement reduction workgroup storage bytes must be at most 2500/
    );
    Object.defineProperty(device, 'limits', {value: limits});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.includes('-refinement-offer-'))).toHaveLength(64);
  } finally {
    Object.defineProperty(device, 'limits', {value: limits});
    device.destroy();
  }
});
