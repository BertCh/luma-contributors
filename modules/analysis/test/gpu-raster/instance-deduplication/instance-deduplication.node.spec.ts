// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  GPUInstanceDeduplication,
  getGPUInstanceDeduplicationParameterValues,
  computeBoxInstanceDeduplicationOnCPU,
  MAXIMUM_DEDUPLICATION_TILE_COUNT,
  type GPUInstanceDeduplicationBoxProps,
  type GPUInstanceDeduplicationMaskProps
} from '../../../src/raster-analysis/instance-deduplication/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CHAIN_BOXES,
  CHAIN_CLASSES,
  CHAIN_SCORES,
  computeMaskReference,
  FIVE_OF_SIX_THRESHOLD,
  FIVE_OF_SIX_TILES,
  PORTABLE_SPAN_BOXES,
  SEAM_TILES,
  SOFT_BOXES,
  SOFT_CLASSES,
  SOFT_SCORES
} from './instance-deduplication-reference';

function setup() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let resource = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${resource++}`, format, length);
  const scalar = () => view('uint32', 1);
  const makeBoxes = (count = 4, capacity = 4): GPUInstanceDeduplicationBoxProps => ({
    mode: 'boxes',
    boxes: view('float32x4', count),
    scores: view('float32', count),
    classIds: view('uint32', count),
    parameters: view('float32', 3),
    output: {
      ids: view('uint32', capacity),
      scores: view('float32', capacity),
      status: {
        count: scalar(),
        requiredCount: scalar(),
        overflow: scalar(),
        complete: scalar(),
        invalidCount: scalar()
      }
    }
  });
  const makeMasks = (): GPUInstanceDeduplicationMaskProps => ({
    mode: 'masks',
    grid: makeGPURasterMetadata({width: 8, height: 4}),
    tiles: SEAM_TILES.map(({values, ...tile}, index) => ({
      ...tile,
      labels: {
        id: `labels-${index}`,
        format: 'uint32',
        storage: {kind: 'buffer', values: view('uint32', values.length)}
      }
    })),
    pairCapacity: 2,
    maximumIterations: 4,
    parameters: view('float32', 3),
    output: {
      globalIds: view('uint32', 4),
      mergedArea: view('uint32', 4),
      status: {
        candidateOverflow: scalar(),
        iterationCount: scalar(),
        converged: scalar(),
        iterationLimitReached: scalar(),
        complete: scalar(),
        invalidCount: scalar()
      }
    }
  });
  return {device, graph, view, makeBoxes, makeMasks};
}

describe('GPUInstanceDeduplication validates layouts and named budgets before declaring work', () => {
  it('refuses malformed box ports, unsupported status, write aliases and bad capacities', () => {
    const {device, view, makeBoxes} = setup();
    const props = makeBoxes();
    const validate = (patch: Partial<GPUInstanceDeduplicationBoxProps>, message: string) => {
      expect(() => new GPUInstanceDeduplication({...props, ...patch})).toThrow(
        `instance-deduplication ${message}`
      );
    };
    try {
      validate(
        {suppression: 'unknown' as 'hard'},
        "suppression must be 'hard', 'linear' or 'gaussian'"
      );
      validate({classAgnostic: 1 as unknown as boolean}, 'classAgnostic must be a boolean');
      validate({maximumBoxes: -1}, 'maximumBoxes');
      validate({suppression: 'linear', maximumBoxes: 257}, 'maximumBoxes');
      validate({maximumBoxes: 3}, 'boxes.length');
      validate(
        {boxes: view('float32', 4) as unknown as typeof props.boxes},
        'boxes must be packed'
      );
      validate({scores: view('float32', 3)}, 'scores must have 4 rows');
      validate({classIds: view('uint32', 3)}, 'classIds must have 4 rows');
      validate({parameters: view('float32', 2)}, 'parameters must have 3 rows');
      validate({output: {...props.output, ids: view('uint32', 1025)}}, 'output.ids.length');
      validate(
        {output: {...props.output, scores: view('float32', 3)}},
        'output.scores must have 4 rows'
      );
      validate(
        {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
        'output.status.complete must have 1 rows'
      );
      validate(
        {output: {...props.output, status: {...props.output.status, complete: undefined!}}},
        'output.status.complete must be one packed view'
      );
      const unsupported = {...props.output.status, candidateOverflow: view('uint32', 1)};
      validate(
        {output: {...props.output, status: unsupported}},
        'output.status.candidateOverflow has no writer'
      );
      validate(
        {output: {...props.output, scores: props.scores}},
        'outputs must not share buffers with inputs'
      );
      expect(
        () =>
          new GPUInstanceDeduplication({
            ...props,
            output: {
              ...props.output,
              status: {...props.output.status, count: props.output.status.complete}
            }
          })
      ).toThrow(/instance-deduplication.*output.status.(?:count|complete)/);

      const pack = (patch: object) =>
        getGPUInstanceDeduplicationParameterValues({intersectionOverUnionThreshold: 0.5, ...patch});
      expect(() => pack({intersectionOverUnionThreshold: 2})).toThrow(
        'instance-deduplication intersectionOverUnionThreshold must be a finite number in [0, 1]'
      );
      expect(() => pack({minimumScore: -1})).toThrow(
        'instance-deduplication minimumScore must be a finite number'
      );
      expect(() => pack({gaussianSigma: 0})).toThrow(
        'instance-deduplication gaussianSigma must be a finite number'
      );
    } finally {
      device.destroy();
    }
  });

  it('refuses malformed mask layouts and out-of-grid tiles with named errors', () => {
    const {device, graph, view, makeMasks} = setup();
    const props = makeMasks();
    const validate = (patch: Partial<GPUInstanceDeduplicationMaskProps>, message: string) => {
      expect(() => new GPUInstanceDeduplication({...props, ...patch})).toThrow(
        `instance-deduplication ${message}`
      );
    };
    try {
      validate({pairCapacity: 32641}, 'pairCapacity');
      validate({maximumInstances: 257}, 'maximumInstances');
      validate({maximumInstances: 3}, 'sum of tiles[].instanceCount');
      validate({maximumIterations: 0}, 'maximumIterations');
      validate({tiles: []}, 'tiles.length');
      validate({grid: {...props.grid, pixelInterpretation: 'point'}}, 'grid.pixelInterpretation');
      validate({grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}}, 'grid.affine determinant');
      validate({tiles: [{...props.tiles[0], columnOffset: -1}]}, 'tiles[0].columnOffset');
      validate({tiles: [{...props.tiles[0], rowOffset: 4}]}, 'tiles[0].rowOffset');
      validate({tiles: [{...props.tiles[0], width: 9}]}, 'tiles[0].width');
      validate({tiles: [{...props.tiles[0], height: 5}]}, 'tiles[0].height');
      validate({tiles: [{...props.tiles[0], instanceCount: 257}]}, 'tiles[0].instanceCount');
      const firstTile = props.tiles[0];
      validate(
        {
          tiles: [
            {
              ...firstTile,
              labels: {...firstTile.labels, storage: {kind: 'buffer', values: undefined!}}
            }
          ]
        },
        'tiles[0].labels.storage.values must be one packed view'
      );
      const copyOnly = graph.createTransientTexture({
        id: 'copy-only-labels',
        width: firstTile.width,
        height: firstTile.height,
        format: 'r32uint',
        usage: Texture.COPY_DST
      });
      validate(
        {
          tiles: [
            {
              ...firstTile,
              labels: {
                ...firstTile.labels,
                storage: {
                  kind: 'texture',
                  view: graph.createTextureView(copyOnly)
                }
              }
            }
          ]
        },
        'tiles[0].labels.storage.view.texture.usage must include Texture.SAMPLE'
      );
      validate(
        {tiles: [{...props.tiles[0], labels: {...props.tiles[0].labels, scale: 2}}]},
        'tiles[0].labels input scale/offset'
      );
      validate(
        {output: {...props.output, globalIds: view('uint32', 3)}},
        'output.globalIds must have 4 rows'
      );
      const unsupported = {...props.output.status, overflow: view('uint32', 1)};
      validate(
        {output: {...props.output, status: unsupported}},
        'output.status.overflow has no writer'
      );
    } finally {
      device.destroy();
    }
  });
});

it('hard NMS follows strict IoU, class policy, stable ties and greedy chain suppression', () => {
  const input = {
    boxes: CHAIN_BOXES,
    scores: CHAIN_SCORES,
    classIds: CHAIN_CLASSES,
    parameters: getGPUInstanceDeduplicationParameterValues({intersectionOverUnionThreshold: 0.4})
  };
  const aware = computeBoxInstanceDeduplicationOnCPU(input);
  const agnostic = computeBoxInstanceDeduplicationOnCPU(input, {classAgnostic: true});
  expect([...aware.ids.slice(0, aware.count[0])]).toEqual([0, 3, 2]);
  expect([...agnostic.ids.slice(0, agnostic.count[0])]).toEqual([0, 2]);
  input.parameters[0] = 0.5;
  const strict = computeBoxInstanceDeduplicationOnCPU(input, {classAgnostic: true, capacity: 2});
  expect([...strict.ids]).toEqual([0, 1]);
  expect(strict.requiredCount[0]).toBe(3);
  expect(strict.overflow[0]).toBe(1);
  expect(strict.complete[0]).toBe(0);
});

it.each([
  'linear',
  'gaussian'
] as const)('soft NMS %s reprioritizes a decayed neighbor', suppression => {
  const result = computeBoxInstanceDeduplicationOnCPU(
    {
      boxes: SOFT_BOXES,
      scores: SOFT_SCORES,
      classIds: SOFT_CLASSES,
      parameters: getGPUInstanceDeduplicationParameterValues({intersectionOverUnionThreshold: 0.5})
    },
    {suppression}
  );
  expect([...result.ids]).toEqual([0, 2, 1]);
  const expected = suppression === 'linear' ? SOFT_SCORES[1] / 2 : SOFT_SCORES[1] * Math.exp(-0.5);
  expect(result.selectedScores[2]).toBeCloseTo(expected, 6);
  expect(result.complete[0]).toBe(1);
});

it('soft NMS resolves ties by input row after decay and counts past capacity', () => {
  const input = {
    boxes: Float32Array.of(0, 0, 3, 1, 0, 0, 3, 1, 0, 0, 3, 1, 1, 0, 4, 1, 0, 0, 3, 1),
    scores: Float32Array.of(1, 0.25, 0.375, 0.75, 0.5),
    classIds: Uint32Array.of(0, 0, 1, 0, 2),
    parameters: getGPUInstanceDeduplicationParameterValues({
      intersectionOverUnionThreshold: 0.5,
      minimumScore: 0.375
    })
  };
  const result = computeBoxInstanceDeduplicationOnCPU(input, {suppression: 'linear', capacity: 3});
  // Row 3 decays to the floor, tying row 2. Row 4 wins the second round across classes.
  expect([...result.ids]).toEqual([0, 4, 2]);
  expect([...result.selectedScores]).toEqual([1, 0.5, 0.375]);
  expect(result.requiredCount[0]).toBe(4);
  expect(result.overflow[0]).toBe(1);
  expect(result.complete[0]).toBe(0);
});

it('the mask oracle distinguishes seam links, exact-threshold equality and deterministic edge overflow', () => {
  expect(computeMaskReference(SEAM_TILES, 0.4, 2)).toEqual({
    globalIds: [0, 1, 0, 0],
    mergedArea: [8, 1, 8, 8],
    complete: 1,
    candidateOverflow: 0,
    invalidCount: 0
  });
  expect(computeMaskReference(SEAM_TILES, 0.5, 2)).toMatchObject({
    globalIds: [0, 1, 2, 2],
    mergedArea: [4, 1, 5, 5],
    complete: 1
  });
  expect(computeMaskReference(SEAM_TILES, 0.4, 1)).toMatchObject({
    globalIds: [0, 1, 0, 3],
    mergedArea: [6, 1, 6, 4],
    complete: 0,
    candidateOverflow: 1
  });
});

it('records bounded bitmask words, reranking, exact comparisons and GPU-gated union passes', () => {
  const {device, graph, makeBoxes, makeMasks} = setup();
  try {
    const hard = new GPUInstanceDeduplication({...makeBoxes(1024), id: 'hard'});
    const soft = new GPUInstanceDeduplication({
      ...makeBoxes(256),
      suppression: 'gaussian',
      id: 'soft'
    });
    const masks = new GPUInstanceDeduplication({...makeMasks(), id: 'masks'});
    for (const contributor of [hard, soft, masks]) {
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const sources = getParsedKernelSources(nodes);
      expect(sources.size).toBeGreaterThan(0);
      for (const {source} of sources.configurations)
        expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
      switch (contributor.id) {
        case 'hard':
          expect(sources.get('hard-pair-matrix')).toContain('suppressionWord |= 1u << bit');
          expect(sources.get('hard-box-resolve')).toContain('var suppressed: array<u32, 32>');
          break;
        case 'soft':
          expect(sources.get('soft-box-resolve')).toContain('exp(log(score) - decay)');
          expect(sources.get('soft-box-resolve')).toContain('let overlap = matrix');
          break;
        case 'masks':
          expect(sources.get('masks-threshold-pairs')).toContain(
            'intersection > shiftRightUint64(scaledUnion, 150u - exponent).y'
          );
          const hooks = nodes.filter(node => node.id.includes('-mask-propose-hooks-'));
          expect(hooks).toHaveLength(4);
          for (const node of hooks)
            expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
          expect(sources.get('masks-mask-propose-hooks-0')).toContain('atomicMin(&proposals');
          expect(sources.get('masks-mask-finish-round-0')).toContain(
            'state[stateOffset + 1u] += 1u'
          );
          expect(sources.get('masks-tile-area-2')).toContain('earlierLabel');
          break;
        default:
          throw new Error('Unexpected test contributor');
      }
    }
  } finally {
    device.destroy();
  }
});

it('snapshots caller-owned tile metadata, nested ports and the declared iteration budget', () => {
  const {device, graph, makeMasks} = setup();
  try {
    const props = makeMasks();
    const contributor = new GPUInstanceDeduplication(props);
    const output = props.output.globalIds;
    props.output.globalIds = props.output.mergedArea;
    props.maximumIterations = 64;
    props.tiles[1].columnOffset = 0;
    expect(contributor.props.mode).toBe('masks');
    if (contributor.props.mode !== 'masks') throw new Error('Expected a mask contributor');
    expect(contributor.props.output.globalIds).toBe(output);
    expect(contributor.props.tiles[1].columnOffset).toBe(2);
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    expect([...sources.keys()].filter(name => name.includes('-mask-finish-round-'))).toHaveLength(
      4
    );
    expect(sources.get('instance-deduplication-iteration-status')).toContain(
      'state[stateOffset + 1u]'
    );
  } finally {
    device.destroy();
  }
});

it('plans only the validated tiles when reading a tile grows the caller array', () => {
  const {device, graph, view, makeMasks} = setup();
  try {
    const props = makeMasks();
    const tileCount = MAXIMUM_DEDUPLICATION_TILE_COUNT;
    const tile = {...props.tiles[0], instanceCount: 1};
    const tiles = Array.from({length: tileCount}, () => tile);
    Object.defineProperty(tiles, 0, {
      get() {
        tiles.push(tile);
        return tile;
      }
    });
    const contributor = new GPUInstanceDeduplication({
      ...props,
      tiles,
      output: {
        ...props.output,
        globalIds: view('uint32', tileCount),
        mergedArea: view('uint32', tileCount)
      }
    });
    expect(tiles).toHaveLength(tileCount + 1);
    expect(contributor.props.mode).toBe('masks');
    if (contributor.props.mode !== 'masks') throw new Error('Expected a mask contributor');
    expect(contributor.props.tiles).toHaveLength(tileCount);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.filter(node => node.id.includes('-overlap-'))).toHaveLength(120);
  } finally {
    device.destroy();
  }
});

it('declares only empty-result status work for zero boxes and no mask joins for empty instance ranges', () => {
  const {device, graph, view, makeBoxes, makeMasks} = setup();
  try {
    const boxes = new GPUInstanceDeduplication({...makeBoxes(0, 0), id: 'empty'});
    const sources = getParsedKernelSources(boxes.getCommandNodes(graph));
    expect([...sources.keys()]).toEqual(['empty-empty-boxes', 'empty-box-status']);
    const props = makeMasks();
    const masks = new GPUInstanceDeduplication({
      ...props,
      id: 'empty-mask',
      maximumInstances: 0,
      tiles: props.tiles.map(tile => ({...tile, instanceCount: 0})),
      output: {...props.output, globalIds: view('uint32', 0), mergedArea: view('uint32', 0)}
    });
    const maskSources = getParsedKernelSources(masks.getCommandNodes(graph));
    expect(maskSources.has('empty-mask-mask-status')).toBe(true);
    expect([...maskSources.keys()].some(name => name.includes('-mask-propose-hooks-'))).toBe(false);
  } finally {
    device.destroy();
  }
});

it('preflights the derived pair matrix against the device binding size', () => {
  const {device, graph, makeBoxes} = setup();
  try {
    const contributor = new GPUInstanceDeduplication(makeBoxes(256));
    // The 4 KiB input box view fits, but the 8 KiB suppression matrix does not.
    Object.assign(device.limits, {maxStorageBufferBindingSize: 6144});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /instance-deduplication.*box pair matrix scratch/
    );
  } finally {
    device.destroy();
  }
});

it('missing class IDs are invalid only for class-aware box suppression', () => {
  const input = {
    boxes: SOFT_BOXES,
    scores: SOFT_SCORES,
    classIds: Uint32Array.of(0xffffffff, 5, 5),
    parameters: getGPUInstanceDeduplicationParameterValues({intersectionOverUnionThreshold: 0.4})
  };
  const aware = computeBoxInstanceDeduplicationOnCPU(input);
  expect([...aware.ids.slice(0, aware.count[0])]).toEqual([1, 2]);
  expect(aware.invalidCount[0]).toBe(1);
  expect(aware.complete[0]).toBe(0);
  const agnostic = computeBoxInstanceDeduplicationOnCPU(input, {classAgnostic: true});
  expect([...agnostic.ids.slice(0, agnostic.count[0])]).toEqual([0, 2]);
  expect(agnostic.invalidCount[0]).toBe(0);
});

it('the exact mask oracle merges five of six cells just above the rounded-down threshold', () => {
  expect(FIVE_OF_SIX_THRESHOLD).toBe(0.8333333134651184);
  expect(computeMaskReference(FIVE_OF_SIX_TILES, FIVE_OF_SIX_THRESHOLD, 1)).toEqual({
    globalIds: [0, 0],
    mergedArea: [6, 6],
    candidateOverflow: 0,
    invalidCount: 0,
    complete: 1
  });
  expect(
    computeMaskReference(FIVE_OF_SIX_TILES, FIVE_OF_SIX_THRESHOLD + 2 ** -24, 1)
  ).toMatchObject({globalIds: [0, 1], mergedArea: [6, 5], complete: 1});
});

it('the CPU twin rejects subnormal spans and accepts an exactly minimum-normal span', () => {
  const result = computeBoxInstanceDeduplicationOnCPU({
    boxes: PORTABLE_SPAN_BOXES,
    scores: Float32Array.of(2, 1),
    classIds: Uint32Array.of(0, 0),
    parameters: getGPUInstanceDeduplicationParameterValues({intersectionOverUnionThreshold: 1})
  });
  expect([...result.ids.subarray(0, result.count[0])]).toEqual([1]);
  expect(result.count[0]).toBe(1);
  expect(result.invalidCount[0]).toBe(1);
  expect(result.complete[0]).toBe(0);
});
