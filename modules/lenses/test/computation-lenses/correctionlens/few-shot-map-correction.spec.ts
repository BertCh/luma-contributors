// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPUEmbeddingFewShotClassifierParameterValues,
  GPUEmbeddingFewShotClassifier,
  type GPUEmbeddingFewShotClassifierProps
} from '@luma-contributors/analysis/raster-analysis';
import {expect, it} from 'vitest';
import {submitGraph} from '../../../../analysis/src/testing/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../../analysis/src/testing/require-test-device';
import {LadderCoordinator} from '../../../src/computation-views/coordinator/ladder-coordinator';
import {
  FewShotMapCorrectionLens,
  mountFewShotMapCorrectionLens,
  type FewShotMapCorrectionEdit,
  type FewShotMapCorrectionFrame
} from '../../../src/gpu-raster/computation-pack/few-shot-map-correction/index';
import {createCorrectionStorage} from './correction-lens-fixture';
import {
  CLASSES,
  expectedCorrectionFrame,
  MISSING,
  NARROW_GRID,
  PIXEL_CENTERS
} from './correction-lens-oracle';

type Method = 'prototype' | 'knn';
type Stage = Parameters<typeof expectedCorrectionFrame>[0];
type CoordinateEdit = Exclude<FewShotMapCorrectionEdit, {kind: 'set-pixel'}>;

const ADD: readonly CoordinateEdit[] = [
  {kind: 'set', slot: 0, classIndex: 0, position: PIXEL_CENTERS[0]},
  {kind: 'set', slot: 1, classIndex: 1, position: PIXEL_CENTERS[1]}
];

function createDirectReplay(
  device: Device,
  method: Method,
  borrowedStorage?: ReturnType<typeof createCorrectionStorage>,
  decorateProps?: (props: GPUEmbeddingFewShotClassifierProps) => GPUEmbeddingFewShotClassifierProps
) {
  const storage = borrowedStorage ?? createCorrectionStorage(device, method);
  const graph = new GPUCommandGraph<undefined>(device, {id: 'direct-few-shot'});
  try {
    const props = storage.bind((name, buffer, format, length, byteOffset) =>
      graph.createDataView(
        graph.importBuffer({id: name, byteLength: buffer.byteLength, usage: buffer.usage}, buffer),
        {format, length, byteOffset}
      )
    );
    if (!borrowedStorage) storage.seed();
    graph.add(new GPUEmbeddingFewShotClassifier(decorateProps?.(props) ?? props));
    const compiled = graph.compile();
    return {
      read: storage.read,
      run(edits: readonly CoordinateEdit[], reset = false) {
        // Encode the underlying replay contract independently of the lens packer.
        const positions: number[] = [];
        const words: number[] = [];
        for (const edit of edits) {
          if (edit.kind === 'erase') {
            positions.push(NaN, NaN);
            words.push(edit.slot, MISSING);
          } else {
            positions.push(...edit.position);
            words.push(edit.slot, edit.classIndex);
          }
        }
        if (words.length > 0) {
          storage.write('positions', new Float32Array(positions));
          storage.write('edits', new Uint32Array(words));
        }
        storage.write(
          'parameters',
          getGPUEmbeddingFewShotClassifierParameterValues({
            temperature: 1,
            editCount: edits.length,
            reset
          })
        );
        submitGraph(device, compiled);
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          if (!borrowedStorage) storage.destroy();
        }
      }
    };
  } catch (error) {
    if (!borrowedStorage) storage.destroy();
    throw error;
  }
}

function withDescriptorBackedClassifierProps(
  props: GPUEmbeddingFewShotClassifierProps,
  reads: {method: number; positions: number}
): GPUEmbeddingFewShotClassifierProps {
  const {method, positions, ...ordinaryProps} = props;
  const prototype = {
    get method() {
      reads.method++;
      return method;
    }
  };
  return Object.create(prototype, {
    ...Object.getOwnPropertyDescriptors(ordinaryProps),
    positions: {
      enumerable: false,
      get() {
        reads.positions++;
        return positions;
      }
    }
  }) as GPUEmbeddingFewShotClassifierProps;
}

function expectFloatValues(actual: Float32Array, expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - expected[index])).toBeLessThanOrEqual(2e-6);
    }
  }
}

async function expectFrame(
  frame: FewShotMapCorrectionFrame,
  direct: ReturnType<typeof createDirectReplay>,
  stage: Stage
) {
  const expected = expectedCorrectionFrame(stage);
  expect(Array.from(frame.labels)).toEqual(expected.labels);
  expect(Array.from(frame.validity)).toEqual(expected.validity);
  expect(Array.from(frame.classCounts)).toEqual(expected.classCounts);
  expectFloatValues(frame.probabilities, expected.probabilities);
  expectFloatValues(frame.margin, expected.margin);
  expect({...frame.suggestions, ids: Array.from(frame.suggestions.ids)}).toEqual(
    expected.suggestions
  );
  expect(frame.status).toEqual(expected.status);
  await expectDirectWords(frame, direct);
}

async function expectDirectWords(
  frame: FewShotMapCorrectionFrame,
  direct: ReturnType<typeof createDirectReplay>
) {
  const exact: readonly (readonly [string, Uint32Array])[] = [
    ['labels', frame.labels],
    ['probabilities', new Uint32Array(frame.probabilities.buffer)],
    ['margin', new Uint32Array(frame.margin.buffer)],
    ['validity', frame.validity],
    ['class-counts', frame.classCounts],
    ['suggestions', frame.suggestions.ids],
    ['suggestion-count', Uint32Array.of(frame.suggestions.count)],
    ['required-count', Uint32Array.of(frame.suggestions.requiredCount)],
    ['overflow', Uint32Array.of(frame.suggestions.overflow)],
    ['invalid-count', Uint32Array.of(frame.status.invalidCount)],
    ['candidate-overflow', Uint32Array.of(frame.status.candidateOverflow)],
    ['complete', Uint32Array.of(frame.status.complete)]
  ];
  for (const [name, words] of exact) {
    expect(words, name).toEqual(await direct.read(name));
  }
}

for (const method of ['prototype', 'knn'] as const) {
  it(`keeps ${method} add, relabel and erase bit-identical to direct replays and refuses stale edits`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const storage = createCorrectionStorage(device, method);
    const coordinator = new LadderCoordinator();
    let lens: FewShotMapCorrectionLens | undefined;
    let direct: ReturnType<typeof createDirectReplay> | undefined;
    try {
      const classNames: string[] = [...CLASSES];
      let bindCount = 0;
      const correction = new FewShotMapCorrectionLens(device, {
        classes: classNames,
        temperature: 1,
        coordinator,
        bind(importBuffer) {
          bindCount++;
          return storage.bind(importBuffer);
        }
      });
      lens = correction;
      classNames[0] = 'Changed after binding';
      expect(correction.classes).toEqual(CLASSES);
      storage.seed();
      direct = createDirectReplay(device, method);

      const vectors = await storage.read('vectors');
      const mask = await storage.read('mask');
      const preseed = createDirectReplay(device, method, storage);
      try {
        preseed.run([{kind: 'set', slot: 3, classIndex: 2, position: PIXEL_CENTERS[4]}], true);
        expect(await storage.read('class-counts')).toEqual(Uint32Array.of(0, 0, 1));
      } finally {
        preseed.destroy();
      }
      direct.run(ADD, true);
      const initial = await correction.applyEdits(0, ADD);
      expect(initial.status).toBe('applied');
      const original = correction.frame!;
      await expectFrame(original, direct, 'add');
      expect(correction.getSuggestion(0)).toEqual({
        rank: 0,
        pixelId: 2,
        position: [11, 13],
        margin: 0
      });
      expect(correction.getSuggestion(1)).toEqual({
        rank: 1,
        pixelId: 3,
        position: [13, 20],
        margin: 0
      });
      expect(correction.getSuggestion(2)).toBeUndefined();
      expect(correction.selectPixel(3, 1, 'keyboard')).toBe(true);
      expect(coordinator.getParam(correction.pixelParam)).toBe(3);
      expect(correction.selectPixel(0, 0)).toBe(false);
      expect(coordinator.getParam(correction.pixelParam)).toBe(3);

      const relabel: CoordinateEdit[] = [
        // The second replacement of the same slot wins.
        {kind: 'set', slot: 0, classIndex: 2, position: correction.positionForPixel(0)},
        {kind: 'set', slot: 0, classIndex: 1, position: correction.positionForPixel(0)}
      ];
      direct.run(relabel);
      const first = correction.applyEdits(1, relabel);
      const competing = correction.applyEdits(1, [{kind: 'erase', slot: 1}]);
      expect((await first).status).toBe('applied');
      expect(await competing).toEqual({status: 'stale', revision: 2});
      expect(await storage.read('parameters')).toEqual(await direct.read('parameters'));
      for (const port of ['edits', 'positions']) {
        expect((await storage.read(port)).subarray(0, 4)).toEqual(
          (await direct.read(port)).subarray(0, 4)
        );
      }
      await expectFrame(correction.frame!, direct, 'relabel');
      expect(coordinator.getParam(correction.revisionParam)).toBe(2);
      expect(original.probabilities[0]).toBeCloseTo(0.73105858, 6);

      const parameterWords = await storage.read('parameters');
      const editWords = await storage.read('edits');
      const positionWords = await storage.read('positions');
      expect(await correction.applyEdits(1, [{kind: 'erase', slot: 0}])).toEqual({
        status: 'stale',
        revision: 2
      });
      expect(await storage.read('parameters')).toEqual(parameterWords);
      expect(await storage.read('edits')).toEqual(editWords);
      expect(await storage.read('positions')).toEqual(positionWords);
      const oversized = Array.from(
        {length: 7},
        (): FewShotMapCorrectionEdit => ({kind: 'erase', slot: 0})
      );
      await expect(correction.applyEdits(2, oversized)).rejects.toThrow(
        /edits.length must be an integer in \[0, 6\]/
      );
      await expect(correction.applyEdits(2, [{kind: 'erase', slot: -1}])).rejects.toThrow(
        /edits\[0\].slot must be an integer in \[0, 4294967295\]/
      );
      await expect(
        correction.applyEdits(2, [
          {kind: 'set', slot: 0, classIndex: MISSING, position: PIXEL_CENTERS[0]}
        ])
      ).rejects.toThrow(/edits\[0\].classIndex must be an integer in \[0, 4294967294\]/);

      const remaining: readonly [Stage, CoordinateEdit][] = [
        ['erase-first', {kind: 'erase', slot: 0}],
        ['masked-relabel', {kind: 'set', slot: 1, classIndex: 2, position: PIXEL_CENTERS[5]}],
        ['erase-last', {kind: 'erase', slot: 1}]
      ];
      for (const [stage, edit] of remaining) {
        direct.run([edit]);
        expect((await correction.applyEdits(correction.revision, [edit])).status).toBe('applied');
        await expectFrame(correction.frame!, direct, stage);
      }
      expect(correction.getSuggestion(0)).toBeUndefined();
      expect(correction.revision).toBe(5);
      expect(bindCount).toBe(1);
      await correction.destroy();
      await expect(correction.applyEdits(5, [])).rejects.toThrow(
        /session must be open with usable classifier state/
      );
      expect(await storage.read('vectors')).toEqual(vectors);
      expect(await storage.read('mask')).toEqual(mask);
      expect(
        coordinator.getActionLog().filter(action => action.label === 'Apply map corrections')
      ).toHaveLength(5);
    } finally {
      try {
        await lens?.destroy();
      } finally {
        try {
          direct?.destroy();
        } finally {
          storage.destroy();
          coordinator.destroy();
        }
      }
    }
  });
}

it('lets a browser user inspect a suggestion and set, relabel, and erase a map label', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const storage = createCorrectionStorage(device);
  const target = document.createElement('div');
  document.body.append(target);
  let lens: FewShotMapCorrectionLens | undefined;
  let unmount: (() => void) | undefined;
  try {
    const correction = new FewShotMapCorrectionLens(device, {classes: CLASSES, bind: storage.bind});
    lens = correction;
    storage.seed();
    await correction.applyEdits(0, [ADD[0]]);
    unmount = mountFewShotMapCorrectionLens(target, correction);
    const inspector = target.querySelector('output')!;
    const canvas = target.querySelector('canvas')!;
    const [set, erase] = target.querySelectorAll<HTMLButtonElement>('fieldset button');
    const [slotPicker, classPicker] = target.querySelectorAll<HTMLSelectElement>('fieldset select');
    const fieldset = target.querySelector('fieldset')!;

    const keyboard = new KeyboardEvent('keydown', {key: 'ArrowRight', cancelable: true});
    canvas.dispatchEvent(keyboard);
    expect(inspector.textContent).toContain('Cell 1 (11, 16) · Forest');
    canvas.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', cancelable: true}));
    expect(inspector.textContent).toContain('Cell 2 (11, 13) · Forest');
    target.querySelector<HTMLButtonElement>('ol button')!.click();
    expect(inspector.textContent).toContain('Cell 1 (11, 16)');
    expect(inspector.textContent).toContain('margin 1.000');

    slotPicker.value = '1';
    classPicker.value = '1';
    set.click();
    await expect.poll(() => correction.revision).toBe(2);
    await expect.poll(() => fieldset.disabled).toBe(false);
    expect(correction.frame?.classCounts).toEqual(Uint32Array.of(1, 1, 0));
    expect(inspector.textContent).toContain('Cell 1 (11, 16) · Water');

    classPicker.value = '2';
    set.click();
    await expect.poll(() => correction.revision).toBe(3);
    await expect.poll(() => fieldset.disabled).toBe(false);
    expect(correction.frame?.classCounts).toEqual(Uint32Array.of(1, 0, 1));
    expect(inspector.textContent).toContain('Cell 1 (11, 16) · Built');

    erase.click();
    await expect.poll(() => correction.revision).toBe(4);
    expect(correction.frame?.classCounts).toEqual(Uint32Array.of(1, 0, 0));
    expect(inspector.textContent).toContain('Cell 1 (11, 16) · Forest');
  } finally {
    unmount?.();
    target.remove();
    try {
      await lens?.destroy();
    } finally {
      storage.destroy();
    }
  }
});

for (const method of ['prototype', 'knn'] as const) {
  const scenario = method === 'knn' ? 'knn with descriptor-backed props' : method;
  it(`distinguishes ${scenario} and commits valid rows of a mixed batch`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const storage = createCorrectionStorage(device, method);
    const directStorage = createCorrectionStorage(device, method);
    let lens: FewShotMapCorrectionLens | undefined;
    let direct: ReturnType<typeof createDirectReplay> | undefined;
    try {
      const lensReads = {method: 0, positions: 0};
      const directReads = {method: 0, positions: 0};
      lens = new FewShotMapCorrectionLens(device, {
        classes: CLASSES,
        temperature: 1,
        bind(importBuffer) {
          const props = storage.bind(importBuffer);
          return method === 'knn' ? withDescriptorBackedClassifierProps(props, lensReads) : props;
        }
      });
      direct = createDirectReplay(
        device,
        method,
        directStorage,
        method === 'knn'
          ? props => withDescriptorBackedClassifierProps(props, directReads)
          : undefined
      );
      // Pixels 0, 2, and 3 share [1, 0]. The first two are class-0 exemplars.
      const vectors = [1, 0, 0, 1, 1, 0, 1, 0, -1, 0, 1, 0];
      storage.seed(vectors);
      directStorage.seed(vectors);
      const mixed: readonly CoordinateEdit[] = [
        ...ADD,
        {kind: 'set', slot: 2, classIndex: 0, position: PIXEL_CENTERS[2]},
        {kind: 'erase', slot: 4},
        {kind: 'set', slot: 1, classIndex: 3, position: PIXEL_CENTERS[1]},
        {kind: 'set', slot: 1, classIndex: 2, position: [NaN, 0]}
      ];
      direct.run(mixed, true);
      const commit = await lens.applyEdits(0, mixed);
      expect(commit.status).toBe('applied');
      const frame = lens.frame!;
      expect(frame.revision).toBe(1);
      expect(frame.classCounts).toEqual(Uint32Array.of(2, 1, 0));
      const query = frame.probabilities.subarray(9, 12);
      if (method === 'knn') {
        // Both retained neighbours vote for class 0.
        expect(query).toEqual(Float32Array.of(1, 0, 0));
      } else {
        const classOneMass = 1 / (1 + Math.E);
        expectFloatValues(query, [1 - classOneMass, classOneMass, 0]);
      }
      expect(frame.suggestions.overflow).toBe(0);
      expect(frame.status).toEqual({invalidCount: 3, candidateOverflow: 0, complete: 0});
      await expectDirectWords(frame, direct);

      direct.run([]);
      expect((await lens.applyEdits(1, [])).status).toBe('applied');
      expect(lens.frame?.revision).toBe(2);
      expect(lens.frame?.status).toEqual({invalidCount: 0, candidateOverflow: 0, complete: 1});
      expect(lens.frame?.probabilities).toEqual(frame.probabilities);
      await expectDirectWords(lens.frame!, direct);
      if (method === 'knn') {
        expect(lensReads).toEqual({method: 1, positions: 1});
        expect(directReads).toEqual({method: 1, positions: 1});
      }
    } finally {
      try {
        await lens?.destroy();
      } finally {
        try {
          direct?.destroy();
        } finally {
          directStorage.destroy();
          storage.destroy();
        }
      }
    }
  });
}

it('accepts disjoint input ranges and uses the first grid and output values from getters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const storage = createCorrectionStorage(device, 'prototype', undefined, {
    sharedInputs: {vectors: 4, positions: 52, parameters: 100}
  });
  let lens: FewShotMapCorrectionLens | undefined;
  try {
    let gridReads = 0;
    let labelsReads = 0;
    let countReads = 0;
    lens = new FewShotMapCorrectionLens(device, {
      classes: CLASSES,
      temperature: 1,
      bind(importBuffer) {
        const props = storage.bind(importBuffer);
        const {grid, output} = props;
        return {
          ...props,
          grid: {
            ...grid,
            get affine(): typeof grid.affine {
              return ++gridReads === 1 ? grid.affine : [1, 0, 0, 0, 1, 0];
            }
          },
          output: {
            ...output,
            get labels() {
              return ++labelsReads === 1 ? output.labels : output.validity;
            },
            suggestions: {
              ids: output.suggestions.ids,
              status: {
                ...output.suggestions.status,
                get count() {
                  return ++countReads === 1
                    ? output.suggestions.status.count
                    : output.suggestions.status.overflow;
                }
              }
            }
          }
        };
      }
    });
    storage.seed();
    const vectorsBefore = await storage.read('vectors');
    expect((await lens.applyEdits(0, ADD)).status).toBe('applied');
    expect(lens.frame?.labels).toEqual(Uint32Array.of(0, 1, 0, 0, 1, MISSING));
    expect(lens.frame?.validity).toEqual(Uint32Array.of(1, 1, 1, 1, 1, 0));
    expect(lens.frame?.suggestions.count).toBe(2);
    expect(lens.positionForPixel(3)).toEqual([13, 20]);
    expect(gridReads).toBe(1);
    expect(labelsReads).toBe(1);
    expect(countReads).toBe(1);
    expect(await storage.read('vectors')).toEqual(vectorsBefore);
  } finally {
    try {
      await lens?.destroy();
    } finally {
      storage.destroy();
    }
  }
});

it('returns the committed revision when a coordinator subscriber throws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const storage = createCorrectionStorage(device);
  const coordinator = new LadderCoordinator();
  let lens: FewShotMapCorrectionLens | undefined;
  try {
    const correction = new FewShotMapCorrectionLens(device, {
      classes: CLASSES,
      coordinator,
      bind: storage.bind
    });
    lens = correction;
    storage.seed();
    const notificationError = new Error('linked subscriber failed');
    coordinator.subscribe(event => {
      if (event.type === 'param' && event.name === correction.revisionParam && event.value === 1) {
        throw notificationError;
      }
    });
    const committed = await correction.applyEdits(0, ADD);
    expect(committed).toEqual({
      status: 'applied',
      frame: correction.frame,
      notificationFailure: {error: notificationError}
    });
    expect(correction.frame?.classCounts).toEqual(Uint32Array.of(1, 1, 0));
    expect(await correction.applyEdits(0, ADD)).toEqual({status: 'stale', revision: 1});
    expect((await correction.applyEdits(1, [{kind: 'erase', slot: 1}])).status).toBe('applied');
    expect(correction.frame?.classCounts).toEqual(Uint32Array.of(1, 0, 0));
  } finally {
    try {
      await lens?.destroy();
    } finally {
      coordinator.destroy();
      storage.destroy();
    }
  }
});

it('refuses an unsafe pixel-selected edit with a visible explanation and preserves its slot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const storage = createCorrectionStorage(device, 'prototype', undefined, {grid: NARROW_GRID});
  const target = document.createElement('div');
  document.body.append(target);
  let lens: FewShotMapCorrectionLens | undefined;
  let unmount: (() => void) | undefined;
  try {
    const correction = new FewShotMapCorrectionLens(device, {classes: CLASSES, bind: storage.bind});
    lens = correction;
    storage.seed();
    expect(
      (await correction.applyEdits(0, [{kind: 'set-pixel', slot: 0, classIndex: 0, pixelId: 0}]))
        .status
    ).toBe('applied');
    unmount = mountFewShotMapCorrectionLens(target, correction);
    correction.selectPixel(1, 1, 'pointer');
    expect(target.querySelector('output')?.textContent).toContain('Cell 1 (5000000.375, 0.5)');
    const [set] = target.querySelectorAll<HTMLButtonElement>('fieldset button');
    const [, classPicker] = target.querySelectorAll<HTMLSelectElement>('fieldset select');
    classPicker.value = '1';
    const oldWords = await storage.read('edits');
    set.click();
    await expect
      .poll(() => target.querySelector('[role="alert"]')?.textContent)
      .toContain('pixelId 1 cannot be addressed reliably at float32 map precision');
    expect(correction.revision).toBe(1);
    expect(correction.frame?.classCounts).toEqual(Uint32Array.of(1, 0, 0));
    expect(await storage.read('edits')).toEqual(oldWords);
    expect(
      (await correction.applyEdits(1, [{kind: 'set-pixel', slot: 0, classIndex: 1, pixelId: 2}]))
        .status
    ).toBe('applied');
    expect(correction.frame?.classCounts).toEqual(Uint32Array.of(0, 1, 0));
  } finally {
    unmount?.();
    target.remove();
    try {
      await lens?.destroy();
    } finally {
      storage.destroy();
    }
  }
});

it('picks the same downsampled raster cell that the clicked preview pixel represents', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 768;
  const storage = createCorrectionStorage(device, 'prototype', undefined, {
    grid: {width, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'}
  });
  const target = document.createElement('div');
  document.body.append(target);
  let lens: FewShotMapCorrectionLens | undefined;
  let unmount: (() => void) | undefined;
  try {
    const correction = new FewShotMapCorrectionLens(device, {classes: CLASSES, bind: storage.bind});
    lens = correction;
    const vectors = Array<number>(width * 2).fill(1);
    const mask = Array<number>(width).fill(1);
    mask[0] = 0;
    storage.seed(vectors, mask);
    await correction.applyEdits(0, [{kind: 'set-pixel', slot: 0, classIndex: 0, pixelId: 2}]);
    unmount = mountFewShotMapCorrectionLens(target, correction);
    const canvas = target.querySelector('canvas')!;
    expect(canvas.width).toBe(384);
    target.style.position = 'fixed';
    target.style.inset = '0 auto auto 0';
    target.style.width = '384px';
    const bounds = canvas.getBoundingClientRect();
    expect(bounds.width).toBeGreaterThan(0);
    const inspector = target.querySelector('output')!;
    expect(inspector.textContent).toContain('Cell 0 (0.5, 0.5) · Unclassified');
    canvas.dispatchEvent(
      new MouseEvent('click', {
        clientX: bounds.left,
        clientY: bounds.top
      })
    );
    expect(inspector.textContent).toContain('Cell 1 (1.5, 0.5) · Forest');
  } finally {
    unmount?.();
    target.remove();
    try {
      await lens?.destroy();
    } finally {
      storage.destroy();
    }
  }
});
