// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getNullTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createNullWebGPUDevice} from '../../../../analysis/src/testing/gpu-contributor-test-utils';
import {runFewShotReference} from '../../../../analysis/test/gpu-raster/few-shot-classifier/few-shot-classifier-reference';
import {
  FewShotMapCorrectionLens,
  type FewShotMapCorrectionLensProps
} from '../../../src/gpu-raster/computation-pack/few-shot-map-correction/index';
import {getCheckedPixelEditPosition} from '../../../src/gpu-raster/computation-pack/few-shot-map-correction/pixel-edit-position';
import {createCorrectionStorage} from './correction-lens-fixture';
import {
  CLASSES,
  GRID,
  MASK,
  MISSING,
  NARROW_GRID,
  PIXEL_CENTERS,
  VECTORS
} from './correction-lens-oracle';

const STORAGE_USAGE = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;

it('validates lens options before asking the caller to bind storage', async () => {
  const device = createNullWebGPUDevice();
  const unsupportedDevice = await getNullTestDevice();
  const props: FewShotMapCorrectionLensProps = {
    classes: CLASSES,
    bind: () => {
      throw new Error('unexpected binder call');
    }
  };
  try {
    expect(() => new FewShotMapCorrectionLens(device, {...props, id: ' '})).toThrow(
      /^few-shot-map-correction id must be a nonempty string/
    );
    expect(() => new FewShotMapCorrectionLens(unsupportedDevice, props)).toThrow(
      /^few-shot-map-correction device must be WebGPU/
    );
    expect(
      () => new FewShotMapCorrectionLens(device, {...props, classes: ['Forest', ' ']})
    ).toThrow(/^few-shot-map-correction classes must contain nonempty string names/);
    expect(() => new FewShotMapCorrectionLens(device, {...props, bind: undefined!})).toThrow(
      /^few-shot-map-correction bind must be a classifier storage binder/
    );
    expect(() => new FewShotMapCorrectionLens(device, {...props, temperature: 0})).toThrow(
      /^few-shot-map-correction temperature must round to float32 in/
    );
    expect(
      () => new FewShotMapCorrectionLens(device, {...props, id: 'parcel-review', temperature: 0})
    ).toThrow(/^parcel-review temperature must round to float32 in/);
  } finally {
    device.destroy();
  }
});

it('checks class-name count and lens buffer usage at construction', () => {
  const device = createNullWebGPUDevice();
  const cases: readonly [readonly string[], string, number, RegExp][] = [
    [
      ['Forest'],
      '',
      STORAGE_USAGE,
      /^few-shot-map-correction classes.length must equal classifier classCount/
    ],
    [
      CLASSES,
      'vectors',
      Buffer.COPY_DST,
      /^few-shot-map-correction vectors requires STORAGE usage/
    ],
    [
      CLASSES,
      'positions',
      Buffer.STORAGE,
      /^few-shot-map-correction positions must be imported with COPY_DST usage/
    ],
    [
      CLASSES,
      'probabilities',
      Buffer.STORAGE,
      /^few-shot-map-correction output.probabilities must be imported with COPY_SRC usage/
    ]
  ];
  try {
    for (const [classes, alteredPort, usage, message] of cases) {
      const storage = createCorrectionStorage(device, 'prototype', name =>
        name === alteredPort ? usage : STORAGE_USAGE
      );
      try {
        expect(() => new FewShotMapCorrectionLens(device, {classes, bind: storage.bind})).toThrow(
          message
        );
      } finally {
        storage.destroy();
      }
    }

    const otherDevice = createNullWebGPUDevice();
    const foreign = createCorrectionStorage(otherDevice);
    try {
      expect(
        () => new FewShotMapCorrectionLens(device, {classes: CLASSES, bind: foreign.bind})
      ).toThrow(/^few-shot-map-correction vectors must be a buffer on the lens device/);
    } finally {
      foreign.destroy();
      otherDevice.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('refuses identical or partially overlapping lens inputs on the same buffer', () => {
  const device = createNullWebGPUDevice();
  const cases = [
    [{positions: 4, vectors: 4}, /positions byte range must be disjoint from vectors/],
    [{positions: 4, edits: 48}, /positions byte range must be disjoint from edits/],
    [{parameters: 8, mask: 4}, /parameters byte range must be disjoint from mask/]
  ] as const;
  try {
    for (const [sharedInputs, message] of cases) {
      const storage = createCorrectionStorage(device, 'prototype', undefined, {sharedInputs});
      try {
        expect(
          () => new FewShotMapCorrectionLens(device, {classes: CLASSES, bind: storage.bind})
        ).toThrow(message);
      } finally {
        storage.destroy();
      }
    }
  } finally {
    device.destroy();
  }
});

it('checks packed centers against their selected cell, including exact inclusive area edges', () => {
  expect(getCheckedPixelEditPosition(GRID, 3, PIXEL_CENTERS[3])).toEqual([13, 20]);
  expect(getCheckedPixelEditPosition(NARROW_GRID, 1, [5_000_000.375, 0.5])).toBeUndefined();
  expect(getCheckedPixelEditPosition(NARROW_GRID, 2, [5_000_000.625, 0.5])).toEqual([
    5_000_000.5, 0.5
  ]);
  const pointGrid = {...GRID, pixelInterpretation: 'point'} as const;
  expect(getCheckedPixelEditPosition(pointGrid, 3, [12, 21])).toEqual([12, 21]);
});

it('derives odds, tie order, and mixed edit outcomes from the supplied raster and edits', () => {
  const inputs = {
    grid: GRID,
    dimensions: 2,
    classCount: 3,
    labelCapacity: 4,
    editCapacity: 6,
    suggestionCapacity: 2,
    vectors: VECTORS,
    mask: MASK
  };
  const added = runFewShotReference(inputs, {
    temperature: 1,
    edits: [
      {slot: 0, classIndex: 0, position: PIXEL_CENTERS[0]},
      {slot: 1, classIndex: 1, position: PIXEL_CENTERS[1]}
    ]
  });
  expect(added.probabilities[0]).toBeCloseTo(0.73105858, 7);
  expect(added.probabilities[1]).toBeCloseTo(0.26894142, 7);
  expect(added.margin[4]).toBeCloseTo(0.46211716, 7);
  expect(added.labels).toEqual([0, 1, 0, 0, 1, MISSING]);
  expect(added.suggestions).toEqual({ids: [2, 3], count: 2, requiredCount: 3, overflow: 1});
  expect(added.probabilities.slice(-3)).toEqual([NaN, NaN, NaN]);
  const corrected = runFewShotReference(
    inputs,
    {
      temperature: 1,
      edits: [
        {slot: 4, classIndex: MISSING, position: [NaN, NaN]},
        {slot: 0, classIndex: 2, position: PIXEL_CENTERS[0]},
        {slot: 0, classIndex: 1, position: PIXEL_CENTERS[0]},
        {slot: 0, classIndex: MISSING, position: [NaN, NaN]},
        {slot: 1, classIndex: 2, position: PIXEL_CENTERS[5]}
      ]
    },
    added.occupiedSlots
  );
  expect(corrected.probabilities.slice(0, 3)).toEqual([0, 1, 0]);
  expect(corrected.suggestions.ids).toEqual([0, 2]);
  expect(corrected.classCounts).toEqual([0, 1, 0]);
  expect(corrected.status.invalidCount).toBe(2);
  const erased = runFewShotReference(
    inputs,
    {
      temperature: 1,
      edits: [{slot: 1, classIndex: MISSING, position: [NaN, NaN]}]
    },
    corrected.occupiedSlots
  );
  expect(erased.validity).toEqual([0, 0, 0, 0, 0, 0]);
});
