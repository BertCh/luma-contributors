// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGPUComputationRecord} from '@luma-contributors/analysis/computation-record';
import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {beforeEach, expect, it, vi} from 'vitest';
import {readCogWindow} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/cog';
import {fetchStacItem} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/stac';
import type {SentinelL2AOptions} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a.display';
import scene from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a.scene';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {createSceneContextFixture} from './scene-context-fixture';

const {ambiguousHref, referenceVersion, reference} = vi.hoisted(() => ({
  ambiguousHref:
    'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/10/T/FK/2022/6/S2A_10TFK_20220623_0_L2A/B04.tif',
  referenceVersion: 'sentinel-gallery-replay-v1',
  // Constructed replay evidence. These values are never published as live SAFE observations.
  reference: {
    referenceHref: 'https://example.test/replay/original-B04.jp2',
    scale: 0.0001,
    offset: 0,
    samples: [
      {column: 7050, row: 4998, storedValue: 1000, reflectance: 0.1},
      {column: 7051, row: 4998, storedValue: 1200, reflectance: 0.12}
    ]
  }
}));

vi.mock(
  import(
    '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a-calibration.json'
  ),
  () => ({default: {version: referenceVersion, references: {[ambiguousHref]: reference}}})
);
vi.mock(
  import('../../../../examples/deck/spatial-analysis-showcase/src/data/remote/stac'),
  async importOriginal => ({...(await importOriginal()), fetchStacItem: vi.fn()})
);
vi.mock(
  import('../../../../examples/deck/spatial-analysis-showcase/src/data/remote/cog'),
  async importOriginal => ({...(await importOriginal()), readCogWindow: vi.fn()})
);

const REPLAY_BANDS = [
  ['red', 'B04', 10],
  ['nir', 'B08', 10],
  ['swir22', 'B12', 20],
  ['coastal', 'B01', 60],
  ['scl', 'SCL', 20]
] as const;

beforeEach(() => {
  vi.mocked(fetchStacItem).mockImplementation(async (collection, itemId) => {
    const date = itemId.split('_')[2];
    const year = date.slice(0, 4);
    const month = date.slice(4, 6);
    const day = date.slice(6, 8);
    const shifted = year !== '2021';
    const directory = `https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/10/T/FK/${year}/${Number(month)}/${itemId}`;
    return {
      type: 'Feature',
      id: itemId,
      collection,
      properties: {
        'proj:epsg': 32610,
        's2:processing_baseline': shifted ? '04.00' : '03.01',
        'earthsearch:boa_offset_applied': shifted,
        datetime: `${year}-${month}-${day}T00:00:00Z`
      },
      assets: Object.fromEntries(
        REPLAY_BANDS.map(([name, band, resolution]) => {
          const href = `${directory}/${band}.tif`;
          const side = 109800 / resolution;
          return [
            name,
            {
              href,
              'proj:shape': [side, side],
              'proj:transform': [resolution, 0, 600000, 0, -resolution, 4500000],
              'raster:bands':
                name === 'scl'
                  ? []
                  : [
                      {
                        scale: 0.0001,
                        offset: href === ambiguousHref ? -0.1 : shifted ? undefined : 0
                      }
                    ]
            }
          ];
        })
      )
    };
  });
  replayCogWindows();
});

function replayCogWindows(stale = false): void {
  vi.mocked(readCogWindow).mockImplementation(async (href, window) => {
    const [left, top, right, bottom] = window;
    const width = right - left;
    const height = bottom - top;
    const filename = String(href).split('/').pop();
    const resolution = REPLAY_BANDS.find(([, band]) => filename === `${band}.tif`)?.[2];
    if (!resolution) throw new Error(`Unexpected replay COG ${String(href)}`);
    const side = 109800 / resolution;
    const values = Uint16Array.from({length: width * height}, (_, index) => {
      if (filename === 'SCL.tif') return 4;
      if (filename !== 'B04.tif') return 3000;
      const column = left + (index % width);
      const row = top + Math.floor(index / width);
      if (stale && href === ambiguousHref && column === 7050 && row === 4998) return 1001;
      return column % 2 === 0 ? 1000 : 1200;
    });
    return {
      width,
      height,
      bands: [values],
      noData: 0,
      overview: 0,
      nativeGrid: {baseSize: [side, side], scale: [1, 1], fractionalWindow: window, window},
      raster: {
        width,
        height,
        bandCount: 1,
        dtype: 'uint16',
        data: [values],
        bands: [{index: 0, dtype: 'uint16'}],
        noData: 0,
        pixelRegistration: 'area'
      }
    };
  });
}

function createContext(device: Device, signal: AbortSignal) {
  return createSceneContextFixture<SentinelL2AOptions>({
    device,
    signal,
    forceSynthetic: false,
    options: {product: 'vegetation'},
    getViewState: () => scene.initialView,
    setStatus: vi.fn(),
    setReadout: vi.fn()
  });
}

it('uses its bundled calibration fixture in the live gallery entry with recorded provider metadata', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const controller = new AbortController();
  const instance = await scene.create(createContext(device, controller.signal));
  const writeText = vi.fn(async (_text: string) => {});
  const previousClipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  Object.defineProperty(navigator, 'clipboard', {configurable: true, value: {writeText}});
  try {
    instance.onAction?.('copyRecord', {product: 'vegetation'});
    expect(writeText).toHaveBeenCalledTimes(1);
    const record = JSON.parse(writeText.mock.calls[0][0]);
    expect(validateGPUComputationRecord(record).valid).toBe(true);
    const provenance = JSON.parse(record.parameters.provenance);
    expect(provenance.dataset.calibrationReferenceVersion).toBe(referenceVersion);
    const [red, nearInfrared] = provenance.cohorts[1].acquisitions[0].assets;
    expect(red).toMatchObject({
      href: ambiguousHref,
      calibration: {
        source: 'independent-safe-samples',
        reportedOffset: -0.1,
        scale: 0.0001,
        offset: 0,
        reference
      }
    });
    expect(nearInfrared.calibration).toMatchObject({
      source: 'provider-shift-flag',
      scale: 0.0001,
      offset: 0
    });
    expect(nearInfrared.calibration.reportedOffset).toBeUndefined();
  } finally {
    controller.abort();
    instance.destroy();
    if (previousClipboard) Object.defineProperty(navigator, 'clipboard', previousClipboard);
    else Reflect.deleteProperty(navigator, 'clipboard');
  }
});

it('rejects the same gallery fixture when its reference DN no longer matches', async () => {
  replayCogWindows(true);
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const controller = new AbortController();
  try {
    await expect(scene.create(createContext(device, controller.signal))).rejects.toThrow(
      /^sentinel-l2a cohort\[1\] acquisition\[0\] red calibrationReference\.samples must match/
    );
  } finally {
    controller.abort();
  }
});
