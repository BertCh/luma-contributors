// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {
  resolveSentinelL2AEncoding,
  validateSentinelL2AInputs
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a-input';
import {mapSentinelReadbacks} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a.compute';
import {makeSentinelL2ATile} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a-synthetic';
import {computeSentinelL2AOracle} from './sentinel-l2a-oracle';

describe('Sentinel-2 L2A scene inputs', () => {
  it('uses the supplied gain and zero offset for a provider-shifted scale-only asset', () => {
    const id = 'sentinel-l2a red';
    const asset = {href: 'https://example.test/red.tif', 'raster:bands': [{scale: 0.0002}]};
    const encoding = resolveSentinelL2AEncoding(id, asset, '05.00', true);
    expect(encoding).toEqual({kind: 'asset-scale-offset'});
    expect(() =>
      resolveSentinelL2AEncoding(
        id,
        {
          ...asset,
          'raster:bands': [{scale: Infinity}]
        },
        '05.00',
        true
      )
    ).toThrow(/^sentinel-l2a red asset scale must be finite float32/);

    const inputs = makeSentinelL2ATile();
    const [west, east] = inputs.cohorts;
    const [shifted, next] = east.acquisitions;
    const [red, ...otherAssets] = shifted.assets;
    const calibration = validateSentinelL2AInputs({
      ...inputs,
      cohorts: [
        west,
        {
          ...east,
          acquisitions: [
            {
              ...shifted,
              assets: [
                {
                  ...red,
                  encoding,
                  raster: {...red.raster, bands: [{index: 0, dtype: 'uint16', scale: 0.0002}]}
                },
                ...otherAssets
              ]
            },
            next
          ]
        }
      ]
    })[1][0][0];
    expect(calibration).toMatchObject({
      scale: 0.0002,
      offset: 0,
      reportedScale: 0.0002,
      source: 'provider-shift-flag'
    });
    expect(calibration?.reportedOffset).toBeUndefined();
  });

  it('distinguishes raw DN from provider-shifted samples at the same processing baseline', () => {
    const asset = {href: 'https://example.test/red.tif'};
    expect(resolveSentinelL2AEncoding('sentinel-l2a red', asset, '04.00', false)).toEqual({
      kind: 'sentinel-2-l2a-dn',
      processingBaseline: '04.00'
    });
    expect(
      resolveSentinelL2AEncoding(
        'sentinel-l2a red',
        {
          ...asset,
          'raster:bands': [{scale: 0.0001, offset: 0}]
        },
        '04.00',
        true
      )
    ).toEqual({kind: 'asset-scale-offset'});
    expect(() =>
      resolveSentinelL2AEncoding(
        'sentinel-l2a red',
        {
          ...asset,
          'raster:bands': [{scale: 0.0001}]
        },
        '04.00',
        false
      )
    ).toThrow(/^sentinel-l2a red asset scale and offset must both be supplied/);
    expect(() => resolveSentinelL2AEncoding('sentinel-l2a red', asset, '04.00', undefined)).toThrow(
      /^sentinel-l2a red asset without scale and offset requires an unshifted provider DN/
    );

    const inputs = makeSentinelL2ATile();
    const calibration = validateSentinelL2AInputs(inputs)[1][0][0];
    expect(calibration).toMatchObject({
      scale: 0.0001,
      offset: 0,
      reportedOffset: -0.1,
      source: 'provider-shift-flag'
    });
    const pinnedDataset = {...inputs.dataset, version: 'dixie-earth-search-windows-v1'};
    const [west, east] = inputs.cohorts;
    const [early, next] = west.acquisitions;
    expect(() =>
      validateSentinelL2AInputs({
        ...inputs,
        dataset: pinnedDataset,
        cohorts: [{...west, acquisitions: [early, {...early, datetime: next.datetime}]}, east]
      })
    ).toThrow(
      /^sentinel-l2a cohort\[1\] acquisition\[0\] red calibrationReference is required for a pinned 04\.00\+ Earth Search COG/
    );
  });

  it('refuses invalid limits, lattice and acquisition metadata before graph construction', () => {
    const input = makeSentinelL2ATile();
    expect(() => validateSentinelL2AInputs(input)).not.toThrow();
    expect(() => validateSentinelL2AInputs({...input, grid: {...input.grid, width: 241}})).toThrow(
      /^sentinel-l2a grid\.width/
    );
    expect(() => validateSentinelL2AInputs({...input, grid: {...input.grid, height: 5}})).toThrow(
      /^sentinel-l2a grid\.height/
    );
    expect(() =>
      validateSentinelL2AInputs({...input, grid: {...input.grid, pixelInterpretation: 'point'}})
    ).toThrow(/^sentinel-l2a grid must be a north-up 10 m area grid/);
    expect(() => validateSentinelL2AInputs({...input, cohorts: []})).toThrow(
      /^sentinel-l2a cohorts\.length/
    );
    expect(() =>
      validateSentinelL2AInputs({...input, dataset: {...input.dataset, version: ''}})
    ).toThrow(/^sentinel-l2a dataset must supply a nonempty version and attribution/);
    const [first, second] = input.cohorts;
    const update = (cohort: typeof first) =>
      validateSentinelL2AInputs({...input, cohorts: [cohort, second]});
    expect(() => update({...first, pixelBounds: [1, 0, 12, 6]})).toThrow(
      /^sentinel-l2a cohort\[0\] pixelBounds must be/
    );
    expect(() => update({...first, acquisitions: []})).toThrow(
      /^sentinel-l2a cohort\[0\] acquisitions\.length/
    );
    expect(() => update({...first, acquisitions: [...first.acquisitions].reverse()})).toThrow(
      /^sentinel-l2a cohort\[0\] acquisition\[1\] acquisitions must be in strictly increasing/
    );
    const [acquisition, ...others] = first.acquisitions;
    const withAssets = (assets: typeof acquisition.assets) =>
      update({...first, acquisitions: [{...acquisition, assets}, ...others]});
    expect(() => withAssets([])).toThrow(
      /^sentinel-l2a cohort\[0\] acquisition\[0\] assets\.length/
    );
    const [red, ...otherAssets] = acquisition.assets;
    expect(() => withAssets([{...red, name: 'nir'}, ...otherAssets])).toThrow(
      /assets\[0\]\.name must be red/
    );
    expect(() => withAssets([{...red, encoding: undefined}, ...otherAssets])).toThrow(
      /red encoding must be supplied/
    );
    expect(() =>
      withAssets([{...red, raster: {...red.raster, width: 99}}, ...otherAssets])
    ).toThrow(/red raster must be one area band on the expected 10 m window/);
    expect(() => withAssets([{...red, window: [0, 0, 1, 1]}, ...otherAssets])).toThrow(
      /red window must be a nonnegative native pixel rectangle/
    );
    expect(() =>
      withAssets([
        {
          ...red,
          encoding: {kind: 'sentinel-2-l2a-dn', processingBaseline: '04.00'}
        },
        ...otherAssets
      ])
    ).toThrow(
      /^sentinel-l2a cohort\[0\] acquisition\[0\] red encoding\.processingBaseline must agree/
    );
    expect(() =>
      update({...first, acquisitions: [{...acquisition, providerOffsetApplied: true}, ...others]})
    ).toThrow(
      /^sentinel-l2a cohort\[0\] acquisition\[0\] red encoding\.kind must use asset coefficients/
    );
  });

  it('accepts independently qualified coefficients and rejects evidence for stale pixel bytes', () => {
    const input = makeSentinelL2ATile();
    const [west, east] = input.cohorts;
    const [shifted, unshifted] = east.acquisitions;
    const shortwave = shifted.assets[2];
    const calibrationReference = {
      referenceHref: 'https://example.test/independent-safe.jp2',
      scale: 0.0001,
      offset: -0.1,
      samples: [
        {
          column: shortwave.window[0] + 3,
          row: shortwave.window[1] + 3,
          storedValue: 1600,
          reflectance: 0.06
        },
        {
          column: shortwave.window[0] + 4,
          row: shortwave.window[1] + 3,
          storedValue: 1800,
          reflectance: 0.08
        }
      ]
    };
    const resolve = (reference: typeof calibrationReference) =>
      validateSentinelL2AInputs({
        ...input,
        cohorts: [
          west,
          {
            ...east,
            acquisitions: [
              {
                ...shifted,
                assets: shifted.assets.map(asset =>
                  asset === shortwave ? {...asset, calibrationReference: reference} : asset
                )
              },
              unshifted
            ]
          }
        ]
      })[1][0][2];
    expect(resolve(calibrationReference)).toMatchObject({
      source: 'independent-safe-samples',
      scale: 0.0001,
      offset: -0.1,
      reference: calibrationReference
    });
    expect(() =>
      resolve({
        ...calibrationReference,
        samples: [
          {...calibrationReference.samples[0], storedValue: 1610, reflectance: 0.061},
          calibrationReference.samples[1]
        ]
      })
    ).toThrow(
      /^sentinel-l2a cohort\[1\] acquisition\[0\] swir22 calibrationReference\.samples must match/
    );
  });
});

it('matches hand-calculated radiometry, SCL edge, pair medoid and seam on the reference tile', () => {
  const {cohorts, mosaic} = computeSentinelL2AOracle(makeSentinelL2ATile());
  const [first, middle, last] = cohorts[0].acquisitions;
  // Native red at the first core pixel (row 6, column 6, stride 24).
  expect(first.raw[0].validity[150]).toBe(0);
  expect(first.calibrated[0].values[150]).toBeNaN();
  expect(middle.raw[0].values[150]).toBe(3000);
  expect(middle.calibrated[0].values[150]).toBeCloseTo(0.2, 12);
  expect(middle.calibrated[3].values[4]).toBe(0);
  expect(middle.calibrated[3].values[5]).toBeCloseTo(-0.05, 12);
  expect(middle.calibrated[3].validity[5]).toBe(1);
  // A north-up ramp of coastal reflectance and a cloudy SCL cell inside a coarse footprint.
  expect(first.aligned[3].values[13]).toBeCloseTo(0.22, 12);
  expect(first.aligned[3].validity[19]).toBe(0);
  expect(first.aligned[4].values.slice(6, 10)).toEqual([4, 4, 9, 9]);
  expect(first.aligned[2].values[7]).toBeNaN();
  expect(last.burnRatio.validity[8]).toBe(1);
  expect(last.burnRatio.validity[9]).toBe(0);
  expect(first.aligned[2].values[1]).toBeCloseTo(0.105, 12);
  // NDVI alone picks slice 1. In (NDVI, NBR), the approximate pairwise
  // distances are d(0,1)=0.491, d(0,2)=0.400 and d(1,2)=0.467, so slice 2 wins.
  expect(first.vegetation.values[1]).toBeCloseTo(0.2, 12);
  expect(middle.vegetation.values[1]).toBeCloseTo(3 / 7, 12);
  expect(last.vegetation.values[1]).toBeCloseTo(0.6, 12);
  expect(middle.burnRatio.values[1]).toBeCloseTo(9 / 191, 12);
  expect(cohorts[0].sliceIndex[1]).toBe(2);
  expect(mosaic.vegetation[1]).toBeCloseTo(0.6, 12);
  expect(mosaic.burnRatio[1]).toBeCloseTo(13 / 27, 12);
  expect(mosaic.sourceIndex.slice(6, 12)).toEqual([0, 0, 0, 1, 1, 1]);
  expect(mosaic.vegetation[9]).toBeCloseTo(0.5, 12);
  const coastal = cohorts[1].acquisitions[0];
  expect(coastal.calibrated[3].values[3]).toBeCloseTo(0.5, 12);
  expect(coastal.raw[3].values[4]).toBe(3400);
  expect(coastal.raw[3].validity[4]).toBe(0);
  expect(coastal.calibrated[3].values[4]).toBeNaN();
  expect(mosaic.sourceIndex[70]).toBe(0xffffffff);
  expect(mosaic.vegetation[70]).toBeNaN();
});

it('stops starting audit reads on the first error', async () => {
  const started: number[] = [];
  const failure = new Error('read failed');
  await expect(
    mapSentinelReadbacks([0, 1, 2], async index => {
      started.push(index);
      await Promise.resolve();
      if (index === 1) throw failure;
      return index;
    })
  ).rejects.toBe(failure);
  expect(started).toEqual([0, 1]);
});
