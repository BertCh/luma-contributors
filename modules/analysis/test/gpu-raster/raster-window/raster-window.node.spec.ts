// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import '@loaders.gl/core/polyfills';
import type {
  NumericRasterData,
  RasterData,
  RasterValidityMask
} from '@loaders.gl/core/loader-utils';
import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPURasterWindow} from '../../../src/raster-analysis/raster-window/gpu-raster-window';
import {
  describeRasterWindow,
  planRasterWindow,
  type RasterWindowOptions
} from '../../../src/raster-analysis/raster-window/raster-window-parameters';
import {packRasterWindow} from '../../../src/raster-analysis/raster-window/raster-window-data';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  AREA_WINDOW,
  createMixedWindow,
  MIXED_WINDOW,
  OVERVIEW_WINDOW,
  POINT_WINDOW,
  TIFF_CALIBRATION,
  TIFF_CRS
} from './raster-window-oracle';
import {AREA_TIFF, POINT_TIFF, readTiffOverview, readTiffWindow} from './raster-window-tiff';

const OUTPUT_USAGE = Buffer.STORAGE | Buffer.COPY_DST;

function createRaster(): RasterData {
  return {
    width: 2,
    height: 1,
    bandCount: 1,
    data: Uint16Array.of(1, 2),
    dtype: 'uint16',
    transform: [1, 0, 0, 0, -1, 2]
  };
}

function createCase() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const values = createTransientView(graph, 'values', 'uint32', 2, OUTPUT_USAGE);
  const validity = createTransientView(graph, 'validity', 'uint32', 2, OUTPUT_USAGE);
  const complete = createTransientView(graph, 'complete', 'uint32', 1, OUTPUT_USAGE);
  return {
    graph,
    props: {
      id: 'window-test',
      raster: createRaster(),
      output: {bands: [{values, validity}], status: {complete}}
    }
  };
}

function getPackedWindow(raster: NumericRasterData, options: RasterWindowOptions = {}) {
  const {description, alphaBand, uploadBytes, payload} = planRasterWindow(
    raster,
    options,
    'window-test'
  );
  const staging = packRasterWindow(payload, description, alphaBand, uploadBytes);
  const {pixelCount, bands} = description;
  const planeBytes = pixelCount * Uint32Array.BYTES_PER_ELEMENT;
  return {
    description,
    values: bands.map(({format}, band) => {
      const sampleArray =
        format === 'sint32' ? Int32Array : format === 'uint32' ? Uint32Array : Float32Array;
      return Array.from(new sampleArray(staging, 2 * band * planeBytes, pixelCount));
    }),
    validity: bands.map((_, band) =>
      Array.from(new Uint32Array(staging, (2 * band + 1) * planeBytes, pixelCount))
    ),
    complete: new Uint32Array(staging).at(-1)
  };
}

it('matches the native GDAL window with translated corner affine and reversed source order', async () => {
  const raster = await readTiffWindow(AREA_TIFF, {
    bounds: [
      [500002, 1188],
      [500012, 1197]
    ],
    width: 5,
    height: 3,
    bands: [1, 0]
  });
  const result = getPackedWindow(raster, {
    pixelBounds: [1, -1, 6, 3],
    corePixelBounds: [2, 1, 4, 2]
  });
  expect([raster.width, raster.height]).toEqual([4, 3]);
  expect(result.description.availablePixelBounds).toEqual([1, 0, 4, 3]);
  expect(result.description.corePixelBounds).toEqual([1, 1, 3, 2]);
  expect(result.description.grid.affine).toEqual(AREA_WINDOW.affine);
  expect(result.description.grid.pixelInterpretation).toBe('area');
  expect(result.description.grid.coordinateReferenceSystem).toEqual({authority: TIFF_CRS});
  expect(result.description.bands.map(band => band.sourceBandIndex)).toEqual([1, 0]);
  expect(result.values).toEqual(AREA_WINDOW.values);
  expect(result.validity).toEqual(AREA_WINDOW.validity);
  expect(result.complete).toBe(1);
});

it('keeps the loader-normalized affine of a PixelIsPoint TIFF', async () => {
  const raster = await readTiffWindow(POINT_TIFF, {
    bounds: [
      [500003, 1189.5],
      [500009, 1195.5]
    ],
    width: 3,
    height: 2,
    bands: [1, 0],
    interleaved: true
  });
  const result = getPackedWindow(raster);
  expect(result.description.grid.pixelInterpretation).toBe('area');
  expect(result.description.grid.affine).toEqual(POINT_WINDOW.affine);
  expect(result.values).toEqual(POINT_WINDOW.values);
  expect(result.validity).toEqual(POINT_WINDOW.validity);
});

it('decodes and packs a calibrated odd-width overview from the public loader entry', async () => {
  const raster = await readTiffOverview();
  const {band, scale, offset} = TIFF_CALIBRATION;
  const result = getPackedWindow(raster);
  expect(raster.overview).toBe(OVERVIEW_WINDOW.level);
  expect(raster.bands?.[0]).toMatchObject({index: band - 1, scale, offset});
  expect(result.description.grid.level).toBe(OVERVIEW_WINDOW.level);
  expect([result.description.grid.width, result.description.grid.height]).toEqual(
    OVERVIEW_WINDOW.size
  );
  expect(result.description.grid.affine).toEqual(OVERVIEW_WINDOW.affine);
  expect(result.description.nativeResolution).toEqual(OVERVIEW_WINDOW.nativeResolution);
  expect(result.description.resolution).toEqual(OVERVIEW_WINDOW.nativeResolution);
  expect(result.description.bands[0]).toMatchObject({sourceBandIndex: band - 1, scale, offset});
  expect(result.values).toEqual([OVERVIEW_WINDOW.values]);
  expect(result.validity).toEqual([OVERVIEW_WINDOW.validity]);
});

it('packs mixed planes, applies payload-indexed and strided masks, and retains point registration', () => {
  const result = getPackedWindow(createMixedWindow(), {bands: [1, 0], pixelBounds: [1, -2, 5, 2]});
  expect(result.values).toEqual(MIXED_WINDOW.values);
  expect(result.validity).toEqual(MIXED_WINDOW.validity);
  expect(result.description.grid).toMatchObject({
    affine: MIXED_WINDOW.affine,
    pixelInterpretation: 'point',
    level: 2
  });
  expect(result.description.bands[0]).toMatchObject({sourceBandIndex: 2, scale: 2, offset: -1});
  expect(result.description.overzoom).toBe(true);
  expect(result.description.nativeResolution).toEqual([4.5, 6]);
  expect(result.description.resolution).toEqual([Math.hypot(2, 0.25), Math.hypot(0.5, -3)]);

  const alphaDisabled = getPackedWindow(createMixedWindow(), {bands: [0, 2], alphaBand: null});
  expect(alphaDisabled.validity[0][6]).toBe(1);
  const alphaSelected = getPackedWindow(createMixedWindow(), {bands: [2]});
  expect(alphaSelected.values[0][6]).toBe(0);
  expect(alphaSelected.validity[0][6]).toBe(1);
});

it('translates both affine axes and reads the correct row for a positive crop top', () => {
  const result = getPackedWindow(createMixedWindow(), {bands: [1, 0], pixelBounds: [1, 1, 2, 2]});
  expect(result.description.grid.affine).toEqual([2, 0.5, 102.5, 0.25, -3, 197.25]);
  expect(result.description.grid.pixelInterpretation).toBe('point');
  expect(result.values).toEqual([[0.125], [0]]);
  expect(result.validity).toEqual([[1], [1]]);
});

it('reads each getter-backed window option exactly once', () => {
  let bandReads = 0;
  let pixelBoundsReads = 0;
  let coreBoundsReads = 0;
  let alphaBandReads = 0;
  const window: RasterWindowOptions = {
    get bands(): RasterWindowOptions['bands'] {
      return ++bandReads === 1 ? [1, 0] : [0, 1];
    },
    get pixelBounds(): RasterWindowOptions['pixelBounds'] {
      return ++pixelBoundsReads === 1 ? [1, 0, 3, 2] : undefined;
    },
    get corePixelBounds(): RasterWindowOptions['corePixelBounds'] {
      return ++coreBoundsReads === 1 ? [1, 1, 2, 2] : undefined;
    },
    get alphaBand() {
      return ++alphaBandReads === 1 ? null : 2;
    }
  };
  const result = getPackedWindow(createMixedWindow(), window);
  expect([bandReads, pixelBoundsReads, coreBoundsReads, alphaBandReads]).toEqual([1, 1, 1, 1]);
  expect(result.description.bands.map(band => band.payloadBandIndex)).toEqual([1, 0]);
  expect(result.description.availablePixelBounds).toEqual([1, 0, 3, 2]);
  expect(result.description.corePixelBounds).toEqual([0, 1, 1, 2]);
  expect(result.validity[1][3]).toBe(1);
});

it('accepts cross-realm samples and masks while checking their intrinsic storage brands', () => {
  const data = runInNewContext('Uint16Array.of(65535, 42)') as Uint16Array;
  const mask = runInNewContext('Uint8Array.of(1, 0)') as Uint8Array;
  const raster: RasterData = {
    ...createRaster(),
    data,
    validityMasks: [{data: mask, width: 2, height: 1}]
  };
  expect(getPackedWindow(raster).values).toEqual([[65535, 42]]);
  expect(getPackedWindow(raster).validity).toEqual([[1, 0]]);

  const wrongSamples = runInNewContext('Int16Array.of(-1, 42)') as Int16Array;
  Object.defineProperty(wrongSamples, Symbol.toStringTag, {value: 'Uint16Array'});
  expect(() => describeRasterWindow({...raster, data: wrongSamples})).toThrow(
    /must be a uint16 typed array/
  );
  const wrongMask = runInNewContext('Int8Array.of(1, 0)') as Uint8Array;
  Object.defineProperty(wrongMask, Symbol.toStringTag, {value: 'Uint8Array'});
  expect(() =>
    describeRasterWindow({...raster, validityMasks: [{data: wrongMask, width: 2, height: 1}]})
  ).toThrow(/validityMasks\[0\]\.data must be a Uint8Array/);
});

it('accepts packed band-sequential input, a float32 nodata sentinel, and non-finite values', () => {
  const result = getPackedWindow(
    {
      ...createRaster(),
      bandCount: 2,
      dtype: 'float32',
      noData: 0.1,
      data: Float32Array.of(0.1, 3, NaN, 0.25)
    },
    {bands: [1, 0]}
  );
  expect(result.values).toEqual([
    [NaN, 0.25],
    [Math.fround(0.1), 3]
  ]);
  expect(result.validity).toEqual([
    [0, 1],
    [0, 1]
  ]);
});

it('publishes a completed window whose source validity is entirely zero', async () => {
  const raster = await readTiffWindow(AREA_TIFF, {
    bounds: [
      [600000, 2000],
      [600002, 2003]
    ],
    width: 1,
    height: 1,
    bands: [0]
  });
  const result = getPackedWindow(raster);
  expect(result.description.grid.affine).toEqual([2, 0, 600000, 0, -3, 2003]);
  expect(result.validity).toEqual([[0]]);
  expect(result.complete).toBe(1);
});

const INVALID_RASTERS: Array<[string, Partial<RasterData>, RegExp]> = [
  ['width', {width: 0}, /raster\.width/],
  ['height', {height: 1.5}, /raster\.height/],
  ['cell budget', {width: 8001, height: 2000}, /raster cell count.*16000000/],
  ['band count', {bandCount: 257}, /raster\.bandCount.*256/],
  ['band metadata count', {bands: []}, /raster\.bands must have 1/],
  ['data type', {data: Float32Array.of(1, 2)}, /raster\.data.*uint16 typed array/],
  ['data length', {data: Uint16Array.of(1)}, /raster\.data.*2 samples/],
  ['planar array count', {data: []}, /raster\.data must have 1 planar arrays/],
  [
    'interleaved array of planes',
    {data: [Uint16Array.of(1, 2)], interleaved: true},
    /raster\.data.*packed typed array.*interleaved/
  ],
  ['interleaved flag', {interleaved: 1 as unknown as boolean}, /raster\.interleaved/],
  ['global nodata', {noData: '1' as unknown as number}, /raster\.noData/],
  ['band type declaration', {bands: [{index: 0, dtype: 'float32'}]}, /raster\.bands\[0\]\.dtype/],
  ['band identity', {bands: [{index: -1, dtype: 'uint16'}]}, /raster\.bands\[0\]\.index/],
  [
    'band nodata',
    {bands: [{index: 0, dtype: 'uint16', noData: '' as unknown as number}]},
    /raster\.bands\[0\]\.noData/
  ],
  [
    'band scale',
    {bands: [{index: 0, dtype: 'uint16', scale: Infinity}]},
    /raster\.bands\[0\]\.scale.*finite/
  ],
  [
    'band offset',
    {bands: [{index: 0, dtype: 'uint16', offset: NaN}]},
    /raster\.bands\[0\]\.offset.*finite/
  ],
  ['missing affine', {transform: undefined}, /raster\.transform.*six finite/],
  ['singular affine', {transform: [1, 1, 0, 1, 1, 2]}, /raster\.transform.*invertible/],
  ['registration', {pixelRegistration: 'unknown' as never}, /raster\.pixelRegistration/],
  ['overview', {overview: -1}, /raster\.overview/],
  ['native resolution', {nativeResolution: [1, 0]}, /raster\.nativeResolution/],
  ['CRS format', {crs: '+proj=longlat'}, /raster\.crs/]
];

it.each(INVALID_RASTERS)('rejects invalid %s at construction', (_, patch, message) => {
  const {props} = createCase();
  expect(() => new GPURasterWindow({...props, raster: {...createRaster(), ...patch}})).toThrow(
    new RegExp(`^window-test ${message.source}`)
  );
});

const INVALID_MASKS: Array<[string, Partial<RasterValidityMask>, RegExp]> = [
  ['width', {width: 3}, /width/],
  ['height', {height: 0}, /height/],
  ['band', {band: 1}, /band/],
  ['offset', {offset: -1}, /offset/],
  ['pixel stride', {pixelStride: 0}, /pixelStride/],
  ['row stride', {rowStride: 0}, /rowStride/],
  ['address', {offset: 1}, /data.*covering/]
];

it.each(INVALID_MASKS)('rejects the malformed mask %s at construction', (_, patch, message) => {
  const {props} = createCase();
  const mask = {data: Uint8Array.of(1, 1), width: 2, height: 1, ...patch};
  expect(
    () => new GPURasterWindow({...props, raster: {...createRaster(), validityMasks: [mask]}})
  ).toThrow(new RegExp(`^window-test raster\\.validityMasks\\[0\\]\\.${message.source}`));
});

const INVALID_WINDOWS: Array<[string, RasterWindowOptions, RegExp]> = [
  ['selection size', {bands: []}, /bands\.length/],
  ['missing band', {bands: [1]}, /bands\[0\]/],
  ['alpha band', {alphaBand: 1}, /alphaBand/],
  ['inverted window', {pixelBounds: [0, 0, -1, 1]}, /pixelBounds.*increasing/],
  ['disjoint window', {pixelBounds: [-3, 0, -1, 1]}, /pixelBounds.*intersect/],
  ['core outside requested window', {corePixelBounds: [0, 0, 3, 1]}, /corePixelBounds.*contained/],
  [
    'core outside available window',
    {pixelBounds: [-3, 0, 2, 1], corePixelBounds: [-2, 0, -1, 1]},
    /corePixelBounds.*intersect/
  ]
];

it.each(INVALID_WINDOWS)('rejects %s at construction', (_, window, message) => {
  const {props} = createCase();
  expect(() => new GPURasterWindow({...props, window})).toThrow(
    new RegExp(`^window-test ${message.source}`)
  );
});

it('rejects repeated positions, ambiguous alpha and mixed data without real planes', () => {
  const raster = createMixedWindow();
  expect(() => describeRasterWindow(raster, {bands: [1, 1]})).toThrow(
    /^raster-window bands must contain unique/
  );
  raster.bands[0].colorInterpretation = 'alpha';
  expect(() => describeRasterWindow(raster)).toThrow(/^raster-window alphaBand must be explicit/);
  expect(() =>
    describeRasterWindow({...raster, interleaved: true} as unknown as NumericRasterData)
  ).toThrow(/^raster-window raster\.dtype mixed requires separate planar/);
});

it('refuses an oversized staging snapshot before packing even when all source planes alias', () => {
  const plane = new Uint8Array(65536);
  expect(() =>
    describeRasterWindow({
      ...createRaster(),
      width: plane.length,
      bandCount: 256,
      dtype: 'uint8',
      data: Array.from({length: 256}, () => plane)
    })
  ).toThrow(/^raster-window selected raster upload byteLength must be at most 134217728/);
});

it('rejects a finite affine if the crop translation or axis length would overflow', () => {
  expect(() =>
    describeRasterWindow(
      {
        ...createRaster(),
        transform: [1.7e308, 0, 1.7e308, 0, 0.5, 0]
      },
      {pixelBounds: [1, 0, 2, 1]}
    )
  ).toThrow(/^raster-window raster\.transform.*finite clipped window origin/);
  expect(() =>
    describeRasterWindow({
      ...createRaster(),
      width: 1,
      data: Uint16Array.of(1),
      transform: [1.7e308, 0, 0, 1.7e308, 0.5, 0]
    })
  ).toThrow(/^raster-window raster\.transform.*positive finite pixel spacing/);
});

it('requires finite extremal sample centers within the resident crop', () => {
  const {props} = createCase();
  const raster: RasterData = {...createRaster(), transform: [1e308, 0, 1e308, 0, -1, 0]};
  expect(() => new GPURasterWindow({...props, raster})).toThrow(
    /^window-test raster\.transform.*finite extremal sample centers/
  );
  const safeCrop = describeRasterWindow(raster, {pixelBounds: [0, 0, 1, 1]});
  expect(safeCrop.pixelCount).toBe(1);
  expect(safeCrop.grid.affine).toEqual(raster.transform);
});

it('checks destination format, length, usage, graph, overlap and status shape', () => {
  const {graph, props} = createCase();
  const {values, validity} = props.output.bands[0];
  const withValues = (replacement: GraphDataView<'uint32'>) =>
    new GPURasterWindow({
      ...props,
      output: {...props.output, bands: [{values: replacement, validity}]}
    });
  expect(() =>
    withValues(
      createTransientView(
        graph,
        'float',
        'float32',
        2,
        OUTPUT_USAGE
      ) as unknown as GraphDataView<'uint32'>
    )
  ).toThrow(/^window-test output\.bands\[0\]\.values must be packed.*uint32/);
  expect(() => withValues(createTransientView(graph, 'short', 'uint32', 1, OUTPUT_USAGE))).toThrow(
    /^window-test output\.bands\[0\]\.values must have 2 rows/
  );
  expect(() => withValues(createTransientView(graph, 'usage', 'uint32', 2))).toThrow(
    /^window-test output\.bands\[0\]\.values.*COPY_DST/
  );
  expect(() => withValues(createCase().props.output.bands[0].values)).toThrow(
    /^window-test output\.bands\[0\]\.values must belong to the same graph/
  );
  expect(() => withValues(validity)).toThrow(/^window-test .*logical byte ranges must not overlap/);
  expect(() => new GPURasterWindow({...props, output: {...props.output, bands: []}})).toThrow(
    /^window-test output\.bands must provide 1/
  );
  const overflow = createTransientView(graph, 'overflow', 'uint32', 1, OUTPUT_USAGE);
  const ownStatus = {...props.output.status, overflow};
  const inheritedStatus = Object.assign(Object.create({overflow}), props.output.status);
  for (const status of [ownStatus, inheritedStatus]) {
    expect(() => new GPURasterWindow({...props, output: {...props.output, status}})).toThrow(
      /^window-test output\.status\.overflow has no writer; supported fields: complete/
    );
  }
  expect(
    () => new GPURasterWindow({...props, output: {...props.output, status: {complete: values}}})
  ).toThrow(/^window-test output\.status\.complete must have 1 rows/);
});

it('accepts aligned planes in one writable import and refuses duplicate handles of the same buffer', () => {
  const {graph, props} = createCase();
  const shared = graph.device.createBuffer({byteLength: 512, usage: OUTPUT_USAGE});
  try {
    const descriptor = {byteLength: shared.byteLength, usage: OUTPUT_USAGE};
    const valuesHandle = graph.importBuffer({id: 'shared-values', ...descriptor}, shared);
    const duplicateHandle = graph.importBuffer({id: 'shared-validity', ...descriptor}, shared);
    const values = graph.createDataView(valuesHandle, {format: 'uint32', length: 2});
    const makeOutput = (handle: typeof valuesHandle) => ({
      status: props.output.status,
      bands: [
        {
          values,
          validity: graph.createDataView(handle, {format: 'uint32', length: 2, byteOffset: 256})
        }
      ]
    });
    expect(() => new GPURasterWindow({...props, output: makeOutput(valuesHandle)})).not.toThrow();
    expect(() => new GPURasterWindow({...props, output: makeOutput(duplicateHandle)})).toThrow(
      /^window-test output\.bands\[0\]\.validity and output\.bands\[0\]\.values must use one graph handle/
    );
  } finally {
    shared.destroy();
  }
});

it('declares one copy node against the snapshotted graph views and preflights its device size', () => {
  const {graph, props} = createCase();
  const contributor = new GPURasterWindow(props);
  const {values, validity} = props.output.bands[0];
  const {complete} = props.output.status;
  props.output.bands[0].values = validity;
  props.raster.transform![2] = 300;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.map(node => node.type)).toEqual(['copy']);
  expect(nodes[0].resources).toEqual([
    {buffer: values, usage: 'copy-destination'},
    {buffer: validity, usage: 'copy-destination'},
    {buffer: complete, usage: 'copy-destination'}
  ]);
  expect(nodes[0].workload).toMatchObject({
    commandCount: 3,
    readByteLength: 20,
    writeByteLength: 20
  });
  expect(contributor.raster.metadata.affine[2]).toBe(0);
  expect(() => contributor.getCommandNodes(createCase().graph)).toThrow(
    /^window-test views must belong/
  );
  Object.defineProperty(graph.device.limits, 'maxBufferSize', {value: 16});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^window-test staging byteLength must be at most 16/
  );
});
