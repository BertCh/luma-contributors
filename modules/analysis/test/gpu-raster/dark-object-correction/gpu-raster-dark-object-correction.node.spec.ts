// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterDarkObjectCorrection,
  type GPURasterDarkObjectCorrectionProps
} from '../../../src/raster-analysis/dark-object-correction/index';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {createRasterContributorFixture} from '../raster-grid/raster-contributor-test-fixture';
import {
  computeBurnRatioOracle,
  computeDarkObjectOracle,
  DARK_PIXELS,
  FLOAT32_MAXIMUM,
  NEAR_INFRARED,
  OTHER_DARK_PIXELS,
  SHORTWAVE_INFRARED,
  UNUSABLE_DARK_PIXELS
} from './dark-object-correction-oracle';

function createFixture() {
  const context = createRasterContributorFixture(5, 2);
  const {view, grid} = context;
  const input = {
    id: 'near-infrared',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32')},
    validity: view('uint32')
  };
  const output = {
    values: view('float32'),
    validity: view('uint32'),
    pathReflectance: view('float32', 1),
    status: {approximation: view('uint32', 1)}
  };
  const props = {id: 'darkband', grid, input, mask: view('uint32'), output};
  return {...context, props};
}

it('recovers the known clear reflectance and hand-computed burn ratio from injected haze', () => {
  const near = computeDarkObjectOracle(NEAR_INFRARED.calibrated, DARK_PIXELS);
  const short = computeDarkObjectOracle(SHORTWAVE_INFRARED.calibrated, DARK_PIXELS);
  expect(near.pathReflectance).toBe(0.08);
  expect(short.pathReflectance).toBe(0.04);
  for (const [result, fixture] of [
    [near, NEAR_INFRARED],
    [short, SHORTWAVE_INFRARED]
  ] as const) {
    expect(result.validity).toEqual([1, 1, 1, 1, 0, 1, 1, 0, 1, 1]);
    for (const [index, value] of result.values.entries()) {
      if (index === 4 || index === 7) expect(value).toBeNull();
      else expect(value).toBeCloseTo(fixture.clear[index], 14);
    }
  }
  const ratio = computeBurnRatioOracle(near.values, short.values);
  expect(ratio[0]).toBeCloseTo(0.4, 14);
  expect(ratio[1]).toBeNull();
  expect(ratio[5]).toBeCloseTo(0.5, 14);
  const replay = computeDarkObjectOracle(NEAR_INFRARED.calibrated, OTHER_DARK_PIXELS);
  expect(replay.pathReflectance).toBe(0.105);
  expect(replay.values[0]).toBeCloseTo(0.255, 14);
  const empty = computeDarkObjectOracle(NEAR_INFRARED.calibrated, UNUSABLE_DARK_PIXELS);
  expect(empty).toEqual({
    pathReflectance: null,
    values: Array(10).fill(null),
    validity: Array(10).fill(0)
  });
});

it('uses nonzero flags, excludes nonfinite inputs, and floors only the path estimate', () => {
  expect(
    computeDarkObjectOracle(
      [-0.5, -0.25, 1.5, NaN, -Infinity, Infinity],
      [7, 3, 0, 1, 1, 1],
      [0, 2, 1, 1, 1, 1]
    )
  ).toEqual({
    pathReflectance: 0,
    values: [null, -0.25, 1.5, null, null, null],
    validity: [0, 1, 1, 0, 0, 0]
  });
});

it('classifies residuals outside float32 range as missing and preserves the exact boundary', () => {
  expect(computeDarkObjectOracle([FLOAT32_MAXIMUM, -FLOAT32_MAXIMUM], [1, 0])).toEqual({
    pathReflectance: FLOAT32_MAXIMUM,
    values: [0, null],
    validity: [1, 0]
  });
  expect(computeDarkObjectOracle([FLOAT32_MAXIMUM, -1], [1, 0]).validity).toEqual([1, 0]);
  const boundaryPath = 2 ** 127;
  const boundarySource = boundaryPath - FLOAT32_MAXIMUM;
  expect(computeDarkObjectOracle([boundaryPath, boundarySource], [1, 0])).toEqual({
    pathReflectance: boundaryPath,
    values: [0, -FLOAT32_MAXIMUM],
    validity: [1, 1]
  });
});

it('refuses incompatible grids, uncalibrated bands and malformed input views', () => {
  const {graph, props, view} = createFixture();
  const {grid, input} = props;
  const construct = (changes: Partial<GPURasterDarkObjectCorrectionProps>) => () =>
    new GPURasterDarkObjectCorrection({...props, ...changes});
  try {
    expect(construct({grid: {...grid, width: 0}})).toThrow(
      /^darkband grid dimensions must be positive integers/
    );
    expect(construct({grid: {...grid, width: 2 ** 32}})).toThrow(
      /^darkband grid cell count .*4294967295/
    );
    expect(construct({grid: {...grid, affine: [1, 0, 0, 0, 1, Infinity]}})).toThrow(
      /^darkband grid affine must be six finite values/
    );
    expect(construct({grid: {...grid, affine: [1, 0, 0, 0, 0, 0]}})).toThrow(
      /^darkband input affine must be invertible/
    );
    expect(construct({grid: {...grid, pixelInterpretation: 'edge' as 'area'}})).toThrow(
      /^darkband grid\.pixelInterpretation must be area or point/
    );
    expect(construct({input: {...input, id: ''}})).toThrow(/^darkband input\.id must be nonempty/);
    expect(construct({input: {...input, format: 'uint32' as 'float32'}})).toThrow(
      /^darkband input\.format must be float32/
    );
    const texture = graph.createTransientTexture({
      id: 'calibrated-texture',
      format: 'r32float',
      width: 5,
      height: 2,
      usage: Texture.SAMPLE
    });
    const textureInput = {
      ...input,
      storage: {kind: 'texture', view: graph.createTextureView(texture)}
    };
    expect(construct({input: textureInput as unknown as typeof input})).toThrow(
      /^darkband input\.storage\.kind must be buffer/
    );
    expect(construct({input: {...input, scale: 0.0001}})).toThrow(
      /^darkband input\.scale must be absent or 1/
    );
    expect(construct({input: {...input, offset: -0.1}})).toThrow(
      /^darkband input\.offset must be absent or 0/
    );
    expect(construct({input: {...input, noDataValue: 0}})).toThrow(
      /^darkband input\.noDataValue must be absent/
    );
    expect(
      construct({input: {...input, storage: {...input.storage, values: view('float32', 9)}}})
    ).toThrow(/^darkband input\.storage\.values must have 10 rows/);
    expect(
      construct({
        input: {
          ...input,
          storage: {
            ...input.storage,
            values: view('uint32') as unknown as GraphDataView<'float32'>
          }
        }
      })
    ).toThrow(/^darkband input\.storage\.values must be packed, uint32-aligned float32 GPU data/);
    expect(construct({input: {...input, validity: view('uint32', 9)}})).toThrow(
      /^darkband input\.validity must have 10 rows/
    );
    expect(
      construct({
        input: {...input, validity: view('float32') as unknown as GraphDataView<'uint32'>}
      })
    ).toThrow(/^darkband input\.validity must be packed, uint32-aligned uint32 GPU data/);
    expect(construct({mask: view('uint32', 9)})).toThrow(/^darkband mask must have 10 rows/);
    expect(construct({mask: view('float32') as unknown as GraphDataView<'uint32'>})).toThrow(
      /^darkband mask must be packed, uint32-aligned uint32 GPU data/
    );
  } finally {
    graph.device.destroy();
  }
});

it('refuses missing containers and buffer usage with the named port at construction', () => {
  const {graph, props} = createFixture();
  const construct = (changes: object) => () =>
    new GPURasterDarkObjectCorrection({...props, ...changes});
  try {
    expect(
      () =>
        new GPURasterDarkObjectCorrection(
          undefined as unknown as GPURasterDarkObjectCorrectionProps
        )
    ).toThrow(/^raster-dark-object-correction props must be an object/);
    expect(construct({grid: undefined})).toThrow(/^darkband grid must be an object/);
    expect(construct({grid: {...props.grid, affine: undefined}})).toThrow(
      /^darkband grid affine must be six finite values/
    );
    expect(construct({grid: {...props.grid, levelZeroOrigin: 123}})).toThrow(
      /^darkband grid\.levelZeroOrigin must contain two finite coordinates/
    );
    expect(construct({grid: {...props.grid, coordinateReferenceSystem: 123}})).toThrow(
      /^darkband grid\.coordinateReferenceSystem must be an object/
    );
    expect(construct({input: undefined})).toThrow(/^darkband input must be an object/);
    expect(construct({input: {...props.input, storage: undefined}})).toThrow(
      /^darkband input\.storage must be an object/
    );
    expect(construct({output: undefined})).toThrow(/^darkband output must be an object/);
    expect(construct({output: {...props.output, status: null}})).toThrow(
      /^darkband output\.status must be an object when supplied/
    );

    const copyOnly = graph.importBuffer({id: 'copy-only', byteLength: 40, usage: Buffer.COPY_DST});
    const copyOnlyMask = graph.createDataView(copyOnly, {format: 'uint32', length: 10});
    expect(construct({mask: copyOnlyMask})).toThrow(
      /^darkband mask buffer usage must include Buffer\.STORAGE/
    );
    const copyOnlyPath = graph.createDataView(copyOnly, {format: 'float32', length: 1});
    expect(construct({output: {...props.output, pathReflectance: copyOnlyPath}})).toThrow(
      /^darkband output\.pathReflectance buffer usage must include Buffer\.STORAGE/
    );
  } finally {
    graph.device.destroy();
  }
});

it('refuses malformed, unsupported, aliased and foreign destinations', () => {
  const {graph, props, view} = createFixture();
  const foreign = createFixture();
  const make = (changes: Partial<GPURasterDarkObjectCorrectionProps['output']>) => () =>
    new GPURasterDarkObjectCorrection({...props, output: {...props.output, ...changes}});
  try {
    expect(make({values: view('uint32') as unknown as GraphDataView<'float32'>})).toThrow(
      /^darkband output\.values must be packed, uint32-aligned float32 GPU data/
    );
    expect(make({values: view('float32', 11)})).toThrow(
      /^darkband output\.values must have 10 rows/
    );
    expect(make({validity: view('uint32', 9)})).toThrow(
      /^darkband output\.validity must have 10 rows/
    );
    expect(make({validity: view('float32') as unknown as GraphDataView<'uint32'>})).toThrow(
      /^darkband output\.validity must be packed, uint32-aligned uint32 GPU data/
    );
    expect(make({pathReflectance: view('float32', 2)})).toThrow(
      /^darkband output\.pathReflectance must have 1 rows/
    );
    expect(
      make({pathReflectance: view('uint32', 1) as unknown as GraphDataView<'float32'>})
    ).toThrow(/^darkband output\.pathReflectance must be packed, uint32-aligned float32 GPU data/);
    expect(make({status: {approximation: view('uint32', 2)}})).toThrow(
      /^darkband output\.status\.approximation must have 1 rows/
    );
    expect(
      make({status: {approximation: view('float32', 1) as unknown as GraphDataView<'uint32'>}})
    ).toThrow(
      /^darkband output\.status\.approximation must be packed, uint32-aligned uint32 GPU data/
    );
    const unsupportedStatus = {...props.output.status, complete: view('uint32', 1)};
    expect(make({status: unsupportedStatus})).toThrow(
      /^darkband output\.status\.complete has no writer; supported fields: approximation/
    );
    expect(make({validity: props.mask})).toThrow(
      /^darkband outputs must not share buffers with inputs: output\.validity conflicts with mask/
    );
    const pathAlias = graph.createDataView(props.output.values.buffer, {
      format: 'float32',
      length: 1
    });
    expect(make({pathReflectance: pathAlias})).toThrow(
      /^darkband outputs must not share buffers with inputs: output\.pathReflectance conflicts with output\.values/
    );
    expect(make({pathReflectance: foreign.props.output.pathReflectance})).toThrow(
      /^darkband output\.pathReflectance must belong to the same graph as input/
    );
  } finally {
    graph.device.destroy();
    foreign.graph.device.destroy();
  }
});

it('captures all nested layouts and keeps mask selection distinct from correction', () => {
  const {graph, props, view} = createFixture();
  const originalMask = props.mask;
  const originalSource = props.input.storage.values;
  const originalPath = props.output.pathReflectance;
  const originalValues = props.output.values;
  const originalApproximation = props.output.status.approximation;
  try {
    const correction = new GPURasterDarkObjectCorrection(props);
    props.grid.width = 1;
    props.input.storage.values = view('float32');
    props.mask = view('uint32');
    props.output.pathReflectance = view('float32', 1);
    props.output.values = view('float32');
    props.output.status.approximation = view('uint32', 1);
    expect(correction.grid.width).toBe(5);
    expect(correction.outputBand.storage.values).toBe(originalValues);
    const nodes = correction.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(correction.estimatedCommandNodeCount);
    expect(nodes[0].resources).toContainEqual({buffer: originalMask, usage: 'storage-read'});
    expect(nodes[0].resources).toContainEqual({buffer: originalSource, usage: 'storage-read'});
    const pathNode = nodes.find(node => node.id === 'darkband-estimate-path');
    expect(pathNode?.resources).toContainEqual({buffer: originalPath, usage: 'storage-read-write'});
    expect(pathNode?.resources).toContainEqual({
      buffer: originalApproximation,
      usage: 'storage-read-write'
    });
    const extentId = 'darkband-internal-statistics-extent-finalize';
    const extentNode = nodes.find(node => node.id === extentId);
    expect(extentNode).toBeDefined();
    const correctionNodes = nodes.filter(node => !node.id.startsWith('darkband-internal-'));
    const sources = getParsedKernelSources(correctionNodes);
    expect(sources.get('darkband-select-dark-pixels')).toContain(
      'darkMask[darkMaskOffset + index] != 0u'
    );
    expect(sources.get('darkband-estimate-path')).toContain(
      'selectedCount[selectedCountOffset] != 0u'
    );
    const subtractSource = sources.get('darkband-subtract-path');
    expect(subtractSource).toMatch(
      /usable = min\(sourceMagnitude, pathWord\) <= headroom;[\s\S]+if \(usable\) \{\s+let differenceWord/
    );
    expect(subtractSource).not.toContain('darkMask');
    expect(() => graph.add(correction)).not.toThrow();
    const registeredNodes = correction.getCommandNodes(graph);
    expect(registeredNodes[0]).toBe(nodes[0]);
    expect(registeredNodes.find(node => node.id === extentId)).toBe(extentNode);
  } finally {
    graph.device.destroy();
  }
});
