// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import {dirname, join} from 'node:path';
import {HeatmapLayer} from '@deck.gl/aggregation-layers';
import {GlobeViewport, WebMercatorViewport, type Layer, type UpdateParameters} from '@deck.gl/core';
import {expect, test, vi} from 'vitest';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {createNullWebGPUDevice} from '../../analysis/test/utils/gpu-contributor-test-utils';
import {
  makeResidentHeatmapLayer,
  renderResidentHeatmapPasses,
  getResidentHeatmapReadiness,
  getResidentHeatmapUnsupportedReason
} from '../../../examples/deck/kepler-compute/src/resident-heatmap-layer';
import {getResidentHeatmapWeightShader} from '../../../examples/deck/kepler-compute/src/heatmap-weight-runtime';

function fixture() {
  const device = createNullWebGPUDevice();
  const positions = new GPUVector({
    format: 'float32x2',
    type: 'data',
    name: 'position',
    data: [
      new GPUData({format: 'float32x2', length: 2, buffer: device.createBuffer({byteLength: 16})})
    ]
  });
  const selectionMask = new GPUVector({
    format: 'uint32',
    type: 'data',
    name: 'mask',
    data: [new GPUData({format: 'uint32', length: 2, buffer: device.createBuffer({byteLength: 8})})]
  });
  return {device, inputs: {positions, selectionMask, revision: 1}};
}

test('resident wrapper preserves native configuration and constructor framing without CPU rows', () => {
  const {device, inputs} = fixture();
  class NativeHeatmap extends HeatmapLayer {
    override _updateTextureRenderingBounds(): void {
      throw new Error('native framing retained');
    }
  }
  const accessor = vi.fn(() => {
    throw new Error('CPU accessor');
  });
  const native = new NativeHeatmap({
    id: 'native',
    data: [{opaque: true}],
    getPosition: accessor,
    radiusPixels: 31,
    intensity: 2.25,
    threshold: 0.12,
    aggregation: 'MEAN',
    colorRange: [
      [1, 2, 3, 4],
      [5, 6, 7, 8]
    ],
    extensions: [],
    pickable: true
  });
  try {
    const resident = makeResidentHeatmapLayer(native, inputs);
    const replay = makeResidentHeatmapLayer(native, {...inputs, revision: 2});
    expect(resident.constructor).toBe(replay.constructor);
    expect(resident).toBeInstanceOf(NativeHeatmap);
    expect(resident.props).toMatchObject({
      radiusPixels: 31,
      intensity: 2.25,
      threshold: 0.12,
      aggregation: 'MEAN',
      data: [],
      extensions: [],
      pickable: false,
      weightsTextureSize: 512,
      debounceTimeout: 0
    });
    expect((resident as HeatmapLayer).props.colorRange).toBe(native.props.colorRange);
    expect(() => (resident as HeatmapLayer)._updateTextureRenderingBounds()).toThrow(
      'native framing retained'
    );
    (resident as HeatmapLayer)._setupAttributes();
    expect(accessor).not.toHaveBeenCalled();
    expect(inputs.positions.data[0].buffer.destroyed).toBe(false);
  } finally {
    device.destroy();
  }
});

test('mask revisions invalidate native density while unchanged controls do not', () => {
  const {device, inputs} = fixture();
  const native = new HeatmapLayer({id: 'revision', radiusPixels: 20});
  const resident = makeResidentHeatmapLayer(native, inputs) as HeatmapLayer;
  Object.defineProperty(resident, 'context', {value: {viewport: {zoom: 5}}});
  resident.state = {zoom: 5} as HeatmapLayer['state'];
  const flags = (revision: number, radiusPixels = 20) =>
    resident._getChangeFlags({
      props: {...resident.props, radiusPixels, residentInputs: {...inputs, revision}},
      oldProps: resident.props,
      changeFlags: {viewportChanged: false}
    } as unknown as UpdateParameters<HeatmapLayer>);
  try {
    expect(flags(1).dataChanged).toBe(false);
    expect(flags(2).dataChanged).toBeTruthy();
    expect(flags(1, 30).dataChanged).toBeTruthy();
    expect(flags(1).viewportZoomChanged).toBe(false);
  } finally {
    device.destroy();
  }
});

test('resident heatmap keeps its renderable, filterable rgba16float target on float32-capable devices', () => {
  const {device, inputs} = fixture();
  const resident = makeResidentHeatmapLayer(
    new HeatmapLayer({id: 'target-format'}),
    inputs
  ) as HeatmapLayer;
  resident.state = {} as HeatmapLayer['state'];
  try {
    const capabilities = vi
      .spyOn(device, 'getTextureFormatCapabilities')
      .mockImplementation(format => ({
        format,
        create: true,
        render: true,
        filter: true,
        blend: true,
        store: false
      }));
    Object.defineProperty(resident, 'context', {value: {device}});
    expect(getResidentHeatmapUnsupportedReason(device)).toBeUndefined();
    resident._setupTextureParams();
    expect(resident.state).toMatchObject({
      format: 'rgba16float',
      textureSize: 512,
      weightsScale: 1
    });
    for (const capability of ['render', 'filter', 'blend'] as const) {
      capabilities.mockReturnValueOnce({
        format: 'rgba16float',
        create: true,
        render: true,
        filter: true,
        blend: true,
        store: false,
        [capability]: false
      });
      expect(getResidentHeatmapUnsupportedReason(device)).toContain('rgba16float');
    }
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

test('resident palette reuses equal ramps and refreshes when Deck changes the color convention', () => {
  const {device, inputs} = fixture();
  const resident = makeResidentHeatmapLayer(
    new HeatmapLayer({id: 'palette', colorRange: [[0, 1, 1]]}),
    inputs
  ) as HeatmapLayer;
  const context = {device, viewport: new WebMercatorViewport({zoom: 5}), normalizedColors: false};
  Object.defineProperty(resident, 'context', {value: context});
  resident.state = {zoom: 5, worldBounds: [0, 0, 1, 1]} as HeatmapLayer['state'];
  const update = (colorRange: HeatmapLayer['props']['colorRange']) => {
    resident._updateHeatmapState({
      props: {...resident.props, colorRange},
      oldProps: resident.props,
      context,
      changeFlags: {viewportChanged: false}
    } as unknown as UpdateParameters<HeatmapLayer>);
  };
  const createTexture = vi.spyOn(device, 'createTexture');
  try {
    update([[0, 1, 1]]);
    const bytePalette = resident.state.colorTexture;
    update([[0, 1, 1]]);
    expect(resident.state.colorTexture).toBe(bytePalette);
    expect(createTexture).toHaveBeenCalledTimes(1);
    expect(createTexture).toHaveBeenLastCalledWith(
      expect.objectContaining({data: Uint8Array.of(0, 1, 1, 255)})
    );
    context.normalizedColors = true;
    update(resident.props.colorRange);
    expect(createTexture).toHaveBeenCalledTimes(2);
    expect(createTexture).toHaveBeenLastCalledWith(
      expect.objectContaining({data: Uint8Array.of(0, 255, 255, 255)})
    );
  } finally {
    resident.state.colorTexture?.destroy();
    vi.restoreAllMocks();
    device.destroy();
  }
});

test('resident kernel matches pinned native WebGPU Gaussian and documents the distinct GLSL patch', () => {
  const require = createRequire(import.meta.url);
  const deckDirectory = dirname(require.resolve('@deck.gl/aggregation-layers'));
  const nativeShader = readFileSync(join(deckDirectory, 'heatmap-layer/weights.wgsl.js'), 'utf8');
  const nativeMaximum = readFileSync(join(deckDirectory, 'heatmap-layer/max.wgsl.js'), 'utf8');
  const keplerPatch = readFileSync(
    join(dirname(require.resolve('@kepler.gl/layers')), 'heatmap-layer/deck-heatmap-layer.js'),
    'utf8'
  );
  const residentShader = getResidentHeatmapWeightShader('float32x2');
  for (const expression of [
    'exp(-pow(2.0 * distanceFromCenter, 2.0) / 0.05555)',
    '(1.77245385 * 0.166666)',
    'if (distanceFromCenter > 0.5)',
    'project_position_vec3_f64'
  ]) {
    expect(nativeShader).toContain(expression);
    expect(residentShader).toContain(expression);
  }
  expect(nativeMaximum).toContain('weights.r / max(1.0, weights.a)');
  expect(keplerPatch).toContain('value - 0.00443');
  expect(keplerPatch).toContain('fragColor.r = 1.0;');
  expect(residentShader).not.toContain('0.00443');
  expect(residentShader).toContain('attributes.weightValidity != 0u');
  expect(residentShader).toContain('attributes.selectionMask == 0u');
});

test('cold weight pipelines stay dirty and schedule a current-layer retry without source access', async () => {
  const {device, inputs} = fixture();
  const resident = makeResidentHeatmapLayer(new HeatmapLayer({id: 'cold'}), inputs) as HeatmapLayer;
  const pipeline = {isPending: true, isErrored: false};
  const render = vi.fn(() => true);
  const maximum = vi.fn();
  Object.defineProperty(resident, 'context', {
    value: {device, viewport: new WebMercatorViewport({zoom: 5})}
  });
  resident.state = {
    worldBounds: [0, 0, 1, 1],
    textureSize: 512,
    residentWeightRuntime: {transform: {model: {pipeline}}, render},
    maxWeightTransform: {
      model: {pipeline: {isPending: false, isErrored: false}, needsRedraw: () => false}
    }
  } as unknown as HeatmapLayer['state'];
  const retry = vi.spyOn(resident, 'setNeedsRedraw').mockImplementation(() => {});
  vi.spyOn(resident, 'getCurrentLayer').mockReturnValue(resident);
  vi.spyOn(resident, '_worldToCommonBounds').mockReturnValue([0, 0, 1, 1]);
  vi.spyOn(resident, '_updateMaxWeightValue').mockImplementation(maximum);
  try {
    resident._updateWeightmap();
    resident._updateWeightmap();
    expect(render).not.toHaveBeenCalled();
    renderResidentHeatmapPasses([resident]);
    renderResidentHeatmapPasses([resident]);
    expect(resident.state.isWeightMapDirty).toBe(true);
    expect(render).not.toHaveBeenCalled();
    expect(maximum).not.toHaveBeenCalled();
    await Promise.resolve();
    expect(retry).toHaveBeenCalledTimes(1);
    pipeline.isPending = false;
    renderResidentHeatmapPasses([resident]);
    expect(render).toHaveBeenCalledTimes(1);
    expect(maximum).toHaveBeenCalledTimes(1);
    expect(resident.state.isWeightMapDirty).toBe(false);
    expect(getResidentHeatmapReadiness(resident)).toMatchObject({
      revision: 1,
      completedRevision: 1,
      densityPending: false,
      presentationReady: false
    });
    retry.mockClear();
    render.mockReturnValueOnce(false);
    resident._updateWeightmap();
    renderResidentHeatmapPasses([resident]);
    expect(resident.state.isWeightMapDirty).toBe(true);
    expect(maximum).toHaveBeenCalledTimes(1);
    await Promise.resolve();
    expect(retry).toHaveBeenCalledTimes(1);
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

test('density waits for producer encoding and native loading waits for a later display draw', () => {
  const {device, inputs} = fixture();
  const resident = makeResidentHeatmapLayer(
    new HeatmapLayer({id: 'ordered', colorDomain: [2, 6]}),
    inputs
  ) as HeatmapLayer;
  const operations: string[] = [];
  const model = {pipeline: {isPending: false, isErrored: false}, _lastDrawTimestamp: -1};
  const viewport = new WebMercatorViewport({zoom: 5});
  Object.defineProperty(resident, 'context', {value: {device, viewport}});
  Object.defineProperty(resident, 'internalState', {value: {isAsyncPropLoading: () => false}});
  vi.spyOn(resident, 'getSubLayers').mockReturnValue([
    {isLoaded: true, getModels: () => [model]} as unknown as HeatmapLayer
  ]);
  vi.spyOn(resident, 'setNeedsRedraw').mockImplementation(() => {});
  vi.spyOn(resident, '_worldToCommonBounds').mockReturnValue([0, 0, 1, 1]);
  vi.spyOn(resident, '_updateMaxWeightValue').mockImplementation(() => {
    operations.push('maximum');
  });
  resident.state = {
    worldBounds: [0, 0, 1, 1],
    textureSize: 512,
    isWeightMapDirty: true,
    residentWeightRuntime: {
      transform: {model},
      render: () => {
        operations.push('density');
        return true;
      }
    },
    maxWeightTransform: {model: {...model, needsRedraw: () => false}}
  } as unknown as HeatmapLayer['state'];
  try {
    const triangle = resident.renderLayers() as Layer<{getColorDomain: () => readonly number[]}>;
    const metersPerPixel = viewport.distanceScales.metersPerUnit[2] / 512;
    expect(triangle.props.getColorDomain()).toEqual([2 * metersPerPixel, 6 * metersPerPixel]);
    expect(operations).toEqual([]);
    expect(resident.isLoaded).toBe(false);
    operations.push('selection', 'normalized weights');
    renderResidentHeatmapPasses([resident]);
    expect(operations).toEqual(['selection', 'normalized weights', 'density', 'maximum']);
    expect(resident.isLoaded).toBe(false);
    model._lastDrawTimestamp = device.timestamp;
    expect(resident.isLoaded).toBe(true);
    renderResidentHeatmapPasses([resident]);
    expect(operations).toHaveLength(4);
    resident._updateWeightmap();
    expect(resident.isLoaded).toBe(false);
    renderResidentHeatmapPasses([resident]);
    expect(resident.isLoaded).toBe(false);
    model._lastDrawTimestamp = device.timestamp;
    expect(resident.isLoaded).toBe(true);
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

test('globe reframing captures the Mercator density viewport before Deck renders sublayers', () => {
  const {device, inputs} = fixture();
  const globeViewport = new GlobeViewport({zoom: 4, resolution: 120});
  const densityViewport = new WebMercatorViewport({zoom: 7, latitude: 40});
  const context = {device, viewport: globeViewport};
  class NativeGlobeHeatmap extends HeatmapLayer {
    static override layerName = 'NativeGlobeHeatmap';

    _isGlobeHeatmap(): boolean {
      return true;
    }
    _getRadiusScale(): number {
      return 2;
    }
    override updateState(options: UpdateParameters<this>): void {
      // Kepler clears the previous bounds and swaps viewports when the density frame changes.
      this.state.worldBounds = undefined;
      this.context.viewport = densityViewport;
      try {
        super.updateState(options);
      } finally {
        this.context.viewport = globeViewport;
      }
    }
  }
  const resident = makeResidentHeatmapLayer(
    new NativeGlobeHeatmap({id: 'globe-reframe', radiusPixels: 20, colorDomain: [2, 6]}),
    inputs
  ) as HeatmapLayer;
  Object.defineProperty(resident, 'context', {value: context});
  const render = vi.fn(() => true);
  const pipeline = {isPending: false, isErrored: false};
  const texture = device.createTexture({width: 1, height: 1});
  resident.state = {
    zoom: 7,
    worldBounds: [-5, -5, 5, 5],
    textureSize: 512,
    weightsTexture: texture,
    maxWeightsTexture: texture,
    colorTexture: texture,
    normalizedColorRange: false,
    residentWeightRuntime: {transform: {model: {pipeline}}, render},
    maxWeightTransform: {model: {pipeline, needsRedraw: () => false}}
  } as unknown as HeatmapLayer['state'];
  const reframe = vi.spyOn(resident, '_updateBounds').mockImplementation(() => {
    resident.state.worldBounds = [-2, -2, 2, 2];
    return true;
  });
  vi.spyOn(resident, '_updateTextureRenderingBounds').mockImplementation(() => {});
  vi.spyOn(resident, '_worldToCommonBounds').mockImplementation(() => {
    expect(resident.context.viewport).toBe(densityViewport);
    return [0, 0, 16, 16];
  });
  vi.spyOn(resident, '_updateMaxWeightValue').mockImplementation(() => {});
  try {
    resident.updateState({
      props: resident.props,
      oldProps: resident.props,
      context,
      changeFlags: {viewportChanged: false}
    } as unknown as UpdateParameters<HeatmapLayer>);
    expect(reframe).toHaveBeenCalledWith(false);
    expect(resident.context.viewport).toBe(globeViewport);
    const triangle = resident.renderLayers() as Layer<{colorDomain: readonly number[]}>;
    const metersPerPixel = densityViewport.distanceScales.metersPerUnit[2] / 32;
    expect(triangle.props.colorDomain).toEqual([2 * metersPerPixel, 6 * metersPerPixel]);
    expect(render).not.toHaveBeenCalled();
    renderResidentHeatmapPasses([resident]);
    expect(render).toHaveBeenCalledWith(
      expect.objectContaining({
        viewport: densityViewport,
        commonBounds: [0, 0, 16, 16],
        radiusPixels: 40
      })
    );
  } finally {
    texture.destroy();
    vi.restoreAllMocks();
    device.destroy();
  }
});
