// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterAll, expect, expectTypeOf, test, vi} from 'vitest';
import type {Buffer} from '@luma.gl/core';
import {GPUVector, type GPUVectorFormat} from '@luma.gl/graph/gpu-data';

// Node uses isolate:false: discard previously evaluated consumers before applying this file's mocks.
vi.hoisted(() => vi.resetModules());
import {LayerClasses} from '@kepler.gl/layers';
import {
  createResidentAggregationLayerClasses,
  type ResidentAggregationLayerOptions
} from '../../../examples/deck/kepler-compute/src/resident-aggregation-layers';

// Exercise the adapter's native render gate without loading Kepler's WebGL bootstrap in Node.
vi.mock('@kepler.gl/utils', () => ({
  DataRow: class {
    constructor(
      readonly _dataContainer: unknown,
      readonly _rowIndex: number
    ) {}
  }
}));

vi.mock('@kepler.gl/layers', () => {
  class NativeLayer {
    id: string;
    config = {
      dataId: 'resident',
      isVisible: true,
      colorScale: 'quantize',
      visConfig: {opacity: 1, clusterRadius: 40, minClusterSize: 2, radiusRange: [2, 10]}
    };
    meta = {};
    constructor({id}: {id: string}) {
      this.id = id;
    }
    hasLayerData(layerData: {data?: unknown[]}) {
      return Boolean(layerData?.data?.length);
    }
    formatLayerData() {
      return {data: ['native']};
    }
    updateLayerMeta() {}
    getHoverData() {
      return 'native';
    }
    getZoomFactor() {
      return 1;
    }
    getCountLabelProps() {
      return {};
    }
    renderLayer() {
      return ['native'];
    }
  }
  class NativeGridLayer extends NativeLayer {}
  class NativeHexagonLayer extends NativeLayer {}
  class NativeClusterLayer extends NativeLayer {
    getColorRange() {
      return [
        [0, 0, 0],
        [255, 255, 255]
      ];
    }
  }
  return {
    LayerClasses: {grid: NativeGridLayer, hexagon: NativeHexagonLayer, cluster: NativeClusterLayer}
  };
});

function makeRenderVector<Format extends GPUVectorFormat>(
  format: Format,
  valueLength = 1
): GPUVector<Format> {
  // Deck layer construction borrows the vector; this spec does not initialize a GPU model.
  return new GPUVector({
    type: 'buffer',
    name: format,
    format,
    length: 1,
    valueLength,
    buffer: {byteLength: 64} as Buffer
  });
}

test('native aggregate overrides admit only the resident sentinel and honor split-map visibility', () => {
  const resolveAggregation = vi.fn<ResidentAggregationLayerOptions['resolveAggregation']>(() => ({
    reason: 'Unsupported native control'
  }));
  const resolveCluster = vi.fn<NonNullable<ResidentAggregationLayerOptions['resolveCluster']>>(
    () => ({reason: 'Unsupported cluster control'})
  );
  const onUnsupported = vi.fn();
  const classes = createResidentAggregationLayerClasses({
    isResidentDataset: datasetId => datasetId === 'resident',
    resolveAggregation,
    resolveCluster,
    onUnsupported,
    getBounds: () => [-75, 39, -73, 41]
  });
  for (const [layerIndex, kind] of [
    [0, 'grid'],
    [7, 'hexagon'],
    [12, 'cluster']
  ] as const) {
    const Constructor = classes[kind];
    const nativePrototype = LayerClasses[kind].prototype;
    expect(Object.getPrototypeOf(Constructor.prototype)).toBe(nativePrototype);
    const formatNativeLayerData = vi.spyOn(nativePrototype, 'formatLayerData');
    const getNativeHoverData = vi.spyOn(nativePrototype, 'getHoverData');
    const renderNativeLayer = vi.spyOn(nativePrototype, 'renderLayer');
    try {
      const layer = new Constructor({id: kind});
      type RenderParameters = Parameters<typeof layer.renderLayer>;
      expectTypeOf<[]>().not.toExtend<RenderParameters>();
      expectTypeOf<[{visible: boolean}]>().not.toExtend<RenderParameters>();
      expectTypeOf<[Omit<RenderParameters[0], 'idx'>]>().not.toExtend<RenderParameters>();

      const datasets = {};
      const previousLayerData = {data: ['previous']};
      const animationConfig = {
        domain: [0, 10],
        currentTime: 5,
        speed: 1,
        timeSteps: [0, 5, 10],
        defaultTimeFormat: null
      } satisfies NonNullable<Parameters<typeof layer.formatLayerData>[2]>;
      const sentinel = layer.formatLayerData(datasets, previousLayerData, animationConfig);
      expect(sentinel.residentAggregation).toBe(true);
      expect(layer.hasLayerData(sentinel)).toBe(true);
      expect(layer.hasLayerData({residentAggregation: true})).toBe(false);
      expect(layer.hasLayerData({data: [1]})).toBe(false);
      expect(formatNativeLayerData).not.toHaveBeenCalled();

      const dataContainer = {} as Parameters<typeof layer.getHoverData>[1];
      const nativeSourceRowIndex = (index: number) => index + 10;
      expect(
        layer.getHoverData(99, dataContainer, [], animationConfig, {
          index: 2,
          layer: {props: {nativeSourceRowIndex}}
        })
      ).toMatchObject({
        sourceRowIndex: 12,
        _dataContainer: null
      });
      expect(getNativeHoverData).not.toHaveBeenCalled();

      const renderOptions = {
        idx: layerIndex,
        data: sentinel,
        gpuFilter: {filterRange: [], filterValueUpdateTriggers: {}},
        mapState: {zoom: 10, width: 640, height: 480},
        layerCallbacks: {},
        animationConfig,
        visible: true
      } satisfies RenderParameters[0];
      expect(layer.renderLayer({...renderOptions, visible: false})).toEqual([]);
      expect(resolveAggregation).not.toHaveBeenCalled();
      expect(resolveCluster).not.toHaveBeenCalled();
      expect(layer.renderLayer(renderOptions)).toEqual([]);
      const resolver = kind === 'cluster' ? resolveCluster : resolveAggregation;
      expect(resolver).toHaveBeenCalledTimes(1);
      expect(resolver.mock.lastCall?.[0]).toBe('resident');
      expect(resolver.mock.lastCall?.[1]).toBe(layer);
      expect(onUnsupported.mock.calls).toEqual([
        [kind, kind === 'cluster' ? 'Unsupported cluster control' : 'Unsupported native control']
      ]);

      if (kind === 'cluster') {
        resolveCluster.mockReturnValueOnce({
          binding: {
            centers: makeRenderVector('float32x2'),
            radii: makeRenderVector('float32'),
            colors: makeRenderVector('unorm8x4'),
            clusterCount: 1,
            revision: 1,
            getMembers: async () => ({rows: [0], total: 1, truncated: false}),
            getValue: () => 1
          }
        });
      } else {
        resolveAggregation.mockReturnValueOnce({
          binding: {
            layout: {kind, bounds: [0, 0, 1, 1], gridSize: [1, 1], cellCount: 1},
            positions: makeRenderVector('vertex-list<float32x4>', 3),
            indices: makeRenderVector('vertex-list<uint32>', 3),
            rowIndices: makeRenderVector('vertex-list<uint32>', 3),
            counts: makeRenderVector('uint32'),
            values: makeRenderVector('float32'),
            contract: 'mercator-centroid-meters-float32',
            extruded: false
          }
        });
      }
      const emittedLayers = layer.renderLayer(renderOptions);
      expect(emittedLayers).toHaveLength(1);
      expect(emittedLayers[0].props).toMatchObject({idx: layerIndex, pickable: true});
      expect(renderNativeLayer).not.toHaveBeenCalled();

      layer.config.dataId = 'ordinary';
      const nativeData = layer.formatLayerData(datasets, previousLayerData, animationConfig);
      expect(nativeData).toEqual({data: ['native']});
      expect(formatNativeLayerData).toHaveBeenCalledTimes(1);
      // Native Kepler declares shorter methods even though the adapter forwards the whole tuple.
      const formatArguments: readonly unknown[] | undefined = formatNativeLayerData.mock.lastCall;
      expect(formatArguments?.[0]).toBe(datasets);
      expect(formatArguments?.[1]).toBe(previousLayerData);
      expect(formatArguments?.[2]).toBe(animationConfig);
      expect(layer.hasLayerData(sentinel)).toBe(false);
      expect(layer.hasLayerData({data: [1]})).toBe(true);
      const fields: NonNullable<Parameters<typeof layer.getHoverData>[2]> = [];
      const pickingInfo = {index: 2, layer: {props: {nativeSourceRowIndex}}};
      expect(layer.getHoverData(99, dataContainer, fields, animationConfig, pickingInfo)).toBe(
        'native'
      );
      expect(getNativeHoverData).toHaveBeenCalledTimes(1);
      const hoverArguments: readonly unknown[] | undefined = getNativeHoverData.mock.lastCall;
      expect(hoverArguments?.[0]).toBe(99);
      expect(hoverArguments?.[1]).toBe(dataContainer);
      expect(hoverArguments?.[2]).toBe(fields);
      expect(hoverArguments?.[3]).toBe(animationConfig);
      expect(hoverArguments?.[4]).toBe(pickingInfo);

      const nativeRenderOptions = {...renderOptions, data: nativeData};
      expect(layer.renderLayer(nativeRenderOptions)).toEqual(['native']);
      expect(renderNativeLayer).toHaveBeenCalledTimes(1);
      expect(renderNativeLayer.mock.lastCall?.[0]).toBe(nativeRenderOptions);
      resolveAggregation.mockClear();
      resolveCluster.mockClear();
      onUnsupported.mockClear();
    } finally {
      formatNativeLayerData.mockRestore();
      getNativeHoverData.mockRestore();
      renderNativeLayer.mockRestore();
    }
  }
});

// Remove mocked dependencies and their consumers before the next shared-worker spec.
afterAll(() => {
  vi.doUnmock('@kepler.gl/utils');
  vi.doUnmock('@kepler.gl/layers');
  vi.resetModules();
});
