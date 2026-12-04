// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {act, createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {Deck, MapView, CompositeLayer, type Layer} from '@deck.gl/core';
import type {Device} from '@luma.gl/core';
import type {GPUData} from '@luma.gl/graph/gpu-data';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {KeplerComputeSession} from '../../src/session/compute-session';
import {GPUSolidPolygonLayer} from '../../../../examples/deck/kepler-compute/gpu-layers/index';
import {assembleKeplerGroupedPolygons} from '../../../../examples/deck/kepler-compute/src/geometry-preparation/grouped-polygons/grouped-polygons';
import {makeKeplerGeometryGPUVectors} from '../../../../examples/deck/kepler-compute/src/geometry-preparation/geometry-gpu-vectors';
import {
  preparePublishedGeometry,
  PublishedSourceRuntime
} from '../../../../examples/deck/kepler-compute/src/source-publication';
import {GroupedPolygonSourcePanel} from '../../../../examples/deck/kepler-compute/src/grouped-polygon-source-panel';
import {loadLocalSource} from '../../../../examples/deck/kepler-compute/src/remote-source-loader';
import {createResidentInputValidator} from '../../../../examples/deck/kepler-compute/src/resident-input-validator';
import {readViewerLayer} from '../../../../examples/deck/kepler-compute/src/standalone-viewer-config';
import {createViewerDataset} from '../../../../examples/deck/kepler-compute/src/standalone-viewer-data';
import {buildViewerLayers} from '../../../../examples/deck/kepler-compute/src/standalone-viewer-layers';
import {
  CLOSED_XYZ,
  FEATURE_IDS,
  FILL_XYZW,
  RING_VERTEX_OFFSETS,
  VERTEX_COLUMNS,
  makeReferencePolygonTable,
  makeShuffledVertices,
  position
} from './grouped-polygons-reference';

const PICK_POSITIONS = [
  position(-10, 0), // Shell, safely outside the hole.
  position(6, 10), // The same feature's detached polygon.
  position(6, 0), // The second feature shares XY with the shell, including one different Z.
  position(-6, 0) // The hole.
];

async function inspectLayer(
  device: Device,
  layer: Layer,
  inspect: (deck: Deck<MapView>) => Promise<void>
): Promise<void> {
  const parent = document.createElement('div');
  document.body.append(parent);
  let drawingError: Error | undefined;
  let drawn = false;
  const deck = new Deck({
    device,
    parent,
    width: 256,
    height: 256,
    useDevicePixels: false,
    views: new MapView({id: 'map'}),
    initialViewState: {longitude: 0, latitude: 0, zoom: 14, pitch: 35},
    layers: [layer],
    onError: error => {
      drawingError = error;
    },
    onAfterRender: () => {
      drawn = true;
    }
  });
  try {
    await vi.waitFor(
      () => {
        if (drawingError) throw drawingError;
        expect(deck.isInitialized && drawn && layer.isLoaded).toBe(true);
        const drawingLayer =
          layer instanceof CompositeLayer
            ? layer.getSubLayers().find(child => child.id === `${layer.id}-polygons-fill`)
            : layer;
        const models = drawingLayer?.getModels() ?? [];
        expect(models.length).toBeGreaterThan(0);
        for (const model of models) expect(model.pipeline.linkStatus).toBe('success');
      },
      {timeout: 10_000}
    );
    await inspect(deck);
    expect(drawingError).toBeUndefined();
  } finally {
    deck.finalize();
    parent.remove();
  }
}

async function readPacked(
  chunk: GPUData,
  ArrayType: new (
    buffer: ArrayBufferLike,
    byteOffset: number,
    length: number
  ) => Float32Array | Uint32Array
) {
  const bytes = await chunk.buffer.readAsync(
    chunk.byteOffset,
    chunk.valueLength * chunk.byteStride
  );
  return Array.from(new ArrayType(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4));
}

test('resident WebGPU buffers and picks at XYZ positions match the multipart GeoArrow control', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grouped = assembleKeplerGroupedPolygons(makeShuffledVertices(), VERTEX_COLUMNS).table;
  const reference = makeReferencePolygonTable();
  const indexBuffers: number[][] = [];
  for (const [route, table] of [
    ['grouped', grouped],
    ['reference', reference]
  ] as const) {
    const geometry = makeKeplerGeometryGPUVectors(
      device,
      preparePublishedGeometry(table, 'geometry')
    );
    try {
      const [fill] = geometry.polygons.positions.data;
      const [indices] = geometry.polygons.indices.data;
      const [rowIndices] = geometry.polygons.rowIndices.data;
      const [outlines] = geometry.polygonOutlines.getPath.data;
      expect(Array.from(fill.valueOffsets!), route).toEqual([0, 12, 16]);
      expect(Array.from(indices.valueOffsets!), route).toEqual([0, 30, 36]);
      expect(Array.from(outlines.valueOffsets!), route).toEqual(RING_VERTEX_OFFSETS);
      // XYZ values are exact in Float32. The fill omits the closing copies and pads each XYZ to vec4.
      expect(await readPacked(fill, Float32Array), route).toEqual(FILL_XYZW);
      expect(await readPacked(outlines, Float32Array), route).toEqual(CLOSED_XYZ);
      indexBuffers.push(await readPacked(indices, Uint32Array));
      expect(await readPacked(rowIndices, Uint32Array), route).toEqual([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1
      ]);
      const layer = new GPUSolidPolygonLayer({
        id: route,
        ...geometry.polygons,
        getFillColor: [40, 150, 200, 255],
        pickable: true
      });
      const expectedRows = [0, 0, 1, null];
      const expectedIds = [FEATURE_IDS[0], FEATURE_IDS[0], FEATURE_IDS[1], null];
      await inspectLayer(device, layer, async deck => {
        const featureIds = table.getChild('featureId')!;
        const viewport = deck.getViewports()[0];
        for (const [index, probe] of PICK_POSITIONS.entries()) {
          const [x, y] = viewport.project(probe);
          const identity = await deck.pickObjectAsync({x, y});
          const row = expectedRows[index];
          if (row === null) {
            expect(identity, route).toBeNull();
            continue;
          }
          expect(identity?.index, route).toBe(row);
          expect(identity).toHaveProperty('gpuVector', {
            rowIndex: row,
            batchIndex: 0,
            batchRowIndex: row
          });
          expect(featureIds.get(identity!.index), route).toBe(expectedIds[index]);
        }
      });
    } finally {
      const fence = device.createFence();
      try {
        await fence.signaled;
      } finally {
        fence.destroy();
        geometry.destroy();
      }
    }
  }
  expect(indexBuffers[0]).toEqual(indexBuffers[1]);
}, 35_000);

test('standalone WebGPU picks preserve distinct UTF-8 IDs across IPC and both parts of a feature', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const vertices = makeShuffledVertices();
  const ids = Array.from(vertices.getChild('parcel')!, value =>
    value === BigInt(FEATURE_IDS[0]) ? 'A' : '\uFEFFA'
  );
  const input = vertices.setChild('parcel', arrow.vectorFromArray(ids, new arrow.Utf8()));
  const {table} = assembleKeplerGroupedPolygons(input, VERTEX_COLUMNS);
  const dataset = createViewerDataset('grouped', arrow.tableFromIPC(arrow.tableToIPC(table)));
  const spec = readViewerLayer({
    id: 'parcels',
    type: 'geojson',
    config: {dataId: 'grouped', columns: {geojson: 'geometry'}, visConfig: {stroked: false}}
  })!;
  const result = buildViewerLayers([spec], {
    datasets: new Map([['grouped', dataset]]),
    filters: [],
    currentTime: 0,
    parseJson: () => null
  });
  expect(result.layers).toHaveLength(1);
  await inspectLayer(device, result.layers[0], async deck => {
    const expectations = [[0, 'A'], [0, 'A'], [1, '\uFEFFA'], null];
    for (const [index, probe] of PICK_POSITIONS.entries()) {
      const [x, y] = deck.getViewports()[0].project(probe);
      const picked = await deck.pickObjectAsync({x, y});
      const expected = expectations[index];
      if (expected === null) expect(picked).toBeNull();
      else
        expect(picked?.object).toMatchObject({id: expected[1], properties: {__row: expected[0]}});
    }
  });
}, 20_000);

test('the local CSV panel publishes both zero-padded IDs as required native identities', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const file = new File(
    [
      'parcel,component,boundary,sequence,longitude,latitude,altitude\n' +
        '001,0,0,0,-0.003,-0.001,10\n' +
        '001,0,0,1,-0.001,-0.001,10\n' +
        '001,0,0,2,-0.003,0.001,10\n' +
        '1,1,0,0,0.001,-0.001,20\n' +
        '1,1,0,1,0.003,-0.001,20\n' +
        '1,1,0,2,0.001,0.001,20\n'
    ],
    'parcels.csv',
    {type: 'text/csv'}
  );
  const candidate = await loadLocalSource(file);
  expect(Array.from(candidate.table.getChild('parcel')!)).toEqual([1, 1, 1, 1, 1, 1]);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 48 * 1024 * 1024});
  const panel = document.createElement('div');
  document.body.append(panel);
  const root = createRoot(panel);
  const publications: PublishedSourceRuntime[] = [];
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  const selectRole = async (label: string, column: string) => {
    const selector = Array.from(panel.querySelectorAll('label'))
      .find(element => element.firstChild?.textContent === label)
      ?.querySelector('select');
    if (!selector) throw new Error(`Missing grouped polygon column selector ${label}`);
    await act(async () => {
      selector.value = column;
      selector.dispatchEvent(new Event('change', {bubbles: true}));
    });
  };
  const click = async (label: string) => {
    const button = Array.from(panel.querySelectorAll('button')).find(
      element => element.textContent === label
    );
    if (!button) throw new Error(`Missing grouped polygon publication button ${label}`);
    await act(async () => {
      button.click();
    });
  };
  try {
    await act(async () => {
      root.render(
        createElement(GroupedPolygonSourcePanel, {
          source: candidate.originalTable ?? candidate.table,
          readCsvTextColumn: candidate.readCsvTextColumn,
          label: candidate.label,
          onPublish: async (table, normalization) => {
            expect(normalization.columns).toEqual([]);
            const dataset = session.importArrowDataset({id: 'parcels', table, normalization});
            publications.push(
              new PublishedSourceRuntime(
                dataset,
                candidate.label,
                undefined,
                session,
                () => {},
                () => {},
                () => {},
                'geometry'
              )
            );
          }
        })
      );
    });
    panel.querySelector('details')!.open = true;
    await selectRole('Feature ID', 'parcel');
    await selectRole('Polygon part order', 'component');
    await selectRole('Ring order', 'boundary');
    await selectRole('Vertex order', 'sequence');
    await selectRole('Vertex longitude', 'longitude');
    await selectRole('Vertex latitude', 'latitude');
    await selectRole('Vertex altitude (metres)', 'altitude');
    expect(panel.querySelectorAll('input[type=checkbox]')).toHaveLength(0);
    await click('Check schema and precision');
    await click('Publish selected fields');
    expect(publications, panel.querySelector('[role=status]')?.textContent ?? '').toHaveLength(1);
    const [published] = publications;
    expect(published.nativeData.fields).toContainEqual(
      expect.objectContaining({name: 'featureId', type: 'string'})
    );
    const native = createResidentInputValidator(() => null)(published.nativeData);
    const nativeId = native?.fields.find(field => field.name === 'featureId');
    expect(nativeId).toBeDefined();
    const binding = published.renderBinding?.geojson?.polygons;
    if (!binding) throw new Error('Missing published polygon binding');
    const encoder = device.createCommandEncoder();
    published.encode(encoder);
    published.geometry!.encode(encoder);
    device.submit(encoder.finish());
    const layer = new GPUSolidPolygonLayer({
      id: 'published-parcels',
      positions: binding.positions,
      indices: binding.indices,
      rowIndices: binding.rowIndices,
      selectionMask: binding.selectionMask,
      getFillColor: [40, 150, 200, 255],
      pickable: true
    });
    await inspectLayer(device, layer, async deck => {
      for (const [probe, expected] of [
        [[-0.0025, -0.0005, 10], '001'],
        [[0.0015, -0.0005, 20], '1']
      ] as const) {
        const [x, y] = deck.getViewports()[0].project([...probe]);
        const picked = await deck.pickObjectAsync({x, y});
        expect(picked).not.toBeNull();
        const sourceRow = binding.resolveSourceRow!(picked!.index);
        expect(published.readPickedFeatureIdentity(sourceRow)).toEqual({
          column: 'featureId',
          value: expected
        });
        expect(nativeId!.valueAccessor({index: sourceRow})).toBe(expected);
      }
    });
  } finally {
    try {
      await act(async () => root.unmount());
    } finally {
      vi.unstubAllGlobals();
      panel.remove();
      const fence = device.createFence();
      try {
        await fence.signaled;
        for (const published of publications) await published.destroy();
      } finally {
        fence.destroy();
        await session.destroy(Promise.resolve());
      }
    }
  }
}, 30_000);
