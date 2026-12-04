// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {act, createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {createRasterTerrainHost} from '../../../examples/deck/kepler-compute/src/analysis4-raster-terrain-host';
import {RasterTerrainPanel} from '../../../examples/deck/kepler-compute/src/raster-terrain-panel';
import {
  createNumericRasterSource,
  createNumericRasterTile
} from '../../../examples/deck/kepler-compute/src/raster-tile-ingest';
import {ResidentPanelView} from '../../../examples/deck/kepler-compute/src/resident-panel-request';
import {
  ResidentTooltip,
  type ResidentTooltipPin
} from '../../../examples/deck/kepler-compute/src/resident-tooltip';
import {registerTooltipComputedProvider} from '../../../examples/deck/kepler-compute/src/resident-tooltip-fields';
import {ResidentTooltipPins} from '../../../examples/deck/kepler-compute/src/resident-tooltip-pin';

function makeGate() {
  let release!: () => void;
  const promise = new Promise<void>(resolve => {
    release = resolve;
  });
  return {promise, release};
}

test('pinned tooltip comparison uses its own dataset, layer and live view', async () => {
  const parent = document.createElement('div');
  document.body.append(parent);
  const root = createRoot(parent);
  const pinView = new ResidentPanelView();
  const pin: ResidentTooltipPin = {
    datasetId: 'pinned-source',
    datasetRevision: 2,
    layerId: 'pinned-layer',
    sourceRowIndex: 0,
    view: pinView,
    getRevision: () => (pinView.isCurrent() ? 'pinned-source:2' : null)
  };
  const readTooltip = vi.fn(
    async (
      datasetId: string,
      layerId: string,
      sourceRowIndex: number,
      _fields: readonly string[],
      isCurrent?: () => boolean
    ) => {
      if (isCurrent?.() === false) return null;
      if (sourceRowIndex !== 0) return null;
      if (datasetId === 'pinned-source' && layerId === 'pinned-layer') return {value: 100};
      if (datasetId === 'hovered-source' && layerId === 'hovered-layer') return {value: 7};
      return null;
    }
  );
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  try {
    await act(async () =>
      root.render(
        createElement(ResidentTooltip, {
          datasetId: 'hovered-source',
          layerId: 'hovered-layer',
          sourceRowIndex: 0,
          fieldNames: ['value'],
          readTooltip,
          compare: {type: 'absolute', pin}
        })
      )
    );
    expect(readTooltip).toHaveBeenCalledWith(
      'pinned-source',
      'pinned-layer',
      0,
      ['value'],
      expect.any(Function)
    );
    expect(parent.querySelector('[data-resident-tooltip-difference]')?.textContent).toContain(
      '-93'
    );
    await act(async () => pinView.dispose());
    expect(parent.querySelector('[data-resident-tooltip-difference]')).toBeNull();
    const displayed = parent.querySelector('dd');
    expect(displayed?.textContent).toBe('7');
  } finally {
    await act(async () => root.unmount());
    parent.remove();
    vi.unstubAllGlobals();
  }
});

test('a rebuilt cluster at the same index cannot become the pinned comparison', async () => {
  const parent = document.createElement('div');
  document.body.append(parent);
  const root = createRoot(parent);
  const view = new ResidentPanelView();
  const listeners = new Set<() => void>();
  const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  };
  const notify = () => listeners.forEach(listener => listener());
  const source = {};
  const original = {centers: {}, members: [[0], [1], [2, 3]]};
  const rebuilt = {centers: {}, members: [[0], [1], [4, 5, 6]]};
  let layer = original;
  let clicked: object | undefined;
  const pins = new ResidentTooltipPins({
    getClicked: () => clicked,
    clearClicked: () => {
      clicked = undefined;
      notify();
    },
    resolve: () => ({
      source,
      revision: 'same-dataset-and-selection',
      clusterGeneration: layer.centers
    }),
    subscribe
  });
  const clickCluster = (rendered = layer) => {
    const pick = {index: 2, layer: {props: {getPosition: rendered.centers}}};
    pins.capture(
      {
        datasetId: 'source',
        datasetRevision: 1,
        layerId: 'clusters',
        layerIndex: 0,
        layerType: 'cluster',
        sourceRowIndex: pick.index
      },
      view,
      pick,
      pick.layer.props.getPosition
    );
    clicked = pick;
    notify();
  };
  const readTooltip = vi.fn(
    async (
      _datasetId: string,
      layerId: string,
      row: number,
      _fields: readonly string[],
      isCurrent?: () => boolean
    ) => {
      if (isCurrent?.() === false) return null;
      return {Points: layerId === 'clusters' ? layer.members[row].length : 7};
    }
  );
  const render = () =>
    root.render(
      createElement(ResidentTooltip, {
        datasetId: 'source',
        layerId: 'hovered',
        sourceRowIndex: 0,
        readTooltip,
        subscribe,
        fieldNames: ['Points'],
        compare: pins.current && {pin: pins.current, type: 'absolute'}
      })
    );
  const delta = () => parent.querySelector('[data-resident-tooltip-difference]')?.textContent;
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  try {
    clickCluster();
    await act(async () => render());
    expect(delta()).toContain('+5');
    const oldPin = pins.current;
    const originalReadCount = readTooltip.mock.calls.filter(
      ([, layerId]) => layerId === 'clusters'
    ).length;
    await act(async () => {
      layer = rebuilt;
      pins.revalidate();
    });
    expect(oldPin?.getRevision()).toBeNull();
    expect(pins.current).toBeUndefined();
    expect(delta()).toBeUndefined();
    expect(readTooltip.mock.calls.filter(([, layerId]) => layerId === 'clusters')).toHaveLength(
      originalReadCount
    );
    clickCluster(original);
    expect(pins.current).toBeUndefined();
    await act(async () => {
      clickCluster();
      render();
    });
    expect(delta()).toContain('+4');
  } finally {
    await act(async () => root.unmount());
    pins.clear();
    parent.remove();
    vi.unstubAllGlobals();
  }
});

test('computed tooltip values disappear on analysis invalidation without a pick or selection change', async () => {
  const parent = document.createElement('div');
  document.body.append(parent);
  const root = createRoot(parent);
  const listeners = new Set<() => void>();
  const heldResult = makeGate();
  let resultRevision = 1;
  const unregister = registerTooltipComputedProvider(
    'analysis-source',
    async (): Promise<Record<string, number> | null> => {
      if (resultRevision === 1) return {'Previous analysis': 11};
      if (resultRevision === 2) {
        await heldResult.promise;
        return {'Superseded analysis': 19};
      }
      return null;
    },
    {
      getRevision: () => String(resultRevision),
      subscribe: listener => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      }
    }
  );
  const setRevision = (revision: number) => {
    resultRevision = revision;
    listeners.forEach(listener => listener());
  };
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  try {
    await act(async () =>
      root.render(
        createElement(ResidentTooltip, {
          datasetId: 'analysis-source',
          layerId: 'points',
          sourceRowIndex: 0,
          fieldNames: ['value'],
          revisionKey: 'dataset:1:selection:1',
          readTooltip: async () => ({value: 7})
        })
      )
    );
    expect(parent.textContent).toContain('Previous analysis');
    await act(async () => setRevision(2));
    expect(parent.textContent).not.toContain('Previous analysis');
    await act(async () => setRevision(3));
    expect(parent.querySelector('dd')?.textContent).toBe('7');
    await act(async () => heldResult.release());
    expect(parent.textContent).not.toContain('Superseded analysis');
    expect(parent.querySelector('dd')?.textContent).toBe('7');

    const replacement = () =>
      registerTooltipComputedProvider('analysis-source', async () => ({Replacement: 23}));
    let unregisterReplacement: (() => void) | undefined;
    try {
      await act(async () => {
        unregisterReplacement = replacement();
      });
      expect(parent.textContent).toContain('Replacement');
    } finally {
      await act(async () => unregisterReplacement?.());
    }
  } finally {
    heldResult.release();
    await act(async () => root.unmount());
    unregister();
    parent.remove();
    vi.unstubAllGlobals();
  }
});

test('terrain displays and exports only the latest request for the current raster revision', async () => {
  const parent = document.createElement('div');
  document.body.append(parent);
  const root = createRoot(parent);
  const enteredFirst = makeGate();
  const holdFirst = makeGate();
  const finishedFirst = makeGate();
  const published: string[] = [];
  const listeners = new Set<() => void>();
  const makeRaster = (id: string) =>
    createNumericRasterSource({
      id,
      kind: 'xyz-tiles',
      crs: 'EPSG:4326',
      tiles: [
        createNumericRasterTile({
          id: `${id}-tile`,
          width: 4,
          height: 4,
          extent: [0, 0, 0.004, 0.004],
          zoom: 3,
          bands: [{values: Float32Array.from({length: 16}, (_, index) => index % 4)}]
        })
      ]
    });
  const rasters = new Map([
    ['first', makeRaster('first')],
    ['second', makeRaster('second')]
  ]);
  const terrain = createRasterTerrainHost({
    getDevice: () => undefined,
    getTilesSource: id => rasters.get(id),
    subscribeInputs: listener => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    async publishTable({label, isCurrent}) {
      if (label.endsWith('First')) {
        enteredFirst.release();
        await holdFirst.promise;
        finishedFirst.release();
      }
      if (isCurrent?.()) published.push(label);
    }
  });
  const runButton = () => parent.querySelector<HTMLButtonElement>('[data-testid="terrain-run"]')!;
  const exportButton = () =>
    parent.querySelector<HTMLButtonElement>('[data-testid="terrain-export"]')!;
  const status = () => parent.querySelector('[data-testid="terrain-status"]')?.textContent;
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  try {
    await act(async () =>
      root.render(
        createElement(RasterTerrainPanel, {
          terrain,
          rasterLayers: [
            {id: 'first', label: 'First'},
            {id: 'second', label: 'Second'}
          ],
          isDerivedGridAvailable: false
        })
      )
    );
    await act(async () => {
      runButton().click();
      await enteredFirst.promise;
    });
    await act(async () => {
      const select = parent.querySelector<HTMLSelectElement>(
        '[data-testid="terrain-raster-select"]'
      )!;
      select.value = 'second';
      select.dispatchEvent(new Event('change', {bubbles: true}));
    });
    expect(exportButton().disabled).toBe(true);
    expect(status()).toBe('');
    await act(async () => runButton().click());
    expect(exportButton().disabled).toBe(false);
    const freshStatus = status();
    expect(freshStatus).toContain('Published');
    await act(async () => {
      holdFirst.release();
      await finishedFirst.promise;
    });
    expect(published).toEqual(['Terrain slope Second']);
    expect(status()).toBe(freshStatus);
    expect((await terrain.exportTerrainGeoTIFF()).filename).toBe('terrain-slope-second.tif');

    await act(async () => {
      rasters.set('second', makeRaster('second-replacement'));
      listeners.forEach(listener => listener());
    });
    expect(exportButton().disabled).toBe(true);
    expect(status()).toBe('');
    await expect(terrain.exportTerrainGeoTIFF()).rejects.toThrow(/current terrain operation/);
  } finally {
    holdFirst.release();
    await act(async () => root.unmount());
    parent.remove();
    vi.unstubAllGlobals();
  }
});
