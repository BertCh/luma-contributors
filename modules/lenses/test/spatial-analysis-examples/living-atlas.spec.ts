// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import type {DeckHost} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/deck-host';
import {
  WebMercatorViewport,
  type Viewport
} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/showcase-deck-test-adapter';
import {getLivingAtlasFrame} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/living-atlas-data';
import {
  createLivingAtlasGraph,
  createLivingAtlasStages,
  type LivingAtlasOutputs
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/living-atlas-graph';
import {
  createLivingAtlasReadback,
  type LivingAtlasDisplay
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/living-atlas-readback';
import scene from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/living-atlas.scene';
import type {LivingAtlasOptions} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/index';
import type {
  SceneContext,
  SceneInstance
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/scene';
import {measureActiveScene} from '../../../../examples/deck/spatial-analysis-showcase/src/shell/story-engine';
import {submitGraph} from '../../../../examples/deck/spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-shared/resources';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  EDGE_VIEWPORT,
  getLivingAtlasBundleOracle,
  getLivingAtlasOracle,
  REPLAY_VIEWPORTS
} from './living-atlas-oracle';

async function readWords(buffer: Buffer): Promise<Uint32Array> {
  const bytes = await buffer.readAsync();
  return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

function asFloats(words: Uint32Array): Float32Array {
  return new Float32Array(words.buffer, words.byteOffset, words.length);
}

async function readFields<Field extends string>(fields: Record<Field, Buffer>) {
  const names = Object.keys(fields) as Field[];
  const words = await Promise.all(names.map(name => readWords(fields[name])));
  return Object.fromEntries(names.map((name, index) => [name, words[index]])) as Record<
    Field,
    Uint32Array
  >;
}

async function readAtlas(outputs: LivingAtlasOutputs, history: Buffer) {
  const {labels, buildings, flows} = outputs;
  const {status: labelStatus, ...labelFields} = labels;
  const {status: buildingStatus, ...buildingFields} = buildings;
  const [
    labelWords,
    labelStatusWords,
    buildingWords,
    buildingStatusWords,
    flowWords,
    historyWords
  ] = await Promise.all([
    readFields(labelFields),
    readFields(labelStatus),
    readFields(buildingFields),
    readFields(buildingStatus),
    readFields(flows),
    readWords(history)
  ]);
  return {
    labelWords,
    labelStatusWords,
    buildingWords,
    buildingStatusWords,
    flowWords,
    historyWords
  };
}

async function readDisplayBytes(layout: ReturnType<typeof createLivingAtlasReadback>) {
  const sources = await Promise.all(
    layout.sources.map(({buffer, size}) => buffer.readAsync(0, size))
  );
  const bytes = new Uint8Array(layout.byteLength);
  let offset = 0;
  for (const source of sources) {
    bytes.set(source, offset);
    offset += source.byteLength;
  }
  return bytes.buffer;
}

function expectGeographicPath(
  path: readonly (readonly [number, number])[],
  planar: ArrayLike<number>,
  tolerance: number
): void {
  expect(path).toHaveLength(planar.length / 2);
  for (const [index, [longitude, latitude]] of path.entries()) {
    expect(Number.isFinite(longitude) && Number.isFinite(latitude)).toBe(true);
    expect(Math.abs(longitude - (-30 + planar[index * 2] / 1000))).toBeLessThan(tolerance);
    expect(Math.abs(latitude - planar[index * 2 + 1] / 1000)).toBeLessThan(tolerance);
  }
}

it('preserves separate operation results and caller history across a composed camera replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const composedResources = new SpatialAnalysisResources(device, 'living-atlas-composed-test');
  const directResources = new SpatialAnalysisResources(device, 'living-atlas-direct-test');
  try {
    const history = composedResources.createBuffer('history', new Uint32Array(16));
    const atlas = await createLivingAtlasGraph(composedResources, history);
    const readback = createLivingAtlasReadback(atlas.outputs);
    const directHistory = directResources.createBuffer('history', new Uint32Array(16));
    const direct = createLivingAtlasStages(directResources, directHistory);
    const labelGraph = new GPUCommandGraph<void>(device, {id: 'direct-atlas-labels'});
    const buildingGraph = new GPUCommandGraph<void>(device, {id: 'direct-atlas-buildings'});
    const flowGraph = new GPUCommandGraph<void>(device, {id: 'direct-atlas-flows'});
    direct.addLabels(labelGraph);
    direct.addBuildings(buildingGraph);
    direct.addFlows(flowGraph);
    const compiledLabels = directResources.track(await labelGraph.compileAsync());
    const compiledBuildings = directResources.track(await buildingGraph.compileAsync());
    const compiledFlows = directResources.track(await flowGraph.compileAsync());
    const separateGraphs = [compiledLabels, compiledBuildings, compiledFlows];
    expect(atlas.compiled.stats.nodeOrder).toHaveLength(
      separateGraphs.reduce((count, graph) => count + graph.stats.nodeOrder.length, 0)
    );

    const reference = getLivingAtlasOracle([0, 1, 2, 3]);
    const bundleReference = getLivingAtlasBundleOracle();
    let lastSnapshot: Awaited<ReturnType<typeof readAtlas>> | undefined;
    for (const [index, viewport] of REPLAY_VIEWPORTS.entries()) {
      const frame = getLivingAtlasFrame(viewport);
      const commandEncoder = device.createCommandEncoder({id: `living-atlas-replay-${index}`});
      expect(atlas.encode(commandEncoder, frame)).toBe(true);
      device.submit(commandEncoder.finish());
      direct.writeFrame(frame);
      for (const graph of separateGraphs) submitGraph(device, graph);

      const snapshot = await readAtlas(atlas.outputs, history);
      expect(snapshot).toEqual(await readAtlas(direct.outputs, directHistory));
      const expected = reference[index];
      expect(Array.from(snapshot.historyWords)).toEqual(expected.historyWords);
      expect(Array.from(snapshot.labelWords.chosenPositions)).toEqual(expected.choices);
      expect(Array.from(snapshot.labelWords.validity)).toEqual(
        expected.labels.draw.map(draw => Number(draw !== undefined))
      );
      expect(Array.from(asFloats(snapshot.labelWords.opacity))).toEqual(
        expected.labels.history.map(row => row.opacity)
      );
      expect(snapshot.labelStatusWords.appearanceCount[0]).toBe(expected.labels.appearanceCount);
      expect(snapshot.labelStatusWords.disappearanceCount[0]).toBe(
        expected.labels.disappearanceCount
      );
      expect(snapshot.labelStatusWords.unresolvedCount[0]).toBe(0);
      expect(snapshot.labelStatusWords.invalidCount[0]).toBe(0);
      expect(snapshot.labelStatusWords.candidateOverflow[0]).toBe(0);
      expect(snapshot.labelStatusWords.iterationCount[0]).toBeGreaterThan(0);
      expect(snapshot.labelStatusWords.iterationCount[0]).toBeLessThanOrEqual(20);
      expect(snapshot.labelStatusWords.converged[0]).toBe(1);
      expect(snapshot.labelStatusWords.iterationLimitReached[0]).toBe(0);
      expect(snapshot.labelStatusWords.approximation[0]).toBe(0);
      expect(snapshot.labelStatusWords.validity[0]).toBe(1);
      expect(snapshot.labelStatusWords.complete[0]).toBe(1);
      expect(snapshot.labelStatusWords.count[0]).toBe(expected.stableLabelIds.length);

      const boxes = asFloats(snapshot.labelWords.boxes);
      expected.labels.draw.forEach((draw, row) => {
        const actual = Array.from(boxes.slice(row * 4, row * 4 + 4));
        if (!draw) {
          expect(actual.every(Number.isNaN)).toBe(true);
        } else {
          actual.forEach((value, word) => {
            expect(Number.isFinite(value)).toBe(true);
            expect(Math.abs(value - draw.box[word])).toBeLessThan(0.001);
          });
        }
      });

      const {buildings} = expected;
      const count = buildings.status.count;
      expect(Array.from(snapshot.buildingWords.geometryOffsets.slice(0, count + 1))).toEqual(
        buildings.geometryOffsets
      );
      expect(Array.from(snapshot.buildingWords.geometryTypes.slice(0, count))).toEqual(
        buildings.geometryTypes
      );
      expect(Array.from(snapshot.buildingWords.sourceFeatureRows.slice(0, count))).toEqual(
        buildings.sourceFeatureRows
      );
      expect(Array.from(snapshot.buildingWords.representativeRows)).toEqual(
        buildings.representativeRows
      );
      expect(
        Array.from(asFloats(snapshot.buildingWords.positions).slice(0, buildings.positions.length))
      ).toEqual(buildings.positions);
      for (const [field, value] of Object.entries(buildings.status)) {
        expect(snapshot.buildingStatusWords[field as keyof typeof buildings.status][0]).toBe(value);
      }

      expect(Array.from(snapshot.flowWords.lineOffsets)).toEqual([0, 8, 16, 24]);
      const paths = asFloats(snapshot.flowWords.paths);
      expect(paths).toHaveLength(bundleReference.paths.length);
      paths.forEach((value, word) => {
        expect(Number.isFinite(value)).toBe(true);
        // One iteration, allowing 0.01% of the work-box side for float32 GPU arithmetic.
        expect(Math.abs(value - bundleReference.paths[word])).toBeLessThan(
          bundleReference.box[2] * 1e-4
        );
      });
      if (lastSnapshot) expect(snapshot.flowWords).toEqual(lastSnapshot.flowWords);
      lastSnapshot = snapshot;

      const rendered = readback.decode(await readDisplayBytes(readback), frame);
      expect(rendered.labels.map(label => label.id)).toEqual(expected.stableLabelIds);
      expect(rendered.buildings.map(building => building.id)).toEqual(expected.stableBuildingIds);
      expect(rendered.flows.map(flow => flow.id)).toEqual([203, 112, 305]);
      for (const [row, id] of expected.stableBuildingIds.entries()) {
        const building = rendered.buildings.find(feature => feature.id === id);
        const {geometryOffsets, positions} = buildings;
        expectGeographicPath(
          building?.polygon ?? [],
          positions.slice(geometryOffsets[row] * 2, geometryOffsets[row + 1] * 2),
          1e-10
        );
      }
      const pathTolerance = bundleReference.box[2] * 1e-7;
      for (const [row, id] of [203, 112, 305].entries()) {
        const route = rendered.flows.find(feature => feature.id === id);
        expectGeographicPath(
          route?.path ?? [],
          bundleReference.paths.slice(row * 16, row * 16 + 16),
          pathTolerance
        );
      }
      const route112 = rendered.flows.find(feature => feature.id === 112)?.path ?? [];
      expectGeographicPath([route112[0], route112[7]], [-25, -2, 25, 6], 1e-10);
      const building34 = rendered.buildings.find(feature => feature.id === 34)?.polygon ?? [];
      expectGeographicPath(building34, [-17, 5, -13, 5, -13, 8, -17, 8], 1e-10);
      expect(rendered.labels.find(label => label.id === 103)?.offset[0]).toBeCloseTo(-40, 3);
      expect(rendered.labelsComplete && rendered.buildingsComplete).toBe(true);

      if (index === 1) {
        const repeated = device.createCommandEncoder({id: 'living-atlas-stationary'});
        expect(atlas.encode(repeated, getLivingAtlasFrame(viewport))).toBe(false);
        device.submit(repeated.finish());
        expect(await readAtlas(atlas.outputs, history)).toEqual(snapshot);
      }
    }

    // The isolated detail graph sees the same anchors and parameters with fresh history.
    directHistory.write(new Uint32Array(16));
    direct.writeFrame(getLivingAtlasFrame(REPLAY_VIEWPORTS[1]));
    submitGraph(device, compiledLabels);
    expect(Array.from(await readWords(direct.outputs.labels.chosenPositions))).toEqual(
      getLivingAtlasOracle([1])[0].choices
    );

    const edgeEncoder = device.createCommandEncoder({id: 'living-atlas-viewport-edges'});
    expect(atlas.encode(edgeEncoder, getLivingAtlasFrame(EDGE_VIEWPORT))).toBe(true);
    device.submit(edgeEncoder.finish());
    const edge = await readAtlas(atlas.outputs, history);
    expect(Array.from(edge.labelWords.chosenPositions)).toEqual([5, 4, 4, 0xffffffff]);
    expect(Array.from(edge.labelWords.validity)).toEqual([1, 1, 1, 0]);
    const boxes = asFloats(edge.labelWords.boxes);
    expect(Array.from(boxes.slice(0, 12))).toEqual([
      686,
      228,
      754,
      252, // Market faces left from x = 760.
      46,
      228,
      114,
      252, // Quay faces right from x = 40.
      732,
      78,
      800,
      102 // Marina's right edge can touch x = 800.
    ]);
    expect(edge.labelStatusWords.complete[0]).toBe(1);
  } finally {
    directResources.destroy();
    composedResources.destroy();
  }
}, 60_000);

function createSceneContext(device: Device, signal: AbortSignal) {
  const options = {showStraightRoutes: false};
  const readouts = new Map<string, string | number | null>();
  const ignore = () => {};
  const context: SceneContext<LivingAtlasOptions> = {
    device,
    options,
    datasets: {
      get: id => {
        throw new Error(`Unexpected dataset ${id}`);
      }
    },
    signal,
    forceSynthetic: true,
    theme: () => 'light',
    ground: () => 'light',
    getViewport: () => REPLAY_VIEWPORTS[0],
    requestLayers: ignore,
    setReadout: (id, value) => {
      readouts.set(id, value);
    },
    setLegendExtent: ignore,
    refreshLegends: ignore,
    setLegendData: ignore,
    setOptions: ignore,
    flyTo: ignore,
    getViewState: () => scene.initialView,
    setChart: ignore,
    refreshTooltip: ignore,
    limits: device.limits,
    setStatus: ignore,
    setAnnotations: ignore,
    setMapDragEnabled: ignore,
    setHighlight: ignore,
    setAnnotationTime: ignore,
    fitBounds: ignore,
    setCost: ignore,
    setTimelineData: ignore,
    reducedMotion: () => true,
    getMetersPerPixel: () => 1,
    setFurniture: ignore,
    setAnnotationHalo: ignore,
    getCompare: () => null
  };
  return {context, options, readouts};
}

it('advances scene history during delayed display copies and isolates the timing action', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const controller = new AbortController();
  const {context, options, readouts} = createSceneContext(device, controller.signal);
  const creation = vi.spyOn(SpatialAnalysisResources.prototype, 'createBuffer');
  let instance: SceneInstance<LivingAtlasOptions> | undefined;
  try {
    const active = await scene.create(context);
    instance = active;
    const sceneBuffers = creation.mock.results.flatMap(result =>
      result.type === 'return' && result.value.id.startsWith('living-atlas-') ? [result.value] : []
    );
    const liveBuffers = sceneBuffers.filter(
      buffer => !buffer.id.startsWith('living-atlas-timing-')
    );
    const liveHistory = liveBuffers.find(buffer => buffer.id === 'living-atlas-history');
    expect(liveHistory).toBeDefined();
    const appearanceCount = liveBuffers.find(
      buffer => buffer.id === 'living-atlas-labels-appearanceCount'
    );
    expect(appearanceCount).toBeDefined();
    const timingCount = sceneBuffers.find(
      buffer => buffer.id === 'living-atlas-timing-labels-count'
    );
    expect(timingCount).toBeDefined();
    const overview = REPLAY_VIEWPORTS[0];
    const detail = REPLAY_VIEWPORTS[1];
    const offHarbour = new WebMercatorViewport({width: 800, height: 480, longitude: -29, zoom: 13});
    let frameIndex = 0;
    function submit(viewport: Viewport): void {
      const commandEncoder = context.device.createCommandEncoder({
        id: `living-atlas-entry-${frameIndex}`
      });
      active.encode(commandEncoder, {
        viewport,
        timeSeconds: frameIndex / 60,
        deltaSeconds: 1 / 60,
        frameIndex
      });
      context.device.submit(commandEncoder.finish());
      frameIndex++;
    }
    function labelOffset(id: number): number | undefined {
      const labels = active.getLayers().find(layer => layer.id === 'living-atlas-labels');
      const data = labels?.props.data as LivingAtlasDisplay['labels'] | undefined;
      return data?.find(label => label.id === id)?.offset[0];
    }

    submit(overview);
    await expect.poll(() => readouts.get('changes'), {timeout: 8000}).toBe('+4 / −0');
    expect(Array.from(await readWords(appearanceCount!))).toEqual([4]);
    const beforeTiming = await Promise.all(liveBuffers.map(readWords));
    const timingGraphs = active.getCompiledGraphs();
    expect(timingGraphs).toHaveLength(1);
    options.showStraightRoutes = true;
    active.setOption?.('showStraightRoutes', true, options);
    expect(
      active.getLayers().find(layer => layer.id === 'living-atlas-straight-routes')?.props.visible
    ).toBe(true);
    expect(active.getCompiledGraphs()[0]).toBe(timingGraphs[0]);
    const timingHost: Pick<DeckHost, 'gpuDevice' | 'activeInstance'> = {
      gpuDevice: device,
      activeInstance: active
    };
    const measurement = await measureActiveScene(timingHost as DeckHost);
    expect(measurement).not.toBeNull();
    expect(Number.isFinite(measurement?.milliseconds)).toBe(true);
    expect(Array.from(await readWords(timingCount!))).toEqual([4]);
    expect(await Promise.all(liveBuffers.map(readWords))).toEqual(beforeTiming);
    submit(overview);
    expect(await Promise.all(liveBuffers.map(readWords))).toEqual(beforeTiming);
    expect(readouts.get('changes')).toBe('+4 / −0');

    // SummaryReader maps its copy on the next task. These three inputs reach encode before then.
    submit(offHarbour);
    submit(overview);
    submit(detail);
    await expect.poll(() => readouts.get('labelCount'), {timeout: 8000}).toBe(0);
    // The stationary detail frame drains the pending display copy without advancing history again.
    submit(detail);
    await expect.poll(() => readouts.get('buildingCount'), {timeout: 8000}).toBe(6);
    expect(labelOffset(103)).toBe(-40);
    expect(Array.from((await readWords(liveHistory!)).slice(4, 8))).toEqual([6, 1, 2 ** 24, 1]);

    // An overview copy already in flight must keep its own projected anchors through a detail solve.
    submit(overview);
    submit(detail);
    await expect.poll(() => readouts.get('buildingCount'), {timeout: 8000}).toBe(3);
    expect(labelOffset(407)).toBe(40); // Market's anchor moves by over 100 px between these frames.
    submit(detail);
    await expect.poll(() => readouts.get('buildingCount'), {timeout: 8000}).toBe(6);
    expect(labelOffset(407)).toBe(40);
    expect(labelOffset(103)).toBe(-40);
  } finally {
    controller.abort();
    instance?.destroy();
    creation.mockRestore();
  }
}, 90_000);
