// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGPUComputationRecord} from '@luma-contributors/analysis/computation-record';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {runSentinelL2A} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a.compute';
import {
  createSentinelL2AScene,
  type SentinelL2AOptions
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a.display';
import sentinelScene from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a.scene';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {makeSentinelL2ATile} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a-synthetic';
import {createSceneContextFixture} from './scene-context-fixture';
import {computeSentinelL2AOracle} from './sentinel-l2a-oracle';

function compareFloats(actual: Float32Array, expected: readonly number[], label: string): void {
  expect(actual.length, label).toBe(expected.length);
  expected.forEach((value, index) => {
    const context = `${label} [${index}]`;
    if (Number.isNaN(value)) {
      expect(actual[index], context).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), context).toBe(true);
      expect(Math.abs(actual[index] - value), context).toBeLessThanOrEqual(2e-6);
    }
  });
}

it('records the Sentinel-2 L2A chain and matches the native, aligned, temporal and mosaic planes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = makeSentinelL2ATile();
  const expected = computeSentinelL2AOracle(inputs);
  const originalGrid = structuredClone(inputs.grid);
  const [west, east] = inputs.cohorts;
  const [first, ...otherAcquisitions] = west.acquisitions;
  const [red, ...otherAssets] = first.assets;
  const affine: [...typeof originalGrid.affine] = [...originalGrid.affine];
  const pixelBounds: [...typeof west.pixelBounds] = [...west.pixelBounds];
  const window: [...typeof red.window] = [...red.window];
  const dataset = {...inputs.dataset};
  const pending = runSentinelL2A(
    device,
    {
      dataset,
      grid: {...originalGrid, affine},
      cohorts: [
        {
          pixelBounds,
          acquisitions: [
            {...first, assets: [{...red, window}, ...otherAssets]},
            ...otherAcquisitions
          ]
        },
        east
      ]
    },
    {readStages: true}
  );
  affine[2] += 10;
  pixelBounds[2] = 6;
  window[0] += 1;
  dataset.version = 'modified-after-declaration';
  dataset.attribution = 'Modified after declaration';
  const result = await pending;
  expect(validateGPUComputationRecord(result.record).valid).toBe(true);
  expect(result.provenance.grid).toEqual(originalGrid);
  expect(result.provenance.dataset).toEqual(inputs.dataset);
  expect(result.record.datasetVersion).toBe(inputs.dataset.version);
  expect(JSON.parse(String(result.record.parameters?.['provenance']))).toEqual(
    JSON.parse(JSON.stringify(result.provenance))
  );
  expect(result.provenance.cohorts[0].pixelBounds).toEqual(west.pixelBounds);
  expect(result.provenance.cohorts[0].acquisitions[0].assets[0].window).toEqual(red.window);
  expect(result.provenance.cohorts[0].acquisitions[1].assets[3]).toMatchObject({
    name: 'coastal',
    calibration: {
      encoding: {kind: 'sentinel-2-l2a-dn', processingBaseline: '04.00'},
      scale: 0.0001,
      offset: -0.1,
      source: 'safe-baseline'
    },
    href: 'https://example.test/cohort-0/slice-1/coastal.tif',
    window: [7, 7, 11, 10],
    grid: {affine: [60, 0, 669960, 0, -60, 4450080]}
  });
  expect(result.provenance.cohorts[1].acquisitions[0].assets[0].calibration).toMatchObject({
    scale: 0.0001,
    offset: 0,
    reportedOffset: -0.1,
    source: 'provider-shift-flag'
  });
  expect(result.provenance.cohorts[0].acquisitions[0].assets[0].stages.read.nodeIds).toEqual([
    'cohort-0-slice-0-red-read-upload'
  ]);
  expect(
    result.provenance.cohorts[0].acquisitions[0].stages.alignment.nodeIds.length
  ).toBeGreaterThan(1);
  const stageReferences = [result.provenance.mosaic.stage];
  for (const cohort of result.provenance.cohorts) {
    stageReferences.push(...Object.values(cohort.stages));
    for (const acquisition of cohort.acquisitions) {
      stageReferences.push(...Object.values(acquisition.stages));
      for (const asset of acquisition.assets) {
        stageReferences.push(asset.stages.read);
        if (asset.name !== 'scl') {
          expect(asset.stages.calibration).toBeDefined();
          expect(asset.stages.validity).toBeDefined();
          stageReferences.push(asset.stages.calibration!, asset.stages.validity!);
        }
      }
    }
  }
  const graphNodes = result.record.graphs
    .flatMap(graph => graph.nodes.map(node => `${graph.id}:${node.id}`))
    .sort();
  for (const stage of stageReferences) expect(stage.nodeIds.length, stage.id).toBeGreaterThan(0);
  expect(
    stageReferences
      .flatMap(stage => stage.nodeIds.map(nodeId => `${stage.graphId}:${nodeId}`))
      .sort()
  ).toEqual(graphNodes);

  expect(result.stages).toBeDefined();
  const stages = result.stages!;
  expect(stages).toHaveLength(expected.cohorts.length);
  expect(result.provenance.cohorts).toHaveLength(expected.cohorts.length);
  for (const [cohortIndex, reference] of expected.cohorts.entries()) {
    const cohort = stages[cohortIndex];
    expect(cohort.acquisitions).toHaveLength(reference.acquisitions.length);
    const recordedAcquisitions = result.provenance.cohorts[cohortIndex].acquisitions;
    expect(recordedAcquisitions).toHaveLength(reference.acquisitions.length);
    for (const [sliceIndex, slice] of reference.acquisitions.entries()) {
      const acquisition = cohort.acquisitions[sliceIndex];
      const label = `cohort ${cohortIndex}, acquisition ${sliceIndex}`;
      expect(recordedAcquisitions[sliceIndex].assets).toHaveLength(slice.raw.length);
      expect(acquisition.raw, label).toHaveLength(slice.raw.length);
      expect(acquisition.calibrated, label).toHaveLength(slice.calibrated.length);
      expect(acquisition.aligned, label).toHaveLength(slice.aligned.length);
      slice.raw.forEach((expectedBand, bandIndex) => {
        const stage = acquisition.raw[bandIndex];
        expect(Array.from(stage.values), `${label}, raw band ${bandIndex}`).toEqual(
          expectedBand.values
        );
        expect(Array.from(stage.validity)).toEqual(expectedBand.validity);
        expect(stage.complete).toBe(1);
      });
      slice.calibrated.forEach((expectedBand, bandIndex) => {
        const stage = acquisition.calibrated[bandIndex];
        compareFloats(stage.values, expectedBand.values, `${label}, calibrated band ${bandIndex}`);
        expect(Array.from(stage.validity)).toEqual(expectedBand.validity);
        expect(Array.from(stage.clearValidity)).toEqual(expectedBand.clearValidity);
        expect(stage.invalidCount).toBe(expectedBand.invalidCount);
      });
      slice.aligned.forEach((expectedBand, bandIndex) => {
        const stage = acquisition.aligned[bandIndex];
        if (stage.values instanceof Uint32Array) {
          expect(Array.from(stage.values)).toEqual(expectedBand.values);
        } else {
          compareFloats(stage.values, expectedBand.values, `${label}, aligned band ${bandIndex}`);
        }
        expect(Array.from(stage.validity)).toEqual(expectedBand.validity);
        expect(stage.invalidCount).toBe(expectedBand.invalidCount);
      });
      compareFloats(acquisition.vegetation, slice.vegetation.values, `${label}, NDVI`);
      compareFloats(acquisition.burnRatio, slice.burnRatio.values, `${label}, NBR`);
      expect(Array.from(acquisition.vegetationValidity)).toEqual(slice.vegetation.validity);
      expect(Array.from(acquisition.burnRatioValidity)).toEqual(slice.burnRatio.validity);
    }
    expect(Array.from(cohort.status)).toEqual(reference.status);
    expect(Array.from(cohort.validity)).toEqual(reference.validity);
    expect(Array.from(cohort.sliceIndex)).toEqual(reference.sliceIndex);
    compareFloats(cohort.vegetation, reference.vegetation, `cohort ${cohortIndex}, medoid NDVI`);
    compareFloats(cohort.burnRatio, reference.burnRatio, `cohort ${cohortIndex}, medoid NBR`);
  }
  expect(Array.from(result.mosaic.sourceIndex)).toEqual(expected.mosaic.sourceIndex);
  expect(Array.from(result.mosaic.validity)).toEqual(expected.mosaic.validity);
  compareFloats(result.mosaic.vegetation, expected.mosaic.vegetation, 'mosaic NDVI');
  compareFloats(result.mosaic.burnRatio, expected.mosaic.burnRatio, 'mosaic NBR');
});

it('copies the completed gallery record after the compute graph has been released', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const controller = new AbortController();
  const setReadout = vi.fn();
  const context = createSceneContextFixture<SentinelL2AOptions>({
    device,
    forceSynthetic: true,
    signal: controller.signal,
    options: {product: 'vegetation'},
    getViewState: () => sentinelScene.initialView,
    setStatus: vi.fn(),
    setReadout,
    flyTo: vi.fn()
  });
  const scene = await createSentinelL2AScene(context);
  const writeText = vi.fn(async (_text: string) => {});
  const previousClipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  Object.defineProperty(navigator, 'clipboard', {configurable: true, value: {writeText}});
  try {
    expect(scene.getCompiledGraphs()).toEqual([]);
    scene.onAction?.('copyRecord', {product: 'vegetation'});
    await Promise.resolve();
    expect(writeText).toHaveBeenCalledTimes(1);
    const record = JSON.parse(writeText.mock.calls[0][0]);
    expect(validateGPUComputationRecord(record).valid).toBe(true);
    expect(JSON.parse(record.parameters.provenance).dataset.version).toBe('synthetic-tile-v2');
    expect(setReadout).toHaveBeenCalledWith('recorded', 'Record copied as JSON');
  } finally {
    controller.abort();
    scene.destroy();
    if (previousClipboard) Object.defineProperty(navigator, 'clipboard', previousClipboard);
    else Reflect.deleteProperty(navigator, 'clipboard');
  }
});
