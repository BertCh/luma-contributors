// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterWatershedSegmentation} from '../../../src/raster-analysis/gpu-raster-watershed-segmentation';
import {GPURasterWatershedSeamEvidence} from '../../../src/raster-analysis/raster-watershed/seam-evidence/index';
import {
  GPUTileSeamReconciliation,
  type GPUTileSeamReconciliationTile
} from '../../../src/raster-analysis/tile-seam-reconciliation/gpu-tile-seam-reconciliation';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {getSeamGrid} from './tile-seam-oracle';
import {
  computeWatershedSeamEvidence,
  getWatershedStripSeamLabels,
  MISSING_WATERSHED_EVIDENCE,
  UNRESOLVED_WATERSHED_LABEL,
  WATERSHED_STRIP_PAIRS
} from './watershed-seam-evidence-oracle';

function createWatershedGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function allocate<Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    initial?: Float32Array | Uint32Array
  ) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    if (initial?.length) buffer.write(initial);
    const view = importGraphBuffer(
      graph,
      `watershed-test-${buffers.length}`,
      buffer,
      format,
      length
    );
    return {buffer, view, read: () => readUint32(buffer, length)};
  }
  const words = (values: readonly number[]) =>
    allocate('uint32', values.length, Uint32Array.from(values));
  const destination = (length: number) => words(Array<number>(length).fill(0xdeadbeef));
  return {
    graph,
    allocate,
    words,
    destination,
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('stitches marked watershed tiles by the explicit equivalence table on successive frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createWatershedGraph(device);
  const {graph, allocate, words, destination} = fixture;
  const missing = MISSING_WATERSHED_EVIDENCE;
  try {
    const bounds = [
      [0, 0, 2, 3],
      [2, 0, 4, 3]
    ] as const;
    const elevation = allocate('float32', 6, Float32Array.of(0, 1, 0, 0, 1, 0));
    const inputValidity = words([1, 1, 0, 0, 1, 1]);
    const classes = words([3, 3, 3, 3, 3, 3]);
    const inputs = bounds.map((pixelBounds, tileIndex) => {
      const [topLabel, bottomLabel] = WATERSHED_STRIP_PAIRS.map(
        pair => pair.localLabels[tileIndex]
      );
      const expectedLabels = [topLabel, topLabel, 0, 0, bottomLabel, bottomLabel];
      const markers = words(
        tileIndex === 0 ? [topLabel, 0, 0, 0, bottomLabel, 0] : [0, topLabel, 0, 0, 0, bottomLabel]
      );
      const initialMarkerLabels = [topLabel, bottomLabel];
      const initialGlobalIds = WATERSHED_STRIP_PAIRS.map(pair => pair.globalMarkerIds[tileIndex]);
      const markerLabels = words(initialMarkerLabels);
      const globalMarkerIds = words(initialGlobalIds);
      const labels = destination(6);
      const converged = destination(1);
      const keys = destination(6);
      const validity = destination(6);
      const complete = destination(1);
      const tileGrid = getSeamGrid(2, 3);
      graph.add(
        new GPURasterWatershedSegmentation({
          id: `marked-watershed-${tileIndex}`,
          grid: {
            ...tileGrid,
            affine: [2, 0.25, 103 + 2 * pixelBounds[0], -0.5, -3, 51 - 0.5 * pixelBounds[0]]
          },
          input: {
            id: 'elevation',
            format: 'float32',
            storage: {kind: 'buffer', values: elevation.view},
            validity: inputValidity.view
          },
          markers: markers.view,
          output: {labels: labels.view, status: {converged: converged.view}}
        })
      );
      graph.add(
        new GPURasterWatershedSeamEvidence({
          id: `marked-watershed-evidence-${tileIndex}`,
          labels: labels.view,
          inputComplete: converged.view,
          markerLabels: markerLabels.view,
          globalMarkerIds: globalMarkerIds.view,
          output: {keys: keys.view, validity: validity.view, status: {complete: complete.view}}
        })
      );
      const tile: GPUTileSeamReconciliationTile = {
        pixelBounds,
        labels: {
          id: 'watershed-labels',
          format: 'uint32',
          storage: {kind: 'buffer', values: labels.view},
          validity: validity.view
        },
        classes: {id: 'classes', format: 'uint32', storage: {kind: 'buffer', values: classes.view}},
        inputComplete: complete.view,
        seamEvidence: {kind: 'watershed-equivalence', values: keys.view}
      };
      return {
        tile,
        labels,
        converged,
        markerLabels,
        globalMarkerIds,
        keys,
        validity,
        complete,
        initialMarkerLabels,
        initialGlobalIds,
        expectedLabels
      };
    });
    const outputs = bounds.map(() => ({labels: destination(6), validity: destination(6)}));
    const status = {
      complete: destination(1),
      converged: destination(1),
      inputIncomplete: destination(1),
      iterationCount: destination(1),
      iterationLimitReached: destination(1)
    };
    graph.add(
      new GPUTileSeamReconciliation({
        grid: getSeamGrid(4, 3),
        tiles: inputs.map(input => input.tile),
        maximumIterations: 4,
        output: {
          tiles: outputs.map(({labels, validity}) => ({
            labels: labels.view,
            validity: validity.view
          })),
          status: {
            complete: status.complete.view,
            converged: status.converged.view,
            inputIncomplete: status.inputIncomplete.view,
            iterationCount: status.iterationCount.view,
            iterationLimitReached: status.iterationLimitReached.view
          }
        }
      })
    );
    const [left, right] = inputs;
    const originalFrame = {
      labels: right.initialMarkerLabels,
      ids: right.initialGlobalIds,
      equivalent: [WATERSHED_STRIP_PAIRS[0].equivalent, WATERSHED_STRIP_PAIRS[1].equivalent],
      complete: 1
    } as const;
    const frames = [
      originalFrame,
      {
        labels: right.initialMarkerLabels,
        ids: [101, missing],
        equivalent: [true, false],
        complete: 1
      },
      {
        labels: [8, right.initialMarkerLabels[1]],
        ids: [101, 0],
        equivalent: [false, true],
        complete: 1
      },
      {labels: [7, 7], ids: [101, 0], equivalent: [false, false], complete: 0},
      {labels: [8, 7], ids: [301, 101], equivalent: [false, false], complete: 0},
      {labels: [0, 7], ids: [301, 101], equivalent: [false, false], complete: 0},
      {
        labels: [7, UNRESOLVED_WATERSHED_LABEL],
        ids: [101, 301],
        equivalent: [false, false],
        complete: 0
      },
      originalFrame
    ] as const;
    const compiled = graph.compile();
    try {
      for (const frame of frames) {
        right.markerLabels.buffer.write(Uint32Array.from(frame.labels));
        right.globalMarkerIds.buffer.write(Uint32Array.from(frame.ids));
        submitGraph(device, compiled);
        const expectedOutputs = getWatershedStripSeamLabels(frame.equivalent);
        for (const [tileIndex, input] of inputs.entries()) {
          const markerLabels = input === left ? input.initialMarkerLabels : frame.labels;
          const globalMarkerIds = input === left ? input.initialGlobalIds : frame.ids;
          const evidence = computeWatershedSeamEvidence(
            input.expectedLabels,
            markerLabels,
            globalMarkerIds,
            1
          );
          expect(await input.labels.read()).toEqual(input.expectedLabels);
          expect(await input.converged.read()).toEqual([1]);
          expect(await input.keys.read()).toEqual(evidence.keys);
          expect(await input.validity.read()).toEqual(evidence.validity);
          expect(await input.complete.read()).toEqual([input === left ? 1 : frame.complete]);
          expect(await outputs[tileIndex].labels.read()).toEqual(expectedOutputs[tileIndex]);
          expect(await outputs[tileIndex].validity.read()).toEqual(evidence.validity);
        }
        expect(await status.converged.read()).toEqual([1]);
        expect(await status.iterationLimitReached.read()).toEqual([0]);
        expect(await status.complete.read()).toEqual([frame.complete]);
        expect(await status.inputIncomplete.read()).toEqual([1 - frame.complete]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('applies a label mapping to both disconnected markers and honors packed view offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createWatershedGraph(device);
  const {graph, allocate, words, destination} = fixture;
  const missing = MISSING_WATERSHED_EVIDENCE;
  const outputPrefix = 0xcafebabe;
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
  try {
    const elevation = allocate('float32', 3, Float32Array.of(1, 0, 1));
    const mask = words([1, 0, 1]);
    const markers = words([7, 0, 7]);
    const labels = destination(3);
    const converged = destination(1);
    graph.add(
      new GPURasterWatershedSegmentation({
        grid: getSeamGrid(3, 1),
        input: {
          id: 'elevation',
          format: 'float32',
          storage: {kind: 'buffer', values: elevation.view},
          validity: mask.view
        },
        markers: markers.view,
        output: {labels: labels.view, status: {converged: converged.view}}
      })
    );

    const markerLabels = graph.createDataView(words([44, 5, 7]).view.buffer, {
      format: 'uint32',
      length: 2,
      byteOffset: wordBytes
    });
    const globalMarkerIds = graph.createDataView(words([303, 51, 101]).view.buffer, {
      format: 'uint32',
      length: 2,
      byteOffset: wordBytes
    });
    const packed = words([outputPrefix, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef]);
    const keys = graph.createDataView(packed.view.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: wordBytes
    });
    const complete = graph.createDataView(packed.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4 * wordBytes
    });
    const validity = destination(3);
    graph.add(
      new GPURasterWatershedSeamEvidence({
        labels: labels.view,
        inputComplete: converged.view,
        markerLabels,
        globalMarkerIds,
        output: {keys, validity: validity.view, status: {complete}}
      })
    );

    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await labels.read()).toEqual([7, 0, 7]);
      expect(await packed.read()).toEqual([outputPrefix, 101, missing, 101, 1]);
      expect(await validity.read()).toEqual([1, 0, 1]);

      // Give the unknown marker its own local label before flooding.
      markers.buffer.write(Uint32Array.of(7, 0, 8));
      submitGraph(device, compiled);
      expect(await labels.read()).toEqual([7, 0, 8]);
      expect(await packed.read()).toEqual([outputPrefix, 101, missing, missing, 1]);
      expect(await validity.read()).toEqual([1, 0, 1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps fixed markers and withholds evidence from unresolved cells on watershed budget exit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createWatershedGraph(device);
  const {graph, allocate, words, destination} = fixture;
  try {
    const elevation = allocate('float32', 3, Float32Array.of(1, 0, 1));
    const labels = destination(3);
    const converged = destination(1);
    const iterationLimitReached = destination(1);
    const keys = destination(3);
    const validity = destination(3);
    const complete = destination(1);
    graph.add(
      new GPURasterWatershedSegmentation({
        grid: getSeamGrid(3, 1),
        input: {
          id: 'elevation',
          format: 'float32',
          storage: {kind: 'buffer', values: elevation.view}
        },
        markers: words([0, 7, 0]).view,
        maximumSteps: 1,
        output: {
          labels: labels.view,
          status: {converged: converged.view, iterationLimitReached: iterationLimitReached.view}
        }
      })
    );
    graph.add(
      new GPURasterWatershedSeamEvidence({
        labels: labels.view,
        inputComplete: converged.view,
        markerLabels: words([7]).view,
        globalMarkerIds: words([0]).view,
        output: {keys: keys.view, validity: validity.view, status: {complete: complete.view}}
      })
    );
    const emptyKeys = destination(3);
    const emptyValidity = destination(3);
    const emptyComplete = destination(1);
    graph.add(
      new GPURasterWatershedSeamEvidence({
        id: 'watershed-empty-marker-table',
        labels: words([7, MISSING_WATERSHED_EVIDENCE, 0]).view,
        inputComplete: words([1]).view,
        markerLabels: words([]).view,
        globalMarkerIds: words([]).view,
        output: {
          keys: emptyKeys.view,
          validity: emptyValidity.view,
          status: {complete: emptyComplete.view}
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const expectedLabels = [UNRESOLVED_WATERSHED_LABEL, 7, UNRESOLVED_WATERSHED_LABEL];
      const expected = computeWatershedSeamEvidence(expectedLabels, [7], [0], 0);
      expect(await labels.read()).toEqual(expectedLabels);
      expect(await converged.read()).toEqual([0]);
      expect(await iterationLimitReached.read()).toEqual([1]);
      expect(await keys.read()).toEqual(expected.keys);
      expect(await validity.read()).toEqual(expected.validity);
      expect(await complete.read()).toEqual([expected.complete]);
      const expectedEmpty = computeWatershedSeamEvidence(
        [7, MISSING_WATERSHED_EVIDENCE, 0],
        [],
        [],
        1
      );
      expect(await emptyKeys.read()).toEqual(expectedEmpty.keys);
      expect(await emptyValidity.read()).toEqual(expectedEmpty.validity);
      expect(await emptyComplete.read()).toEqual([expectedEmpty.complete]);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});
