// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUBayesianChangeAccumulation} from '../../../src/gpu-spatial-analysis/bayesian-change/index';
import {GPUObjectLineage} from '../../../src/gpu-spatial-analysis/object-lineage/gpu-object-lineage';
import {
  GPUObjectLineageChange,
  GPU_OBJECT_LINEAGE_OBSERVATION as OBSERVATION
} from '../../../src/gpu-spatial-analysis/object-lineage/object-history/index';
import {getGPUObjectLineageChangeParameterValues} from '../../../src/gpu-spatial-analysis/object-lineage/object-history/object-history-parameters';
import {GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW} from '../../../src/gpu-spatial-analysis/object-lineage/object-lineage-types';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createChangeEpochBoundaryFixture,
  createChangeEpochFixture,
  referenceChangeEpochs
} from './object-change-epochs-reference';
import {
  createDetectionFixture,
  createHistoryLineageProps,
  createObjectHistoryEvidence,
  createObjectHistoryOutput,
  createObjectHistoryProps,
  HISTORY_LINKS,
  HISTORY_METRICS
} from './object-history-fixture';
import {referenceObjectHistory, type ObjectHistoryEvidence} from './object-history-reference';
import {
  createEpochs,
  createLineageOutput,
  type LineageTestFormat,
  type LineageTestInput,
  type LineageTestView
} from './object-lineage-fixture';
import {referenceLineage} from './object-lineage-reference';

const CANARY = 0xa5a5a5a5;
// Allow 3e-5 absolute error for log-evidence quantization and GPU normalization.
const POSTERIOR_TOLERANCE = 3e-5;
const WORDS_PER_ROW = {uint32: 1, float32: 1, float32x2: 2, float32x3: 3, float32x4: 4} as const;

function createHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, {buffer: Buffer; wordsPerRow: number}>();
  function makeView<Format extends LineageTestFormat>(
    name: string,
    format: Format,
    length: number
  ) {
    const wordsPerRow = WORDS_PER_ROW[format];
    const buffer = createOutputBuffer(device, (length + 2) * wordsPerRow);
    buffers.set(name, {buffer, wordsPerRow});
    buffer.write(new Uint32Array((length + 2) * wordsPerRow).fill(CANARY));
    const backing = importGraphBuffer(graph, name, buffer, format, length + 2);
    return graph.createDataView(backing.buffer, {format, length, byteOffset: 4 * wordsPerRow});
  }
  function write(name: string, values: Float32Array | Uint32Array, wordOffset = 0) {
    const {buffer, wordsPerRow} = buffers.get(`input-${name}`)!;
    if (values.length > 0) buffer.write(values, 4 * (wordsPerRow + wordOffset));
  }
  const input: LineageTestInput = (name, format, length, values) => {
    const view = makeView(`input-${name}`, format, length);
    write(name, values);
    return view;
  };
  const outputs =
    (prefix: string): LineageTestView =>
    (name, format, length) =>
      makeView(`${prefix}-${name}`, format, length);
  async function read(prefix: string) {
    const entries = [...buffers].filter(([name]) => name.startsWith(`${prefix}-`));
    return Object.fromEntries(
      await Promise.all(
        entries.map(async ([name, {buffer, wordsPerRow}]) => {
          const words = await readUint32(buffer);
          expect(words.slice(0, wordsPerRow), name).toEqual(Array(wordsPerRow).fill(CANARY));
          expect(words.slice(-wordsPerRow), name).toEqual(Array(wordsPerRow).fill(CANARY));
          return [name.slice(prefix.length + 1), words.slice(wordsPerRow, -wordsPerRow)] as const;
        })
      )
    );
  }
  return {
    graph,
    input,
    outputs,
    read,
    write,
    destroy: () => {
      for (const {buffer} of buffers.values()) buffer.destroy();
    }
  };
}

function expectHistory(
  actual: Record<string, number[]>,
  expected: ReturnType<typeof referenceObjectHistory>,
  lineageComplete: boolean,
  validThresholds = true
) {
  expect(actual['observationRows']).toEqual(Array.from(expected.observationRows));
  expect(actual['observationStates']).toEqual(Array.from(expected.observationStates));
  expect(actual['semanticLabels']).toEqual(Array.from(expected.semanticLabels));
  expect(actual['appearanceEvidence']).toEqual(
    Array.from(new Uint32Array(expected.appearanceEvidence.buffer))
  );
  expect(actual['validity']).toEqual(Array.from(expected.validity));
  const invalidCount = expected.validity.filter(value => value === 0).length;
  expect(actual['invalidCount']).toEqual([invalidCount]);
  expect(actual['approximation']).toEqual([Number(expected.validity.length > 0)]);
  expect(actual['complete']).toEqual([
    Number(lineageComplete && invalidCount === 0 && validThresholds)
  ]);
  expect(actual['inputIncomplete']).toEqual([Number(!lineageComplete)]);

  const probabilities = new Float32Array(Uint32Array.from(actual['posterior']).buffer);
  expected.posterior.forEach((value, index) => {
    if (Number.isNaN(value)) {
      expect(probabilities[index]).toBeNaN();
    } else {
      expect(Number.isFinite(probabilities[index])).toBe(true);
      expect(Math.abs(probabilities[index] - value)).toBeLessThanOrEqual(POSTERIOR_TOLERANCE);
    }
  });
  return probabilities;
}

function scanPublishedEpochs(
  ordinary: Record<string, number[]>,
  epochCount: number,
  thresholds: Float32Array
) {
  return referenceChangeEpochs(
    {
      posterior: new Float32Array(Uint32Array.from(ordinary['posterior']).buffer),
      observationStates: ordinary['observationStates'],
      validity: ordinary['validity']
    },
    epochCount,
    thresholds
  );
}

function importEpochHistory(
  input: LineageTestInput,
  history: Parameters<typeof referenceObjectHistory>[0]
) {
  const column = (name: string, values: number[]) =>
    input(name, 'uint32', history.length, Uint32Array.from(values));
  return {
    history: {
      objectIds: column(
        'history-ids',
        history.map(row => row.object)
      ),
      observationRows: column(
        'history-rows',
        history.map(row => row.observation)
      ),
      epochs: column(
        'history-epochs',
        history.map(row => row.epoch)
      )
    },
    status: {complete: input('lineage-complete', 'uint32', 1, Uint32Array.of(1))}
  };
}

it('scans live lineage through a split, merge, surveyed miss, occlusion and reappearance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const {graph, input, outputs, read, write} = harness;
    const data = createObjectHistoryEvidence();
    const lineage = createHistoryLineageProps(input, outputs('lineage'));
    const reference = referenceLineage(HISTORY_METRICS, HISTORY_LINKS);
    const initial = referenceObjectHistory(reference.history, data);
    const props = createObjectHistoryProps(lineage.output, data, input, outputs('history'));
    graph.add(new GPUObjectLineage(lineage));
    graph.add(new GPUObjectLineageChange(props));
    graph.add(
      new GPUObjectLineage({
        ...lineage,
        id: 'standalone-lineage',
        output: createLineageOutput(16, 24, outputs('baseline'))
      })
    );
    const supplied = outputs('supplied');
    graph.add(
      new GPUBayesianChangeAccumulation({
        epochCount: data.epochCount,
        priors: props.priors,
        likelihoods: input(
          'supplied-likelihoods',
          'float32x3',
          data.mask.length,
          initial.likelihoods
        ),
        output: {
          posterior: supplied('posterior', 'float32x4', data.mask.length),
          validity: supplied('validity', 'uint32', data.mask.length),
          status: {
            invalidCount: supplied('invalidCount', 'uint32', 1),
            approximation: supplied('approximation', 'uint32', 1),
            complete: supplied('complete', 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      async function run(expected: typeof initial, lineageComplete = true) {
        write('supplied-likelihoods', expected.likelihoods);
        submitGraph(graph.device, compiled);
        const actual = await read('history');
        const probabilities = expectHistory(actual, expected, lineageComplete);
        const direct = await read('supplied');
        for (const field of ['posterior', 'validity', 'invalidCount', 'approximation'] as const) {
          // Compare raw 32-bit words with the unchanged caller-supplied evidence entry point.
          expect(actual[field]).toEqual(direct[field]);
        }
        expect(direct['complete']).toEqual([Number(expected.validity.every(value => value === 1))]);
        expect(await read('lineage')).toEqual(await read('baseline'));
        return {actual, direct, probabilities};
      }

      const {probabilities: first} = await run(initial);
      expect((await read('lineage'))['objectIds']).toEqual(reference.objectIds);
      const tinyProbability = first[4 * (4 * data.epochCount + 1) + 1];
      expect(tinyProbability / 2 ** -121).toBeCloseTo(1, 5);
      expect(first[4 * (4 * data.epochCount + 2) + 1]).toBe(0);

      // The row at this slot exists geometrically, but its malformed data previously hid behind
      // the coverage mask. Once surveyed, only this prefix is invalidated.
      const occludedSlot = 2 * data.epochCount + 2;
      data.mask[occludedSlot] = 1;
      write('mask', data.mask);
      await run(referenceObjectHistory(reference.history, data));

      data.appearanceEvidence.set([1, 1 / 4, 1 / 2], 3 * 9);
      // Normal input factors 1/2 and 2^-126 give a positive subnormal product.
      data.semanticLikelihoods[3 * 12] = 2 ** -126;
      data.objectIds[0] = 5; // A source row, but its persistent lineage ID is 0.
      write('source-appearance', data.appearanceEvidence);
      write('semanticLikelihoods', data.semanticLikelihoods);
      write('objectIds', data.objectIds);
      await run(referenceObjectHistory(reference.history, data));

      // Uncertified conflation withholds all lineage IDs. A successful previous run must not leak.
      data.objectIds[0] = NO_ROW;
      write('objectIds', data.objectIds);
      write('transition-1-complete', Uint32Array.of(0));
      const withheld = reference.history
        .map(row => ({...row, object: NO_ROW, area: NaN, perimeter: NaN, validity: 0}))
        .sort((first, second) => first.observation - second.observation);
      const {actual: uncertified} = await run(referenceObjectHistory(withheld, data), false);
      const withheldReadback = await read('lineage');
      expect(withheldReadback['history-objectIds']).toEqual(withheld.map(row => row.object));
      expect(withheldReadback['history-observationRows']).toEqual(
        withheld.map(row => row.observation)
      );
      expect(withheldReadback['history-epochs']).toEqual(withheld.map(row => row.epoch));
      expect(uncertified['observationStates'].slice(0, data.epochCount)).toEqual(
        Array(data.epochCount).fill(OBSERVATION.invalid)
      );

      // Invalid geometry metrics alone clear the lineage certificate while preserving IDs.
      write('transition-1-complete', Uint32Array.of(1));
      data.objectIds[0] = 15;
      data.semanticLikelihoods[3 * 12] = 1;
      write('objectIds', data.objectIds);
      write('semanticLikelihoods', data.semanticLikelihoods);
      const restored = referenceObjectHistory(reference.history, data);
      write('epoch-0-areas', Float32Array.of(NaN));
      const {actual, direct} = await run(restored, false);
      expect(actual['validity']).toEqual(Array(data.mask.length).fill(1));
      expect(actual['invalidCount']).toEqual([0]);
      expect(direct['complete']).toEqual([1]);
      expect(actual['inputIncomplete']).toEqual([1]);
      expect(actual['complete']).toEqual([0]);

      write('epoch-0-areas', Float32Array.of(8));
      await run(restored);
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('retains evidence of detection with neutral features and accepts a small lone factor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const {graph, input, outputs, read, write} = harness;
    const {history, data} = createDetectionFixture();
    const lineage = {
      history: {
        objectIds: input('history-ids', 'uint32', 2, Uint32Array.of(0, 0)),
        observationRows: input('history-rows', 'uint32', 2, Uint32Array.of(0, 1)),
        epochs: input('history-epochs', 'uint32', 2, Uint32Array.of(0, 1))
      },
      status: {complete: input('lineage-complete', 'uint32', 1, Uint32Array.of(1))}
    };
    const props = createObjectHistoryProps(lineage, data, input, outputs('history'));
    graph.add(new GPUObjectLineageChange(props));
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const detected = expectHistory(
        await read('history'),
        referenceObjectHistory(history, data),
        true
      );
      expect(detected[4] / detected[5]).toBeCloseTo(9, 3);
      expect(detected[8]).toBeCloseTo(0.5, 5);

      data.priors.fill(1);
      data.semanticLabels[1] = NO_ROW;
      write('priors', data.priors);
      write('source-labels', data.semanticLabels);
      for (const likelihood of [2 ** -61, 2 ** -140]) {
        data.appearanceEvidence.fill(likelihood, 3);
        write('source-appearance', data.appearanceEvidence);
        submitGraph(device, compiled);
        const actual = await read('history');
        const small = expectHistory(actual, referenceObjectHistory(history, data), true);
        expect(actual['validity'][1]).toBe(1);
        expect(small[4]).toBeCloseTo(1 / 3, 6);
        expect(small[5]).toBeCloseTo(1 / 3, 6);
        expect(small[6]).toBeCloseTo(1 / 3, 6);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('publishes inclusive onset and reversal epochs and recomputes them on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const {graph, input, outputs, read, write} = harness;
    const {history, data} = createChangeEpochFixture();
    const lineage = importEpochHistory(input, history);
    const initialThresholds = getGPUObjectLineageChangeParameterValues({
      onsetThreshold: 0.5,
      reversalThreshold: 0.25
    });
    const parameters = input('thresholds', 'float32', initialThresholds.length, initialThresholds);
    const destinations = outputs('epochs');
    const props = createObjectHistoryProps(lineage, data, input, destinations);
    const reversalOnly = outputs('reversal-only');
    graph.add(
      new GPUObjectLineageChange({
        ...props,
        parameters,
        output: {
          ...props.output,
          onsetEpoch: destinations('onsetEpoch', 'uint32', data.objectIds.length),
          reversalEpoch: destinations('reversalEpoch', 'uint32', data.objectIds.length)
        }
      })
    );
    graph.add(
      new GPUObjectLineageChange({
        ...props,
        id: 'ordinary',
        output: createObjectHistoryOutput(data.mask.length, outputs('ordinary'))
      })
    );
    graph.add(
      new GPUObjectLineageChange({
        ...props,
        id: 'reversal-only',
        parameters,
        output: {
          ...createObjectHistoryOutput(data.mask.length, reversalOnly),
          reversalEpoch: reversalOnly('reversalEpoch', 'uint32', data.objectIds.length)
        }
      })
    );
    const compiled = graph.compile();
    try {
      async function run(thresholds: Float32Array, lineageComplete = true, validThresholds = true) {
        write('thresholds', thresholds);
        submitGraph(graph.device, compiled);
        const expected = referenceObjectHistory(history, data);
        const [actual, ordinary, reversal] = await Promise.all([
          read('epochs'),
          read('ordinary'),
          read('reversal-only')
        ]);
        expectHistory(actual, expected, lineageComplete, validThresholds);
        for (const field of [
          'posterior',
          'validity',
          'observationStates',
          'observationRows',
          'appearanceEvidence',
          'semanticLabels',
          'inputIncomplete',
          'approximation',
          'invalidCount'
        ] as const) {
          expect(actual[field], field).toEqual(ordinary[field]);
        }
        const epochs = scanPublishedEpochs(ordinary, data.epochCount, thresholds);
        expect(actual['onsetEpoch']).toEqual(epochs.onsetEpoch);
        expect(actual['reversalEpoch']).toEqual(epochs.reversalEpoch);
        expect(reversal['reversalEpoch']).toEqual(epochs.reversalEpoch);
        return epochs;
      }

      // The first series begins on exact equality and reverses at a surveyed miss.
      // The second series has the same ID and prior change probability but starts after its gaps.
      expect(await run(initialThresholds)).toEqual({
        onsetEpoch: [1, 3, NO_ROW, 3],
        reversalEpoch: [7, 6, NO_ROW, 7]
      });
      expect(
        await run(
          getGPUObjectLineageChangeParameterValues({
            onsetThreshold: 0.625,
            reversalThreshold: 0.5
          })
        )
      ).toEqual({
        onsetEpoch: [3, 3, NO_ROW, 3],
        reversalEpoch: [7, 4, NO_ROW, 7]
      });
      for (const invalid of [Float32Array.of(NaN, 0.5), Float32Array.of(0.5, 0.5)]) {
        await run(invalid, true, false);
      }
      await run(Float32Array.of(0.75, 0.5));

      // Replay invalid evidence at the first otherwise-eligible slot.
      data.appearanceEvidence[0] = NaN;
      write('source-appearance', data.appearanceEvidence);
      expect((await run(initialThresholds)).onsetEpoch).toEqual([3, 3, NO_ROW, 3]);

      // Reuse the graph with an uncertified lineage. Epochs computed from its
      // available history are provisional, as are the existing posteriors.
      data.appearanceEvidence[0] = 0.5;
      write('source-appearance', data.appearanceEvidence);
      write('lineage-complete', Uint32Array.of(0));
      expect((await run(initialThresholds, false)).onsetEpoch).toEqual([1, 3, NO_ROW, 3]);
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('qualifies quantized threshold equality and keeps onset from a miss with no reversal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const {graph, input, outputs, read, write} = harness;
    const {history, data} = createChangeEpochBoundaryFixture();
    const thresholds = Float32Array.of(0.5, 0.25);
    const parameters = input('thresholds', 'float32', 2, thresholds);
    const ordinaryDestinations = outputs('ordinary');
    const props = createObjectHistoryProps(
      importEpochHistory(input, history),
      data,
      input,
      ordinaryDestinations
    );
    graph.add(new GPUObjectLineageChange({...props, id: 'ordinary'}));
    for (const [id, writeReversal] of [
      ['both', true],
      ['onset-only', false]
    ] as const) {
      const destinations = outputs(id);
      graph.add(
        new GPUObjectLineageChange({
          ...props,
          id,
          parameters,
          output: {
            ...createObjectHistoryOutput(data.mask.length, destinations),
            onsetEpoch: destinations('onsetEpoch', 'uint32', data.objectIds.length),
            ...(writeReversal
              ? {reversalEpoch: destinations('reversalEpoch', 'uint32', data.objectIds.length)}
              : {})
          }
        })
      );
    }
    const compiled = graph.compile();
    try {
      const expected = referenceObjectHistory(history, data);
      expect(Math.fround(expected.posterior[3])).toBeLessThan(0.5);
      expect(referenceChangeEpochs(expected, data.epochCount, thresholds).onsetEpoch).toEqual([
        NO_ROW,
        1
      ]);
      for (const [currentThresholds, onsetEpoch] of [
        [thresholds, [0, 1]],
        [Float32Array.of(0.75, 0.25), [NO_ROW, 1]]
      ] as const) {
        write('thresholds', currentThresholds);
        submitGraph(device, compiled);
        const [ordinary, both, onsetOnly] = await Promise.all([
          read('ordinary'),
          read('both'),
          read('onset-only')
        ]);
        const published = expectHistory(ordinary, expected, true);
        expect(published[3]).toBe(0.5);
        expect(published[11]).toBeCloseTo(1 / 3, 6);
        expect(published[15]).toBe(1);
        expect(ordinary['observationStates']).toEqual([
          OBSERVATION.observed,
          OBSERVATION.occluded,
          OBSERVATION.observed,
          OBSERVATION.missed
        ]);
        const epochs = scanPublishedEpochs(ordinary, data.epochCount, currentThresholds);
        expect(epochs).toEqual({onsetEpoch, reversalEpoch: [NO_ROW, NO_ROW]});
        expect(both['onsetEpoch']).toEqual(epochs.onsetEpoch);
        expect(both['reversalEpoch']).toEqual(epochs.reversalEpoch);
        expect(onsetOnly['onsetEpoch']).toEqual(epochs.onsetEpoch);
        expect(both['posterior']).toEqual(ordinary['posterior']);
        expect(onsetOnly['posterior']).toEqual(ordinary['posterior']);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});

it('publishes an empty batch and invalid requested IDs against empty lineage on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const {graph, input, outputs, read, write} = harness;
    const lineage = createLineageOutput(0, 0, outputs('lineage'));
    graph.add(
      new GPUObjectLineage({epochs: createEpochs([[]], input), transitions: [], output: lineage})
    );
    const empty: ObjectHistoryEvidence = {
      epochCount: 1,
      objectIds: new Uint32Array(),
      priors: new Float32Array(),
      missedLikelihoods: new Float32Array(),
      mask: new Uint32Array(),
      semanticLabels: new Uint32Array(),
      semanticLikelihoods: new Float32Array(),
      appearanceEvidence: new Float32Array()
    };
    const missing = {
      ...empty,
      objectIds: Uint32Array.of(0),
      priors: Float32Array.of(1, 1, 1),
      missedLikelihoods: Float32Array.of(1, 1, 1),
      mask: Uint32Array.of(1)
    };
    const validParameters = Float32Array.of(0.5, 0.25);
    const parameters = input('thresholds', 'float32', 2, validParameters);
    for (const [id, data] of [
      ['empty', empty],
      ['missing', missing]
    ] as const) {
      const destinations = outputs(id);
      const props = createObjectHistoryProps(
        lineage,
        data,
        (name, format, length, values) => input(`${id}-${name}`, format, length, values),
        destinations
      );
      if (id === 'empty') {
        graph.add(
          new GPUObjectLineageChange({
            ...props,
            id: 'ordinary-empty',
            output: createObjectHistoryOutput(0, outputs('ordinary-empty'))
          })
        );
      } else {
        props.lineage = {
          ...lineage,
          history: {
            ...lineage.history,
            epochs: graph.createDataView(props.output.status.complete.buffer, {
              format: 'uint32',
              length: 0,
              byteOffset: props.output.status.complete.byteOffset
            })
          }
        };
        props.semanticLabels = graph.createDataView(props.output.semanticLabels.buffer, {
          format: 'uint32',
          length: 0,
          byteOffset: props.output.semanticLabels.byteOffset
        });
      }
      graph.add(
        new GPUObjectLineageChange({
          ...props,
          id,
          parameters,
          output: {
            ...props.output,
            onsetEpoch: destinations('onsetEpoch', 'uint32', data.objectIds.length),
            reversalEpoch: destinations('reversalEpoch', 'uint32', data.objectIds.length)
          }
        })
      );
    }
    const compiled = graph.compile();
    try {
      for (const [thresholds, validThresholds] of [
        [validParameters, true],
        [Float32Array.of(0.5, 0.5), false],
        [validParameters, true]
      ] as const) {
        write('thresholds', thresholds);
        submitGraph(device, compiled);
        const [emptyResult, ordinaryEmpty, missingResult] = await Promise.all([
          read('empty'),
          read('ordinary-empty'),
          read('missing')
        ]);
        expectHistory(emptyResult, referenceObjectHistory([], empty), true, validThresholds);
        expectHistory(ordinaryEmpty, referenceObjectHistory([], empty), true);
        expectHistory(missingResult, referenceObjectHistory([], missing), true, validThresholds);
        expect(emptyResult['onsetEpoch']).toEqual([]);
        expect(emptyResult['reversalEpoch']).toEqual([]);
        expect(missingResult['onsetEpoch']).toEqual([NO_ROW]);
        expect(missingResult['reversalEpoch']).toEqual([NO_ROW]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    harness.destroy();
  }
});
