// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUFeatureConflationParameterValues,
  GPU_FEATURE_CONFLATION_CHANGE,
  GPU_OBJECT_LINEAGE_NO_ROW,
  GPU_OBJECT_LINEAGE_OBSERVATION,
  GPUObjectLineage,
  GPUObjectLineageChange,
  type GPUObjectLineageOutput,
  type GPUObjectLineageTransition
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './object-lineage-change.parameters';

// A smaller version of the GPU fixture: one polygon splits, rejoins, disappears for
// a survey and returns under a new ID. Supply synthetic conflation evidence to the live lineage stage.
const AREAS = [[8], [4, 4], [8], [8], [], [8]];
const PERIMETERS = [[12], [8, 8], [12], [12], [], [12]];
const PAIRS = [
  [
    [0, 0],
    [0, 1]
  ],
  [
    [0, 0],
    [1, 0]
  ],
  [[0, 0]],
  [],
  []
] as const;
const EPOCH_COUNT = AREAS.length;
const OBSERVATION_COUNT = AREAS.flat().length;
const OBJECT_IDS = [0, 2, 5];
const SLOT_COUNT = OBJECT_IDS.length * EPOCH_COUNT;
const CONFLATION_CHANGE = GPU_FEATURE_CONFLATION_CHANGE;
const NO_ROW = GPU_OBJECT_LINEAGE_NO_ROW;
const OBSERVATION_STATES = ['unknown ID', 'before birth', 'occluded', 'surveyed miss', 'observed'];
const DETECTION_PROBABILITIES = [0.87, 0.22, 0.75];
const SOURCE_LABELS = [8, 8, 12, 8, 12, 8];

function createTransition(builder: RunBuilder, epoch: number): GPUObjectLineageTransition {
  const leftCount = AREAS[epoch].length;
  const rightCount = AREAS[epoch + 1].length;
  const pairs = PAIRS[epoch];
  const linked = pairs.length > 0;
  const unsigned = (name: string, values: readonly number[]) =>
    (values.length
      ? builder.upload(`transition-${epoch}-${name}`, 'uint32', Uint32Array.from(values))
      : builder.allocate(`transition-${epoch}-${name}`, 'uint32', 0)
    ).view;
  const features = (side: string, count: number, changeClass: number) => ({
    matchRows: unsigned(`${side}-match`, Array(count).fill(epoch === 2 ? 0 : NO_ROW)),
    componentRows: unsigned(`${side}-component`, Array(count).fill(linked ? 0 : NO_ROW)),
    changeClasses: unsigned(`${side}-class`, Array(count).fill(changeClass)),
    validity: unsigned(`${side}-validity`, Array(count).fill(1))
  });
  const scores = linked
    ? builder.upload(
        `transition-${epoch}-scores`,
        'float32x3',
        Float32Array.from(pairs.flatMap(() => [epoch === 2 ? 1 : 0.5, 1, 0.9]))
      )
    : builder.allocate(`transition-${epoch}-scores`, 'float32x3', 0);
  const changeClass = [
    CONFLATION_CHANGE.split,
    CONFLATION_CHANGE.merged,
    CONFLATION_CHANGE.unchanged
  ].at(epoch);
  return {
    parameters: builder.upload(
      `transition-${epoch}-parameters`,
      'float32',
      getGPUFeatureConflationParameterValues({minimumGroupIoU: 0.25})
    ).view,
    conflation: {
      leftRows: unsigned(
        'left-rows',
        pairs.map(([left]) => left)
      ),
      rightRows: unsigned(
        'right-rows',
        pairs.map(([, right]) => right)
      ),
      scores: scores.view,
      left: features('left', leftCount, changeClass ?? CONFLATION_CHANGE.removed),
      right: features('right', rightCount, changeClass ?? CONFLATION_CHANGE.added),
      status: {
        count: unsigned('count', [pairs.length]),
        requiredCount: unsigned('required-count', [pairs.length]),
        overflow: unsigned('overflow', [0]),
        complete: unsigned('complete', [1]),
        approximation: unsigned('approximation', [0])
      }
    }
  };
}

function addLineage(builder: RunBuilder): GPUObjectLineageOutput {
  const eventCapacity = 16;
  const unsigned = (name: string, length = 1) =>
    builder.allocate(`lineage-${name}`, 'uint32', length).view;
  const metricView = (name: string, values: number[]) =>
    (values.length
      ? builder.upload(name, 'float32', Float32Array.from(values))
      : builder.allocate(name, 'float32', 0)
    ).view;
  const output = {
    objectIds: unsigned('ids', OBSERVATION_COUNT),
    history: {
      objectIds: unsigned('history-ids', OBSERVATION_COUNT),
      observationRows: unsigned('history-rows', OBSERVATION_COUNT),
      epochs: unsigned('history-epochs', OBSERVATION_COUNT),
      geometryMetrics: builder.allocate('lineage-metrics', 'float32x2', OBSERVATION_COUNT).view,
      validity: unsigned('history-validity', OBSERVATION_COUNT)
    },
    events: {
      epochs: unsigned('event-epochs', eventCapacity),
      eventTypes: unsigned('event-types', eventCapacity),
      sourceObservationRows: unsigned('event-sources', eventCapacity),
      destinationObservationRows: unsigned('event-destinations', eventCapacity),
      confidence: builder.allocate('lineage-event-confidence', 'float32', eventCapacity).view
    },
    status: {
      count: unsigned('event-count'),
      requiredCount: unsigned('event-required-count'),
      overflow: unsigned('event-overflow'),
      invalidCount: unsigned('invalid-count'),
      complete: unsigned('complete'),
      inputIncomplete: unsigned('input-incomplete'),
      approximation: unsigned('approximation')
    }
  };
  builder.graph.add(
    new GPUObjectLineage({
      epochs: AREAS.map((areas, epoch) => ({
        areas: metricView(`epoch-${epoch}-areas`, areas),
        lengths: metricView(`epoch-${epoch}-perimeters`, PERIMETERS[epoch])
      })),
      transitions: PAIRS.map((_, epoch) => createTransition(builder, epoch)),
      output
    })
  );
  return output;
}

export default defineOperationRun({
  parameters,
  caption:
    'Object IDs run down the grid and surveys run across. Color shows the probability of change after each survey.',
  createInputs({world}) {
    const centers = new Float32Array(SLOT_COUNT * 2);
    for (let row = 0; row < SLOT_COUNT; row++) {
      centers.set(
        getRasterCellCenter(
          EPOCH_COUNT,
          OBJECT_IDS.length,
          [0, 0, world.width, world.height],
          row % EPOCH_COUNT,
          Math.floor(row / EPOCH_COUNT)
        ),
        row * 2
      );
    }
    return {cellIndex: createPointIndex(centers), hoveredRow: -1};
  },
  build(builder) {
    const lineage = addLineage(builder);
    const unsigned = (name: string, length = 1) => builder.allocate(name, 'uint32', length);
    const priors = builder.allocate('priors', 'float32x3', OBJECT_IDS.length);
    const mask = unsigned('mask', SLOT_COUNT);
    const posterior = builder.allocate('posterior', 'float32x4', SLOT_COUNT);
    const states = unsigned('observation-states', SLOT_COUNT);
    const labels = unsigned('labels', SLOT_COUNT);
    const surveyed = new Uint32Array(SLOT_COUNT).fill(1);
    const partialCoverage = surveyed.slice();
    partialCoverage[2] = 0;
    const priorRows = new Float32Array(OBJECT_IDS.length * 3);
    const appearance = Float32Array.from(
      SOURCE_LABELS.flatMap(label => {
        const conditional = label === 12 ? [0.25, 0.8, 0.97] : [0.95, 0.8, 0.3];
        return DETECTION_PROBABILITIES.map(
          (probability, hypothesis) => probability * conditional[hypothesis]
        );
      })
    );
    const semantics = Float32Array.from(
      SOURCE_LABELS.flatMap(label => (label === 12 ? [0.3, 1, 0.95] : [0.95, 1, 0.6]))
    );
    const missedLikelihoods = Float32Array.from(
      OBJECT_IDS.flatMap(() => DETECTION_PROBABILITIES.map(probability => 1 - probability))
    );
    builder.graph.add(
      new GPUObjectLineageChange({
        epochCount: EPOCH_COUNT,
        lineage,
        objectIds: builder.upload('selected-ids', 'uint32', Uint32Array.from(OBJECT_IDS)).view,
        priors: priors.view,
        missedLikelihoods: builder.upload('missed-likelihoods', 'float32x3', missedLikelihoods)
          .view,
        mask: mask.view,
        semanticLabels: builder.upload('source-labels', 'uint32', Uint32Array.from(SOURCE_LABELS))
          .view,
        semanticLikelihoods: builder.upload('semantic-likelihoods', 'float32x3', semantics).view,
        appearanceEvidence: builder.upload('source-appearance', 'float32x3', appearance).view,
        output: {
          observationRows: unsigned('observation-rows', SLOT_COUNT).view,
          observationStates: states.view,
          semanticLabels: labels.view,
          appearanceEvidence: builder.allocate('appearance', 'float32x3', SLOT_COUNT).view,
          posterior: posterior.view,
          validity: unsigned('validity', SLOT_COUNT).view,
          status: {
            invalidCount: unsigned('invalid-count').view,
            complete: unsigned('complete').view,
            inputIncomplete: unsigned('input-incomplete').view,
            approximation: unsigned('approximation').view
          }
        }
      })
    );
    return {
      outputs: {posterior, states, labels},
      update(values) {
        const change = values.priors;
        for (let object = 0; object < OBJECT_IDS.length; object++) {
          priorRows.set([1 - change, 0.6 * change, 0.4 * change], object * 3);
        }
        priors.write(priorRows);
        mask.write(values.mask === 1 ? partialCoverage : surveyed);
      }
    };
  },
  async afterRun({outputs, read, upload}) {
    const bytes = await read(outputs.posterior);
    const posterior = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    return upload(
      'change-probability',
      'float32',
      Float32Array.from({length: SLOT_COUNT}, (_, row) => posterior[row * 4 + 3])
    );
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a survey',
    rest: [2.5 / EPOCH_COUNT, 0.5 / OBJECT_IDS.length],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const row = chooseSticky(inputs.cellIndex, pointer.x, pointer.y, inputs.hoveredRow);
      inputs.hoveredRow = row;
      const epoch = row % EPOCH_COUNT;
      const object = Math.floor(row / EPOCH_COUNT);
      const posterior = peek(outputs.posterior)?.[row * 4 + 3];
      const state = peek(outputs.states)?.[row];
      const label = peek(outputs.labels)?.[row];
      return {
        glyphs: [
          {
            shape: 'box',
            minimum: [(epoch * world.width) / EPOCH_COUNT, 1 - (object + 1) / OBJECT_IDS.length],
            maximum: [((epoch + 1) * world.width) / EPOCH_COUNT, 1 - object / OBJECT_IDS.length],
            dashed: state === GPU_OBJECT_LINEAGE_OBSERVATION.occluded
          }
        ],
        spotlight: null,
        readout:
          (posterior === undefined || !Number.isFinite(posterior)
            ? ''
            : `${Math.round(posterior * 100)}% change · `) +
          `ID ${OBJECT_IDS[object]} · survey ${epoch + 1}` +
          (state === undefined ? '' : ` · ${OBSERVATION_STATES[state]}`) +
          (label === undefined || label === NO_ROW ? '' : ` · label ${label}`)
      };
    }
  },
  draw: ({extra}) => [
    {layer: 'raster', values: extra, columns: EPOCH_COUNT, rows: OBJECT_IDS.length, range: [0, 1]}
  ]
});
