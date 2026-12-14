// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {getInt64TimeWords} from '@luma-contributors/analysis/dataframe-analysis';
import {
  createGPUComputationRecord,
  describeGPUCommandGraph,
  getGPUComputationAdapter
} from '@luma-contributors/analysis/computation-record';
import {createSpatialChoice} from '../../../../gpu-spatial-analysis/computation-pack/choices';
import {LINES_OPERATORS} from '../../../../gpu-spatial-analysis/computation-pack/operators/lines';
import {mergeGPUCoreFormulaRefsForGraphs} from '../../../../computation-views/packs/gpu-core/formulas';
import {
  addLensViewSnapshot,
  destroyLensResources,
  LENS_RECORD_SOURCE_TEXT
} from '../../../lens-view-snapshot';
import {assertValidLensRecord} from '../../../validate-lens-record';
import {
  createSpatialRecordingGraph,
  runSpatialScenario,
  uploadSpatialView,
  type SpatialCaptureTag,
  type SpatialScenarioRun
} from '../spatial-scenario-utils';
import {runExample as runEncounterExample} from './crossing-encounters.example';
import {runExample as runRecursionExample} from './crossing-recursions.example';
import {
  CROSSING_DATASET,
  ENCOUNTER_SETTINGS,
  PAIR_CAPACITY,
  POSITIONS,
  RECURSION_SETTINGS,
  RELATIVE_SECONDS,
  SPATIAL_CONTEXT,
  TEMPORAL_CONTEXT,
  TIME_WORD_ORIGIN,
  TRACK_OFFSETS
} from './crossing-fixture';
import {TRAJECTORY_RECURSIONS_OPERATOR} from './operator';
import {
  CROSSING_ENCOUNTER_SCENARIO_ID,
  CROSSING_RECURSION_SCENARIO_ID
} from './trajectory-intervals-scenarios';

type CrossingOptions = {
  positions?: readonly number[];
  datasetVersion?: string;
  distance?: number;
  hitCapacity?: number;
  maximumTrackSegments?: number;
};

async function buildCrossing(
  device: Device,
  kind: 'encounters' | 'recursions',
  options: CrossingOptions
) {
  const encounters = kind === 'encounters';
  const id = encounters ? CROSSING_ENCOUNTER_SCENARIO_ID : CROSSING_RECURSION_SCENARIO_ID;
  const encounterSettings = {
    ...ENCOUNTER_SETTINGS,
    distance: options.distance ?? ENCOUNTER_SETTINGS.distance,
    hitCapacity: options.hitCapacity ?? ENCOUNTER_SETTINGS.hitCapacity
  };
  const recursionSettings = {
    ...RECURSION_SETTINGS,
    maximumTrackSegments: options.maximumTrackSegments ?? RECURSION_SETTINGS.maximumTrackSegments
  };
  const graph = createSpatialRecordingGraph(device, id);
  const resources: {destroy(): void}[] = [];
  const destroy = () => destroyLensResources(resources);
  const views: Record<string, GraphDataView> = {};
  const tags: Record<string, SpatialCaptureTag> = {};
  const capture = (name: string, view: GraphDataView, tag: SpatialCaptureTag) => {
    views[name] = view;
    tags[name] = tag;
  };
  const upload = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    data: Float32Array | Uint32Array,
    format: Format
  ) => {
    const resource = uploadSpatialView(graph, name, data, format);
    resources.push(resource);
    return resource.view;
  };
  const captureStatus = (name: string, view: GraphDataView<'uint32'>, meaning: string) =>
    capture(name, view, {role: 'intermediate', keySpace: 'status', meaning});

  try {
    const positions = upload(
      'positions',
      Float32Array.from(options.positions ?? POSITIONS),
      'float32x2'
    );
    const trackOffsets = upload('trackOffsets', Uint32Array.from(TRACK_OFFSETS), 'uint32');
    const timestampWords = getInt64TimeWords(
      BigInt64Array.from(RELATIVE_SECONDS, second => TIME_WORD_ORIGIN + BigInt(second))
    );
    // The scalar upload helper has no uint32x2 overload. Import the packed timestamp rows
    // directly so the compute binding and the snapshot both retain low/high word order.
    const timestampBuffer = device.createBuffer({
      id: 'timestamps',
      data: timestampWords,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    resources.push(timestampBuffer);
    const timestampHandle = graph.importBuffer(
      {id: 'timestamps', byteLength: timestampBuffer.byteLength, usage: timestampBuffer.usage},
      timestampBuffer
    );
    const timestamps = graph.createDataView(timestampHandle, {
      format: 'uint32x2',
      length: positions.length
    });
    const tracks = {
      positions,
      timestamps,
      trackOffsets,
      spatialContext: SPATIAL_CONTEXT,
      temporalContext: TEMPORAL_CONTEXT
    };
    capture('positions', positions, {
      role: 'input',
      keySpace: 'fix',
      meaning: 'Planar positions in metres'
    });
    capture('timestamps', timestamps, {
      role: 'input',
      keySpace: 'fix',
      meaning: 'Int64 Unix seconds in low, high word order'
    });
    capture('trackOffsets', trackOffsets, {
      role: 'input',
      keySpace: 'trackOffset',
      meaning: 'Track starts followed by the terminal fix offset'
    });

    if (encounters) {
      const distance = upload('distance', Float32Array.of(encounterSettings.distance), 'float32');
      capture('distance', distance, {
        role: 'input',
        keySpace: 'distance',
        meaning: 'Encounter distance in metres'
      });
      const {pairs, status} = await runEncounterExample(graph, tracks, distance, {
        ...encounterSettings,
        pairCapacity: PAIR_CAPACITY
      });
      const capturePair = (name: string, view: GraphDataView, meaning: string) =>
        capture(name, view, {
          role: 'output',
          keySpace: 'pair',
          meaning: `${meaning}. Rows past pairCount are unused.`
        });
      capturePair('pairTracks', pairs.ids, 'Lower track row');
      capturePair('pairPartners', pairs.partners, 'Higher track row');
      capturePair(
        'firstTimes',
        pairs.firstTimes,
        'First time in range, in seconds since the lower track began'
      );
      capturePair(
        'closestTimes',
        pairs.closestTimes,
        'Earliest closest time, in seconds since the lower track began'
      );
      capturePair(
        'durations',
        pairs.durations,
        'Total seconds in range across all encounters of the pair'
      );
      capturePair('minimumDistances', pairs.minimumDistances, 'Minimum separation in metres');
      captureStatus('pairCount', pairs.status.count, 'Number of published pairs');
      captureStatus(
        'pairRequiredCount',
        pairs.status.requiredCount,
        'Pairs required before truncation'
      );
      captureStatus('pairOverflow', pairs.status.overflow, 'Pair output capacity loss');
      captureStatus('entryOverflow', status.entryOverflow, 'Space-time grid entry loss');
      captureStatus('hitOverflow', status.hitOverflow, 'Segment-pair hit loss');
      captureStatus('candidateOverflow', status.candidateOverflow, 'Combined candidate-stage loss');
    } else {
      const radius = upload('radius', Float32Array.of(recursionSettings.radius), 'float32');
      capture('radius', radius, {
        role: 'input',
        keySpace: 'radius',
        meaning: 'Disc radius in metres'
      });
      const output = await runRecursionExample(
        graph,
        tracks,
        radius,
        recursionSettings.maximumTrackSegments
      );
      const captureFix = (name: string, view: GraphDataView, meaning: string) =>
        capture(name, view, {role: 'output', keySpace: 'fix', meaning});
      captureFix(
        'revisits',
        output.revisits,
        'Visit count excluding the visit containing this fix'
      );
      captureFix(
        'firstPassageTimes',
        output.firstPassageTimes,
        'Seconds from the fix to the first exit or the track end'
      );
      captureFix(
        'firstPassageCensored',
        output.firstPassageCensored,
        'One when no forward exit was observed'
      );
      captureFix(
        'residenceTimes',
        output.residenceTimes,
        'Seconds in the disc over the whole track'
      );
      captureStatus(
        'candidateOverflow',
        output.status.candidateOverflow,
        'A track exceeded the segment window'
      );
    }

    const fixSpace = {
      id: 'fix',
      label: 'Track fix',
      size: positions.length,
      indexSpace: '1d'
    } as const;
    const pairSpace = {
      id: 'pair',
      label: 'Track pair',
      size: PAIR_CAPACITY,
      indexSpace: '1d'
    } as const;
    const datumSpace = encounters ? pairSpace : fixSpace;
    const props: SpatialScenarioRun = {
      id,
      graph,
      encodeOptions: {parameters: undefined},
      entry: encounters
        ? LINES_OPERATORS['GPUTrajectoryClosestApproach']
        : TRAJECTORY_RECURSIONS_OPERATOR,
      choices: encounters ? encounterSettings : recursionSettings,
      datasetVersion: options.datasetVersion ?? CROSSING_DATASET.id,
      seed: 0,
      axes: {
        axes: [
          {
            id: 'entity',
            label: datumSpace.label,
            kind: 'data',
            keySpace: datumSpace.id,
            size: datumSpace.size
          }
        ],
        keySpaces: [
          ...(encounters ? [pairSpace] : []),
          fixSpace,
          {id: 'trackOffset', label: 'Track boundary', size: trackOffsets.length, indexSpace: '1d'},
          {
            id: encounters ? 'distance' : 'radius',
            label: 'Distance in metres',
            size: 1,
            indexSpace: '1d'
          },
          {id: 'status', label: 'Status scalar', size: 1, indexSpace: '1d'}
        ]
      },
      views,
      tags,
      metadata: {
        // The metric guard uses 'projected' for Cartesian metre coordinates, including this
        // synthetic local frame, which has no geographic CRS or transformation.
        coordinateModel: 'projected',
        coordinateFrame: 'synthetic local Cartesian metres',
        timestampEncoding: TEMPORAL_CONTEXT.encoding,
        timestampUnit: TEMPORAL_CONTEXT.unit
      }
    };
    return {props, destroy};
  } catch (error) {
    destroy();
    throw error;
  }
}

/** Builds an in-memory crossing lesson, with optional fixture overrides for focused tests. */
export function createCrossingScenario(
  kind: 'encounters' | 'recursions',
  options: CrossingOptions = {}
) {
  return {
    async run(device: Device) {
      const {props, destroy} = await buildCrossing(device, kind, options);
      try {
        const record = await runSpatialScenario(props);
        const lossFlags =
          kind === 'encounters'
            ? ['pairOverflow', 'entryOverflow', 'hitOverflow', 'candidateOverflow']
            : ['candidateOverflow'];
        for (const name of lossFlags) {
          const capture = record.captures?.snapshots.find(snapshot => snapshot.name === name);
          validateRequirement(
            props.id,
            capture?.elementType === 'u32' &&
              capture.values.length === 1 &&
              capture.values[0] === 0,
            `${name} must be a zero uint32 word to publish a complete trajectory result`
          );
        }
        return record;
      } finally {
        destroy();
      }
    },
    async describeStructure(device: Device) {
      const {props, destroy} = await buildCrossing(device, kind, options);
      try {
        const {id, graph, views, entry, axes, choices, datasetVersion, seed, metadata} = props;
        const snapshot = addLensViewSnapshot(graph, device, {id, views});
        try {
          const compiled = await graph.compileAsync();
          try {
            const description = describeGPUCommandGraph(compiled, {
              graph,
              sourceText: LENS_RECORD_SOURCE_TEXT
            });
            const record = createGPUComputationRecord({
              id,
              adapter: getGPUComputationAdapter(device),
              domains: ['gpu-spatial-analysis'],
              graphs: [description],
              axes,
              datasetVersion,
              seed,
              parameters: choices,
              formulas: mergeGPUCoreFormulaRefsForGraphs(
                [description],
                'tex' in entry.formula ? [entry.formula] : []
              ),
              choices: [
                ...entry.choices.map(template =>
                  createSpatialChoice(template, props.choices[template.name])
                ),
                ...Object.entries(metadata ?? {}).map(([name, value]) =>
                  createSpatialChoice({name, stage: 'presentation', sweepable: false}, value)
                )
              ]
            });
            assertValidLensRecord(record);
            return record;
          } finally {
            compiled.destroy();
          }
        } finally {
          snapshot.arena.destroy();
        }
      } finally {
        destroy();
      }
    }
  };
}

export const crossingEncounters = createCrossingScenario('encounters');
export const crossingRecursions = createCrossingScenario('recursions');
