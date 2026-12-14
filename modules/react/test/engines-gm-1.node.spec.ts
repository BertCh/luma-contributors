// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {expect, it, vi} from 'vitest';
import {type MapFeature, validateMapFeatures} from '../src/map/features';
import {measureDistance} from '../src/map/projection';
import {executeTool} from '../src/workspace/processing/execution';
import {collectTrackRows, packTrajectory} from '../src/workspace/processing/gpu/gm-1-tracks';
import {drawTrackPath} from '../src/workspace/processing/gpu/track-paths';
import trackQuality, {publishTrackQuality} from '../src/workspace/processing/gpu/track-quality';
import trackResample, {
  planTrackSamples,
  publishTrackSamples
} from '../src/workspace/processing/gpu/track-resample';
import {motionTools} from '../src/workspace/processing/motion';
import {analyzeTracks} from '../src/workspace/processing/motion-tracks';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ToolRun} from '../src/workspace/processing/types';
import {createWorkflowBudget} from '../src/workspace/processing/workflow-model';
import {createLayer, filterRows, loadLayers, saveLayers} from '../src/workspace/session';

function makeInput(): ToolRun {
  const layer = createLayer(
    {
      name: 'Fixes',
      features: [
        [7, '2024-01-01', 0],
        [7, -0.001, 179.75],
        ['7', 0, 4],
        [7, 0.001, -179.75],
        [7, 0.001, -179.5],
        [7, null, 5]
      ].map(
        ([Track, Time, longitude]): MapFeature => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [Number(longitude), 0]},
          properties: {Track, Time}
        })
      )
    },
    'fixes'
  );
  return {
    layer,
    layers: [layer],
    rows: [3, 2, 1, 4],
    kind: layer.kind,
    values: {
      track: 'Track',
      time: 'Time',
      unit: 'seconds',
      gap: 0.71,
      maximumSpeed: 5,
      mode: 'point'
    },
    signal: new AbortController().signal
  };
}

it('packs only selected fixes, preserving signed milliseconds, typed IDs and stable ties', async () => {
  const input = makeInput();
  const tracks = await collectTrackRows(input);
  expect(tracks.map(track => track.identifier)).toEqual([7, '7']);
  expect(tracks[0].fixes.map(fix => fix.row)).toEqual([1, 3, 4]);
  const packed = packTrajectory(tracks, 'local', 1);
  expect([...packed.offsets]).toEqual([0, 3, 4]);
  expect([...packed.positions]).toEqual([0, 0, 0.5, 0, 0.75, 0, 0, 0]);
  expect([...packTrajectory(tracks).timestamps]).toEqual([
    0xffffffff, 0xffffffff, 1, 0, 1, 0, 0, 0
  ]);
  expect([...packed.timestamps]).toEqual([0, 0, 2, 0, 2, 0, 0, 0]);
  await expect(collectTrackRows({...input, rows: [1, 5]})).rejects.toThrow(
    /Invalid timestamp at row 6/
  );
  await expect(collectTrackRows({...input, rows: [0, 1]})).rejects.toThrow(/mixes dates/);
});

it('rejects oversized selections and device bindings before allocation', async () => {
  const input = makeInput();
  const device = {
    type: 'webgpu',
    isLost: false,
    limits: {maxBufferSize: 1024, maxStorageBufferBindingSize: 48}
  } as Device;
  await expect(trackQuality.run(input)).rejects.toThrow(/shared WebGPU device/);
  await expect(
    trackQuality.run({...input, device, rows: new Array<number>(250001)})
  ).rejects.toThrow(/250,000 observations limit/);
  await expect(trackQuality.run({...input, device})).rejects.toThrow(
    /48-byte WebGPU storage binding limit/
  );
});

it('counts quality report rows and fields against the output budget before allocating buffers', async () => {
  const createBuffer = vi.fn();
  const device = {
    type: 'webgpu',
    isLost: false,
    limits: {maxBufferSize: 1024, maxStorageBufferBindingSize: 1024},
    createBuffer
  } as unknown as Device;
  const input = {...makeInput(), device};
  // Four feature rows with 13 fields and two report rows with six fields use 122 cells.
  await expect(trackQuality.run({...input, outputLimits: {rows: 5}})).rejects.toThrow(
    /5-row output budget/
  );
  await expect(trackQuality.run({...input, outputLimits: {cells: 121}})).rejects.toThrow(
    /121-cell output budget/
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

it('publishes quality in selection order and splits date-line display geometry', async () => {
  const input = makeInput();
  const tracks = await collectTrackRows(input);
  const columns = {
    flags: Uint32Array.of(4, 0, 2, 0),
    counts: Uint32Array.of(2, 0),
    steps: Float32Array.of(0, 12, 5, 0),
    speeds: Float32Array.of(0, 0.01, 0, 0),
    lengths: Float32Array.of(17, 0),
    durations: Float32Array.of(2, 0),
    peaks: Float32Array.of(0.01, 0)
  };
  const result = publishTrackQuality(input, tracks, columns);
  expect(result.features.map(feature => feature.properties.quality)).toEqual([
    'OK',
    'OK',
    'Excess speed',
    'Duplicate time'
  ]);
  expect(result.features[3].properties).toMatchObject({
    stepSeconds: 0,
    stepMeters: 5,
    speedMetersPerSecond: null,
    trackFlagged: 2
  });
  expect(getReportSummary(result)).toEqual([
    {label: 'Tracks', value: 2},
    {label: 'Flagged fixes', value: 2}
  ]);
  expect(drawTrackPath(tracks[0].fixes)).toEqual({
    type: 'MultiLineString',
    coordinates: [
      [
        [179.75, 0],
        [180, 0]
      ],
      [
        [-180, 0],
        [-179.75, 0],
        [-179.5, 0]
      ]
    ]
  });
  columns.flags[0] = 0xffffffff;
  expect(() => publishTrackQuality(input, tracks, columns)).toThrow(/unwritten row/);
  columns.flags[0] = 4;
  columns.steps[1] = NaN;
  expect(() => publishTrackQuality(input, tracks, columns)).toThrow(/nonfinite trajectory/);
});

it('retains copied precision across quality publication and reopening a reordered grid selection', async () => {
  const below = Math.fround(0.7);
  const layer = createLayer(
    {
      name: 'Track observations on a grid',
      features: Array.from(
        {length: 4},
        (_, pixel): MapFeature => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [0.5 + (pixel % 2), 1.5 - Math.floor(pixel / 2)]},
          properties: {
            Track: 'A',
            Time: pixel,
            Reading: below,
            Mixed: below,
            trackSeconds: below,
            trackMeters: below
          }
        })
      ),
      summary: [
        {label: 'float32Fields', value: JSON.stringify(['Reading', 'trackSeconds'])},
        {
          label: 'grid',
          value: JSON.stringify({
            width: 2,
            height: 2,
            spacing: [1, 1],
            firstCenter: [0.5, 1.5],
            float32Bands: ['trackMeters'],
            float32Cells: {Mixed: [1, 3], trackSeconds: [2]}
          })
        }
      ]
    },
    'quality-input'
  );
  const base = makeInput();
  const input = {
    ...base,
    layer,
    layers: [layer],
    rows: [3, 2, 1],
    values: {...base.values, maximumSpeed: 1_000_000}
  };
  const tracks = await collectTrackRows(input);
  const gpu = publishTrackQuality(input, tracks, {
    flags: new Uint32Array(3),
    counts: Uint32Array.of(0),
    steps: Float32Array.of(0, below, below),
    speeds: Float32Array.of(0, 0.0007, 0.0007),
    lengths: Float32Array.of(below),
    durations: Float32Array.of(2000),
    peaks: Float32Array.of(0.0007)
  });
  const cpu = await analyzeTracks(input, 'quality');
  expect(getReportSummary(gpu)).toEqual(getReportSummary(cpu));
  // Compare metadata separately from the synthetic GPU report values and the CPU measurements.
  for (const [dataset, expectedFields] of [
    [gpu, ['Reading', 'stepMeters', 'trackMeters']],
    [cpu, ['Reading']]
  ] as const) {
    const [restored] = loadLayers(saveLayers([createLayer(dataset, 'quality-result')]));
    expect(restored.summary?.find(item => item.label === 'float32Fields')?.value).toBe(
      JSON.stringify(expectedFields)
    );
    const grid = restored.summary?.find(item => item.label === 'grid')?.value;
    expect(JSON.parse(String(grid))).toMatchObject({
      float32Bands: [],
      float32Cells: {Mixed: [1, 3]}
    });
    expect(JSON.parse(String(grid)).float32Cells).toEqual({Mixed: [1, 3]});
    const select = (field: string) =>
      filterRows(restored, {
        attributes: {match: 'all', rules: [{field, operator: 'between', value: [0.7, 0.7]}]}
      });
    expect(select('Reading')).toEqual([0, 1, 2]);
    expect(select('Mixed')).toEqual([0, 1, 2]);
    if (dataset === gpu) {
      expect(select('stepMeters')).toEqual([0, 1]);
      expect(select('trackMeters')).toEqual([0, 1, 2]);
    }
  }
});

it('groups clocks without reordering features and enforces output and precision limits', async () => {
  const [track] = await collectTrackRows(makeInput());
  const segment = {...track, fixes: track.fixes.slice(0, 2)};
  const longer = {...segment, fixes: [track.fixes[0], {...track.fixes[1], time: 3}]};
  const {groups, count} = planTrackSamples([segment, longer, segment], 2);
  expect(count).toBe(7);
  const twoSampleGroup = groups.get('2-2');
  if (!twoSampleGroup) throw new Error('Missing two-sample clock group');
  expect(twoSampleGroup.segments.map(entry => entry.outputStart)).toEqual([0, 5]);
  const features = new Array<MapFeature>(count);
  publishTrackSamples(
    features,
    twoSampleGroup,
    2,
    Float32Array.of(0, 0, 0.5, 0, 0, 0, 0.5, 0),
    Float32Array.of(0, 4, 0, 4),
    Uint32Array.of(0, 2, 4)
  );
  expect(features[6].geometry).toEqual({type: 'Point', coordinates: [-179.75, 0]});
  expect(features[6].properties).toMatchObject({
    elapsedSeconds: 0.002,
    interpolated: false,
    stepSpeed: 2000
  });
  const span = (time: number) => [
    {
      ...segment,
      fixes: [
        {...track.fixes[0], time: 0},
        {...track.fixes[1], time}
      ]
    }
  ];
  expect(() => planTrackSamples(span(100000), 1)).toThrow(/100,000 resampled points/);
  expect(() => planTrackSamples(span(2 ** 24 + 1), 1000)).toThrow(/16,777,216 ticks/);
  expect(() => planTrackSamples([segment], 1.25)).toThrow(/whole milliseconds.*CPU engine/);
});

it('keeps supported clocks independent of differently sampled tracks in either order', async () => {
  const [track] = await collectTrackRows(makeInput());
  const makeSegment = (identifier: string, times: number[]) => ({
    identifier,
    fixes: times.map(time => ({...track.fixes[0], time}))
  });
  const coarse = makeSegment(
    'A',
    Array.from({length: 13}, (_, index) => index * 1800000)
  );
  const fine = makeSegment('B', [0, 30001]);
  for (const segments of [
    [coarse, fine],
    [fine, coarse]
  ]) {
    const {groups, count} = planTrackSamples(segments, 30000);
    expect(count).toBe(723);
    expect(
      [...groups.values()].map(({sampleCount, tick, segments: members}) => [
        members[0].segment.identifier,
        sampleCount,
        tick,
        members[0].outputStart
      ])
    ).toEqual(
      segments[0] === coarse
        ? [
            ['A', 721, 30000, 0],
            ['B', 2, 1, 721]
          ]
        : [
            ['B', 2, 1, 0],
            ['A', 721, 30000, 2]
          ]
    );
  }
  const sameCount = planTrackSamples([makeSegment('C', [0, 30000]), fine], 30000);
  expect([...sameCount.groups.keys()]).toEqual(['2-30000', '2-1']);
});

it('checks the remaining workflow capacity against the planned resample footprint', async () => {
  const [track] = await collectTrackRows(makeInput());
  const segment = {
    ...track,
    fixes: [
      {...track.fixes[0], time: 0},
      {...track.fixes[1], time: 6000}
    ]
  };
  const budget = createWorkflowBudget({rows: 10, cells: 110, estimatedBytes: 2400});
  budget.add({rows: 3, cells: 33});
  const remaining = budget.remaining();
  expect(remaining).toEqual({rows: 7, cells: 77, estimatedBytes: 1680});
  expect(planTrackSamples([segment], 1000, remaining).count).toBe(7);
  expect(() => planTrackSamples([segment], 1000, {...remaining, rows: 6})).toThrow(
    /6-row output budget/
  );
  expect(() => planTrackSamples([segment], 1000, {...remaining, cells: 76})).toThrow(
    /76-cell output budget/
  );
  expect(() => planTrackSamples([segment], 1000, {...remaining, estimatedBytes: 1679})).toThrow(
    /estimated output memory budget/
  );
});

it('preserves very short latitude and longitude steps through float32 spherical packing', async () => {
  const [track] = await collectTrackRows(makeInput());
  const segment = {
    ...track,
    fixes: [
      {...track.fixes[0], point: [150.000006, 60] as [number, number]},
      {...track.fixes[1], point: [149.999994, 60.0000009] as [number, number]}
    ]
  };
  const {positions} = packTrajectory([segment], 'metric');
  const rotated = [
    [positions[0], positions[1]],
    [positions[2], positions[3]]
  ];
  expect(rotated[0]).toEqual([0, 0]);
  expect(measureDistance(rotated)).toBeCloseTo(
    measureDistance(segment.fixes.map(fix => fix.point)),
    6
  );
  const slowlyMoving = {
    ...track,
    fixes: Array.from({length: 301}, (_, index) => ({
      ...track.fixes[0],
      point: [12, 60 + index * 0.0000009] as [number, number],
      time: index * 1000
    }))
  };
  const metric = packTrajectory([slowlyMoving], 'metric').positions;
  const steps = Array.from({length: 300}, (_, index) =>
    measureDistance([
      [metric[index * 2], metric[index * 2 + 1]],
      [metric[index * 2 + 2], metric[index * 2 + 3]]
    ])
  );
  expect(Math.min(...steps)).toBeGreaterThan(0.1);
  expect(Math.max(...steps)).toBeLessThan(0.101);
});

it('publishes valid polar samples and preserves the source longitude at the dateline', async () => {
  const [track] = await collectTrackRows(makeInput());
  const segment = {
    identifier: track.identifier,
    fixes: [
      {...track.fixes[0], time: 0, point: [179.9, 45.1] as [number, number]},
      {...track.fixes[1], time: 1001, point: [180, 90] as [number, number]},
      {...track.fixes[2], time: 3000, point: [180, 90] as [number, number]}
    ]
  };
  const {positions, offsets} = packTrajectory([segment], 'local');
  const polarLongitude = positions[4];
  const polarLatitude = positions[5];
  expect(45.1 + polarLatitude).toBeGreaterThan(90);
  const group = {sampleCount: 4, tick: 1, segments: [{segment, outputStart: 0}]};
  const output = new Array<MapFeature>(4);
  const samplePositions = Float32Array.of(
    0,
    0,
    polarLongitude,
    polarLatitude,
    polarLongitude,
    polarLatitude,
    polarLongitude,
    polarLatitude
  );
  const speeds = Float32Array.of(0, 0.5, 0);
  publishTrackSamples(output, group, 1000, samplePositions, speeds, offsets);
  const valid = validateMapFeatures(output);
  expect(valid[0].geometry).toEqual({type: 'Point', coordinates: [179.9, 45.1]});
  expect((valid[2].geometry as GeoJSON.Point).coordinates[1]).toBe(90);
  expect(valid[2].properties.interpolated).toBe(true);
  expect(valid[3].geometry).toEqual({type: 'Point', coordinates: [180, 90]});
  expect(valid[3].properties.interpolated).toBe(false);
  samplePositions[4] = Infinity;
  expect(() => publishTrackSamples(output, group, 1000, samplePositions, speeds, offsets)).toThrow(
    /nonfinite trajectory/
  );
});

it('validates whole seconds before selecting an engine in the workspace', async () => {
  const input = makeInput();
  const native = motionTools.find(tool => tool.id === 'track-resample');
  if (!native) throw new Error('Missing workspace resampling tool');
  const tool = {
    ...native,
    engine: 'WebGPU' as const,
    engines: {CPU: {run: native.run}, WebGPU: trackResample}
  };
  for (const engine of [undefined, 'CPU', 'WebGPU'] as const) {
    await expect(
      executeTool(tool, {...input, engine, values: {...input.values, interval: 1.0015}})
    ).rejects.toThrow('Interval (seconds) must be a whole number.');
  }
});

it('keeps automatic device fallback and names the engine that ran', async () => {
  const input = {
    ...makeInput(),
    device: {type: 'webgpu', isLost: true} as Device
  };
  const native = motionTools.find(tool => tool.id === 'track-quality');
  if (!native) throw new Error('Missing workspace quality tool');
  const tool = {
    ...native,
    engine: 'WebGPU' as const,
    engines: {CPU: {run: native.run}, WebGPU: trackQuality}
  };
  const automatic = await executeTool(tool, input);
  expect(automatic.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  expect(automatic.summary?.[1]).toEqual({
    label: 'Engine selection',
    value: 'WebGPU unavailable. Ran on CPU.'
  });
  await expect(executeTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(
    /WebGPU is unavailable/
  );
});
