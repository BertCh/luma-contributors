// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUTrajectoryConvoys,
  getGPUTrajectoryConvoyParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './trajectory-convoys.parameters';

const TRACK_COUNT = 4;
const BUCKET_COUNT = 6;
const CAPACITY = TRACK_COUNT * BUCKET_COUNT ** 2;

// The split/reunion fixture with one row per distinct undirected edge. Bucket 3 is empty.
const OBSERVATIONS = [
  [0, 0, 1],
  [0, 1, 2],
  [0, 2, 3],
  [1, 0, 1],
  [1, 2, 3],
  [2, 0, 2],
  [2, 1, 2],
  [2, 1, 3],
  [4, 0, 2],
  [4, 1, 2],
  [5, 0, 1],
  [5, 1, 2]
] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Each row is a track. Muted links show encounters. Colored spans show convoy membership.',
  createInputs({world}) {
    const bucketWidth = (world.width * 0.82) / BUCKET_COUNT;
    const bucketPositions = Array.from(
      {length: BUCKET_COUNT},
      (_, bucket) => world.width * 0.13 + (bucket + 0.5) * bucketWidth
    );
    const trackPositions = [0.73, 0.57, 0.41, 0.25];
    const points = trackPositions.flatMap(height => bucketPositions.flatMap(x => [x, height]));
    const links = OBSERVATIONS.flatMap(([bucket, left, right]) => {
      const x = bucketPositions[bucket];
      return [x, trackPositions[left], x, trackPositions[right]];
    });
    return {
      bucketWidth,
      bucketPositions,
      trackPositions,
      points: Float32Array.from(points),
      links: Float32Array.from(links)
    };
  },
  build(builder, inputs) {
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const parameterBuffer = builder.allocate('parameters', 'uint32', 2);
    const ids = builder.allocate('convoy-ids', 'uint32', CAPACITY);
    const firstBuckets = builder.allocate('first-buckets', 'uint32', CAPACITY);
    const lastBuckets = builder.allocate('last-buckets', 'uint32', CAPACITY);
    const memberMasks = builder.allocate('member-masks', 'uint32', CAPACITY);
    const count = builder.allocate('convoy-count', 'uint32', 1);
    const edgeColumn = (name: string, column: 0 | 1 | 2) =>
      builder.upload(
        name,
        'uint32',
        Uint32Array.from(OBSERVATIONS, row => row[column])
      ).view;
    builder.graph.add(
      new GPUTrajectoryConvoys({
        trackCount: TRACK_COUNT,
        bucketCount: BUCKET_COUNT,
        edges: {
          leftRows: edgeColumn('left-rows', 1),
          rightRows: edgeColumn('right-rows', 2),
          buckets: edgeColumn('buckets', 0),
          status: {
            count: builder.upload('edge-count', 'uint32', Uint32Array.of(OBSERVATIONS.length)).view,
            overflow: builder.upload('edge-overflow', 'uint32', Uint32Array.of(0)).view,
            complete: builder.upload('edge-complete', 'uint32', Uint32Array.of(1)).view
          }
        },
        parameters: parameterBuffer.view,
        output: {
          ids: ids.view,
          firstBuckets: firstBuckets.view,
          lastBuckets: lastBuckets.view,
          memberMasks: memberMasks.view,
          status: {
            count: count.view,
            requiredCount: scalar('required-count'),
            overflow: scalar('overflow'),
            candidateOverflow: scalar('candidate-overflow'),
            inputIncomplete: scalar('input-incomplete'),
            invalidCount: scalar('invalid-count'),
            iterationCount: scalar('iteration-count'),
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit-reached'),
            complete: scalar('complete')
          }
        }
      })
    );
    return {
      outputs: {
        ids,
        firstBuckets,
        lastBuckets,
        memberMasks,
        count,
        points: builder.upload('track-bucket-points', 'float32x2', inputs.points),
        links: builder.upload('encounter-links', 'float32x4', inputs.links)
      },
      update: ({minimumGroupSize, minimumBucketCount}) =>
        parameterBuffer.write(
          getGPUTrajectoryConvoyParameterValues({minimumGroupSize, minimumBucketCount})
        )
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [count, ids, firstBuckets, lastBuckets, memberMasks] = await Promise.all(
      [
        outputs.count,
        outputs.ids,
        outputs.firstBuckets,
        outputs.lastBuckets,
        outputs.memberMasks
      ].map(async output => {
        const bytes = await read(output, 0, output.length * 4);
        return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
      })
    );
    if (count[0] === 0) return null;
    const spans: number[] = [];
    const colors: number[] = [];
    const inset = inputs.bucketWidth * 0.36;
    for (let row = 0; row < count[0]; row++) {
      const left = inputs.bucketPositions[firstBuckets[row]] - inset;
      const right = inputs.bucketPositions[lastBuckets[row]] + inset;
      for (const [track, height] of inputs.trackPositions.entries()) {
        if ((memberMasks[row] & (1 << track)) === 0) continue;
        spans.push(left, height, right, height);
        colors.push(ids[row]);
      }
    }
    return {
      spans: upload('convoy-spans', 'float32x4', Float32Array.from(spans)),
      colors: upload('convoy-colors', 'uint32', Uint32Array.from(colors))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'set convoy thresholds',
    x: 'minimumBucketCount',
    y: 'minimumGroupSize',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `At least ${values.minimumBucketCount} buckets, ${values.minimumGroupSize} tracks`
    })
  }),
  draw({inputs, outputs, extra, world}) {
    return [
      {layer: 'lines', context: true, segments: outputs.links, radius: 1.5},
      {layer: 'dots', context: true, positions: outputs.points, radius: 3},
      ...(extra
        ? [
            {
              layer: 'lines' as const,
              segments: extra.spans,
              segmentValues: extra.colors,
              ramp: 'categorical' as const,
              radius: 4
            }
          ]
        : []),
      {
        layer: 'text',
        labels: [
          ...inputs.bucketPositions.map((x, bucket) => ({
            text: String(bucket),
            at: [x, 0.86] as [number, number],
            anchor: 'center' as const
          })),
          ...inputs.trackPositions.map((height, track) => ({
            text: String(track),
            at: [0.08 * world.width, height] as [number, number],
            anchor: 'center' as const
          }))
        ]
      }
    ];
  }
});
