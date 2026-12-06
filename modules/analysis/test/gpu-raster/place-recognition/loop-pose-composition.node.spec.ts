// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  composePoseRecords,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  invertPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPULoopPoseCorrespondences,
  type GPULoopPoseCorrespondencesProps
} from '../../../src/raster-analysis/place-recognition/gpu-loop-pose-correspondences';
import {
  GPULoopPoseEdge,
  getGPULoopPoseEdgeParameterValues,
  type GPULoopPoseEdgeProps
} from '../../../src/raster-analysis/place-recognition/gpu-loop-pose-edge';
import {getGPUVideoFrameStampWords} from '../../../src/raster-analysis/video-frame-tensor/video-frame-replay-source';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {drawOraclePoseSample} from '../../gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-oracle';
import {
  getLoopCandidateSubpixel,
  getLoopCurrentPixel,
  LOOP_CANDIDATE_PIXELS,
  LOOP_CANDIDATE_POINTS,
  LOOP_HYPOTHESIS_COUNT,
  LOOP_MATCH_CAPACITY,
  LOOP_MEASUREMENTS,
  LOOP_WORLD_TO_CANDIDATE,
  LOOP_WORLD_TO_CURRENT
} from './loop-pose-composition-fixture';

const ANGULAR_FRAME_WITH_METRE_OVERRIDE = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters',
  frame: {
    id: 'geographic',
    kind: 'crs',
    crs: 'EPSG:4326',
    unit: {name: 'metre', metersPerUnit: 1}
  }
} as const;

const NON_METRE_CRS_IDENTIFIERS = [
  'EPSG:4326',
  'urn:ogc:def:crs:EPSG::4326',
  '+proj=longlat +datum=WGS84',
  '+proj=utm +zone=32 +units=ft'
];

it('checks frame rollover, integer-centre pinholes, and both edge directions against closed-form values', () => {
  expect([
    ...getGPUVideoFrameStampWords({
      frameIndex: 0x100000003n,
      timestampMicroseconds: -7n
    })
  ]).toEqual([3, 1, 0xfffffff9, 0xffffffff]);

  // Bottom and right centres are addressed directly, with no extra half-pixel shift.
  expect(LOOP_CANDIDATE_POINTS.map(([x, y, z]) => [5 - (8 * y) / z, 5 + (8 * x) / z])).toEqual(
    LOOP_CANDIDATE_PIXELS
  );
  expect(getLoopCurrentPixel(LOOP_CANDIDATE_POINTS[0])).toEqual([5, 4]);

  const worldToCurrentWithFocalScale = Float32Array.of(...LOOP_WORLD_TO_CURRENT, 1.25);
  const worldToCurrent = worldToCurrentWithFocalScale.subarray(0, GPU_POSE_RECORD_LAYOUT.wordCount);
  expect([
    ...composePoseRecords(invertPoseRecord(worldToCurrent), LOOP_WORLD_TO_CANDIDATE)
  ]).toEqual(LOOP_MEASUREMENTS.destinationToSource);
  expect([
    ...composePoseRecords(invertPoseRecord(LOOP_WORLD_TO_CANDIDATE), worldToCurrent)
  ]).toEqual(LOOP_MEASUREMENTS.sourceToDestination);
});

it('traces the subpixel rays and the fixed consensus budget over the masked tail', () => {
  LOOP_CANDIDATE_POINTS.forEach(([, , axialDepth], feature) => {
    const [column, row] = getLoopCandidateSubpixel(feature);
    expect(Math.round(column)).toBe(LOOP_CANDIDATE_PIXELS[feature][0]);
    expect(Math.round(row)).toBe(LOOP_CANDIDATE_PIXELS[feature][1]);
    expect(((column - Math.round(column)) * axialDepth) / 8).toBeCloseTo(0.01, 12);
  });
  const fixture = {
    mode: 'dlt' as const,
    source: new Float32Array(3 * LOOP_MATCH_CAPACITY),
    target: new Float32Array(2 * LOOP_MATCH_CAPACITY),
    parameters: {inlierThreshold: 0.02}
  };
  const samples = Array.from({length: LOOP_HYPOTHESIS_COUNT}, (_, hypothesis) =>
    drawOraclePoseSample(fixture, hypothesis)
  );
  expect(samples.some(sample => sample.every(row => row < LOOP_CANDIDATE_POINTS.length))).toBe(
    true
  );
  expect(samples.some(sample => sample.includes(LOOP_MATCH_CAPACITY - 1))).toBe(true);
});

it('validates loop correspondence identity, packed widths and disjoint outputs during construction', () => {
  const {device, view, graph} = createKernelAuditContext('loop-correspondences');
  try {
    const scalar = () => view('uint32', 1);
    const stamp = () => view('uint32', GPU_FRAME_STAMP_LAYOUT.wordCount);
    const props: GPULoopPoseCorrespondencesProps = {
      retrieval: {
        ids: view('uint32x2', 2),
        frameStamp: stamp(),
        status: {count: scalar(), complete: scalar()}
      },
      parameters: scalar(),
      candidateKeypoints: view('float32', 6),
      currentKeypoints: view('float32', 6),
      matches: {
        leftRows: view('uint32', 3),
        rightRows: view('uint32', 3),
        frameStamps: view('uint32', 2 * GPU_FRAME_STAMP_LAYOUT.wordCount),
        status: {count: scalar(), complete: scalar()}
      },
      candidateDepth: {
        width: 2,
        height: 2,
        depth: view('float32', 4),
        frameStamp: stamp(),
        intrinsics: view('float32', GPU_PINHOLE_RECORD_LAYOUT.wordCount),
        cameraToWorld: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
        validity: view('uint32', 4),
        status: {complete: scalar()}
      },
      output: {
        worldPoints: view('float32x3', 3),
        currentPixels: view('float32x2', 3),
        validity: view('uint32', 3),
        status: {complete: scalar()}
      }
    };
    const contributor = new GPULoopPoseCorrespondences(props);
    expect(contributor.getCommandNodes(graph)).toHaveLength(4);
    // Execute the production scalar admission pass without dispatching a WebGPU device.
    const [kernel] = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph).slice(0, 1));
    const execution = new WgslExec(
      new WgslParser().parse(kernel.source.replaceAll(/_ = .*?;/g, ''))
    );
    const candidate = Uint32Array.of(7, 0, 100, 0);
    const current = Uint32Array.of(13, 1, 0xfffffffe, 0xffffffff);
    for (const [candidateTimeDelta, currentHighDelta] of [
      [0, 0],
      [1, 0],
      [0, -1],
      [0, 0]
    ]) {
      const ready = Uint32Array.of(0xdeadbeef);
      const depthStamp = candidate.slice();
      depthStamp[GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsLow] += candidateTimeDelta;
      const queryStamp = current.slice();
      queryStamp[GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsHigh] += currentHighDelta;
      execution.dispatchWorkgroups(
        kernel.entryPoint,
        1,
        {
          0: {
            0: candidate.subarray(0, 2),
            1: Uint32Array.of(1),
            2: Uint32Array.of(1),
            3: Uint32Array.of(0),
            4: Uint32Array.of(...candidate, ...current),
            5: depthStamp,
            6: queryStamp,
            7: ready
          }
        },
        {constants: kernel.constants}
      );
      expect.soft([...ready]).toEqual([Number(candidateTimeDelta === 0 && currentHighDelta === 0)]);
    }
    for (const crs of NON_METRE_CRS_IDENTIFIERS) {
      expect
        .soft(
          () =>
            new GPULoopPoseCorrespondences({
              ...props,
              spatialContext: {
                ...ANGULAR_FRAME_WITH_METRE_OVERRIDE,
                frame: {...ANGULAR_FRAME_WITH_METRE_OVERRIDE.frame, crs}
              }
            }),
          crs
        )
        .toThrow(
          /loop-pose-correspondences spatialContext.frame.unit must use a linear metre scale/
        );
    }

    const malformedPorts: [Partial<GPULoopPoseCorrespondencesProps>, string][] = [
      [
        {retrieval: undefined!},
        'retrieval must supply ids, the query frameStamp, status.count and status.complete'
      ],
      [{matches: undefined!}, 'matches must supply rows, frameStamps and matcher status'],
      [
        {candidateDepth: undefined!},
        'candidateDepth must supply axial depth, validity, frameStamp, camera records and status.complete'
      ],
      [
        {output: undefined!},
        'output must supply worldPoints, currentPixels, validity and status.complete'
      ],
      [
        {currentKeypoints: view('float32', 5)},
        'currentKeypoints.length / 2 must be an integer in [1, 11184810]'
      ],
      [
        {retrieval: {...props.retrieval, ids: view('uint32x2', 0)}},
        'retrieval.ids.length must be an integer in [1, 11184810]'
      ],
      [
        {matches: {...props.matches, leftRows: view('uint32', 0)}},
        'matches.leftRows.length must be an integer in [1, 11184810]'
      ],
      [
        {candidateDepth: {...props.candidateDepth, validity: view('uint32', 3)}},
        'candidateDepth.validity must have 4 rows'
      ],
      [
        {output: {...props.output, worldPoints: view('float32x3', 2)}},
        'output.worldPoints must have 3 rows'
      ],
      [
        {output: {...props.output, currentPixels: view('float32x2', 2)}},
        'output.currentPixels must have 3 rows'
      ],
      [{output: {...props.output, validity: view('uint32', 2)}}, 'output.validity must have 3 rows']
    ];
    for (const field of ['count', 'complete'] as const) {
      malformedPorts.push(
        [
          {
            retrieval: {
              ...props.retrieval,
              status: {...props.retrieval.status, [field]: view('uint32', 2)}
            }
          },
          `retrieval.status.${field} must have 1 rows`
        ],
        [
          {
            matches: {
              ...props.matches,
              status: {...props.matches.status, [field]: view('uint32', 2)}
            }
          },
          `matches.status.${field} must have 1 rows`
        ]
      );
    }
    for (const field of ['candidateDepth', 'output'] as const) {
      malformedPorts.push([
        {[field]: {...props[field], status: {complete: view('uint32', 2)}}},
        `${field}.status.complete must have 1 rows`
      ]);
    }
    for (const [override, message] of malformedPorts) {
      expect(() => new GPULoopPoseCorrespondences({...props, ...override})).toThrow(
        `loop-pose-correspondences ${message}`
      );
    }
    const invalid = [
      [{parameters: view('uint32', 2)}, /loop-pose-correspondences parameters must have 1 rows/],
      [
        {
          retrieval: {...props.retrieval, frameStamp: view('uint32', 2)}
        },
        /loop-pose-correspondences retrieval.frameStamp must have 4 rows/
      ],
      [
        {
          matches: {...props.matches, frameStamps: stamp()}
        },
        /loop-pose-correspondences matches.frameStamps must have 8 rows/
      ],
      [
        {
          candidateDepth: {...props.candidateDepth, frameStamp: scalar()}
        },
        /loop-pose-correspondences candidateDepth.frameStamp must have 4 rows/
      ],
      [
        {
          candidateDepth: {...props.candidateDepth, intrinsics: view('float32', 3)}
        },
        /loop-pose-correspondences candidateDepth.intrinsics must have 4 rows/
      ],
      [
        {
          candidateDepth: {...props.candidateDepth, cameraToWorld: view('float32', 11)}
        },
        /loop-pose-correspondences candidateDepth.cameraToWorld must have 12 rows/
      ],
      [
        {candidateKeypoints: view('float32', 5)},
        /loop-pose-correspondences candidateKeypoints.length \/ 2 must be an integer/
      ],
      [
        {candidateDepth: {...props.candidateDepth, width: 0}},
        /loop-pose-correspondences candidateDepth.width must be an integer in \[1,/
      ],
      [
        {candidateDepth: {...props.candidateDepth, height: 0}},
        /loop-pose-correspondences candidateDepth.height must be an integer in \[1,/
      ],
      [
        {candidateDepth: {...props.candidateDepth, width: 2 ** 23, height: 2}},
        /loop-pose-correspondences candidateDepth.width \* height must be an integer/
      ],
      [
        {candidateDepth: {...props.candidateDepth, width: 3}},
        /loop-pose-correspondences candidateDepth.depth must have 6 rows/
      ],
      [
        {matches: {...props.matches, rightRows: view('uint32', 2)}},
        /loop-pose-correspondences matches.rightRows must have 3 rows/
      ],
      [
        {
          matches: {...props.matches, status: {count: props.matches.status.count}}
        },
        /loop-pose-correspondences matches.status.complete must supply a uint32 scalar certificate/
      ],
      [
        {output: {...props.output, validity: props.matches.leftRows}},
        /loop-pose-correspondences outputs must not share buffers with inputs/
      ]
    ] as const;
    for (const [override, message] of invalid) {
      expect(() => new GPULoopPoseCorrespondences({...props, ...override})).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('validates loop-edge thresholds, matrix prefix length and named measurement direction', () => {
  expect([
    ...getGPULoopPoseEdgeParameterValues({minimumInlierCount: 6, maximumTruncatedCost: 0.0625})
  ]).toEqual([6, 0.0625]);
  expect(() =>
    getGPULoopPoseEdgeParameterValues({minimumInlierCount: 2, maximumTruncatedCost: 1})
  ).toThrow(/loop-pose-edge minimumInlierCount must be an integer in \[3, 16777216\]/);
  expect(() =>
    getGPULoopPoseEdgeParameterValues({minimumInlierCount: 6, maximumTruncatedCost: Infinity})
  ).toThrow(/loop-pose-edge maximumTruncatedCost must be a finite number in \[0,/);

  const {device, view, graph} = createKernelAuditContext('loop-edge');
  try {
    const scalar = () => view('uint32', 1);
    const props: GPULoopPoseEdgeProps = {
      direction: 'destinationToSource',
      worldToCandidate: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
      absolutePose: {
        transform: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount + 1),
        validity: scalar(),
        inlierCount: scalar(),
        truncatedCost: view('float32', 1)
      },
      parameters: view('float32', 2),
      output: {
        measurement: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
        status: {validity: scalar()}
      }
    };
    expect(new GPULoopPoseEdge(props).getCommandNodes(graph)).toHaveLength(1);
    const invalid: [Partial<GPULoopPoseEdgeProps>, string][] = [
      [
        {absolutePose: undefined!},
        'absolutePose must supply transform, validity, inlierCount and truncatedCost'
      ],
      [{output: undefined!}, 'output must supply measurement and status.validity'],
      [{worldToCandidate: view('float32', 11)}, 'worldToCandidate must have 12 rows'],
      [{parameters: view('float32', 1)}, 'parameters must have 2 rows'],
      [
        {absolutePose: {...props.absolutePose, validity: view('uint32', 2)}},
        'absolutePose.validity must have 1 rows'
      ],
      [
        {absolutePose: {...props.absolutePose, inlierCount: view('uint32', 2)}},
        'absolutePose.inlierCount must have 1 rows'
      ],
      [
        {absolutePose: {...props.absolutePose, truncatedCost: view('float32', 2)}},
        'absolutePose.truncatedCost must have 1 rows'
      ],
      [
        {output: {...props.output, status: {validity: view('uint32', 2)}}},
        'output.status.validity must have 1 rows'
      ],
      [
        {output: {...props.output, measurement: view('float32', 11)}},
        'output.measurement must have 12 rows'
      ]
    ];
    for (const [override, message] of invalid) {
      expect(() => new GPULoopPoseEdge({...props, ...override})).toThrow(
        `loop-pose-edge ${message}`
      );
    }

    for (const crs of NON_METRE_CRS_IDENTIFIERS) {
      expect
        .soft(
          () =>
            new GPULoopPoseEdge({
              ...props,
              spatialContext: {
                ...ANGULAR_FRAME_WITH_METRE_OVERRIDE,
                frame: {...ANGULAR_FRAME_WITH_METRE_OVERRIDE.frame, crs}
              }
            }),
          crs
        )
        .toThrow(/loop-pose-edge spatialContext.frame.unit must use a linear metre scale/);
    }

    expect(
      () =>
        new GPULoopPoseEdge({
          ...props,
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'none'
          }
        })
    ).toThrow(/loop-pose-edge spatialContext does not support longitude-latitude coordinates/);
    expect(
      () =>
        new GPULoopPoseEdge({
          ...props,
          direction: 'worldToCamera' as GPULoopPoseEdgeProps['direction']
        })
    ).toThrow(/loop-pose-edge direction.*destinationToSource.*sourceToDestination/);
    expect(
      () =>
        new GPULoopPoseEdge({
          ...props,
          absolutePose: {...props.absolutePose, transform: props.worldToCandidate}
        })
    ).toThrow(/loop-pose-edge absolutePose.transform must have 13 rows/);
    expect(
      () =>
        new GPULoopPoseEdge({
          ...props,
          output: {...props.output, measurement: props.worldToCandidate}
        })
    ).toThrow(/loop-pose-edge outputs must not share buffers with inputs/);
  } finally {
    device.destroy();
  }
});
