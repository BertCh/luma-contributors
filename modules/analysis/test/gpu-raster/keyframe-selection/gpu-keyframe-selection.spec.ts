// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUKeyframeSelectionParameterValues,
  GPUKeyframeSelection,
  type GPUKeyframeSelectionProps,
  type GPUKeyframeSelectionStatus
} from '../../../src/raster-analysis/image-feature-match/keyframe-selection/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {invertReferencePose} from '../depth-odometry/depth-odometry-reference';
import {
  CERTIFIED_INPUTS,
  createKeyframeScene,
  createKeyframeThresholdScene,
  PARAMETERS,
  QUARTER_TURN_PARALLAX,
  referenceKeyframes,
  THRESHOLD_PARAMETERS
} from './keyframe-selection-reference';

const PREFIX = 1;
const CANARY = 0xfedcba98;
type HarnessOptions = {
  omitMatchCertificate?: boolean;
  omitObservationCertificate?: boolean;
  useWorldToCamera?: boolean;
};

function createHarness(
  device: Device,
  scene: ReturnType<typeof createKeyframeScene>,
  capacity: number,
  maximumIterations?: number,
  certificates: HarnessOptions = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function bind<Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    values: Uint32Array | Float32Array
  ) {
    const padded = new Uint32Array(values.length + 2 * PREFIX).fill(CANARY);
    padded.set(new Uint32Array(values.buffer, values.byteOffset, values.length), PREFIX);
    const buffer = device.createBuffer({
      data: padded,
      usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {format, byteOffset: PREFIX * 4, length: values.length})
    };
  }
  const scalar = (name: string, value = CANARY) => bind(name, 'uint32', Uint32Array.of(value));
  const destination = (name: string, length: number) =>
    bind(name, 'uint32', new Uint32Array(length).fill(CANARY));
  const poses = bind('poses', 'float32', scene.poseWords);
  const positions = bind('positions', 'float32', scene.positions);
  const mask = bind('mask', 'uint32', scene.mask);
  const parameters = bind(
    'parameters',
    'float32',
    getGPUKeyframeSelectionParameterValues(PARAMETERS)
  );
  const matchFrameRows = bind('match-frame-rows', 'uint32', scene.matchFrameRows);
  const matchCount = scalar('match-count', scene.matchFrameRows.length);
  const matchComplete = scalar('match-complete', 1);
  const matchOverflow = scalar('match-overflow', 0);
  const observationComplete = scalar('observation-complete', 1);
  const frameRows = destination('keyframe-rows', capacity);
  const keyframePoses = bind(
    'keyframe-poses',
    'float32',
    new Uint32Array(capacity * 12).fill(CANARY)
  );
  const matchValidity = destination('match-validity', scene.matchFrameRows.length);
  const status = {
    count: scalar('count'),
    requiredCount: scalar('required-count'),
    overflow: scalar('overflow'),
    invalidCount: scalar('invalid-count'),
    iterationCount: scalar('iteration-count'),
    iterationLimitReached: scalar('iteration-limit-reached'),
    complete: scalar('complete'),
    approximation: scalar('approximation')
  } satisfies Record<keyof GPUKeyframeSelectionStatus, ReturnType<typeof scalar>>;

  function add(): void {
    const props = {
      frameCount: scene.frameCount,
      trackCount: scene.trackCount,
      maximumIterations,
      poses: poses.view,
      extrinsicDirection: certificates.useWorldToCamera ? undefined : 'camera-to-world',
      positions: positions.view,
      mask: mask.view,
      parameters: parameters.view,
      observationStatus: certificates.omitObservationCertificate
        ? undefined
        : {complete: observationComplete.view},
      matches: {
        frameRows: matchFrameRows.view,
        status: {
          count: matchCount.view,
          overflow: matchOverflow.view,
          ...(certificates.omitMatchCertificate ? {} : {complete: matchComplete.view})
        }
      },
      output: {
        ids: frameRows.view,
        poses: keyframePoses.view,
        matches: {validity: matchValidity.view},
        status: {
          count: status.count.view,
          requiredCount: status.requiredCount.view,
          overflow: status.overflow.view,
          invalidCount: status.invalidCount.view,
          iterationCount: status.iterationCount.view,
          iterationLimitReached: status.iterationLimitReached.view,
          complete: status.complete.view,
          approximation: status.approximation.view
        }
      }
    } satisfies GPUKeyframeSelectionProps;
    graph.add(new GPUKeyframeSelection(props));
  }

  return {
    poses,
    positions,
    mask,
    parameters,
    matchFrameRows,
    matchCount,
    matchComplete,
    matchOverflow,
    observationComplete,
    add,
    write(buffer: Buffer, data: Uint32Array | Float32Array) {
      buffer.write(data, PREFIX * 4);
    },
    async submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
      const entries = await Promise.all(
        Object.entries(status).map(async ([name, {buffer}]) => {
          const words = await readUint32(buffer);
          expect([words[0], words.at(-1)]).toEqual([CANARY, CANARY]);
          return [name, words[PREFIX]];
        })
      );
      return {
        status: Object.fromEntries(entries),
        frameRows: await readUint32(frameRows.buffer),
        poses: await readUint32(keyframePoses.buffer),
        matchValidity: await readUint32(matchValidity.buffer)
      };
    },
    destroy() {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

type Harness = ReturnType<typeof createHarness>;

async function withKeyframes(
  scene: ReturnType<typeof createKeyframeScene>,
  capacity: number,
  budget: number | undefined,
  evaluate: (harness: Harness) => Promise<void>,
  certificates?: HarnessOptions
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, scene, capacity, budget, certificates);
  try {
    harness.add();
    await evaluate(harness);
  } finally {
    harness.destroy();
  }
}

function expectReadback(
  actual: Awaited<ReturnType<Harness['submit']>>,
  oracle: ReturnType<typeof referenceKeyframes>
): void {
  expect(actual.status).toEqual(oracle.status);
  expect(actual.frameRows.slice(PREFIX, PREFIX + oracle.frameRows.length)).toEqual(
    oracle.frameRows
  );
  expect(actual.poses.slice(PREFIX, PREFIX + oracle.poses.length)).toEqual(oracle.poses);
  expect(actual.matchValidity).toEqual([CANARY, ...oracle.matchValidity, CANARY]);
  expect([
    actual.frameRows[0],
    actual.frameRows.at(-1),
    actual.poses[0],
    actual.poses.at(-1)
  ]).toEqual([CANARY, CANARY, CANARY, CANARY]);
}

it('accepts default world-to-camera extrinsics and compacts their original float32 words', async () => {
  const scene = createKeyframeScene();
  const expected = referenceKeyframes(scene, {...CERTIFIED_INPUTS, capacity: 6});
  const cameraToWorld = new Float32Array(scene.poseWords.buffer);
  const worldToCamera = Float32Array.from(
    Array.from({length: scene.frameCount}, (_, frame) =>
      invertReferencePose(Array.from(cameraToWorld.subarray(frame * 12, (frame + 1) * 12)))
    ).flat()
  );
  const poseWords = new Uint32Array(worldToCamera.buffer);
  const expectedWords = expected.frameRows.flatMap(frame =>
    Array.from(poseWords.subarray(frame * 12, (frame + 1) * 12))
  );
  await withKeyframes(
    {...scene, poseWords},
    6,
    undefined,
    async harness => {
      expectReadback(await harness.submit(), {...expected, poses: expectedWords});
    },
    {useWorldToCamera: true}
  );
});

it('matches the CPU sequence and exactly preserves pose words, match order and guard words', async () => {
  const scene = createKeyframeScene();
  await withKeyframes(scene, 6, undefined, async harness => {
    const expected = referenceKeyframes(scene, {...CERTIFIED_INPUTS, capacity: 6});
    const first = await harness.submit();
    expectReadback(first, expected);
    expect(expected.frameRows).toEqual([0, 3, 4, 6]);
    expect(first.frameRows).toEqual([CANARY, 0, 3, 4, 6, CANARY, CANARY, CANARY]);
    expect(first.poses.slice(PREFIX + expected.poses.length)).toEqual(new Array(25).fill(CANARY));
    expect(await readUint32(harness.poses.buffer)).toEqual([CANARY, ...scene.poseWords, CANARY]);
    expect(await readUint32(harness.matchFrameRows.buffer)).toEqual([
      CANARY,
      ...scene.matchFrameRows,
      CANARY
    ]);

    // The camera translates one unit and rotates by a quarter-turn. Translation alone gives
    // less than 0.25 rad at depth four. Uncompensated image-ray motion exceeds the new cutoff.
    const parameters = {...PARAMETERS, minimumParallax: 0.4};
    harness.write(harness.parameters.buffer, getGPUKeyframeSelectionParameterValues(parameters));
    harness.write(harness.matchCount.buffer, Uint32Array.of(5));
    const second = await harness.submit();
    const updated = referenceKeyframes(scene, {
      ...CERTIFIED_INPUTS,
      parameters,
      capacity: 6,
      matchCount: 5
    });
    expect(updated.frameRows).toEqual([0, 4, 6]);
    expectReadback(second, updated);
    expect(second.frameRows[4]).toBe(first.frameRows[4]);

    const inclusiveMotion = {
      ...PARAMETERS,
      minimumParallax: 0,
      minimumOverlap: 0.5,
      minimumTrackSurvival: 0.5
    };
    harness.write(
      harness.parameters.buffer,
      getGPUKeyframeSelectionParameterValues(inclusiveMotion)
    );
    const equality = await harness.submit();
    const boundary = referenceKeyframes(scene, {
      ...CERTIFIED_INPUTS,
      parameters: inclusiveMotion,
      capacity: 6,
      matchCount: 5
    });
    expect(boundary.frameRows).toEqual([0, 3]);
    expectReadback(equality, boundary);

    // Reject a raw malformed parameter record and clear status and match flags on replay.
    harness.write(harness.parameters.buffer, Float32Array.of(NaN));
    const failed = await harness.submit();
    expect(failed.status).toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      invalidCount: 0,
      iterationCount: 0,
      iterationLimitReached: 0,
      complete: 0,
      approximation: 0
    });
    expect(failed.matchValidity).toEqual([
      CANARY,
      ...new Array(scene.matchFrameRows.length).fill(0),
      CANARY
    ]);
    expect(failed.frameRows).toEqual(equality.frameRows);
    expect(failed.poses).toEqual(equality.poses);
  });
});

it('clamps output and tests full selections past publication capacity and the frame budget', async () => {
  const scene = createKeyframeScene();
  await withKeyframes(scene, 2, 7, async harness => {
    expectReadback(
      await harness.submit(),
      referenceKeyframes(scene, {...CERTIFIED_INPUTS, capacity: 2, budget: 7})
    );
  });
  await withKeyframes(scene, 2, 0, async harness => {
    const actual = await harness.submit();
    expectReadback(
      actual,
      referenceKeyframes(scene, {...CERTIFIED_INPUTS, capacity: 2, budget: 0})
    );
    expect(actual.frameRows).toEqual(new Array(4).fill(CANARY));
  });
});

it('propagates source loss and updates the seed after unusable poses or observations', async () => {
  const scene = createKeyframeScene();
  await withKeyframes(scene, 6, undefined, async harness => {
    const options = {...CERTIFIED_INPUTS, capacity: 6};
    expectReadback(await harness.submit(), referenceKeyframes(scene, options));
    harness.write(harness.observationComplete.buffer, Uint32Array.of(0));
    expectReadback(
      await harness.submit(),
      referenceKeyframes(scene, {...options, observationComplete: 0})
    );
    harness.write(harness.observationComplete.buffer, Uint32Array.of(1));
    harness.write(harness.matchComplete.buffer, Uint32Array.of(0));
    expectReadback(
      await harness.submit(),
      referenceKeyframes(scene, {...options, matchComplete: 0})
    );
    harness.write(harness.matchComplete.buffer, Uint32Array.of(1));
    harness.write(harness.matchOverflow.buffer, Uint32Array.of(1));
    expectReadback(
      await harness.submit(),
      referenceKeyframes(scene, {...options, matchOverflow: 1})
    );
    harness.write(harness.matchOverflow.buffer, Uint32Array.of(0));
    harness.write(harness.matchCount.buffer, Uint32Array.of(100));
    expectReadback(
      await harness.submit(),
      referenceKeyframes(scene, {...options, matchCount: 100})
    );
    harness.write(harness.matchCount.buffer, Uint32Array.of(scene.matchFrameRows.length));

    const invalid = {
      ...scene,
      poseWords: scene.poseWords.slice(),
      mask: scene.mask.slice(),
      positions: scene.positions.slice()
    };
    invalid.poseWords[0] = 0xbf800000;
    for (let trackRow = 0; trackRow < scene.trackCount; trackRow++) {
      invalid.mask[trackRow * scene.frameCount + 1] = 0;
    }
    invalid.mask[1] = 1;
    invalid.positions[2] = NaN;
    harness.write(harness.poses.buffer, invalid.poseWords);
    harness.write(harness.mask.buffer, invalid.mask);
    harness.write(harness.positions.buffer, invalid.positions);
    const expected = referenceKeyframes(invalid, options);
    expect(expected.frameRows).toEqual([2, 3, 4, 6]);
    expectReadback(await harness.submit(), expected);
  });
});

it('replays identical input without an upstream certificate by recompiling the port topology', async () => {
  const scene = createKeyframeThresholdScene([[0]]);
  const options = {...CERTIFIED_INPUTS, capacity: 1};
  const certified = referenceKeyframes(scene, options);
  expect(certified.status.complete).toBe(1);
  await withKeyframes(scene, 1, undefined, async harness => {
    expectReadback(await harness.submit(), certified);
  });
  for (const [topology, certificate] of [
    [{omitMatchCertificate: true}, 'matchComplete'],
    [{omitObservationCertificate: true}, 'observationComplete']
  ] as const) {
    const expected = referenceKeyframes(scene, {...options, [certificate]: undefined});
    expect(expected).toEqual({...certified, status: {...certified.status, complete: 0}});
    await withKeyframes(
      scene,
      1,
      undefined,
      async harness => {
        expectReadback(await harness.submit(), expected);
      },
      topology
    );
  }
});

it.each([
  {
    name: 'encoded threshold just above two-thirds survival',
    scene: createKeyframeThresholdScene([
      [0, 1, 2],
      [0, 1]
    ]),
    parameters: {...THRESHOLD_PARAMETERS, minimumTrackSurvival: Math.fround(2 / 3)},
    selected: [0, 1]
  },
  {
    name: 'encoded threshold just above two-thirds overlap',
    scene: createKeyframeThresholdScene([
      [0, 1, 2],
      [0, 1]
    ]),
    parameters: {...THRESHOLD_PARAMETERS, minimumOverlap: Math.fround(2 / 3)},
    selected: [0, 1]
  },
  {
    name: 'a positive subnormal survival threshold with no shared tracks',
    scene: createKeyframeThresholdScene([[0], [1]]),
    parameters: {...THRESHOLD_PARAMETERS, minimumTrackSurvival: 2 ** -149},
    selected: [0, 1]
  },
  {
    name: 'one of two stable IDs replaced, so overlap is one-third',
    scene: createKeyframeThresholdScene([
      [0, 1],
      [1, 2]
    ]),
    parameters: {...THRESHOLD_PARAMETERS, minimumOverlap: 0.5, minimumTrackSurvival: 0.5},
    selected: [0, 1]
  },
  {
    name: 'one of two stable IDs replaced, so survival is one-half',
    scene: createKeyframeThresholdScene([
      [0, 1],
      [1, 2]
    ]),
    parameters: {...THRESHOLD_PARAMETERS, minimumTrackSurvival: 0.75},
    selected: [0, 1]
  },
  {
    name: 'identical bearings when the camera translates along the ray',
    scene: createKeyframeThresholdScene([[0], [0]], 'along-ray'),
    parameters: THRESHOLD_PARAMETERS,
    selected: [0]
  },
  {
    name: 'a positive quantized angle exactly equal to the parallax threshold',
    scene: createKeyframeThresholdScene([[0], [0]], 'quarter-turn'),
    parameters: {...THRESHOLD_PARAMETERS, minimumParallax: QUARTER_TURN_PARALLAX},
    selected: [0, 1]
  },
  {
    name: 'all 256 lanes contribute and only lane 255 is lost',
    scene: createKeyframeThresholdScene([
      Array.from({length: 256}, (_, trackRow) => trackRow),
      Array.from({length: 255}, (_, trackRow) => trackRow)
    ]),
    parameters: {...THRESHOLD_PARAMETERS, minimumTrackSurvival: 1},
    selected: [0, 1]
  }
])('matches the independent result for $name', async ({scene, parameters, selected}) => {
  const capacity = scene.frameCount;
  const expected = referenceKeyframes(scene, {...CERTIFIED_INPUTS, parameters, capacity});
  expect(expected.frameRows).toEqual(selected);
  await withKeyframes(scene, capacity, undefined, async harness => {
    harness.write(harness.parameters.buffer, getGPUKeyframeSelectionParameterValues(parameters));
    expectReadback(await harness.submit(), expected);
  });
});

it('excludes an extreme finite pixel before division by the minimum focal length', async () => {
  const scene = createKeyframeThresholdScene([[0], [0]]);
  scene.positions[2] = 1e38;
  const parameters = {...THRESHOLD_PARAMETERS, focalLengthX: 1e-6};
  const expected = referenceKeyframes(scene, {...CERTIFIED_INPUTS, parameters});
  expect(expected.frameRows).toEqual([0]);
  expect(expected.status).toMatchObject({invalidCount: 1, complete: 0});
  await withKeyframes(scene, 2, undefined, async harness => {
    harness.write(harness.parameters.buffer, getGPUKeyframeSelectionParameterValues(parameters));
    expectReadback(await harness.submit(), expected);
    scene.positions[2] = 1e9;
    harness.write(harness.positions.buffer, scene.positions);
    const boundary = referenceKeyframes(scene, {...CERTIFIED_INPUTS, parameters});
    expect(boundary.status).toMatchObject({invalidCount: 0, complete: 1});
    expectReadback(await harness.submit(), boundary);
  });
});
