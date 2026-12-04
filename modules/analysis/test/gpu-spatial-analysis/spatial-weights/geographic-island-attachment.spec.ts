// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {describe, expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUIslandAttachment,
  type GPUIslandAttachmentProps
} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment';
import {requireTestDevice} from '../../utils/require-test-device';
import {GraphRig} from '../areal-interpolation/areal-interpolation-harness';
import {
  createEmptyIslandScene,
  createGeographicIslandScene,
  createThreeRepresentativeScene,
  getGeographicIslandAttachments
} from './geographic-island-attachment-oracle';
import {
  getIslandAttachmentCSRReference,
  ISLAND_ATTACHMENT_NONE
} from './island-attachment-test-utils';

const GUARD_WORD = 0xa5a5a5a5;
const GUARD_LENGTH = 3;

type HarnessOptions = Pick<
  GPUIslandAttachmentProps,
  'spatialContext' | 'nearestSearch' | 'reciprocal'
> & {
  destinationContext?: GPUIslandAttachmentProps['spatialContext'];
  symmetricInput?: boolean;
  certifyInput?: boolean;
};

function createHarness(
  rig: GraphRig,
  scene: ReturnType<typeof createGeographicIslandScene>,
  options: HarnessOptions,
  capacity: number
) {
  const rowCount = scene.offsets.length - 1;
  const positionStorage = rig.output('float32', scene.positions.length + 2 * GUARD_LENGTH);
  positionStorage.buffer.write(
    new Uint32Array(scene.positions.length + 2 * GUARD_LENGTH).fill(GUARD_WORD)
  );
  const positions = rig.graph.createDataView(positionStorage.view.buffer, {
    format: 'float32x2',
    length: rowCount,
    byteOffset: 4 * GUARD_LENGTH
  });
  const attachmentStorage = rig.output('uint32', rowCount + 2 * GUARD_LENGTH);
  const attachment = rig.graph.createDataView(attachmentStorage.view.buffer, {
    format: 'uint32',
    length: rowCount,
    byteOffset: 4 * GUARD_LENGTH
  });
  attachmentStorage.buffer.write(new Uint32Array(rowCount + 2 * GUARD_LENGTH).fill(GUARD_WORD));
  const inputOverflow = rig.output('uint32', 1);
  const inputComplete = options.certifyInput ? rig.output('uint32', 1) : undefined;
  const offsets = rig.output('uint32', rowCount + 1);
  const neighbors = rig.output('uint32', capacity);
  const weights = rig.output('float32', capacity);
  const added = rig.output('uint32', capacity);
  const count = rig.output('uint32', 1);
  const requiredCount = rig.output('uint32', 1);
  const overflow = rig.output('uint32', 1);
  const candidateOverflow = rig.output('uint32', 1);
  const uncertainCount = rig.output('uint32', 1);
  const inputIncomplete = rig.output('uint32', 1);
  const observedComplete = inputComplete ? rig.output('uint32', 1) : undefined;
  const {destinationContext, symmetricInput, nearestSearch, reciprocal, spatialContext} = options;
  const contributor = new GPUIslandAttachment({
    nearestSearch,
    reciprocal,
    spatialContext,
    positions,
    weights: {
      offsets: rig.input(scene.offsets, 'uint32'),
      neighbors: rig.input(scene.neighbors, 'uint32'),
      weights: rig.input(scene.weights, 'float32'),
      status: {overflow: inputOverflow.view, complete: inputComplete?.view},
      information: symmetricInput
        ? {rowCount, symmetric: true, hasSelfWeights: false, transform: 'raw'}
        : undefined
    },
    output: {
      offsets: offsets.view,
      neighbors: neighbors.view,
      weights: weights.view,
      added: added.view,
      attachment,
      spatialContext: destinationContext,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: overflow.view,
        candidateOverflow: candidateOverflow.view,
        uncertainCount: uncertainCount.view,
        inputIncomplete: inputIncomplete.view
      }
    }
  });
  const writeInputs = (
    positionValues: Float32Array,
    lostCandidates: number,
    certificate: number
  ) => {
    positionStorage.buffer.write(positionValues, 4 * GUARD_LENGTH);
    inputOverflow.buffer.write(new Uint32Array([lostCandidates]));
    inputComplete?.buffer.write(new Uint32Array([certificate]));
  };
  return {
    outputWeights: contributor.outputWeights,
    run(lostCandidates: number, certificate = 1) {
      writeInputs(scene.positions, lostCandidates, certificate);
      rig.graph.add(contributor);
      if (observedComplete) {
        const complete = contributor.outputWeights.status?.complete;
        expect(complete).toBeDefined();
        rig.graph.add(
          createWGSLKernelNode(rig.graph, {
            id: 'observe-island-certificate',
            operation: 'TestObserveCertificate',
            invocationCount: 1,
            bindings: [
              {name: 'complete', view: complete!, type: 'u32', access: 'read'},
              {name: 'observed', view: observedComplete.view, type: 'u32', access: 'read_write'}
            ],
            body: 'observed[observedOffset] = complete[completeOffset];'
          })
        );
      }
      rig.run();
    },
    replay(positionValues: Float32Array, lostCandidates: number, certificate = 1) {
      writeInputs(positionValues, lostCandidates, certificate);
      rig.resubmit();
    },
    async expectResult(
      expectedAttachments: number[],
      expectedStatus: {
        candidateOverflow?: number;
        uncertainCount?: number;
        inputComplete?: number;
      } = {}
    ) {
      const expected = getIslandAttachmentCSRReference(
        scene,
        expectedAttachments,
        options.reciprocal !== false,
        capacity
      );
      const expectedWeightWords = new Uint32Array(Float32Array.from(expected.weights).buffer);
      const retained = expected.neighbors.length;
      const guards = new Array<number>(GUARD_LENGTH).fill(GUARD_WORD);
      const positionWords = await positionStorage.readUint32();
      expect(positionWords.slice(0, GUARD_LENGTH)).toEqual(guards);
      expect(positionWords.slice(-GUARD_LENGTH)).toEqual(guards);
      expect(await attachmentStorage.readUint32()).toEqual([
        ...guards,
        ...expectedAttachments,
        ...guards
      ]);
      expect(await offsets.readUint32()).toEqual(expected.offsets);
      expect((await neighbors.readUint32()).slice(0, retained)).toEqual(expected.neighbors);
      expect((await added.readUint32()).slice(0, retained)).toEqual(expected.added);
      expect((await weights.readUint32()).slice(0, retained)).toEqual(
        Array.from(expectedWeightWords)
      );
      expect(await count.readUint32()).toEqual([retained]);
      expect(await requiredCount.readUint32()).toEqual([expected.requiredCount]);
      expect(await overflow.readUint32()).toEqual([expected.overflow]);
      const inheritedLoss = expectedStatus.candidateOverflow ?? 0;
      const certificate = expectedStatus.inputComplete ?? 1;
      expect(await candidateOverflow.readUint32()).toEqual([inheritedLoss]);
      expect(await uncertainCount.readUint32()).toEqual([expectedStatus.uncertainCount ?? 0]);
      expect(await inputIncomplete.readUint32()).toEqual([1 - certificate]);
      if (observedComplete) {
        expect(await observedComplete.readUint32()).toEqual([
          Number(!expected.overflow && !inheritedLoss && certificate === 1)
        ]);
      }
    }
  };
}

it('qualifies live count-only planar input against the retained CSR on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device, 'islands-count-only');
  try {
    const inputRequiredCount = rig.output('uint32', 1);
    const offsets = rig.output('uint32', 3);
    const neighbors = rig.output('uint32', 2);
    const attachment = rig.output('uint32', 2);
    const overflow = rig.output('uint32', 1);
    const observedLoss = rig.output('uint32', 1);
    const props = {
      positions: rig.input(Float32Array.of(0, 0, 1, 0), 'float32x2', 2),
      weights: {
        offsets: rig.input(Uint32Array.of(0, 1, 1), 'uint32'),
        // This input has room for two links but retains only one in its terminal offset.
        neighbors: rig.input(Uint32Array.of(1, 0), 'uint32'),
        weights: rig.input(Float32Array.of(0.5, 0), 'float32'),
        status: {requiredCount: inputRequiredCount.view}
      },
      output: {
        offsets: offsets.view,
        neighbors: neighbors.view,
        weights: rig.output('float32', 2).view,
        added: rig.output('uint32', 2).view,
        attachment: attachment.view,
        status: {overflow: overflow.view}
      }
    };
    const plan = GPUIslandAttachment.getExecutionPlan(props, device.limits);
    expect(plan.feasible).toBe(true);
    const contributor = new GPUIslandAttachment(props);
    expect(contributor.estimatedCommandNodeCount).toBe(plan.estimatedCommandNodeCount);
    const inheritedLoss = contributor.outputWeights.status?.candidateOverflow;
    expect(inheritedLoss).toBeDefined();
    rig.graph.add(contributor);
    rig.graph.add(
      createWGSLKernelNode(rig.graph, {
        id: 'observe-island-count-loss',
        operation: 'TestObserveCountLoss',
        invocationCount: 1,
        bindings: [
          {name: 'inheritedLoss', view: inheritedLoss!, type: 'u32', access: 'read'},
          {name: 'observed', view: observedLoss.view, type: 'u32', access: 'read_write'}
        ],
        body: 'observed[observedOffset] = inheritedLoss[inheritedLossOffset];'
      })
    );

    const expectResult = async (loss: number) => {
      expect(await offsets.readUint32()).toEqual([0, 1, 2]);
      expect(await neighbors.readUint32()).toEqual([1, 0]);
      expect(await attachment.readUint32()).toEqual([ISLAND_ATTACHMENT_NONE, 0]);
      expect(await overflow.readUint32()).toEqual([0]);
      expect(await observedLoss.readUint32()).toEqual([loss]);
    };
    inputRequiredCount.buffer.write(Uint32Array.of(1));
    rig.run();
    await expectResult(0);
    inputRequiredCount.buffer.write(Uint32Array.of(2));
    rig.resubmit();
    await expectResult(1);
    inputRequiredCount.buffer.write(Uint32Array.of(1));
    rig.resubmit();
    await expectResult(0);
  } finally {
    rig.destroy();
  }
});

describe('GPUIslandAttachment geographic representatives', () => {
  it('matches the float64 search and rewrites attachments and loss status on replay', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'geographic-islands-grid');
    const scene = createGeographicIslandScene();
    try {
      // Capacity retains 15 of 19 edges on the first submission and fits all replays.
      const harness = createHarness(
        rig,
        scene,
        {
          nearestSearch: 'grid',
          certifyInput: true,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        },
        15
      );
      harness.run(0);
      await harness.expectResult(getGeographicIslandAttachments(scene));

      const poles = scene.positions.slice().fill(NaN);
      poles.set([0, 90, 180, 90, 1, 90.25]);
      harness.replay(poles, 1);
      await harness.expectResult(getGeographicIslandAttachments({...scene, positions: poles}), {
        candidateOverflow: 1,
        uncertainCount: 2
      });

      // Only the first island is usable. The earlier attachment must clear because no other
      // representative remains. Existing edges, even those of unusable rows, are still copied.
      poles[3] = 91;
      const singleton = getGeographicIslandAttachments({...scene, positions: poles});
      harness.replay(poles, 0, 0);
      await harness.expectResult(singleton, {uncertainCount: 1, inputComplete: 0});
      harness.replay(poles, 0);
      await harness.expectResult(singleton, {uncertainCount: 1});
    } finally {
      rig.destroy();
    }
  });

  it('matches the same float64 search in a cooperative scan with directed weights', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'geographic-islands-scan');
    const scene = createGeographicIslandScene();
    try {
      const harness = createHarness(
        rig,
        scene,
        {
          nearestSearch: 'scan',
          reciprocal: false,
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle',
            units: 'kilometers',
            sphereRadius: 6371
          }
        },
        30
      );
      harness.run(0);
      await harness.expectResult(getGeographicIslandAttachments(scene));
    } finally {
      rig.destroy();
    }
  });

  it('preserves planar CSR ordering, weight bits and status words', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const scene = createGeographicIslandScene();
    const expected = new Array<number>(20).fill(ISLAND_ATTACHMENT_NONE);
    expected[0] = 12;
    expected[1] = 3;
    expected[4] = 6;
    expected[7] = 8;
    expected[11] = 0;
    expected[12] = 0;
    const options: Pick<GPUIslandAttachmentProps, 'spatialContext' | 'nearestSearch'>[] = [
      {},
      {spatialContext: {coordinateSpace: 'planar', metric: 'native'}, nearestSearch: 'grid'}
    ];
    for (const [index, option] of options.entries()) {
      const rig = new GraphRig(device, `planar-islands-${index}`);
      try {
        const harness = createHarness(rig, scene, option, 30);
        harness.run(0);
        await harness.expectResult(expected);
      } finally {
        rig.destroy();
      }
    }
  });

  it.each([
    'scan',
    'grid'
  ] as const)('resolves a second query batch on the %s route', async nearestSearch => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, `geographic-batches-${nearestSearch}`);
    const rowCount = 129;
    const positions = new Float32Array(rowCount * 2).fill(15);
    // All representatives occupy one grid cell. The final two choose each other, so ignoring the
    // cursor's second query base would leave a sentinel where row 128 must choose row 127.
    positions[2 * 127] = positions[2 * 128] = 16;
    const scene = createEmptyIslandScene(positions);
    try {
      const harness = createHarness(
        rig,
        scene,
        {
          nearestSearch,
          reciprocal: false,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        },
        rowCount
      );
      const expected = getGeographicIslandAttachments(scene);
      expect(expected.slice(-2)).toEqual([128, 127]);
      harness.run(0);
      await harness.expectResult(expected, {
        uncertainCount: nearestSearch === 'grid' ? rowCount : 0
      });
    } finally {
      rig.destroy();
    }
  });

  it('selects the great-circle neighbor when equirectangular distances reverse the rank', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'spherical-rank');
    const scene = createThreeRepresentativeScene([0, 80, 120, 80, 0, 62]);
    try {
      const harness = createHarness(
        rig,
        scene,
        {
          nearestSearch: 'grid',
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        },
        8
      );
      harness.run(0);
      await harness.expectResult(getGeographicIslandAttachments(scene));
    } finally {
      rig.destroy();
    }
  });

  it('reports the selection metric when destination metadata disagrees', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'island-destination-context');
    const scene = createThreeRepresentativeScene([179, 0, -179, 0, 170, 0]);
    try {
      const harness = createHarness(
        rig,
        scene,
        {
          destinationContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        },
        8
      );
      expect(getGeographicIslandAttachments(scene)[0]).toBe(1);
      expect(harness.outputWeights.spatialContext).toMatchObject({
        coordinateSpace: 'planar',
        metric: 'native'
      });
      harness.run(0);
      await harness.expectResult([2, ISLAND_ATTACHMENT_NONE, ISLAND_ATTACHMENT_NONE]);
    } finally {
      rig.destroy();
    }
  });

  it('publishes unknown symmetry when capacity can split a reciprocal pair', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'truncated-island-symmetry');
    const scene = createEmptyIslandScene(Float32Array.of(0, 0, 1, 0));
    try {
      const harness = createHarness(
        rig,
        scene,
        {
          symmetricInput: true,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        },
        1
      );
      expect(harness.outputWeights.information?.symmetric).toBe('unknown');
      harness.run(0);
      // The shared reference asserts CSR offsets [0, 1, 1], neighbor [1], and overflow 1.
      await harness.expectResult([1, 0]);
    } finally {
      rig.destroy();
    }
  });
});
