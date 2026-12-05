// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it, vi} from 'vitest';
import {createGPUComputationRecord} from '@luma-contributors/analysis/computation-record';
import {getFlorence2TextPointingProposals} from '../../../../modules/analysis/src/raster-analysis/florence2/index';
import {getMobileSAMPackedWeightByteLengths} from '../../../../modules/analysis/src/raster-analysis/segment-anything/index';
import {packGPUTextPointingPhraseProposals} from '../../../../modules/analysis/src/raster-analysis/text-pointing/index';
import {prepareMolmoReferenceMasks} from '../../molmo-reference/src/reference-evaluation';
import {addFlorencePhotoPointing} from '../src/florence-pointing';
import {getBoxAxes, readSceneBoxes, BOX_LAYOUT, BOX_STATUS} from '../src/object-scene';
import {addPointReferenceComparison} from '../src/point-reference-comparison';
import {
  checkpointIdentity,
  loadPhotoWeights,
  planPhotoWeights,
  readPhotoManifest,
  verifyMobileSAMPackedWeights,
  verifyTinyCLIPLayout
} from '../src/photo-weights';
import {photoSceneIdentity, readDetectorPrefix} from '../src/photo';
import {originalCamera} from '../src/query';
import {addRoomFrame} from '../src/room';
import type {SceneBuffers} from '../src/scene-buffers';
import {
  FLORENCE_SOURCE_SHA256,
  FLORENCE_SOURCE_SIZE,
  makeCroppedFlorenceProposals,
  makeFlorenceReferenceMasks
} from './florence-pointing-fixture';
import {FIXTURE_IMAGE_SIZE, intersectRoomOnCPU, ODD_WIDTH_MISS, PROBES} from './room-oracle';

function checkpointManifest(modelIds: readonly string[] = ['moge-2', 'rf-detr', 'mobile-sam']) {
  return {
    version: 'preflight',
    mobileSamPackedBytes: getMobileSAMPackedWeightByteLengths(),
    models: modelIds.map(id => ({
      id,
      url: `https://example.test/${id}.safetensors`,
      sha256: '0'.repeat(64),
      bytes: 4,
      licence: 'test fixture',
      dtype: 'F16'
    }))
  };
}

function manifestFile(configuration: unknown): File {
  return new File([JSON.stringify(configuration)], 'manifest.json', {type: 'application/json'});
}

describe('ask the scene', () => {
  it('intersects the closest room surface and marks a ray out the open ceiling as missing', () => {
    for (const {column, row, label, depth, normal} of PROBES) {
      const result = intersectRoomOnCPU(FIXTURE_IMAGE_SIZE, column, row);
      if (depth === 0) {
        expect(result).toBeUndefined();
      } else {
        expect(result?.label).toBe(label);
        expect(result?.depth).toBeCloseTo(depth, 7);
        expect(result?.normal).toEqual(normal);
        expect(result?.position[2]).toBeCloseTo(depth, 7);
      }
    }
  });

  it('refuses invalid image dimensions before allocating anything', () => {
    const unreachable = {} as SceneBuffers;
    expect(() => addRoomFrame(unreachable, {width: 0, height: 60})).toThrow(
      /^ask-the-scene-room width.*\[1, 512\]/
    );
    expect(() => addRoomFrame(unreachable, {width: 96, height: 513})).toThrow(
      /^ask-the-scene-room height.*\[1, 512\]/
    );
    expect(() => addRoomFrame(unreachable, {width: 5.5, height: 60})).toThrow(
      /^ask-the-scene-room width.*\[1, 512\]/
    );
  });

  it('rejects a parallel ray outside each side cuboid when the ray also misses the back wall', () => {
    const {size, column, row} = ODD_WIDTH_MISS;
    expect(intersectRoomOnCPU(size, column, row)).toBeUndefined();
  });

  it('resizes integer-center intrinsics without applying the Molmo boundary shift', () => {
    const unitSize = {width: 4, height: 6};
    const unit = originalCamera(unitSize, unitSize, [2, 3, 1.5, 2.5]);
    expect(unit.intrinsics).toEqual([2, 3, 1.5, 2.5]);
    const camera = originalCamera(
      {width: 320, height: 200},
      {width: 1600, height: 1000},
      [120, 90, 159.5, 80.5]
    );
    expect(camera.intrinsics).toEqual([600, 450, 799.5, 404.5]);
    expect(camera.media).toEqual({kind: 'image', width: 1600, height: 1000, mediaIndex: 0});
  });

  it('packs Florence centre-coordinate proposals at the detector edge boundary with their source row', () => {
    const proposals = makeCroppedFlorenceProposals();
    expect(proposals.status).toEqual({complete: 1, invalidCount: 0});
    expect(proposals.boxes.map(box => box.phrase)).toEqual(['lamp', 'chair', 'chair']);
    const expectedCentre = [2.104, 2.103, 2.904, 2.913];
    proposals.boxes[2].box.forEach((coordinate, index) =>
      expect(coordinate).toBeCloseTo(expectedCentre[index], 10)
    );
    const upload = packGPUTextPointingPhraseProposals(
      getFlorence2TextPointingProposals(proposals),
      'chair',
      3
    );
    const expectedEdges = [5.204, 3.803, 9.996, 7.997, 2.604, 2.603, 3.404, 3.413];
    expectedEdges.forEach((coordinate, index) =>
      expect(upload.pixelBoxes[index]).toBeCloseTo(coordinate, 6)
    );
    expect(upload.pixelBoxes.slice(8)).toEqual(new Float32Array(4));
    expect(upload.sourceRows).toEqual(Uint32Array.of(1, 2, 0xffffffff));
    expect(upload.status.count).toEqual(Uint32Array.of(2));
    expect(upload.status.complete).toEqual(Uint32Array.of(1));
    const incomplete = getFlorence2TextPointingProposals(makeCroppedFlorenceProposals(false));
    const livePrefix = packGPUTextPointingPhraseProposals(incomplete, 'chair', 1);
    expect(livePrefix.sourceRows).toEqual(Uint32Array.of(1));
    expect(livePrefix.status).toEqual({
      count: Uint32Array.of(1),
      requiredCount: Uint32Array.of(2),
      overflow: Uint32Array.of(1),
      complete: Uint32Array.of(0),
      invalidCount: Uint32Array.of(0)
    });
  });

  it('validates proposal identities and the scoring grid before allocating GPU buffers', () => {
    const unreachable = {} as SceneBuffers;
    const proposals = makeCroppedFlorenceProposals();
    const props = {
      sourceSize: FLORENCE_SOURCE_SIZE,
      sourceSha256: FLORENCE_SOURCE_SHA256,
      proposals,
      phrase: 'chair',
      proposalObjectRows: new Uint32Array(3)
    };
    expect(() =>
      addFlorencePhotoPointing(unreachable, {...props, sourceSha256: 'invalid'})
    ).toThrow('ask-the-scene-florence-pointing sourceSha256 must be a lowercase SHA-256 digest');
    expect(() =>
      addFlorencePhotoPointing(unreachable, {...props, proposalObjectRows: new Uint32Array(2)})
    ).toThrow(
      'ask-the-scene-florence-pointing proposalObjectRows must have one entry per decoded proposal'
    );
    expect(() =>
      addFlorencePhotoPointing(unreachable, {...props, proposalMasks: new Array(4)})
    ).toThrow(
      'ask-the-scene-florence-pointing proposalMasks must have at most one entry per decoded proposal'
    );
    const mask = {} as NonNullable<
      Parameters<typeof addFlorencePhotoPointing>[1]['proposalMasks']
    >[number];
    expect(() => addFlorencePhotoPointing(unreachable, {...props, proposalMasks: [mask]})).toThrow(
      'ask-the-scene-florence-pointing proposalMaskRevision must identify the supplied GPU masks and their status'
    );
    const reference = makeFlorenceReferenceMasks();
    const {entry, answer, questionIndex, maskObjectIds, orderedObjectIds} = reference;
    const masks = prepareMolmoReferenceMasks(
      entry,
      answer,
      questionIndex,
      maskObjectIds,
      orderedObjectIds
    );
    const {width, height} = FLORENCE_SOURCE_SIZE;
    const expected = new Uint32Array(2 * width * height);
    expected[3 * width + 3] = 1;
    expected[width * height + 6 * width + 8] = 1;
    expect(masks).toEqual(expected);
    const prediction = {sourceSize: {width: 20, height: 20}} as Parameters<
      typeof addPointReferenceComparison
    >[1];
    const output = {} as Parameters<typeof addPointReferenceComparison>[3];
    expect(() => addPointReferenceComparison(unreachable, prediction, reference, output)).toThrow(
      'ask-the-scene-point-reference reference.entry must be an image matching prediction.sourceSize'
    );
    expect(() =>
      addPointReferenceComparison(
        unreachable,
        {
          ...prediction,
          sourceSize: FLORENCE_SOURCE_SIZE,
          sourceSha256: 'b'.repeat(64)
        },
        reference,
        output
      )
    ).toThrow(
      'ask-the-scene-point-reference reference.entry.sha256 must match the SHA-256 digest in prediction.sourceSha256'
    );
  });

  it('keys a photo scene on both the media digest and all verified checkpoint digests', async () => {
    const manifest = (detectorDigest: string) =>
      readPhotoManifest({
        version: 'same-version',
        mobileSamPackedBytes: {image_encoder: 128},
        models: ['moge-2', 'rf-detr', 'mobile-sam'].map(id => ({
          id,
          sha256: (id === 'rf-detr' ? detectorDigest : '1').repeat(64)
        }))
      });
    const identity = await checkpointIdentity(manifest('2'));
    const changed = await checkpointIdentity(manifest('3'));
    const run = (photoDigest: string, checkpoints: string) =>
      createGPUComputationRecord({
        id: 'fixture',
        adapter: {backend: 'webgpu'},
        domains: [],
        graphs: [],
        datasetVersion: photoSceneIdentity(photoDigest, checkpoints),
        parameters: {width: 320, height: 200}
      }).runId;
    expect(run('first-photo', identity)).not.toBe(run('other-photo', identity));
    expect(run('first-photo', identity)).not.toBe(run('first-photo', changed));
    const reordered = manifest('2');
    expect(await checkpointIdentity({...reordered, models: [...reordered.models].reverse()})).toBe(
      identity
    );
  });

  it('allows empty and partial detector prefixes and rejects counts beyond capacity', () => {
    expect(readDetectorPrefix(0, 8)).toBe(0);
    expect(readDetectorPrefix(2, 8)).toBe(2);
    expect(() => readDetectorPrefix(9, 8)).toThrow(/^ask-the-scene-photo detector count.*\[0, 8\]/);
  });

  it('plans all checkpoint models and refuses a TinyCLIP binding before the first fetch', async () => {
    const configuration = {
      ...checkpointManifest(['moge-2', 'rf-detr', 'mobile-sam', 'tinyclip']),
      tinyclip: {
        vision: {
          modelWidth: 4,
          headCount: 1,
          hiddenWidth: 8,
          layerCount: 1,
          imageSize: 8,
          patchSize: 4
        },
        text: {modelWidth: 512, headCount: 8, hiddenWidth: 8, layerCount: 1},
        tokenizer: {
          contextLength: 4,
          vocabularySize: 49_408,
          startTokenId: 0,
          endTokenId: 1,
          paddingTokenId: 2,
          vocabulary: {},
          merges: []
        },
        embeddingWidth: 4,
        minimumSimilarity: 0.25
      }
    };
    const {plans, mogeLayout, tinyclipTensors} = planPhotoWeights(readPhotoManifest(configuration));
    expect(plans.map(plan => plan.id)).toEqual(['moge-2', 'rf-detr', 'mobile-sam', 'tinyclip']);
    expect(plans[2].buffers.map(buffer => buffer.byteLength)).toEqual(
      Object.values(configuration.mobileSamPackedBytes)
    );
    const geometryTensors = Object.values(mogeLayout.tensors);
    expect(plans[0].buffers).toEqual(
      mogeLayout.bufferLengths.map((length, shard) => ({
        byteLength: length * 4,
        maximumBindingBytes: Math.max(
          ...geometryTensors
            .filter(tensor => tensor.buffer === shard)
            .map(tensor => tensor.shape.reduce((elements, axis) => elements * axis, 1) * 4)
        )
      }))
    );
    expect(tinyclipTensors.get('text.token_embedding')).toEqual([49_408, 512]);
    expect(plans[3].buffers.some(buffer => buffer.byteLength === 49_408 * 512 * 4)).toBe(true);
    const fetchCheckpoint = vi.fn().mockRejectedValue(new Error('unexpected fetch'));
    vi.stubGlobal('fetch', fetchCheckpoint);
    try {
      await expect(
        loadPhotoWeights(
          manifestFile(configuration),
          {
            maxBufferSize: 512 * 1024 ** 2,
            maxStorageBufferBindingSize: 64 * 1024 ** 2
          },
          {}
        )
      ).rejects.toThrow(/tinyclip\.buffers\[\d+\]\.maximumBindingBytes/);
      expect(fetchCheckpoint).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('makes zero checkpoint requests when individually admissible models exceed the chain budget', async () => {
    const configuration = checkpointManifest();
    const deviceLimit = 128 * 1024 ** 2;
    const limits = {maxBufferSize: deviceLimit, maxStorageBufferBindingSize: deviceLimit};
    const {plans} = planPhotoWeights(readPhotoManifest(configuration));
    const modelSizes = plans.map(model =>
      model.buffers.reduce((sum, buffer) => sum + buffer.byteLength, 0)
    );
    const packedBudget = modelSizes.reduce((sum, bytes) => sum + bytes, 0) - 4;
    expect(modelSizes.every(bytes => bytes < packedBudget)).toBe(true);
    expect(
      plans.flatMap(model => model.buffers).every(buffer => buffer.byteLength <= deviceLimit)
    ).toBe(true);

    const fetchCheckpoint = vi.fn().mockRejectedValue(new Error('unexpected fetch'));
    vi.stubGlobal('fetch', fetchCheckpoint);
    try {
      await expect(
        loadPhotoWeights(manifestFile(configuration), limits, {maximumResidentBytes: packedBudget})
      ).rejects.toThrow(
        `residentWeightBytes must be at most maximumResidentBytes (${packedBudget})`
      );
      expect(fetchCheckpoint).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('rejects unknown or understated MobileSAM groups with zero cold-cache fetches', async () => {
    const configuration = checkpointManifest();
    const [group, byteLength] = Object.entries(configuration.mobileSamPackedBytes).find(
      ([, bytes]) => bytes > 4
    )!;
    const deviceLimit = 128 * 1024 ** 2;
    const limits = {maxBufferSize: deviceLimit, maxStorageBufferBindingSize: deviceLimit};
    const fetchCheckpoint = vi.fn().mockRejectedValue(new Error('unexpected fetch'));
    vi.stubGlobal('fetch', fetchCheckpoint);
    vi.stubGlobal('caches', undefined);
    vi.stubGlobal('navigator', undefined);
    try {
      await expect(
        loadPhotoWeights(
          manifestFile({...configuration, mobileSamPackedBytes: {bogus: 4}}),
          limits,
          {}
        )
      ).rejects.toThrow('manifest.mobileSamPackedBytes must name exactly');
      const understated = {...configuration.mobileSamPackedBytes, [group]: byteLength - 4};
      await expect(
        loadPhotoWeights(
          manifestFile({...configuration, mobileSamPackedBytes: understated}),
          limits,
          {}
        )
      ).rejects.toThrow(
        `manifest.mobileSamPackedBytes.${group} must equal the packed model size (${byteLength} bytes)`
      );
      expect(fetchCheckpoint).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it.each([
    null,
    false
  ])('refuses a declared TinyCLIP checkpoint with configuration %s before fetch', async tinyclip => {
    const configuration = {
      ...checkpointManifest(['moge-2', 'rf-detr', 'mobile-sam', 'tinyclip']),
      tinyclip
    };
    const fetchCheckpoint = vi.fn().mockRejectedValue(new Error('unexpected fetch'));
    vi.stubGlobal('fetch', fetchCheckpoint);
    try {
      await expect(
        loadPhotoWeights(
          manifestFile(configuration),
          {
            maxBufferSize: 128 * 1024 ** 2,
            maxStorageBufferBindingSize: 128 * 1024 ** 2
          },
          {}
        )
      ).rejects.toThrow(/manifest\.tinyclip must be a model configuration object/);
      expect(fetchCheckpoint).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('keeps abort during local manifest identity verification ahead of all checkpoint requests', async () => {
    const controller = new AbortController();
    const reason = new DOMException('Photo cancelled', 'AbortError');
    const digest = vi.spyOn(crypto.subtle, 'digest').mockImplementationOnce(async () => {
      controller.abort(reason);
      return new ArrayBuffer(32);
    });
    const fetchCheckpoint = vi.fn().mockRejectedValue(new Error('unexpected fetch'));
    vi.stubGlobal('fetch', fetchCheckpoint);
    try {
      await expect(
        loadPhotoWeights(
          manifestFile(checkpointManifest()),
          {
            maxBufferSize: 128 * 1024 ** 2,
            maxStorageBufferBindingSize: 128 * 1024 ** 2
          },
          {signal: controller.signal}
        )
      ).rejects.toBe(reason);
      expect(digest).toHaveBeenCalledOnce();
      expect(fetchCheckpoint).not.toHaveBeenCalled();
    } finally {
      digest.mockRestore();
      vi.unstubAllGlobals();
    }
  });

  it('rejects MobileSAM packed groups with a different name or size than the manifest plan', () => {
    const plan = {encoder: 8, decoder: 4};
    expect(() =>
      verifyMobileSAMPackedWeights(
        {
          encoder: new Float32Array(2),
          decoder: new Float32Array(1)
        },
        plan
      )
    ).not.toThrow();
    expect(() =>
      verifyMobileSAMPackedWeights(
        {
          encoder: new Float32Array(2),
          swapped: new Float32Array(1)
        },
        plan
      )
    ).toThrow(/mobile-sam packed group names must match/);
    expect(() =>
      verifyMobileSAMPackedWeights(
        {
          encoder: new Float32Array(1),
          decoder: new Float32Array(2)
        },
        plan
      )
    ).toThrow(/mobile-sam packed group encoder\.byteLength must equal 8/);
    expect(() =>
      verifyMobileSAMPackedWeights(
        {
          encoder: new Float32Array(2),
          decoder: new Float32Array(4)
        },
        {encoder: 8, constructor: 4}
      )
    ).toThrow(/mobile-sam packed group names must match/);
  });

  it('verifies the downloaded tensor shape even when the resulting buffer byte count would match', () => {
    const plan = new Map<string, readonly number[]>([['text.token_embedding', [8, 4]]]);
    const tensor = {dtype: 'F16' as const, shape: [8, 4], data: new DataView(new ArrayBuffer(64))};
    expect(() =>
      verifyTinyCLIPLayout(
        {tensors: new Map([['text.token_embedding', tensor]]), metadata: {}},
        plan
      )
    ).not.toThrow();
    expect(() =>
      verifyTinyCLIPLayout(
        {
          tensors: new Map([['text.token_embedding', {...tensor, shape: [4, 8]}]]),
          metadata: {}
        },
        plan
      )
    ).toThrow(/text\.token_embedding\.shape/);
  });

  it('reads stride, bit-cast fields and partial rows from the published box layout', () => {
    const words = new Uint32Array(BOX_LAYOUT.strideWords * 2);
    const floats = new Float32Array(words.buffer);
    words[BOX_LAYOUT.status] = BOX_STATUS.degenerate;
    const start = BOX_LAYOUT.strideWords;
    floats.set([0.25, 0.5, 3], start + BOX_LAYOUT.center);
    floats.set([2, 4, 6], start + BOX_LAYOUT.size);
    floats.set([0, -1, 0], start + BOX_LAYOUT.up);
    floats[start + BOX_LAYOUT.yaw] = Math.PI / 2;
    floats[start + BOX_LAYOUT.confidence] = 0.75;
    words[start + BOX_LAYOUT.classId] = 12;
    words[start + BOX_LAYOUT.objectId] = 7;
    words[start + BOX_LAYOUT.status] = BOX_STATUS.partial;
    words[start + BOX_LAYOUT.supportPixelCount] = 41;

    const boxes = readSceneBoxes(words);
    expect(boxes).toEqual([
      {
        center: [0.25, 0.5, 3],
        size: [2, 4, 6],
        up: [0, -1, 0],
        yaw: Math.fround(Math.PI / 2),
        confidence: 0.75,
        classId: 12,
        objectId: 7,
        partial: true,
        supportPixelCount: 41
      }
    ]);
    const [heading, up, across] = getBoxAxes(boxes[0]);
    expect(heading[0]).toBeCloseTo(0, 6);
    expect(heading[2]).toBeCloseTo(1, 6);
    expect(up).toEqual([0, -1, 0]);
    expect(across[0]).toBeCloseTo(-1, 6);
  });

  it('requires core photo checkpoints and an explicit TinyCLIP configuration', () => {
    const models = [{id: 'moge-2'}, {id: 'rf-detr'}, {id: 'mobile-sam'}];
    expect(() => readPhotoManifest(null)).toThrow(
      /^ask-the-scene-photo manifest must be a JSON object/
    );
    expect(() => readPhotoManifest({})).toThrow(
      /^ask-the-scene-photo manifest.models must be an array/
    );
    expect(() =>
      readPhotoManifest({version: 'fixture', models: [{id: 'moge-2'}, {id: 'rf-detr'}]})
    ).toThrow(/^ask-the-scene-photo manifest.models must include mobile-sam/);
    expect(() =>
      readPhotoManifest({version: 'fixture', models: [...models, {id: 'tinyclip'}]})
    ).toThrow(/^ask-the-scene-photo manifest.tinyclip must be supplied/);
    expect(() =>
      readPhotoManifest({version: 'fixture', models, classNames: ['Chair', 'Chair']})
    ).toThrow(/^ask-the-scene-photo manifest.classNames must contain distinct/);
  });
});
