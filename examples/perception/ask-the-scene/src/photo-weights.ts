// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {JSONLoader, parse} from '@loaders.gl/core';
import {
  getNeuralSafetensorsFloat32,
  parseNeuralSafetensors,
  validateCapacity,
  validateRequirement,
  type NeuralSafetensors
} from '@luma-contributors/analysis/analysis-core';
import {
  getImageGeometryWeightLayout,
  getImageObjectDetectionWeightLayout,
  prepareMobileSAMWeights
} from '@luma-contributors/analysis/raster-analysis';
import {getMobileSAMPackedWeightByteLengths} from '../../../../modules/analysis/src/raster-analysis/segment-anything/index';
import {
  PerceptionWeightCache,
  preflightPerceptionWeights,
  type PerceptionModelWeightPlan,
  type PerceptionWeightLoadOptions,
  type PerceptionWeightManifest
} from '../../shared/weights/index';
import {getImageGeometryWeightBufferPlans} from '../../shared/weights/src/image-geometry-weight-plan';
import {getTinyCLIPPhotoLayout, isRecord, type TinyCLIPPhotoConfig} from './tinyclip-layout';

const PHOTO_ID = 'ask-the-scene-photo';
const MAXIMUM_WEIGHT_BYTES = 640 * 1024 ** 2;
const MAXIMUM_MANIFEST_BYTES = 6 * 1024 ** 2;
const REQUIRED_MODELS = ['moge-2', 'rf-detr', 'mobile-sam'] as const;
type RequiredModel = (typeof REQUIRED_MODELS)[number];

type PhotoManifest = PerceptionWeightManifest & {
  classNames?: readonly string[];
  mobileSamPackedBytes: Readonly<Record<string, number>>;
  tinyclip?: TinyCLIPPhotoConfig;
};

type PackedLayout = ReturnType<typeof getImageGeometryWeightLayout>;

export function readPhotoManifest(input: unknown): PhotoManifest {
  validateRequirement(PHOTO_ID, isRecord(input), 'manifest must be a JSON object');
  const models = input['models'];
  validateRequirement(PHOTO_ID, Array.isArray(models), 'manifest.models must be an array');
  const version = input['version'];
  // The shared cache validates the transport fields and checks for duplicate IDs.
  validateRequirement(PHOTO_ID, typeof version === 'string', 'manifest.version must be a string');
  for (const model of models) {
    validateRequirement(
      PHOTO_ID,
      isRecord(model) && [...REQUIRED_MODELS, 'tinyclip'].some(name => name === model['id']),
      'manifest.models IDs must be moge-2, rf-detr, mobile-sam, or tinyclip'
    );
  }
  // The cache snapshots and validates every model field before fetch.
  const tinyclip = input['tinyclip'];
  for (const id of REQUIRED_MODELS) {
    validateRequirement(
      PHOTO_ID,
      models.some(model => model.id === id),
      `manifest.models must include ${id}`
    );
  }
  validateRequirement(
    PHOTO_ID,
    models.some(model => model.id === 'tinyclip') === (tinyclip !== undefined),
    'manifest.tinyclip must be supplied exactly when the tinyclip model is present'
  );
  validateRequirement(
    PHOTO_ID,
    tinyclip === undefined || isRecord(tinyclip),
    'manifest.tinyclip must be a model configuration object'
  );
  const names = input['classNames'];
  let classNames: string[] | undefined;
  if (names !== undefined) {
    validateRequirement(
      PHOTO_ID,
      Array.isArray(names),
      'manifest.classNames must be an array of detector label names'
    );
    validateCapacity(PHOTO_ID, 'manifest.classNames.length', names.length, 1, 256);
    validateRequirement(
      PHOTO_ID,
      names.every(name => typeof name === 'string' && name.trim().length > 0) &&
        new Set(names).size === names.length,
      'manifest.classNames must contain distinct nonempty names in RF-DETR class order'
    );
    classNames = names;
  }
  // The shape planner validates the TinyCLIP configuration before any checkpoint is loaded.
  const metadata = input['mobileSamPackedBytes'];
  validateRequirement(
    PHOTO_ID,
    isRecord(metadata) && Object.keys(metadata).length > 0,
    'manifest.mobileSamPackedBytes must name the packed MobileSAM groups and their byte lengths'
  );
  const mobileSamPackedBytes: Record<string, number> = Object.create(null);
  for (const [group, length] of Object.entries(metadata)) {
    validateRequirement(
      PHOTO_ID,
      group.length > 0 &&
        typeof length === 'number' &&
        Number.isInteger(length) &&
        length >= 4 &&
        length <= MAXIMUM_WEIGHT_BYTES &&
        length % 4 === 0,
      `manifest.mobileSamPackedBytes.${group} must be a positive multiple of four bytes within 640 MiB`
    );
    mobileSamPackedBytes[group] = length;
  }
  return {
    version,
    models,
    classNames,
    mobileSamPackedBytes,
    tinyclip: tinyclip as PhotoManifest['tinyclip']
  };
}

export async function sha256Hex(bytes: BufferSource): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  validateRequirement(
    PHOTO_ID,
    subtle !== undefined,
    'crypto.subtle must be available to verify SHA-256'
  );
  const digest = await subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, '0')).join('');
}

export async function checkpointIdentity(manifest: PhotoManifest): Promise<string> {
  const checkpoints = manifest.models
    .map(model => [model.id, model.sha256.toLowerCase()])
    .sort(([left], [right]) => left.localeCompare(right));
  const configurationSha256 = await sha256Hex(
    new TextEncoder().encode(
      JSON.stringify(
        {
          classNames: manifest.classNames,
          mobileSamPackedBytes: manifest.mobileSamPackedBytes,
          tinyclip: manifest.tinyclip
        },
        (_name, value: unknown) =>
          isRecord(value)
            ? Object.fromEntries(
                Object.keys(value)
                  .sort()
                  .map(key => [key, value[key]])
              )
            : value
      )
    )
  );
  return JSON.stringify({
    version: manifest.version,
    checkpoints,
    configurationSha256
  });
}

export function getTensor(source: NeuralSafetensors, name: string, shape?: readonly number[]) {
  return getNeuralSafetensorsFloat32(checkTensorLayout(source, name, shape));
}

function checkTensorLayout(source: NeuralSafetensors, name: string, shape?: readonly number[]) {
  const tensor = source.tensors.get(name);
  validateRequirement(PHOTO_ID, tensor !== undefined, `weights must contain tensor ${name}`);
  if (shape) {
    validateRequirement(
      PHOTO_ID,
      shape.length === tensor.shape.length &&
        shape.every((dimension, axis) => dimension === tensor.shape[axis]),
      `weights tensor ${name}.shape must equal [${shape.join(', ')}]`
    );
  }
  const {dtype, data} = tensor;
  validateRequirement(
    PHOTO_ID,
    dtype === 'F32' || dtype === 'F16' || dtype === 'BF16',
    `weights tensor ${name}.dtype must be F32, F16 or BF16`
  );
  const elements = tensor.shape.reduce((length, dimension) => length * dimension, 1);
  validateRequirement(
    PHOTO_ID,
    data.byteLength === elements * (dtype === 'F32' ? 4 : 2),
    `weights tensor ${name}.byteLength must match its shape and dtype`
  );
  return tensor;
}

function packShards(source: NeuralSafetensors, layout: PackedLayout) {
  const shards = layout.bufferLengths.map(length => new Float32Array(length));
  for (const [name, {shape, buffer, offset}] of Object.entries(layout.tensors)) {
    shards[buffer].set(getTensor(source, name, shape), offset);
  }
  return shards;
}

function packMobileSAM(source: NeuralSafetensors) {
  const tensors: Record<string, {offset: number; shape: readonly number[]}> = Object.create(null);
  let elementCount = 0;
  // PyTorch counter tensors do not feed the model; the packer uses only floating-point tensors.
  const shouldPack = (dtype: string) => dtype === 'F32' || dtype === 'F16' || dtype === 'BF16';
  for (const [name, tensor] of source.tensors) {
    if (!shouldPack(tensor.dtype)) continue;
    tensors[name] = {offset: elementCount, shape: tensor.shape};
    elementCount += tensor.data.byteLength / (tensor.dtype === 'F32' ? 4 : 2);
  }
  validateCapacity(
    PHOTO_ID,
    'MobileSAM checkpoint float32 bytes',
    elementCount * 4,
    4,
    MAXIMUM_WEIGHT_BYTES
  );
  const values = new Float32Array(elementCount);
  for (const [name, tensor] of Object.entries(tensors)) {
    values.set(getTensor(source, name), tensor.offset);
  }
  return prepareMobileSAMWeights(values, {elementCount, tensors});
}

export function planPhotoWeights(manifest: PhotoManifest) {
  const mobileSamByteLengths = getMobileSAMPackedWeightByteLengths();
  const declaredGroups = Object.keys(manifest.mobileSamPackedBytes);
  validateRequirement(
    PHOTO_ID,
    declaredGroups.length === Object.keys(mobileSamByteLengths).length &&
      declaredGroups.every(name => Object.hasOwn(mobileSamByteLengths, name)),
    "manifest.mobileSamPackedBytes must name exactly the model's packed MobileSAM groups"
  );
  for (const [name, byteLength] of Object.entries(mobileSamByteLengths)) {
    validateRequirement(
      PHOTO_ID,
      manifest.mobileSamPackedBytes[name] === byteLength,
      `manifest.mobileSamPackedBytes.${name} must equal the packed model size (${byteLength} bytes)`
    );
  }
  const classNames =
    manifest.classNames ?? Array.from({length: 91}, (_, index) => `Class ${index}`);
  const mogeLayout = getImageGeometryWeightLayout();
  const detectorLayout = getImageObjectDetectionWeightLayout({classCount: classNames.length});
  const tinyclipLayout =
    manifest.tinyclip === undefined ? undefined : getTinyCLIPPhotoLayout(manifest.tinyclip);
  const tinyclipTensors = new Map<string, readonly number[]>();
  const rememberTensor = (name: string, shape: readonly number[]) => {
    tinyclipTensors.set(name, shape);
  };
  tinyclipLayout?.text(rememberTensor);
  tinyclipLayout?.vision(rememberTensor);
  const planFromLengths = (
    id: RequiredModel | 'tinyclip',
    lengths: Iterable<number>
  ): PerceptionModelWeightPlan => ({
    id,
    buffers: Array.from(lengths, length => ({byteLength: length * 4}))
  });
  const plans: PerceptionModelWeightPlan[] = [
    {id: 'moge-2', buffers: getImageGeometryWeightBufferPlans(mogeLayout)},
    planFromLengths('rf-detr', detectorLayout.bufferLengths),
    {
      id: 'mobile-sam',
      buffers: Object.values(mobileSamByteLengths).map(byteLength => ({byteLength}))
    }
  ];
  if (tinyclipLayout) {
    plans.push(
      planFromLengths(
        'tinyclip',
        Array.from(tinyclipTensors.values(), shape =>
          shape.reduce((length, dimension) => length * dimension, 1)
        )
      )
    );
  }
  return {
    classNames,
    mogeLayout,
    detectorLayout,
    mobileSamByteLengths,
    tinyclipLayout,
    tinyclipTensors,
    plans
  };
}

function verifyPackedLengths(
  id: RequiredModel,
  actual: Iterable<Float32Array | undefined>,
  expected: Iterable<number>
): void {
  const buffers = Array.from(actual);
  const lengths = Array.from(expected);
  validateRequirement(
    PHOTO_ID,
    buffers.length === lengths.length &&
      buffers.every((buffer, index) => buffer?.length === lengths[index]),
    `${id} packed buffer count and float32 lengths must match the preflight plan`
  );
}

export function verifyMobileSAMPackedWeights(
  groups: Readonly<Record<string, Float32Array>>,
  byteLengths: Readonly<Record<string, number>>
): void {
  const packedGroups = Object.entries(groups);
  validateRequirement(
    PHOTO_ID,
    packedGroups.length === Object.keys(byteLengths).length &&
      packedGroups.every(([name]) => Object.hasOwn(byteLengths, name)),
    'mobile-sam packed group names must match the preflight plan'
  );
  for (const [name, values] of packedGroups) {
    validateRequirement(
      PHOTO_ID,
      values instanceof Float32Array && values.byteLength === byteLengths[name],
      `mobile-sam packed group ${name}.byteLength must equal ${byteLengths[name]} from the preflight plan`
    );
  }
}

export function verifyTinyCLIPLayout(
  source: NeuralSafetensors,
  tensors: ReadonlyMap<string, readonly number[]>
): void {
  for (const [name, shape] of tensors) checkTensorLayout(source, name, shape);
}

export async function loadPhotoWeights(
  file: File,
  limits: Parameters<typeof preflightPerceptionWeights>[1],
  options: PerceptionWeightLoadOptions & {maximumResidentBytes?: number}
) {
  const {signal, onProgress, maximumResidentBytes = MAXIMUM_WEIGHT_BYTES} = options;
  signal?.throwIfAborted();
  validateCapacity(PHOTO_ID, 'manifest file bytes', file.size, 1, MAXIMUM_MANIFEST_BYTES);
  validateCapacity(PHOTO_ID, 'maximumResidentBytes', maximumResidentBytes, 0, MAXIMUM_WEIGHT_BYTES);
  const input = await parse(await file.arrayBuffer(), JSONLoader, {signal});
  signal?.throwIfAborted();
  const manifest = readPhotoManifest(input);
  const cache = new PerceptionWeightCache(manifest);
  const serializedBytes = manifest.models.reduce((sum, model) => sum + model.bytes, 0);
  validateCapacity(
    PHOTO_ID,
    'manifest total checkpoint bytes',
    serializedBytes,
    1,
    MAXIMUM_WEIGHT_BYTES
  );

  const {
    classNames,
    mogeLayout,
    detectorLayout,
    mobileSamByteLengths,
    tinyclipLayout,
    tinyclipTensors,
    plans
  } = planPhotoWeights(manifest);
  preflightPerceptionWeights(plans, limits, maximumResidentBytes);
  const identity = await checkpointIdentity(manifest);
  signal?.throwIfAborted();
  const loadModel = async <Weights>(
    model: RequiredModel | 'tinyclip',
    prepare: (checkpoint: NeuralSafetensors) => Weights
  ): Promise<Weights> => {
    const bytes = await cache.load(model, {signal, onProgress});
    signal?.throwIfAborted();
    return prepare(parseNeuralSafetensors(bytes));
  };
  const moge = await loadModel('moge-2', checkpoint => packShards(checkpoint, mogeLayout));
  verifyPackedLengths('moge-2', moge, mogeLayout.bufferLengths);
  const detector = await loadModel('rf-detr', checkpoint => packShards(checkpoint, detectorLayout));
  verifyPackedLengths('rf-detr', detector, detectorLayout.bufferLengths);
  const mobileSam = await loadModel('mobile-sam', packMobileSAM);
  verifyMobileSAMPackedWeights(mobileSam, mobileSamByteLengths);
  const tinyclip = tinyclipLayout
    ? await loadModel('tinyclip', weights => ({layout: tinyclipLayout, weights}))
    : undefined;
  if (tinyclip) verifyTinyCLIPLayout(tinyclip.weights, tinyclipTensors);
  signal?.throwIfAborted();
  return {
    moge,
    mogeLayout,
    detector,
    detectorLayout,
    mobileSam,
    tinyclip,
    classNames,
    identity
  };
}

export type PhotoWeights = Awaited<ReturnType<typeof loadPhotoWeights>>;
