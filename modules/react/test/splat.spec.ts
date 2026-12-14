// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {getSplatSliceCamera} from '@luma-contributors/analysis/splat-analysis';
import {expect, it, vi} from 'vitest';
import {createSplatRasterSession, splatRasterPipeline} from '../src/splat';

function createScene(device: Device) {
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const positions = device.createBuffer({usage, data: Float32Array.of(0.5, 0.5, 1, 0.5, 0.5, 1)});
  const scales = device.createBuffer({usage, data: new Float32Array(6).fill(1)});
  const rotations = device.createBuffer({usage, data: Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0)});
  const opacities = device.createBuffer({usage, data: Float32Array.of(0.25, 0.5)});
  return {
    scene: {rowCount: 2, positions, scales, rotations, opacities},
    destroy: () => [positions, scales, rotations, opacities].forEach(buffer => buffer.destroy())
  };
}

async function readPixel(buffer: Buffer) {
  const bytes = await buffer.readAsync(0, 4);
  return new DataView(bytes.buffer, bytes.byteOffset, 4).getFloat32(0, true);
}

const sliceAt = (elevation: number) =>
  getSplatSliceCamera({
    origin: [0, 0, elevation],
    columnDirection: [1, 0, 0],
    rowDirection: [0, 1, 0],
    pixelSize: 1
  });

it('renders a splat section, reuses the tiled frame on threshold edits and keeps retained pixels live', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Splat rasters require WebGPU');
  const {scene, destroy} = createScene(device);
  const session = await createSplatRasterSession(device, {
    rowCount: scene.rowCount,
    width: 1,
    height: 1,
    cameraKind: 'slice'
  });
  const input = {scene, camera: sliceAt(1)};
  const inputReads = vi.spyOn(scene.positions, 'readAsync');
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    expect(splatRasterPipeline.inputKey?.(input)).toEqual(
      splatRasterPipeline.inputKey?.({...input, camera: sliceAt(1)})
    );
    const first = session.run(input);
    expect(await readPixel(first.opacity)).toBeCloseTo(0.625, 5);
    expect(await readPixel(first.density)).toBeCloseTo(0.75, 5);
    expect(first.isCurrent()).toBe(true);
    allocate.mockImplementationOnce(() => {
      throw new Error('Status staging unavailable');
    });
    await expect(first.readStatus()).rejects.toThrow('Status staging unavailable');
    const [status, duplicate] = await Promise.all([first.readStatus(), first.readStatus()]);
    expect(status).toBe(duplicate);
    expect(Object.isFrozen(status)).toBe(true);
    expect(status).toEqual({
      writtenPairs: 2,
      requiredPairs: 2,
      pairOverflow: false,
      precisionCullCount: 0,
      invalidCount: 0,
      candidateOverflow: false
    });
    const pending = first.readStatus();
    const filtered = session.run({...input, minimumAlpha: 0.4});
    await expect(pending).rejects.toThrow('no longer current');
    expect(first.isCurrent()).toBe(false);
    expect(filtered.opacity).toBe(first.opacity);
    expect(filtered.frameRevision).toBe(first.frameRevision);
    expect(await readPixel(filtered.opacity)).toBeCloseTo(0.5, 5);
    await expect(first.readStatus()).rejects.toThrow('no longer current');
    const moved = session.run({scene, camera: sliceAt(2)});
    expect(moved.frameRevision).toBe(2);
    expect(await readPixel(moved.density)).toBeCloseTo(0.75 * Math.exp(-0.5), 5);
    scene.opacities.write(Float32Array.of(0.5, 0.5));
    const edited = session.run({scene, camera: sliceAt(2), minimumOpacity: 0, revision: 1});
    expect(edited.frameRevision).toBe(3);
    expect(await readPixel(edited.density)).toBeCloseTo(Math.exp(-0.5), 5);
    expect(inputReads).not.toHaveBeenCalled();
    expect(() => session.run({...input, scene: {...scene, opacities: edited.density}})).toThrow(
      'non-aliasing'
    );
    const release = edited.retain();
    session.destroy();
    expect(edited.isCurrent()).toBe(false);
    expect(edited.density.destroyed).toBe(false);
    expect(edited.status.candidateOverflow.destroyed).toBe(false);
    const opacityDestroy = edited.opacity.destroy.bind(edited.opacity);
    vi.spyOn(edited.opacity, 'destroy').mockImplementationOnce(() => {
      opacityDestroy();
      throw new Error('Opacity cleanup failed');
    });
    expect(release).toThrow(AggregateError);
    expect(release).not.toThrow();
    expect(edited.density.destroyed).toBe(true);
    expect(edited.status.candidateOverflow.destroyed).toBe(true);
    expect(edited.retain).toThrow('resources have been released');
    expect(scene.opacities.destroyed).toBe(false);
  } finally {
    allocate.mockRestore();
    inputReads.mockRestore();
    session.destroy();
    destroy();
  }
}, 60000);

it('restores the original camera after a synchronous projection parameter write failure', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Splat rasters require WebGPU');
  const {scene, destroy} = createScene(device);
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const session = await createSplatRasterSession(device, {
      rowCount: scene.rowCount,
      width: 1,
      height: 1,
      cameraKind: 'slice'
    });
    try {
      const projectionControls = allocate.mock.results.find(
        ({value}) => value?.id === 'splat-raster-projection'
      )?.value;
      if (!projectionControls) throw new Error('Expected a splat projection parameter buffer');
      const input = {scene, camera: sliceAt(1), supportSigma: 3};
      expect(await readPixel(session.run(input).density)).toBeCloseTo(0.75, 5);
      const write = vi.spyOn(projectionControls, 'write').mockImplementationOnce(() => {
        throw new Error('Projection write failed');
      });
      try {
        expect(() => session.run({...input, camera: sliceAt(2), supportSigma: 2})).toThrow(
          'Projection write failed'
        );
        expect(await readPixel(session.run(input).density)).toBeCloseTo(0.75, 5);
      } finally {
        write.mockRestore();
      }
    } finally {
      session.destroy();
    }
  } finally {
    allocate.mockRestore();
    destroy();
  }
}, 60000);

it('restores the original opacity after a threshold upload writes and then throws', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Splat rasters require WebGPU');
  const {scene, destroy} = createScene(device);
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const session = await createSplatRasterSession(device, {
      rowCount: scene.rowCount,
      width: 1,
      height: 1,
      cameraKind: 'slice'
    });
    try {
      const thresholdControls = allocate.mock.results.find(
        ({value}) => value?.id === 'splat-raster-thresholds'
      )?.value;
      if (!thresholdControls) throw new Error('Expected a splat threshold parameter buffer');
      const input = {scene, camera: sliceAt(1), minimumAlpha: 0.1};
      expect(await readPixel(session.run(input).opacity)).toBeCloseTo(0.625, 5);
      const upload = thresholdControls.write.bind(thresholdControls);
      const write = vi.spyOn(thresholdControls, 'write').mockImplementationOnce(values => {
        upload(values);
        throw new Error('Threshold write failed');
      });
      try {
        expect(() => session.run({...input, minimumAlpha: 0.4})).toThrow('Threshold write failed');
        expect(await readPixel(session.run(input).opacity)).toBeCloseTo(0.625, 5);
        expect(write).toHaveBeenCalledTimes(2);
      } finally {
        write.mockRestore();
      }
    } finally {
      session.destroy();
    }
  } finally {
    allocate.mockRestore();
    destroy();
  }
}, 60000);

it('encodes perspective coverage on a borrowed encoder and reports candidate truncation on demand', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Splat rasters require WebGPU');
  const {scene, destroy} = createScene(device);
  const session = await createSplatRasterSession(device, {
    rowCount: scene.rowCount,
    width: 1,
    height: 1,
    cameraKind: 'perspective',
    masked: true,
    pairCapacity: 1
  });
  const mask = device.createBuffer({
    usage: Buffer.STORAGE | Buffer.COPY_DST,
    data: Uint32Array.of(1, 1)
  });
  const camera = {
    kind: 'perspective',
    viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    principalPoint: [0, 0],
    focalLength: [1, 1],
    near: 0.01,
    far: 20
  } as const;
  const input = {camera, scene: {...scene, mask}};
  try {
    expect(() => session.run({scene, camera})).toThrow('scene shape');
    const encoder = device.createCommandEncoder();
    const clipped = session.encode(encoder, input);
    device.submit(encoder.finish());
    expect(await clipped.readStatus()).toMatchObject({
      writtenPairs: 1,
      requiredPairs: 2,
      pairOverflow: true,
      candidateOverflow: true
    });
    mask.write(Uint32Array.of(0, 1));
    const filtered = session.run({...input, revision: 1});
    expect(await filtered.readStatus()).toMatchObject({
      writtenPairs: 1,
      requiredPairs: 1,
      pairOverflow: false,
      candidateOverflow: false
    });
    expect(await readPixel(filtered.opacity)).toBeCloseTo(0.5, 5);
    expect(await readPixel(filtered.density)).toBeCloseTo(0.5, 5);
  } finally {
    mask.destroy();
    session.destroy();
    destroy();
  }
}, 60000);
