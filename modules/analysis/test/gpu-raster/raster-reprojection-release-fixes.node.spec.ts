// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {compileProjectionProgram} from '@luma.gl/graph/gpu-project';
import {expect, it, vi} from 'vitest';
import {GPURasterReprojection} from '../../src/raster-analysis/gpu-raster-reprojection';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {getGPUResourceCounts, getGPUResourceLeaks} from '../../src/testing/gpu-resource-counts';

function createProjectedReprojection() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const grid = {
    width: 1,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0] as const,
    pixelInterpretation: 'area' as const
  };
  const contributor = new GPURasterReprojection({
    id: 'warp',
    sourceGrid: grid,
    destinationGrid: grid,
    inverseProjection: compileProjectionProgram(
      {precision: 'local-f32', operations: []},
      {inputFormat: 'float32x2'}
    ),
    input: {
      id: 'input',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: createTransientView(graph, 'input', 'float32', 1)
      }
    },
    output: {
      values: createTransientView(graph, 'output', 'float32', 1),
      validity: createTransientView(graph, 'validity', 'uint32', 1)
    }
  });
  return {device, graph, contributor};
}

function createDuplicateProjectionImport(destroyFailure?: Error) {
  const {device, graph, contributor} = createProjectedReprojection();
  const parameterId = 'warp-projection-parameters';
  createTransientView(graph, parameterId, 'uint32', 1);
  const createBuffer = device.createBuffer.bind(device);
  const watchDestroy = (buffer: ReturnType<typeof createBuffer>) => vi.spyOn(buffer, 'destroy');
  const releases: ReturnType<typeof watchDestroy>[] = [];
  const affineReleases: ReturnType<typeof watchDestroy>[] = [];
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if (buffer.id === parameterId) {
      const release = watchDestroy(buffer);
      if (destroyFailure && releases.length === 0) {
        release.mockImplementationOnce(() => {
          throw destroyFailure;
        });
      }
      releases.push(release);
    }
    if (buffer.id === 'warp-affine-parameters') affineReleases.push(watchDestroy(buffer));
    return buffer;
  });
  return {device, graph, contributor, parameterId, releases, affineReleases, allocations};
}

it('F3 releases each failed projection-parameter import immediately and exactly once', () => {
  const {device, graph, contributor, parameterId, releases, affineReleases, allocations} =
    createDuplicateProjectionImport();
  try {
    for (const attempt of [1, 2]) {
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        `resource id "${parameterId}" is already in use`
      );
      expect(releases).toHaveLength(attempt);
      expect(affineReleases).toHaveLength(attempt);
      for (const release of [...releases, ...affineReleases]) {
        expect(release).toHaveBeenCalledTimes(1);
      }
    }
    contributor.destroy();
    for (const release of [...releases, ...affineReleases])
      expect(release).toHaveBeenCalledTimes(1);
  } finally {
    contributor.destroy();
    allocations.mockRestore();
    device.destroy();
  }
});

it.each([
  'allocation',
  'import'
] as const)('retries registration after a one-time affine %s failure', stage => {
  const {device, graph, contributor} = createProjectedReprojection();
  const failure = new Error(`affine ${stage} failed`);
  const createBuffer = device.createBuffer.bind(device);
  const importBuffer = graph.importBuffer.bind(graph);
  const allocatedIds: string[] = [];
  const watchDestroy = (buffer: ReturnType<typeof createBuffer>) => vi.spyOn(buffer, 'destroy');
  const releases: ReturnType<typeof watchDestroy>[] = [];
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    allocatedIds.push(buffer.id);
    releases.push(watchDestroy(buffer));
    return buffer;
  });
  const imports = vi.spyOn(graph, 'importBuffer');
  if (stage === 'allocation') {
    allocations.mockImplementationOnce(props => {
      expect(props).toMatchObject({id: 'warp-affine-parameters'});
      throw failure;
    });
  } else {
    imports.mockImplementation((descriptor, buffer) => {
      if (descriptor.id === 'warp-affine-parameters') {
        imports.mockImplementation(importBuffer);
        throw failure;
      }
      return importBuffer(descriptor, buffer);
    });
  }
  try {
    expect(() => contributor.getCommandNodes(graph)).toThrow(failure);
    if (stage === 'allocation') {
      expect(imports).not.toHaveBeenCalled();
      contributor.destroy();
    }
    expect(() => graph.add(contributor)).not.toThrow();
    expect(allocatedIds.sort()).toEqual(['warp-affine-parameters', 'warp-projection-parameters']);
    expect(() => contributor.getCommandNodes(graph)).toThrow(/getCommandNodes can run once/);
    contributor.destroy();
    contributor.destroy();
    for (const release of releases) expect(release).toHaveBeenCalledTimes(1);
  } finally {
    contributor.destroy();
    imports.mockRestore();
    allocations.mockRestore();
    device.destroy();
  }
});

it.each([
  'warp-affine-parameters',
  'warp-projection-parameters',
  'warp-elevation-values'
])('retries graph.add after creation of the %s view fails', id => {
  const {device, graph, contributor} = createProjectedReprojection();
  const baseline = getGPUResourceCounts();
  const createDataView = graph.createDataView.bind(graph);
  const imports = vi.spyOn(graph, 'importBuffer');
  const transients = vi.spyOn(graph, 'createTransientBuffer');
  const failure = new Error('view creation failed');
  const viewAttempts = [] as string[];
  vi.spyOn(graph, 'createDataView').mockImplementation((buffer, props) => {
    viewAttempts.push(buffer.id);
    if (buffer.id === id && viewAttempts.filter(attempt => attempt === id).length === 1) {
      throw failure;
    }
    return createDataView(buffer, props);
  });
  try {
    expect(() => graph.add(contributor)).toThrow(failure);
    expect(() => graph.add(contributor)).not.toThrow();
    expect(viewAttempts.filter(attempt => attempt === id)).toHaveLength(2);
    expect(imports.mock.calls.map(([descriptor]) => descriptor.id)).toEqual([
      'warp-projection-parameters',
      'warp-affine-parameters'
    ]);
    expect(transients.mock.calls.map(([descriptor]) => descriptor.id)).toEqual([
      'warp-elevation-values',
      'warp-elevation-validity'
    ]);
    const releases = imports.mock.calls.map(([, buffer]) => vi.spyOn(buffer!, 'destroy'));
    expect(getGPUResourceLeaks(baseline).buffers).toBe(2);
    contributor.destroy();
    contributor.destroy();
    for (const release of releases) expect(release).toHaveBeenCalledTimes(1);
    expect(getGPUResourceLeaks(baseline)).toEqual({buffers: 0, textures: 0});
  } finally {
    contributor.destroy();
    device.destroy();
  }
});

// graph.add is not transactional: after nodes are returned, a scheduling failure leaves a partial
// graph, so the contributor refuses reuse and still releases everything it owns.
it.each(['warp-elevation', 'warp-sample'])('refuses reuse after scheduling %s fails', id => {
  const {device, graph, contributor} = createProjectedReprojection();
  const baseline = getGPUResourceCounts();
  const failure = new Error('adding compute pass failed');
  const addComputePass = graph.addComputePass.bind(graph);
  const imports = vi.spyOn(graph, 'importBuffer');
  let failed = false;
  vi.spyOn(graph, 'addComputePass').mockImplementation(pass => {
    if (pass.id === id && !failed) {
      failed = true;
      throw failure;
    }
    addComputePass(pass);
  });
  try {
    expect(() => graph.add(contributor)).toThrow(failure);
    expect(() => graph.add(contributor)).toThrow(/getCommandNodes can run once/);
    const releases = imports.mock.calls.map(([, buffer]) => vi.spyOn(buffer!, 'destroy'));
    contributor.destroy();
    contributor.destroy();
    for (const release of releases) expect(release).toHaveBeenCalledTimes(1);
    expect(getGPUResourceLeaks(baseline)).toEqual({buffers: 0, textures: 0});
  } finally {
    contributor.destroy();
    device.destroy();
  }
});

it('F5 preserves both errors and retries a pending projection-parameter release', () => {
  const destroyFailure = new Error('projection buffer destroy failed');
  const {device, graph, contributor, parameterId, releases, affineReleases, allocations} =
    createDuplicateProjectionImport(destroyFailure);
  const baseline = getGPUResourceCounts();
  const register = vi.fn(() => contributor.getCommandNodes(graph));
  const importMessage = `resource id "${parameterId}" is already in use`;
  try {
    expect(register).toThrow(AggregateError);
    const failure = register.mock.results[0].value as AggregateError;
    expect(failure.cause).toMatchObject({message: expect.stringContaining(importMessage)});
    expect(failure.errors).toEqual([failure.cause, destroyFailure]);
    expect(releases).toHaveLength(1);
    expect(releases[0]).toHaveBeenCalledTimes(1);
    expect(affineReleases).toHaveLength(1);
    expect(affineReleases[0]).toHaveBeenCalledTimes(1);
    expect(getGPUResourceCounts()).toEqual({...baseline, buffers: baseline.buffers + 1});

    expect(register).toThrow(/destroy\(\) before retrying/);
    expect(releases).toHaveLength(1);
    expect(releases[0]).toHaveBeenCalledTimes(1);

    contributor.destroy();
    contributor.destroy();
    expect(releases[0]).toHaveBeenCalledTimes(2);
    expect(affineReleases[0]).toHaveBeenCalledTimes(1);
    expect(getGPUResourceCounts()).toEqual(baseline);
    expect(register).toThrow(importMessage);
    expect(releases).toHaveLength(2);
    expect(releases[1]).toHaveBeenCalledTimes(1);
  } finally {
    contributor.destroy();
    allocations.mockRestore();
    device.destroy();
  }
});

it('F1 round 3: destroy() retries a failed affine upload whose cleanup was refused', () => {
  const {device, graph, contributor} = createProjectedReprojection();
  const baseline = getGPUResourceCounts();
  const failure = new Error('affine upload refused');
  const createBuffer = device.createBuffer.bind(device);
  let affineDestroy: ReturnType<typeof vi.spyOn> | undefined;
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementationOnce(props => {
    const buffer = createBuffer(props);
    expect(buffer.id).toBe('warp-affine-parameters');
    vi.spyOn(buffer, 'write').mockImplementation(() => {
      throw failure;
    });
    const realDestroy = buffer.destroy.bind(buffer);
    affineDestroy = vi
      .spyOn(buffer, 'destroy')
      .mockImplementationOnce(() => {
        throw new Error('cleanup refused');
      })
      .mockImplementation(realDestroy);
    return buffer;
  });
  try {
    expect(() => contributor.getCommandNodes(graph)).toThrow(failure);
    expect(getGPUResourceLeaks(baseline).buffers).toBe(1);
    contributor.destroy();
    expect(affineDestroy).toHaveBeenCalledTimes(2);
    expect(getGPUResourceLeaks(baseline)).toEqual({buffers: 0, textures: 0});
  } finally {
    allocations.mockRestore();
    contributor.destroy();
    device.destroy();
  }
});

it('reports pending affine cleanup and frees the buffer on a second destroy()', () => {
  const {device, graph, contributor} = createProjectedReprojection();
  const baseline = getGPUResourceCounts();
  const failure = new Error('affine upload refused');
  const retryFailure = new Error('cleanup refused again');
  const createBuffer = device.createBuffer.bind(device);
  let affineDestroy: ReturnType<typeof vi.spyOn> | undefined;
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    vi.spyOn(buffer, 'write').mockImplementation(() => {
      throw failure;
    });
    const realDestroy = buffer.destroy.bind(buffer);
    affineDestroy = vi
      .spyOn(buffer, 'destroy')
      .mockImplementationOnce(() => {
        throw new Error('cleanup refused');
      })
      .mockImplementationOnce(() => {
        throw retryFailure;
      })
      .mockImplementation(realDestroy);
    return buffer;
  });
  try {
    expect(() => graph.add(contributor)).toThrow(failure);
    expect(() => graph.add(contributor)).toThrow(/destroy\(\) before retrying/);
    expect(allocations).toHaveBeenCalledTimes(1);
    expect(getGPUResourceCounts()).toEqual({...baseline, buffers: baseline.buffers + 1});
    const destroy = vi.fn(() => contributor.destroy());
    expect(destroy).toThrow('warp parameter buffer cleanup is pending for 1 buffer');
    expect(destroy.mock.results[0].value).toMatchObject({errors: [retryFailure]});
    expect(affineDestroy).toHaveBeenCalledTimes(2);
    expect(getGPUResourceLeaks(baseline).buffers).toBe(1);
    expect(() => contributor.getCommandNodes(graph)).toThrow(/destroy\(\) before retrying/);
    contributor.destroy();
    expect(affineDestroy).toHaveBeenCalledTimes(3);
    expect(getGPUResourceLeaks(baseline)).toEqual({buffers: 0, textures: 0});
  } finally {
    allocations.mockRestore();
    contributor.destroy();
    device.destroy();
  }
});

it.each([
  'initial cleanup',
  'retry'
] as const)('retains the terminal affine cleanup error raised by a backend hook during %s', stage => {
  const {device, graph, contributor} = createProjectedReprojection();
  const uploadFailure = new Error('affine write failed');
  const backendFailure = new Error('affine backend destruction failed');
  const createBuffer = device.createBuffer.bind(device);
  const releaseHandle = vi.fn(() => {
    throw backendFailure;
  });
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementationOnce(props => {
    const buffer = createBuffer(props);
    vi.spyOn(buffer, 'write').mockImplementation(() => {
      throw uploadFailure;
    });
    // Let luma.gl run Resource.destroy(), including its transition to the destroyed state.
    vi.spyOn(buffer as unknown as {destroyHandle(): void}, 'destroyHandle').mockImplementation(
      releaseHandle
    );
    if (stage === 'retry') {
      vi.spyOn(buffer, 'destroy').mockImplementationOnce(() => {
        throw new Error('affine cleanup initially refused');
      });
    }
    return buffer;
  });
  try {
    const register = vi.fn(() => graph.add(contributor));
    expect(register).toThrow(uploadFailure);
    expect(register.mock.results[0].value).toBe(uploadFailure);
    const buffer = allocations.mock.results[0].value;
    expect(buffer.destroyed).toBe(stage === 'initial cleanup');
    const destroy = vi.fn(() => contributor.destroy());
    for (const attempt of [0, 1]) {
      expect(destroy).toThrow(
        'warp parameter buffer cleanup failed permanently (1 terminal, 0 live pending)'
      );
      const failure = destroy.mock.results[attempt].value as AggregateError;
      const [resourceFailure] = failure.errors as AggregateError[];
      expect(resourceFailure.errors[0]).toBe(backendFailure);
    }
    expect(buffer.destroyed).toBe(true);
    expect(releaseHandle).toHaveBeenCalledTimes(1);
    expect(register).toThrow('warp parameter buffer cleanup failed permanently');
    expect(allocations).toHaveBeenCalledTimes(1);
  } finally {
    allocations.mockRestore();
    device.destroy();
  }
});

it('counts a pending owned affine buffer and a queued projection buffer together', () => {
  const {device, graph, contributor} = createProjectedReprojection();
  const baseline = getGPUResourceCounts();
  const uploadFailure = new Error('projection write failed');
  const affineFailure = new Error('affine cleanup refused');
  const projectionFailure = new Error('projection cleanup refused');
  const createBuffer = device.createBuffer.bind(device);
  let projectionCleanupAttempts = 0;
  let allowCleanup = false;
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    const isProjection = buffer.id === 'warp-projection-parameters';
    if (isProjection) {
      vi.spyOn(buffer, 'write').mockImplementation(() => {
        throw uploadFailure;
      });
    }
    const destroy = buffer.destroy.bind(buffer);
    vi.spyOn(buffer, 'destroy').mockImplementation(() => {
      if (isProjection) projectionCleanupAttempts++;
      if (!allowCleanup) throw isProjection ? projectionFailure : affineFailure;
      destroy();
    });
    return buffer;
  });
  try {
    const register = vi.fn(() => graph.add(contributor));
    expect(register).toThrow('warp projection parameter allocation and cleanup failed');
    const failure = register.mock.results[0].value as AggregateError;
    expect(failure.cause).toBe(uploadFailure);
    const cleanupFailure = failure.errors[1] as AggregateError;
    expect(cleanupFailure.message).toContain('cleanup is pending for 2 buffer');
    expect(cleanupFailure.errors).toEqual([affineFailure, projectionFailure]);
    // The upload rollback tries once, and the contributor's cleanup sweeps the queue once.
    expect(projectionCleanupAttempts).toBe(2);
    expect(getGPUResourceCounts()).toEqual({...baseline, buffers: baseline.buffers + 2});
    expect(register).toThrow(/destroy\(\) before retrying/);
    expect(allocations).toHaveBeenCalledTimes(2);
    allowCleanup = true;
    contributor.destroy();
    expect(projectionCleanupAttempts).toBe(3);
    expect(getGPUResourceCounts()).toEqual(baseline);
  } finally {
    allowCleanup = true;
    allocations.mockRestore();
    try {
      contributor.destroy();
    } finally {
      device.destroy();
    }
  }
});
