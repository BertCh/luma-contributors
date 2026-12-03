// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPURasterEndmemberDiscovery,
  GPURasterSpectralISRA,
  GPURasterSpectralNMF,
  getGPUSpectralUnmixingParameterValues
} from '../../../src/raster-analysis/remote-sensing/spectral-unmixing/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {createRemoteSensingHarness} from './remote-sensing-test-utils';
import {
  computeISRAIteration,
  computeNMFSweep,
  DISCOVERY_MASK,
  DISCOVERY_SPECTRA,
  findMaximumTriangle,
  NMF_MASK,
  NMF_SPECTRA
} from './spectral-factorization-oracle';

function createPorts(graph: GPUCommandGraph) {
  let next = 0;
  const float = (length: number) =>
    createTransientView(graph, `float-${next++}`, 'float32', length);
  const integer = (length: number) =>
    createTransientView(graph, `uint-${next++}`, 'uint32', length);
  const status = () => ({
    iterationCount: integer(1),
    converged: integer(1),
    iterationLimitReached: integer(1),
    invalidCount: integer(1)
  });
  const common = {
    cellCount: 4,
    bandCount: 3,
    endmemberCount: 2,
    maximumIterations: 2,
    values: float(12),
    parameters: integer(2),
    mask: integer(12)
  };
  return {
    float,
    integer,
    discovery: {
      ...common,
      output: {
        endmembers: float(6),
        sourceCellRows: integer(2),
        validity: integer(1),
        status: {...status(), approximation: integer(1)}
      }
    },
    isra: {
      ...common,
      endmembers: float(6),
      output: {
        abundances: float(8),
        residual: float(4),
        validity: integer(4),
        iterationCount: integer(4),
        converged: integer(4),
        iterationLimitReached: integer(4)
      }
    },
    nmf: {
      ...common,
      output: {
        abundances: float(8),
        endmembers: float(6),
        residual: float(1),
        validity: integer(4),
        status: status()
      }
    }
  };
}

it('packs a lossless uint32 seed and float32 tolerance, and refuses invalid settings', () => {
  const packed = getGPUSpectralUnmixingParameterValues({seed: 0xfffffffe, tolerance: 0.125});
  expect(Array.from(packed)).toEqual([0xfffffffe, 0x3e000000]);
  expect(getGPUSpectralUnmixingParameterValues()[0]).toBe(0);
  for (const seed of [-1, 2 ** 32, 1.25]) {
    expect(() => getGPUSpectralUnmixingParameterValues({seed})).toThrow(
      'spectral-unmixing-parameters seed must be an integer in [0, 4294967295]'
    );
  }
  for (const tolerance of [0, 1e-10, 1.25, Number.NaN, Infinity]) {
    expect(() => getGPUSpectralUnmixingParameterValues({tolerance})).toThrow(
      'spectral-unmixing-parameters tolerance must be a finite number in [1e-7, 1]'
    );
  }
});

it('refuses incompatible dimensions and budgets at construction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const {discovery, isra, nmf} = createPorts(graph);
    for (const [override, message] of [
      [{cellCount: 129}, 'cellCount must be an integer in [2, 128]'],
      [{bandCount: 33}, 'bandCount must be an integer in [1, 32]'],
      [{endmemberCount: 1}, 'endmemberCount must be an integer in [2, 4]'],
      [{cellCount: 2, endmemberCount: 3}, 'endmemberCount must be at most cellCount'],
      [{bandCount: 1, endmemberCount: 3}, 'endmemberCount must be at most bandCount + 1'],
      [{maximumIterations: 33}, 'maximumIterations must be an integer in [0, 32]']
    ] as const) {
      expect(() => new GPURasterEndmemberDiscovery({...discovery, ...override})).toThrow(
        `raster-endmember-discovery ${message}`
      );
    }
    for (const [override, message] of [
      [{cellCount: 0}, 'cellCount must be an integer in [1, 1073741823]'],
      [{bandCount: 257}, 'bandCount must be an integer in [1, 256]'],
      [{endmemberCount: 9}, 'endmemberCount must be an integer in [1, 8]'],
      [{bandCount: 1}, 'bandCount must be at least endmemberCount'],
      [{cellCount: 17_000_000, bandCount: 256}, 'cellCount times bandCount must be an integer'],
      [{maximumIterations: 513}, 'maximumIterations must be an integer in [0, 512]']
    ] as const) {
      expect(() => new GPURasterSpectralISRA({...isra, ...override})).toThrow(
        `raster-spectral-isra ${message}`
      );
    }
    for (const [override, message] of [
      [{cellCount: 129}, 'cellCount must be an integer in [1, 128]'],
      [{bandCount: 0}, 'bandCount must be an integer in [1, 32]'],
      [{endmemberCount: 9}, 'endmemberCount must be an integer in [1, 8]'],
      [{cellCount: 1}, 'endmemberCount must be at most cellCount'],
      [{bandCount: 1}, 'endmemberCount must be at most bandCount'],
      [{maximumIterations: -1}, 'maximumIterations must be an integer in [0, 128]']
    ] as const) {
      expect(() => new GPURasterSpectralNMF({...nmf, ...override})).toThrow(
        `raster-spectral-nmf ${message}`
      );
    }
  } finally {
    device.destroy();
  }
});

it('checks named packed inputs and every result prefix, scalar, and alias before declaring work', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const {float, integer, discovery, isra, nmf} = createPorts(graph);
    const discoveryId = 'raster-endmember-discovery';
    const israId = 'raster-spectral-isra';
    const nmfId = 'raster-spectral-nmf';
    expect(() => new GPURasterEndmemberDiscovery({...discovery, values: float(11)})).toThrow(
      `${discoveryId} values must hold at least 12 entries`
    );
    expect(
      () =>
        new GPURasterEndmemberDiscovery({
          ...discovery,
          values: integer(12) as unknown as typeof discovery.values
        })
    ).toThrow(`${discoveryId} values must have format float32`);
    expect(() => new GPURasterEndmemberDiscovery({...discovery, mask: integer(11)})).toThrow(
      `${discoveryId} mask must hold at least 12 entries`
    );
    expect(() => new GPURasterEndmemberDiscovery({...discovery, parameters: integer(1)})).toThrow(
      `${discoveryId} parameters must hold at least 2 entries`
    );
    expect(() => new GPURasterSpectralISRA({...isra, endmembers: float(5)})).toThrow(
      `${israId} endmembers must hold at least 6 entries`
    );
    expect(
      () =>
        new GPURasterSpectralISRA({
          ...isra,
          output: {...isra.output, abundances: isra.values}
        })
    ).toThrow(/raster-spectral-isra .*logical byte ranges must not overlap/);
    expect(
      () =>
        new GPURasterSpectralNMF({
          ...nmf,
          output: {
            ...nmf.output,
            status: {...nmf.output.status, complete: integer(1)}
          } as typeof nmf.output
        })
    ).toThrow(`${nmfId} output.status.complete has no writer`);
    for (const name of Object.keys(nmf.output.status) as (keyof typeof nmf.output.status)[]) {
      expect(
        () =>
          new GPURasterSpectralNMF({
            ...nmf,
            output: {...nmf.output, status: {...nmf.output.status, [name]: integer(2)}}
          })
      ).toThrow(`${nmfId} output.status.${name} must have 1 rows`);
    }
    expect(
      () =>
        new GPURasterEndmemberDiscovery({
          ...discovery,
          output: {
            ...discovery.output,
            status: {...discovery.output.status, approximation: integer(2)}
          }
        })
    ).toThrow(`${discoveryId} output.status.approximation must have 1 rows`);
    for (const [name, view, limit] of [
      ['endmembers', float(5), 'must hold at least 6 entries'],
      ['sourceCellRows', integer(1), 'must hold at least 2 entries'],
      ['validity', integer(2), 'must have 1 rows']
    ] as const) {
      expect(
        () =>
          new GPURasterEndmemberDiscovery({
            ...discovery,
            output: {...discovery.output, [name]: view}
          })
      ).toThrow(`${discoveryId} output.${name} ${limit}`);
    }
    for (const [name, view, limit] of [
      ['abundances', float(7), 8],
      ['residual', float(3), 4],
      ['validity', integer(3), 4],
      ['iterationCount', integer(3), 4],
      ['converged', integer(3), 4],
      ['iterationLimitReached', integer(3), 4]
    ] as const) {
      expect(
        () =>
          new GPURasterSpectralISRA({
            ...isra,
            output: {...isra.output, [name]: view}
          })
      ).toThrow(`${israId} output.${name} must hold at least ${limit} entries`);
    }
    for (const [name, view, limit] of [
      ['abundances', float(7), 'must hold at least 8 entries'],
      ['endmembers', float(5), 'must hold at least 6 entries'],
      ['residual', float(2), 'must have 1 rows'],
      ['validity', integer(3), 'must hold at least 4 entries']
    ] as const) {
      expect(
        () =>
          new GPURasterSpectralNMF({
            ...nmf,
            output: {...nmf.output, [name]: view}
          })
      ).toThrow(`${nmfId} output.${name} ${limit}`);
    }
  } finally {
    device.destroy();
  }
});

it('snapshots the shape and output maps and emits bounded, parseable kernels', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const {discovery, isra, nmf, integer} = createPorts(graph);
    const discoveryOperator = new GPURasterEndmemberDiscovery(discovery);
    const israOperator = new GPURasterSpectralISRA(isra);
    const nmfOperator = new GPURasterSpectralNMF(nmf);
    const originalInvalidCount = nmf.output.status.invalidCount;
    nmf.output.status.invalidCount = integer(2);
    nmf.cellCount = 129;
    discovery.maximumIterations = 0;
    isra.bandCount = 9;
    expect(nmfOperator.props.output.status.invalidCount).toBe(originalInvalidCount);
    expect(discoveryOperator.maximumIterations).toBe(2);

    const discoveryNodes = discoveryOperator.getCommandNodes(graph);
    const israNodes = israOperator.getCommandNodes(graph);
    const nmfNodes = nmfOperator.getCommandNodes(graph);
    expect(discoveryNodes).toHaveLength(discoveryOperator.estimatedCommandNodeCount);
    expect(nmfNodes).toHaveLength(nmfOperator.estimatedCommandNodeCount);
    for (const nodes of [discoveryNodes, nmfNodes]) {
      expect(nodes).toHaveLength(7);
      expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(2);
    }
    const discoverySource = [...getParsedKernelSources(discoveryNodes).values()].join('\n');
    const israSource = [...getParsedKernelSources(israNodes).values()].join('\n');
    const nmfSource = [...getParsedKernelSources(nmfNodes).values()].join('\n');
    expect(discoverySource).toContain('getDenseCholeskyLogDeterminant_1');
    expect(israSource).toContain('const BAND_COUNT: u32 = 3u');
    expect(israSource).toContain('abundance = candidate');
    expect(nmfSource).toContain('const CELL_COUNT: u32 = 4u');
    expect(nmfSource).toContain('philox4x32');
  } finally {
    device.destroy();
  }
});

it.each([0, 2])('adds discovery and NMF with a budget of %i', maximumIterations => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const {discovery, nmf} = createPorts(graph);
    expect(() =>
      graph.add(new GPURasterEndmemberDiscovery({...discovery, maximumIterations}))
    ).not.toThrow();
    expect(() => graph.add(new GPURasterSpectralNMF({...nmf, maximumIterations}))).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('accepts disjoint ISRA outputs on a shared imported buffer across dispatches', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const buffer = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  try {
    const {isra} = createPorts(graph);
    const handle = graph.importBuffer(
      {id: 'shared-isra-output', byteLength: 512, usage: buffer.usage},
      buffer
    );
    const residual = graph.createDataView(handle, {format: 'float32', length: 1, byteOffset: 0});
    const validity = graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 256});
    expect(() =>
      graph.add(
        new GPURasterSpectralISRA({
          ...isra,
          cellCount: 1,
          output: {...isra.output, residual, validity}
        })
      )
    ).not.toThrow();

    const overlapping = graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 0});
    expect(
      () =>
        new GPURasterSpectralISRA({
          ...isra,
          cellCount: 1,
          output: {...isra.output, residual, validity: overlapping}
        })
    ).toThrow(/raster-spectral-isra .*logical byte ranges must not overlap/);

    const sharedInput = graph.createDataView(handle, {
      format: 'float32',
      length: 3,
      byteOffset: 256
    });
    expect(
      () =>
        new GPURasterSpectralISRA({
          ...isra,
          cellCount: 1,
          values: sharedInput,
          output: {...isra.output, residual}
        })
    ).toThrow(
      /raster-spectral-isra .*read-only and writable storage must not use the same physical buffer/
    );
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it.each([
  'declaration',
  'compilation'
])('cleans up harness buffers after a %s failure', async phase => {
  const device = createNullWebGPUDevice();
  const harness = createRemoteSensingHarness(device);
  const input = harness.input([1]).buffer.defaultBuffer;
  const output = harness.output('output', 'float32', 1).buffer.defaultBuffer;
  const failure = new Error(`fixture ${phase} failed`);
  const method = phase === 'declaration' ? 'add' : 'compile';
  const failingMethod = vi.spyOn(harness.graph, method).mockImplementation(() => {
    throw failure;
  });
  try {
    expect(input).toBeInstanceOf(Buffer);
    expect(output).toBeInstanceOf(Buffer);
    await expect(harness.run({getCommandNodes: () => []})).rejects.toBe(failure);
    expect(input instanceof Buffer && input.destroyed).toBe(true);
    expect(output instanceof Buffer && output.destroyed).toBe(true);
  } finally {
    failingMethod.mockRestore();
    if (input instanceof Buffer && !input.destroyed) input.destroy();
    if (output instanceof Buffer && !output.destroyed) output.destroy();
    device.destroy();
  }
});

it('checks CPU reference geometry and the coupled first ISRA update', () => {
  expect(findMaximumTriangle(DISCOVERY_SPECTRA, DISCOVERY_MASK)).toEqual({
    rows: [0, 1, 2],
    squaredDoubleArea: 400
  });
  const signatures = [
    [1, 1, 0],
    [1, 0, 1]
  ];
  expect(computeISRAIteration([4, 3, 1], signatures, [4, 4], [1, 1, 1])).toEqual([7 / 3, 5 / 3]);
  const secondUpdate = computeISRAIteration([4, 3, 1], signatures, [7 / 3, 5 / 3], [1, 1, 1]);
  expect(secondUpdate[0]).toBeCloseTo(49 / 19, 12);
  expect(secondUpdate[1]).toBeCloseTo(25 / 17, 12);
  expect(computeISRAIteration([2, -20, 1], signatures, [2, 2], [1, 0, 1])).toEqual([1, 1]);
});

it('matches the zero-energy seed and invalidates NMF when usable rows fall below rank', () => {
  expect(
    computeNMFSweep(
      [
        [0, 0],
        [0, 0]
      ],
      [
        [1, 1],
        [1, 1]
      ],
      2,
      47,
      false
    )
  ).toEqual({
    abundances: [
      [0, 0],
      [0, 0]
    ],
    endmembers: [
      [0, 0],
      [0, 0]
    ],
    residual: 0,
    validity: [1, 1]
  });
  const missing = Number.NaN;
  expect(
    computeNMFSweep(
      [
        [1, 2],
        [3, 4]
      ],
      [
        [1, 1],
        [1, 0]
      ],
      2,
      47,
      true
    )
  ).toEqual({
    abundances: [
      [missing, missing],
      [missing, missing]
    ],
    endmembers: [
      [missing, missing],
      [missing, missing]
    ],
    residual: missing,
    validity: [0, 0]
  });
});

it('checks the CPU NMF reference on a hand-reconstructable rank-one matrix', () => {
  const result = computeNMFSweep(
    [
      [1, 2],
      [3, 6]
    ],
    [
      [1, 1],
      [1, 1]
    ],
    1,
    47,
    true
  );
  expect(result.validity).toEqual([1, 1]);
  expect(result.residual).toBeLessThan(1e-24);
  const products = result.abundances.flatMap(([abundance]) =>
    result.endmembers[0].map(value => abundance * value)
  );
  for (const [index, expected] of [1, 2, 3, 6].entries()) {
    expect(products[index]).toBeCloseTo(expected, 12);
  }
  const initial = computeNMFSweep(NMF_SPECTRA, NMF_MASK, 2, 47, false);
  const updated = computeNMFSweep(NMF_SPECTRA, NMF_MASK, 2, 47, true);
  expect(updated.validity).toEqual([1, 1, 1, 0, 0]);
  expect(Number.isFinite(updated.residual)).toBe(true);
  expect(updated.residual).toBeLessThan(initial.residual);
});
