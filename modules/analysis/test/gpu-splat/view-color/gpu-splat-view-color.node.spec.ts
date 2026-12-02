// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {expect, it} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUSplatViewColor,
  type GPUSplatViewColorProps
} from '../../../src/splat-analysis/view-color/gpu-splat-view-color';
import {
  GPUSplatSHRotation,
  type GPUSplatSHRotationProps
} from '../../../src/splat-analysis/view-color/gpu-splat-sh-rotation';
import {
  getGPUSplatSHRotationParameterValues,
  getGPUSplatViewColorParameterValues,
  type GPUSplatSHDegree
} from '../../../src/splat-analysis/view-color/splat-sh-parameters';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateSHReference,
  evaluateViewColorReference,
  makeRotationReference,
  MAXIMUM_FLOAT32,
  rotateDirectionReference
} from './splat-sh-reference';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  function view<Format extends 'float32x3' | 'float32x4' | 'float32' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `sh-view-${viewCount++}`, format, length);
  }
  return {graph, view, destroy: () => device.destroy()};
}

function makeProps(
  view: ReturnType<typeof makeFixture>['view'],
  rows: number,
  degree: GPUSplatSHDegree
): {color: GPUSplatViewColorProps; rotation: GPUSplatSHRotationProps} {
  const triplets = (degree + 1) ** 2 * rows;
  return {
    color: {
      id: 'test-color',
      degree,
      positions: view('float32x3', rows),
      coefficients: view('float32x3', triplets),
      mask: view('uint32', rows),
      parameters: view('float32', 3),
      output: {
        colors: view('float32x4', rows),
        validity: view('uint32', rows),
        status: {invalidCount: view('uint32', 1)}
      }
    },
    rotation: {
      id: 'test-rotation',
      degree,
      coefficients: view('float32x3', triplets),
      mask: view('uint32', rows),
      parameters: view('float32', 9),
      output: {
        coefficients: view('float32x3', triplets),
        validity: view('uint32', rows),
        status: {invalidCount: view('uint32', 1)}
      }
    }
  };
}

it('validates degree, packed layouts, column lengths and degree-dependent binding ceilings', () => {
  const {view, destroy} = makeFixture();
  try {
    const {color, rotation} = makeProps(view, 2, 3);
    expect(() => new GPUSplatViewColor({...color, degree: 4 as GPUSplatSHDegree})).toThrow(
      /^test-color degree must be an integer in \[0, 3\]/
    );
    expect(() => new GPUSplatSHRotation({...rotation, degree: 1.5 as GPUSplatSHDegree})).toThrow(
      /^test-rotation degree must be an integer/
    );
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          coefficients: view('float32', 32) as unknown as typeof color.coefficients
        })
    ).toThrow(/^test-color coefficients must be packed.*float32x3/);
    expect(
      () => new GPUSplatSHRotation({...rotation, coefficients: view('float32x3', 31)})
    ).toThrow(/^test-rotation coefficients\.length \/ 16 \(Gaussian rows\) must be an integer/);
    expect(
      () =>
        new GPUSplatSHRotation({
          ...rotation,
          coefficients: view('float32x3', 16 * 699_051)
        })
    ).toThrow(/^test-rotation coefficients\.length \/ 16 \(Gaussian rows\).*699050/);
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          positions: view('float32', 2) as unknown as typeof color.positions
        })
    ).toThrow(/^test-color positions must be packed.*float32x3/);
    expect(() => new GPUSplatViewColor({...color, positions: view('float32x3', 1)})).toThrow(
      /^test-color positions must have 2 rows/
    );
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          parameters: view('uint32', 3) as unknown as typeof color.parameters
        })
    ).toThrow(/^test-color parameters must be packed.*float32/);
    expect(() => new GPUSplatViewColor({...color, parameters: view('float32', 2)})).toThrow(
      /^test-color parameters must have 3 rows/
    );
    expect(() => new GPUSplatSHRotation({...rotation, parameters: view('float32', 8)})).toThrow(
      /^test-rotation parameters must have 9 rows/
    );
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          mask: view('float32', 2) as unknown as typeof color.mask
        })
    ).toThrow(/^test-color mask must be packed.*uint32/);
    expect(() => new GPUSplatSHRotation({...rotation, mask: view('uint32', 1)})).toThrow(
      /^test-rotation mask must have 2 rows/
    );
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^test-color.*longitude-latitude coordinates/);
  } finally {
    destroy();
  }
});

it('refuses missing, aliased, wrongly sized and unsupported output views', () => {
  const {view, destroy} = makeFixture();
  try {
    const {color, rotation} = makeProps(view, 2, 1);
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          output: undefined as unknown as typeof color.output
        })
    ).toThrow(/^test-color output must be given/);
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          output: {...color.output, colors: view('float32x4', 3)}
        })
    ).toThrow(/^test-color output\.colors must have 2 rows/);
    expect(
      () =>
        new GPUSplatSHRotation({
          ...rotation,
          output: {...rotation.output, coefficients: view('float32x3', 7)}
        })
    ).toThrow(/^test-rotation output\.coefficients must have 8 rows/);
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          output: {
            ...color.output,
            colors: view('float32x3', 2) as unknown as typeof color.output.colors
          }
        })
    ).toThrow(/^test-color output\.colors must be packed.*float32x4/);
    expect(
      () =>
        new GPUSplatSHRotation({
          ...rotation,
          output: {
            ...rotation.output,
            coefficients: view('float32x4', 8) as unknown as typeof rotation.output.coefficients
          }
        })
    ).toThrow(/^test-rotation output\.coefficients must be packed.*float32x3/);
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          output: {...color.output, validity: view('uint32', 1)}
        })
    ).toThrow(/^test-color output\.validity must have 2 rows/);
    expect(
      () =>
        new GPUSplatSHRotation({
          ...rotation,
          output: {
            ...rotation.output,
            validity: view('float32', 2) as unknown as typeof rotation.output.validity
          }
        })
    ).toThrow(/^test-rotation output\.validity must be packed.*uint32/);
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          output: {...color.output, status: {invalidCount: view('uint32', 2)}}
        })
    ).toThrow(/^test-color output\.status\.invalidCount must have 1 rows/);
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          output: {
            ...color.output,
            status: {
              invalidCount: view('float32', 1) as unknown as typeof color.output.status.invalidCount
            }
          }
        })
    ).toThrow(/^test-color output\.status\.invalidCount must be packed.*uint32/);
    expect(
      () =>
        new GPUSplatSHRotation({
          ...rotation,
          output: {...rotation.output, status: null as unknown as typeof rotation.output.status}
        })
    ).toThrow(/^test-rotation output\.status must be given as an object/);
    const status = Object.defineProperty({...rotation.output.status}, 'complete', {
      value: undefined
    });
    expect(
      () => new GPUSplatSHRotation({...rotation, output: {...rotation.output, status}})
    ).toThrow(
      /^test-rotation output\.status\.complete is unsupported; accepted fields are invalidCount/
    );
    expect(
      () =>
        new GPUSplatSHRotation({
          ...rotation,
          output: {...rotation.output, coefficients: rotation.coefficients}
        })
    ).toThrow(/^test-rotation.*output\.coefficients conflicts with coefficients/);
    expect(
      () =>
        new GPUSplatViewColor({
          ...color,
          output: {...color.output, validity: color.mask!}
        })
    ).toThrow(/^test-color.*output\.validity conflicts with mask/);
    const oneRow = makeProps(view, 1, 0).color;
    expect(
      () =>
        new GPUSplatViewColor({
          ...oneRow,
          output: {...oneRow.output, validity: oneRow.output.status.invalidCount}
        })
    ).toThrow(/^test-color.*output\.validity conflicts with output\.status\.invalidCount/);
  } finally {
    destroy();
  }
});

it('packs replay parameters and refuses invalid host encodings with a named limit', () => {
  expect(getGPUSplatViewColorParameterValues({cameraPosition: [-2, 0.25, 4]})).toEqual(
    new Float32Array([-2, 0.25, 4])
  );
  const columnMajorQuarterTurn = [0, 1, 0, -1, 0, 0, 0, 0, 1];
  expect(getGPUSplatSHRotationParameterValues({rotation: columnMajorQuarterTurn})).toEqual(
    new Float32Array(columnMajorQuarterTurn)
  );
  expect(() => getGPUSplatViewColorParameterValues({cameraPosition: [0, 2, 1e40]})).toThrow(
    /^gpu-splat-view-color cameraPosition\[2\] must be a finite number/
  );
  expect(() =>
    getGPUSplatViewColorParameterValues({
      cameraPosition: [0, 0] as unknown as readonly [number, number, number]
    })
  ).toThrow(/^gpu-splat-view-color cameraPosition must have 3 components/);
  expect(() => getGPUSplatSHRotationParameterValues({rotation: [1, 0]})).toThrow(
    /^gpu-splat-sh-rotation rotation must have 9 components/
  );
  expect(() =>
    getGPUSplatSHRotationParameterValues({
      rotation: [...columnMajorQuarterTurn.slice(0, 8), NaN]
    })
  ).toThrow(/^gpu-splat-sh-rotation rotation\[8\] must be a finite number/);
});

it('snapshots shapes and bindings and declares the fixed-stage and reduction kernels', () => {
  for (const rows of [0, 1, 257]) {
    const {view, graph, destroy} = makeFixture();
    try {
      const {color, rotation} = makeProps(view, rows, 3);
      const sourcePosition = color.positions;
      const sourceCoefficients = rotation.coefficients;
      const colorStatus = color.output.status.invalidCount;
      const implementedColor = new GPUSplatViewColor(color);
      const implementedRotation = new GPUSplatSHRotation(rotation);
      color.positions = view('float32x3', 1);
      color.degree = 0;
      color.output.status.invalidCount = view('uint32', 2);
      rotation.coefficients = view('float32x3', 1);
      rotation.output.validity = view('uint32', 1);
      rotation.mask = undefined;
      expect(implementedColor.props.positions).toBe(sourcePosition);
      expect(implementedColor.props.output.status.invalidCount).toBe(colorStatus);
      expect(implementedRotation.props.coefficients).toBe(sourceCoefficients);
      const colorNodes = implementedColor.getCommandNodes(graph);
      const rotationNodes = implementedRotation.getCommandNodes(graph);
      expect(colorNodes.length).toBe(implementedColor.estimatedCommandNodeCount);
      expect(rotationNodes.length).toBe(implementedRotation.estimatedCommandNodeCount);
      const kernels = getParsedKernelSources([...colorNodes, ...rotationNodes]);
      if (rows === 0) {
        expect(Array.from(kernels.keys()).sort()).toEqual([
          'test-color-clear-invalid',
          'test-rotation-clear-invalid'
        ]);
      } else {
        expect(kernels.get('test-color-evaluate')).toContain('COEFFICIENT_COUNT: u32 = 16u');
        expect(kernels.get('test-color-evaluate')).toContain(
          'getSplatSHViewDirection(position, cameraPosition)'
        );
        expect(kernels.get('test-rotation-apply')).toContain('getAdditionRoundingError');
        expect(kernels.get('test-rotation-apply')).toContain('any(abs(value) > limit)');
        expect(kernels.get('test-rotation-project')).toContain(
          'basisOrder * rotation * transpose(basisOrder)'
        );
        expect(kernels.get('test-rotation-project')).toContain('LATITUDE_COUNT: u32 = 4u');
        expect(kernels.get('test-rotation-project')).toContain('AZIMUTH_COUNT: u32 = 8u');
        expect(kernels.get('test-rotation-apply')).toContain('rowMask[rowMaskOffset + index]');
      }
    } finally {
      destroy();
    }
  }
});

it('anchors the angular oracle to DC, signed dipoles, quadrupoles and an odd cubic lobe', () => {
  const constant = new Float64Array([-3, 0, 3]);
  const dc = Math.sqrt(1 / (4 * Math.PI));
  const atCamera = evaluateViewColorReference(0, constant, [1, 2, 3], [1, 2, 3], true);
  expect(atCamera).toEqual({color: [0, 0.5, 0.5 + 3 * dc, 1], validity: 1, invalidCount: 0});

  const coefficients = new Float64Array(48);
  coefficients[3 * 3] = 1; // m=+1, degree 1, red
  coefficients[6 * 3 + 1] = 1; // m=0, degree 2, green
  coefficients[15 * 3 + 2] = 1; // m=+3, degree 3, blue
  const positive = evaluateSHReference(3, coefficients, [2, 0, 0]);
  const negative = evaluateSHReference(3, coefficients, [-2, 0, 0]);
  const dipole = Math.sqrt(3 / (4 * Math.PI));
  const quadrupole = Math.sqrt(5 / (16 * Math.PI));
  const cubic = Math.sqrt(35 / (32 * Math.PI));
  expect(positive[0]).toBeCloseTo(-dipole, 13);
  expect(positive[1]).toBeCloseTo(-quadrupole, 13);
  expect(positive[2]).toBeCloseTo(-cubic, 13);
  expect(negative[0]).toBeCloseTo(dipole, 13);
  expect(negative[1]).toBeCloseTo(-quadrupole, 13);
  expect(negative[2]).toBeCloseTo(cubic, 13);

  expect(evaluateViewColorReference(3, coefficients, [0, 0, 0], [0, 0, 0], true)).toEqual({
    color: [NaN, NaN, NaN, 0],
    validity: 0,
    invalidCount: 1
  });
  expect(evaluateViewColorReference(3, coefficients, [NaN, 0, 0], [0, 0, 0], false)).toEqual({
    color: [NaN, NaN, NaN, 0],
    validity: 0,
    invalidCount: 0
  });

  const rotatedDirection = rotateDirectionReference(
    makeRotationReference([0, 0, 1], Math.PI / 2),
    [1, 0, 0]
  );
  expect(rotatedDirection[0]).toBeCloseTo(0, 13);
  expect(rotatedDirection[1]).toBeCloseTo(1, 13);
  expect(rotatedDirection[2]).toBe(0);
});

it('audits generated shaders for every supported degree with and without masks', () => {
  const {view, graph, destroy} = makeFixture();
  try {
    for (const degree of [0, 1, 2, 3] as const) {
      const {color, rotation} = makeProps(view, 4, degree);
      const nodes = [
        ...new GPUSplatViewColor({
          ...color,
          id: `audit-color-${degree}`,
          mask: degree % 2 === 0 ? color.mask : undefined
        }).getCommandNodes(graph),
        ...new GPUSplatSHRotation({
          ...rotation,
          id: `audit-rotation-${degree}`,
          mask: degree % 2 === 0 ? undefined : rotation.mask
        }).getCommandNodes(graph)
      ];
      for (const {id, source, constants} of getParsedKernelSources(nodes).configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
    }
  } finally {
    destroy();
  }
});

function dispatchSplatSHKernel(
  kernel: {source: string; constants: Readonly<Record<string, number>>},
  buffers: Record<string, Float32Array | Uint32Array>
) {
  const bindings = Object.fromEntries(
    new WgslReflect(kernel.source).storage.map(binding => [binding.binding, buffers[binding.name]])
  );
  // The interpreter lacks frexp, ldexp and bool struct members. Displacements
  // are decomposed from normal float32 values after each axis has been scaled.
  const source = `
struct TestFrexp { fract: f32, exp: i32 }
fn testFrexp(value: f32) -> TestFrexp {
  let word = bitcast<u32>(value);
  return TestFrexp(bitcast<f32>((word & 0x807fffffu) | 0x3f000000u),
    i32((word >> 23u) & 0xffu) - 126);
}
fn testLdexp(value: f32, exponent: i32) -> f32 {
  return value * pow(2.0, f32(exponent));
}
${kernel.source
  .replaceAll('frexp(', 'testFrexp(')
  .replaceAll('ldexp(', 'testLdexp(')
  .replace('valid: bool,', 'valid: u32,')
  .replace('SplatSHResult(vec3f(0.0), false)', 'SplatSHResult(vec3f(0.0), 0u)')
  .replace('bitcast<f32>(blue)), true)', 'bitcast<f32>(blue)), 1u)')
  .replace('valid = evaluated.valid;', 'valid = evaluated.valid != 0u;')
  .replace(/^\s*_ = .*;$/gm, '')}`;
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
    'main',
    [1, 1, 1],
    {0: bindings},
    {constants: kernel.constants}
  );
}

it('preserves the DC color after two scales of cancellation and a normal component near a pole', () => {
  const {view, graph, destroy} = makeFixture();
  try {
    const {color} = makeProps(view, 2, 3);
    const nodes = new GPUSplatViewColor({...color, mask: undefined}).getCommandNodes(graph);
    const [kernel] = getParsedKernelSources(nodes).getConfigurations('test-color-evaluate');
    const coefficients = new Float32Array(96);
    coefficients[0] = 1;
    coefficients[9 * 3] = coefficients[15 * 3] = 2 ** 60;
    coefficients[11 * 3] = 2 ** 30;
    coefficients[13 * 3] = -(2 ** 30);
    coefficients[48 + 7 * 3] = -(2 ** 126);
    const outputColors = new Float32Array(8);
    const validity = new Uint32Array(2);
    const invalidRows = new Uint32Array(2);
    dispatchSplatSHKernel(kernel, {
      positions: new Uint32Array(Float32Array.of(1, 1, 0, 2 ** -126, 0, 1).buffer),
      coefficients,
      parameters: new Uint32Array(3),
      outputColors,
      validity,
      invalidRows
    });
    expect(outputColors[0]).toBeCloseTo(0.5 + 1 / Math.sqrt(4 * Math.PI), 6);
    expect(outputColors[4]).toBeCloseTo(0.5 + Math.sqrt(15 / (4 * Math.PI)), 6);
    expect([...validity]).toEqual([1, 1]);
    expect([...invalidRows]).toEqual([0, 0]);
  } finally {
    destroy();
  }
});

it('preserves maximum finite coefficients and their rows through identity rotation', () => {
  const {view, graph, destroy} = makeFixture();
  try {
    const {rotation} = makeProps(view, 1, 3);
    const nodes = new GPUSplatSHRotation({...rotation, mask: undefined}).getCommandNodes(graph);
    const kernels = getParsedKernelSources(nodes);
    const [project] = kernels.getConfigurations('test-rotation-project');
    const [apply] = kernels.getConfigurations('test-rotation-apply');
    const parameters = Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1);
    const bandMatrices = new Float32Array(84);
    const coefficients = new Uint32Array(48);
    for (const basisIndex of [1, 4, 9]) coefficients[basisIndex * 3] = 0x7f7fffff;
    coefficients[4 * 3 + 1] = 0x80000000; // Negative zero.
    coefficients[9 * 3 + 2] = 1; // Smallest positive subnormal.
    const outputCoefficients = new Uint32Array(48);
    const validity = new Uint32Array(1);
    const invalidRows = new Uint32Array(1);
    dispatchSplatSHKernel(project, {parameters, bandMatrices});
    dispatchSplatSHKernel(apply, {
      coefficients,
      bandMatrices,
      outputCoefficients,
      validity,
      invalidRows
    });
    expect([...validity]).toEqual([1]);
    expect([...invalidRows]).toEqual([0]);
    expect(outputCoefficients).toEqual(coefficients);
  } finally {
    destroy();
  }
});

it('preserves the angular oracle dipole near a pole', () => {
  const coefficients = new Float32Array(12);
  coefficients[9] = 2 ** 30;
  const result = evaluateViewColorReference(1, coefficients, [2 ** -30, 0, 1], [0, 0, 0], true);
  expect(result.validity).toBe(1);
  expect(result.color[0]).toBeCloseTo(0.5 - Math.sqrt(3 / (4 * Math.PI)), 14);
});

it('documents the packed RGB output in the coefficients’ training color space', () => {
  const source = readFileSync(
    new URL('../../../src/splat-analysis/view-color/gpu-splat-view-color.ts', import.meta.url),
    'utf8'
  );
  const output = source.split('export type GPUSplatViewColorOutput = {')[1]?.split('colors:')[0];
  expect(output).toContain("RGB in the coefficients' training color space");
});

it('rejects colour outside the finite float32 output range in the oracle', () => {
  const coefficients = new Float32Array(27);
  for (const basisIndex of [0, 2, 6]) coefficients[basisIndex * 3] = MAXIMUM_FLOAT32;
  expect(evaluateViewColorReference(2, coefficients, [0, 0, 1], [0, 0, 0], true)).toEqual({
    color: [NaN, NaN, NaN, 0],
    validity: 0,
    invalidCount: 1
  });
  for (const basisIndex of [0, 2, 6]) coefficients[basisIndex * 3] = -MAXIMUM_FLOAT32;
  expect(evaluateViewColorReference(2, coefficients, [0, 0, 1], [0, 0, 0], true)).toEqual({
    color: [0, 0.5, 0.5, 1],
    validity: 1,
    invalidCount: 0
  });
});
