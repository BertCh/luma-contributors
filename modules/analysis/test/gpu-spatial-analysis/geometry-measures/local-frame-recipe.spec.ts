// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  createTransientView,
  GPUCommandGraph,
  type CompiledGPUCommandGraph
} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPUStatusScalar} from '../../../src/analysis-core/contracts/status';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUAffineTransform,
  getGPUAffineTransformParameterValues
} from '../../../src/gpu-spatial-analysis/geometry-edit/gpu-affine-transform';
import {
  addLocalFrameRecipe,
  type GPULocalFrameRecipeResult
} from '../../../src/gpu-spatial-analysis/geometry-measures/local-frame-recipe/local-frame-recipe';
import {GPULocalFrameProjection} from '../../../src/gpu-spatial-analysis/geometry-measures/gpu-local-frame-projection';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {LOCAL_FRAME_ORACLES, PLANAR_SCALE, PLANAR_TRANSLATION} from './local-frame-recipe-oracle';

for (const scene of LOCAL_FRAME_ORACLES) {
  const wraps = scene.extent[0] > scene.extent[2];
  const conventions = wraps ? (['canonical', 'continuous'] as const) : (['canonical'] as const);
  for (const longitudeConvention of conventions) {
    it(`projects, transforms and unprojects ${scene.name} (${longitudeConvention})`, async () => {
      const device = await getWebGPUTestDevice();
      requireTestDevice(device);
      const graph = new GPUCommandGraph(device);
      const rowCount = scene.rows.length;
      const usePlanarValidity = wraps && longitudeConvention === 'continuous';
      const useFloat32 = wraps && longitudeConvention === 'canonical';
      const expectedRows = scene.rows.map((row, index) =>
        usePlanarValidity && index === 2 ? null : row.inverse
      );
      const coordinates = scene.rows.flatMap(({input: [longitude, latitude]}) => [
        longitudeConvention === 'continuous' && longitude < 0 ? longitude + 360 : longitude,
        latitude
      ]);
      // The valid canonical dateline rows are exactly representable in float32.
      const sourceWords = useFloat32
        ? new Float32Array(coordinates)
        : new Uint32Array(new Float64Array(coordinates).buffer);
      const input = createInputBuffer(device, sourceWords);
      const transformed = createOutputBuffer(device, rowCount * 4);
      const validity = createOutputBuffer(device, rowCount);
      const forwardInvalidCount = createOutputBuffer(device, 1);
      const inverseInvalidCount = createOutputBuffer(device, 1);
      const approximation = createOutputBuffer(device, 1);
      // The canonical split uses all eight bindings with a mask. Its outside row
      // also has mask zero, so the forward count must count that row only once.
      const sourceMask = useFloat32
        ? createInputBuffer(
            device,
            Uint32Array.from(scene.rows, row => (row.forwardValid ? 7 : 0))
          )
        : undefined;
      const affineWords = getGPUAffineTransformParameterValues({
        scale: PLANAR_SCALE,
        translate: PLANAR_TRANSLATION
      });
      const affineParameters = createInputBuffer(device, affineWords);
      let compiled: CompiledGPUCommandGraph | undefined;
      let recipe: GPULocalFrameRecipeResult | undefined;
      try {
        const output = {
          positions: importGraphBuffer(graph, 'result-positions', transformed, 'float32x4'),
          validity: importGraphBuffer(graph, 'result-validity', validity, 'uint32'),
          status: {
            forward: {
              invalidCount: importGraphBuffer(
                graph,
                'forward-invalid',
                forwardInvalidCount,
                'uint32'
              )
            },
            inverse: {
              invalidCount: importGraphBuffer(
                graph,
                'inverse-invalid',
                inverseInvalidCount,
                'uint32'
              )
            },
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
          }
        };
        recipe = addLocalFrameRecipe(graph, {
          objective: scene.objective,
          extent: scene.extent,
          longitudeConvention,
          planarBounds: scene.planarBounds,
          positions: useFloat32
            ? importGraphBuffer(graph, 'lonlat', input, 'float32x2')
            : importGraphBuffer(graph, 'lonlat', input, 'uint32x4'),
          mask: sourceMask && importGraphBuffer(graph, 'source-mask', sourceMask, 'uint32'),
          output,
          createPlanarStage: ({id, mask, ...ports}, stageGraph) => {
            expect(mask.length).toBe(rowCount);
            expect(ports.spatialContext.frame?.origin?.[1]).toBeCloseTo(scene.origin[1], 10);
            const affine = new GPUAffineTransform({
              ...ports,
              id,
              geometryType: 'points',
              parameters: importGraphBuffer(
                stageGraph,
                'affine-parameters',
                affineParameters,
                'float32'
              )
            });
            if (!usePlanarValidity) return {contributor: affine};
            const planarValidity = createTransientView(
              stageGraph,
              'operation-validity',
              'uint32',
              rowCount
            );
            return {
              validity: planarValidity,
              contributor: {
                getCommandNodes: target => [
                  ...affine.getCommandNodes(target),
                  createWGSLKernelNode(target, {
                    id: 'operation-validity',
                    operation: 'LocalFrameRecipeTest',
                    invocationCount: rowCount,
                    bindings: [
                      {name: 'validity', view: planarValidity, type: 'u32', access: 'read_write'}
                    ],
                    body: 'validity[validityOffset + index] = u32(index != 2u);'
                  })
                ]
              }
            };
          }
        });
        expect(recipe.outputs.positions).toBe(output.positions);
        expect(recipe.outputs.validity).toBe(output.validity);
        expect(recipe.status.stages.map(({stage}) => stage)).toEqual([
          'forward-projection',
          'planar-operation',
          'inverse-projection'
        ]);
        expect(recipe.status.stages[0].status.invalidCount).toBe(
          output.status.forward.invalidCount
        );
        expect(recipe.status.stages[2].status.invalidCount).toBe(
          output.status.inverse.invalidCount
        );
        expect(
          recipe.contributors.filter(stage => stage instanceof GPULocalFrameProjection)
        ).toHaveLength(wraps && longitudeConvention === 'canonical' ? 2 : 1);
        compiled = graph.compile();
        submitGraph(device, compiled);
        expect(await readUint32(validity)).toEqual(expectedRows.map(row => Number(row !== null)));
        expect(await readUint32(forwardInvalidCount)).toEqual([
          scene.rows.filter(row => !row.forwardValid).length
        ]);
        expect(await readUint32(inverseInvalidCount)).toEqual([
          expectedRows.filter(row => row === null).length
        ]);
        expect(await readUint32(approximation)).toEqual([1]);
        const words = await readFloat32(transformed);
        expectedRows.forEach((inverse, index) => {
          const position = words.slice(4 * index, 4 * index + 4);
          if (!inverse) {
            expect(position).toEqual([0, 0, 0, 0]);
            return;
          }
          // Inverse tolerance is 2e-7 degrees; near the pole a forward metre error of
          // a few centimetres can be several microdegrees of longitude.
          expect(Math.abs(position[0] + position[1] - inverse[0])).toBeLessThan(
            scene.name === 'high latitude' ? 0.00004 : 0.000001
          );
          expect(Math.abs(position[2] + position[3] - inverse[1])).toBeLessThan(0.000001);
        });

        if (sourceWords instanceof Float32Array) {
          // Each forward rejection writes zero to the planar input. The nonzero affine
          // translation makes inverse(0) valid, so the final mask must still reject the row.
          sourceWords.fill(NaN);
          input.write(sourceWords);
          submitGraph(device, compiled);
          expect(await readUint32(validity)).toEqual(new Array<number>(rowCount).fill(0));
          expect(await readFloat32(transformed)).toEqual(new Array<number>(rowCount * 4).fill(0));
          expect(await readUint32(forwardInvalidCount)).toEqual([rowCount]);
          expect(await readUint32(inverseInvalidCount)).toEqual([rowCount]);
          expect(await readUint32(approximation)).toEqual([1]);
        }
      } finally {
        compiled?.destroy();
        recipe?.destroy();
        sourceMask?.destroy();
        for (const buffer of [
          input,
          transformed,
          validity,
          forwardInvalidCount,
          inverseInvalidCount,
          approximation,
          affineParameters
        ]) {
          buffer.destroy();
        }
      }
    });
  }
}

const ENDPOINT_CASES = [
  {
    extent: [179, 19, 180, 21],
    longitudes: [179, 180, -180, -179.999, 178.999],
    expectedLongitudes: [179, 180, 180],
    format: 'float32x2'
  },
  {
    extent: [-180, 19, -179, 21],
    longitudes: [-179, -180, 180, 179.999, -178.999, 180 + 2 ** -45],
    expectedLongitudes: [-179, -180, -180],
    format: 'uint32x4'
  }
] as const;

for (const {extent, longitudes, expectedLongitudes, format} of ENDPOINT_CASES) {
  it(`accepts both canonical spellings at the ${extent[0]} to ${extent[2]} closed extent`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rowCount = longitudes.length;
    const coordinates = longitudes.flatMap(longitude => [longitude, 20]);
    const input = createInputBuffer(
      device,
      format === 'float32x2'
        ? new Float32Array(coordinates)
        : new Uint32Array(new Float64Array(coordinates).buffer)
    );
    const transformed = createOutputBuffer(device, rowCount * 4);
    const validity = createOutputBuffer(device, rowCount);
    const graph = new GPUCommandGraph(device);
    let recipe: GPULocalFrameRecipeResult | undefined;
    let compiled: CompiledGPUCommandGraph | undefined;
    try {
      recipe = addLocalFrameRecipe(graph, {
        objective: 'distance',
        extent,
        positions:
          format === 'float32x2'
            ? importGraphBuffer(graph, 'seam-input', input, 'float32x2')
            : importGraphBuffer(graph, 'seam-input', input, 'uint32x4'),
        planarBounds: [-80000, -30000, 80000, 30000],
        output: {
          positions: importGraphBuffer(graph, 'seam-output', transformed, 'float32x4'),
          validity: importGraphBuffer(graph, 'seam-validity', validity, 'uint32')
        },
        createPlanarStage: ({id, positions, output}) => ({
          contributor: {
            getCommandNodes: target => [
              createWGSLKernelNode(target, {
                id,
                operation: 'LocalFrameRecipeTest',
                invocationCount: rowCount,
                bindings: [
                  {name: 'sourcePositions', view: positions, type: 'f32', access: 'read'},
                  {name: 'positions', view: output.positions, type: 'f32', access: 'read_write'}
                ],
                body: `let word = 2u * index;
positions[positionsOffset + word] = sourcePositions[sourcePositionsOffset + word];
positions[positionsOffset + word + 1u] = sourcePositions[sourcePositionsOffset + word + 1u];`
              })
            ]
          }
        })
      });
      compiled = graph.compile();
      submitGraph(device, compiled);
      expect(await readUint32(validity)).toEqual(
        longitudes.map((_, index) => Number(index < expectedLongitudes.length))
      );
      const words = await readFloat32(transformed);
      expectedLongitudes.forEach((longitude, index) => {
        expect(Math.abs(words[4 * index] + words[4 * index + 1] - longitude)).toBeLessThan(2e-6);
        expect(Math.abs(words[4 * index + 2] + words[4 * index + 3] - 20)).toBeLessThan(2e-6);
      });
      expect(words.slice(4 * expectedLongitudes.length)).toEqual(
        new Array<number>(4 * (rowCount - expectedLongitudes.length)).fill(0)
      );
    } finally {
      compiled?.destroy();
      recipe?.destroy();
      for (const buffer of [input, transformed, validity]) buffer.destroy();
    }
  });
}

it('hands a source mask to the planar neighborhood and retains an inherited completeness view across replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const rowCount = 2;
  // Along the equator, AEQD x is proportional to longitude. The mean of both
  // longitudes is 0.003 degrees. With row zero masked, the mean is -0.004 degrees.
  const coordinates = new Float64Array([0.01, 0, -0.004, 0]);
  const input = createInputBuffer(device, new Uint32Array(coordinates.buffer));
  const sourceMask = createInputBuffer(device, new Uint32Array([0, 2]));
  const transformed = createOutputBuffer(device, 4 * rowCount);
  const validity = createOutputBuffer(device, rowCount);
  const forwardInvalidCount = createOutputBuffer(device, 1);
  const inverseInvalidCount = createOutputBuffer(device, 1);
  const completeBuffer = createOutputBuffer(device, 1);
  let recipe: GPULocalFrameRecipeResult | undefined;
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const suppliedCompleteViews: GPUStatusScalar[] = [];
    recipe = addLocalFrameRecipe(graph, {
      objective: 'distance',
      extent: [-0.02, -0.01, 0.02, 0.01],
      positions: importGraphBuffer(graph, 'neighborhood-input', input, 'uint32x4'),
      mask: importGraphBuffer(graph, 'neighborhood-source-mask', sourceMask, 'uint32'),
      planarBounds: [-3000, -3000, 3000, 3000],
      output: {
        positions: importGraphBuffer(graph, 'neighborhood-output', transformed, 'float32x4'),
        validity: importGraphBuffer(graph, 'neighborhood-validity', validity, 'uint32'),
        status: {
          forward: {
            invalidCount: importGraphBuffer(
              graph,
              'neighborhood-forward-invalid',
              forwardInvalidCount,
              'uint32'
            )
          },
          inverse: {
            invalidCount: importGraphBuffer(
              graph,
              'neighborhood-inverse-invalid',
              inverseInvalidCount,
              'uint32'
            )
          }
        }
      },
      createPlanarStage: ({id, positions, mask, output}, stageGraph) => {
        const complete = importGraphBuffer(
          stageGraph,
          'neighborhood-complete',
          completeBuffer,
          'uint32'
        );
        suppliedCompleteViews.push(complete);
        class NeighborhoodStatus {
          get complete(): GPUStatusScalar {
            return complete;
          }
        }
        return {
          status: new NeighborhoodStatus(),
          contributor: {
            getCommandNodes: target => [
              createWGSLKernelNode(target, {
                id,
                operation: 'LocalFrameRecipeTest',
                invocationCount: rowCount,
                bindings: [
                  {name: 'sourcePositions', view: positions, type: 'f32', access: 'read'},
                  {name: 'mask', view: mask, type: 'u32', access: 'read'},
                  {name: 'positions', view: output.positions, type: 'f32', access: 'read_write'},
                  {name: 'complete', view: complete, type: 'u32', access: 'read_write'}
                ],
                body: `let first = mask[maskOffset] != 0u;
let second = mask[maskOffset + 1u] != 0u;
let count = u32(first) + u32(second);
let sum = select(0.0, sourcePositions[sourcePositionsOffset], first) +
  select(0.0, sourcePositions[sourcePositionsOffset + 2u], second);
positions[positionsOffset + 2u * index] = sum / f32(max(1u, count));
positions[positionsOffset + 2u * index + 1u] = 0.0;
if (index == 0u) { complete[completeOffset] = u32(count == 2u); }`
              })
            ]
          }
        };
      }
    });
    expect(suppliedCompleteViews).toHaveLength(2);
    const planarStatus = recipe.status.stages[1].status;
    expect(planarStatus.complete).toBe(suppliedCompleteViews[1]);

    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(validity)).toEqual([0, 1]);
    expect(await readUint32(forwardInvalidCount)).toEqual([1]);
    expect(await readUint32(inverseInvalidCount)).toEqual([1]);
    expect(await readUint32(completeBuffer)).toEqual([0]);
    const masked = await readFloat32(transformed);
    expect(masked.slice(0, 4)).toEqual([0, 0, 0, 0]);
    expect(Math.abs(masked[4] + masked[5] + 0.004)).toBeLessThan(1e-6);

    sourceMask.write(new Uint32Array([1, 2]));
    submitGraph(device, compiled);
    expect(planarStatus.complete).toBe(suppliedCompleteViews[1]);
    expect(await readUint32(validity)).toEqual([1, 1]);
    expect(await readUint32(forwardInvalidCount)).toEqual([0]);
    expect(await readUint32(inverseInvalidCount)).toEqual([0]);
    expect(await readUint32(completeBuffer)).toEqual([1]);
    const unmasked = await readFloat32(transformed);
    for (const index of [0, 1]) {
      expect(Math.abs(unmasked[4 * index] + unmasked[4 * index + 1] - 0.003)).toBeLessThan(1e-6);
    }
  } finally {
    compiled?.destroy();
    recipe?.destroy();
    for (const buffer of [
      input,
      sourceMask,
      transformed,
      validity,
      forwardInvalidCount,
      inverseInvalidCount,
      completeBuffer
    ])
      buffer.destroy();
  }
});
