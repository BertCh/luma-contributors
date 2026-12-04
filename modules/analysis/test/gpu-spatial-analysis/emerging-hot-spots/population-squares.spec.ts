// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getCompiledWGSLKernelNodeRecord,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUEmergingHotSpotsParameterValues} from '../../../src/gpu-spatial-analysis/emerging-hot-spots/emerging-hot-spot-parameters';
import {GPUEmergingHotSpots} from '../../../src/gpu-spatial-analysis/emerging-hot-spots/gpu-emerging-hot-spots';
import {createStatisticsKernelNode} from '../../../src/gpu-spatial-analysis/spatial-weights/statistics-kernel-node';
import {expectNumericArrayClose} from '../../../src/testing/expect-numeric-array-close';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {GraphRig} from '../areal-interpolation/areal-interpolation-harness';
import {getLegacyPopulationReductions} from './population-squares-legacy';
import {
  computePopulationSquaresReference,
  createPopulationSquaresFixtures,
  createPopulationSquaresRoundingBoundary
} from './population-squares-reference';

type PopulationFixture = {
  values: Float32Array;
  sliceCount: number;
  mask?: Uint32Array;
  weighted?: boolean;
};

function runCube(
  rig: GraphRig,
  {values, sliceCount, mask, weighted = false}: PopulationFixture,
  legacySquares = false
) {
  const input = rig.output('float32', values.length);
  input.buffer.write(values);
  const cellCount = values.length / sliceCount;
  const outputs = {
    giZScores: rig.output('float32', values.length),
    pValues: rig.output('float32', values.length),
    adjustedPValues: rig.output('float32', values.length),
    globalStatistics: rig.output('float32', 4),
    includedCount: rig.output('uint32', 1),
    trendZ: rig.output('float32', cellCount),
    trendP: rig.output('float32', cellCount),
    trendS: rig.output('sint32', cellCount),
    category: rig.output('uint32', cellCount),
    hotSliceCount: rig.output('uint32', cellCount),
    coldSliceCount: rig.output('uint32', cellCount),
    lastValidSlice: rig.output('uint32', cellCount)
  };
  const contributor = new GPUEmergingHotSpots({
    values: input.view,
    mask: mask ? rig.input(mask, 'uint32') : undefined,
    ...(weighted
      ? {
          weights: {
            offsets: rig.input(Uint32Array.of(0, 1, 2, 3), 'uint32'),
            neighbors: rig.input(Uint32Array.of(2, 2, 0), 'uint32'),
            weights: rig.input(Float32Array.of(0.125, 0.125, 0.125), 'float32')
          }
        }
      : {gridWidth: cellCount, gridHeight: 1}),
    sliceCount,
    maximumRadius: 0,
    multipleTesting: 'benjamini-hochberg',
    parameters: rig.input(
      getGPUEmergingHotSpotsParameterValues({
        radius: 0,
        temporalWindow: 0,
        minimumTrendSliceCount: 2,
        confidenceLevel: 0.2
      }),
      'float32'
    ),
    output: {
      giZScores: outputs.giZScores.view,
      pValues: outputs.pValues.view,
      adjustedPValues: outputs.adjustedPValues.view,
      globalStatistics: outputs.globalStatistics.view,
      includedCount: outputs.includedCount.view,
      trendZ: outputs.trendZ.view,
      trendP: outputs.trendP.view,
      trendS: outputs.trendS.view,
      category: outputs.category.view,
      hotSliceCount: outputs.hotSliceCount.view,
      coldSliceCount: outputs.coldSliceCount.view,
      lastValidSlice: outputs.lastValidSlice.view
    }
  });
  if (legacySquares) {
    recordWGSLKernelNodes(rig.graph);
    const frozenKernels = new Map(
      Object.entries(getLegacyPopulationReductions(weighted)).map(([variant, kernel]) => {
        const id: string = `${contributor.id}-${variant}`;
        return [id, {...kernel, variant}] as const;
      })
    );
    expect(frozenKernels.size).toBe(4);
    rig.run({
      getCommandNodes(graph) {
        return contributor.getCommandNodes(graph).map(node => {
          const kernel = frozenKernels.get(node.id);
          if (!kernel) return node;
          const reduction = getWGSLKernelNodeRecord(graph, node.id);
          const bindings = kernel.bindingNames.map(name => {
            const binding = reduction?.bindings.find(candidate => candidate.name === name);
            if (!binding) throw new Error(`${node.id} is missing the legacy binding ${name}`);
            return binding;
          });
          return createStatisticsKernelNode(graph, {
            id: node.id,
            operation: 'GPUEmergingHotSpots',
            variant: kernel.variant,
            bindings,
            declarations: kernel.declarations,
            body: kernel.body,
            workgroupSize: 256,
            invocationCount: 256,
            guardIndex: false
          });
        });
      }
    });
    for (const [id, kernel] of frozenKernels) {
      expect(getCompiledWGSLKernelNodeRecord(rig.graph, id)?.body, id).toContain(kernel.body);
    }
  } else {
    rig.run(contributor);
  }
  return {outputs, input};
}

function readOutputWords(outputs: ReturnType<typeof runCube>['outputs']) {
  // Reading float and signed outputs as raw words includes NaN payloads and signed zero.
  return Promise.all(Object.values(outputs).map(output => output.readUint32()));
}

const {individualSquare, blockSum, finalSum, secondBlock, residualCorrection} =
  createPopulationSquaresFixtures();
const extremeFixtures: readonly (readonly [string, PopulationFixture])[] = [
  ['an individual square overflows', individualSquare],
  ['finite squares overflow within a block', blockSum],
  ['finite block sums overflow in the final merge', finalSum],
  ['only the second block signals the need to scale', secondBlock],
  ['the corrected center includes a nonzero residual', residualCorrection]
];
for (const [description, fixture] of extremeFixtures) {
  it(`recovers population variance when ${description}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const rig = new GraphRig(device, 'population-squares');
    try {
      const {outputs} = runCube(rig, fixture);
      const expected = computePopulationSquaresReference(
        fixture.values,
        fixture.sliceCount,
        fixture.mask
      );
      expectNumericArrayClose(
        await outputs.globalStatistics.readFloat32(),
        expected.globalStatistics,
        {relativeTolerance: 2e-6, label: 'population moments'}
      );
      expect(await outputs.includedCount.readUint32()).toEqual(expected.includedCount);
      expectNumericArrayClose(await outputs.giZScores.readFloat32(), expected.scores, {
        absoluteTolerance: 2e-6,
        label: 'focal Gi* scores'
      });
    } finally {
      rig.destroy();
    }
  });
}

it('allows variance to round to infinity at the float32 ceiling and recovers with headroom', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPopulationSquaresRoundingBoundary();
  const rig = new GraphRig(device, 'population-squares-rounding-boundary');
  try {
    const {input, outputs} = runCube(rig, fixture);
    const expected = computePopulationSquaresReference(fixture.values, fixture.sliceCount);
    const moments = await outputs.globalStatistics.readFloat32();
    expect(moments.slice(0, 2)).toEqual([10, 0]);
    expect(await outputs.includedCount.readUint32()).toEqual([10]);
    // A backend can preserve more precision in the reduction. If it reaches the ceiling,
    // the documented limit covers the infinity result and its dependent Gi* scores.
    if (moments[2] !== Infinity) {
      expectNumericArrayClose(moments, expected.globalStatistics, {relativeTolerance: 2e-6});
      expectNumericArrayClose(await outputs.giZScores.readFloat32(), expected.scores, {
        absoluteTolerance: 2e-6
      });
    }

    const withHeadroom = fixture.values.map(value => value * 0.5);
    const expectedWithHeadroom = computePopulationSquaresReference(
      withHeadroom,
      fixture.sliceCount
    );
    input.buffer.write(withHeadroom);
    rig.resubmit();
    expectNumericArrayClose(
      await outputs.globalStatistics.readFloat32(),
      expectedWithHeadroom.globalStatistics,
      {relativeTolerance: 2e-6}
    );
    expectNumericArrayClose(await outputs.giZScores.readFloat32(), expectedWithHeadroom.scores, {
      absoluteTolerance: 2e-6
    });
  } finally {
    rig.destroy();
  }
});

for (const weighted of [false, true]) {
  const route = weighted ? 'CSR' : 'lattice';
  it(`keeps all twelve ordinary ${route} output arrays bit for bit across scaled and empty submissions`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = {
      values: Float32Array.of(0, 7, 0, 7, 6, 1, 6, 1, 3, 3, 3, NaN),
      sliceCount: 4,
      weighted
    };
    const legacy = new GraphRig(device, 'population-squares-legacy');
    const rig = new GraphRig(device, 'population-squares-replay');
    try {
      const baseline = runCube(legacy, fixture, true);
      const expected = await readOutputWords(baseline.outputs);
      expect(expected).toHaveLength(12);
      expect(await baseline.outputs.category.readUint32()).toEqual([7, 15, 17]);
      expect(await baseline.outputs.adjustedPValues.readUint32()).not.toEqual(
        await baseline.outputs.pValues.readUint32()
      );
      const {input, outputs} = runCube(rig, fixture);
      expect(await readOutputWords(outputs)).toEqual(expected);

      const scaled = fixture.values.map(value => value * 2 ** 62);
      input.buffer.write(scaled);
      rig.resubmit();
      expectNumericArrayClose(
        await outputs.globalStatistics.readFloat32(),
        computePopulationSquaresReference(scaled, fixture.sliceCount).globalStatistics,
        {relativeTolerance: 2e-6}
      );
      input.buffer.write(new Float32Array(fixture.values.length).fill(NaN));
      rig.resubmit();
      expect(await outputs.globalStatistics.readUint32()).toEqual([0, 0, 0, 0]);
      expect(await outputs.includedCount.readUint32()).toEqual([0]);
      input.buffer.write(fixture.values);
      rig.resubmit();
      expect(await readOutputWords(outputs)).toEqual(expected);
    } finally {
      legacy.destroy();
      rig.destroy();
    }
  });
}
