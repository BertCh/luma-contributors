// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  COMPONENT_WORKGROUP_SIZE,
  getWeakComponentFlattenNodes
} from '../../../src/analysis-core/kernels/weak-component-forest';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSplatCodebookQuery} from '../../../src/splat-analysis/feature-lifting/codebook-query/index';
import {GPUSplatFeatureLifting} from '../../../src/splat-analysis/feature-lifting/gpu-splat-feature-lifting';
import {
  GPUSplatSemanticComponents,
  getGPUSplatSemanticComponentsParameterValues,
  type GPUSplatSemanticComponentsOutput
} from '../../../src/splat-analysis/feature-lifting/semantic-components/index';
import {GPUSplatFrame} from '../../../src/splat-analysis/operations/gpu-splat-frame';
import {getGPUSplatCameraParameterValues} from '../../../src/splat-analysis/operations/splat-camera';
import {GPU_SPLAT_FRAME_RECORD_STRIDE} from '../../../src/splat-analysis/operations/splat-limits';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {
  MISSING_COMPONENT,
  computeSplatSemanticComponentsReference,
  makeSemanticLabelFixture,
  makeSemanticScoreFixture,
  makeSemanticSmallScoreFixture
} from './splat-semantic-components-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Reference = ReturnType<typeof computeSplatSemanticComponentsReference>;

function makeOutput(fixture: Fixture, rowCount: number) {
  const stale = (length: number) => new Uint32Array(length).fill(99);
  const componentIds = fixture.view('uint32', stale(rowCount), 20);
  const componentSizes = fixture.view('uint32', stale(rowCount), 24);
  const componentCount = fixture.view('uint32', stale(1), 4);
  const candidateOverflow = fixture.view('uint32', stale(1), 8);
  const inputIncomplete = fixture.view('uint32', stale(1), 12);
  const complete = fixture.view('uint32', stale(1), 16);
  const iterationCount = fixture.view('uint32', stale(1), 20);
  const converged = fixture.view('uint32', stale(1), 24);
  const iterationLimitReached = fixture.view('uint32', stale(1), 28);
  const output: GPUSplatSemanticComponentsOutput = {
    componentIds: componentIds.view,
    componentSizes: componentSizes.view,
    status: {
      componentCount: componentCount.view,
      candidateOverflow: candidateOverflow.view,
      inputIncomplete: inputIncomplete.view,
      complete: complete.view,
      iterationCount: iterationCount.view,
      converged: converged.view,
      iterationLimitReached: iterationLimitReached.view
    }
  };
  async function check(
    expected: Reference,
    progress: {converged: number; rounds?: number} = {converged: 1}
  ) {
    const [ids, sizes, count, overflow, incomplete, certificate, rounds, stable, limit] =
      await Promise.all([
        readIntegers(componentIds.buffer, 20),
        readIntegers(componentSizes.buffer, 24),
        readIntegers(componentCount.buffer, 4),
        readIntegers(candidateOverflow.buffer, 8),
        readIntegers(inputIncomplete.buffer, 12),
        readIntegers(complete.buffer, 16),
        readIntegers(iterationCount.buffer, 20),
        readIntegers(converged.buffer, 24),
        readIntegers(iterationLimitReached.buffer, 28)
      ]);
    expect(ids.slice(0, rowCount)).toEqual(expected.componentIds);
    expect(sizes.slice(0, rowCount)).toEqual(expected.componentSizes);
    expect([count[0], overflow[0], incomplete[0], certificate[0]]).toEqual([
      expected.componentCount,
      expected.candidateOverflow,
      expected.inputIncomplete,
      expected.complete
    ]);
    expect([stable[0], limit[0]]).toEqual([progress.converged, 1 - progress.converged]);
    if (progress.rounds !== undefined) {
      expect(rounds[0]).toBe(progress.rounds);
    } else {
      expect(rounds[0]).toBeGreaterThan(0);
      expect(rounds[0]).toBeLessThan(8);
    }
  }
  return {output, check};
}

it('separates disconnected same-label objects and republishes loss for masked and malformed neighbor lists', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeSemanticLabelFixture();
    const labels = fixture.view('uint32', scene.labels, 4);
    const validity = fixture.view('uint32', scene.validity, 8);
    const indices = fixture.view('uint32', scene.indices, 12);
    const counts = fixture.view('uint32', scene.counts, 16);
    const flags = new Uint32Array(scene.counts.length);
    const neighborStatus = fixture.view('uint32', flags, 20);
    const sourceScores = Float32Array.of(0, 0.25, NaN, 0.5, 0.75, -1, NaN, NaN, 1);
    const sourceFeatures = Float32Array.from(scene.labels, label =>
      label === MISSING_COMPONENT ? NaN : label + 0.25
    );
    const scores = fixture.view('float32', sourceScores, 8);
    const mean = fixture.view('float32', sourceFeatures, 12);
    const result = makeOutput(fixture, scene.counts.length);
    const semantics = {
      labels: labels.view,
      validity: validity.view,
      scores: scores.view,
      mean: mean.view
    };
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'labels',
        input: semantics,
        mask: fixture.view('uint32', scene.mask, 8).view,
        neighbors: {
          indices: indices.view,
          counts: counts.view,
          capacity: scene.capacity,
          status: neighborStatus.view
        },
        maximumIterations: 8,
        output: result.output
      })
    );
    await fixture.run();
    await result.check(computeSplatSemanticComponentsReference(scene));

    flags[2] = 4;
    neighborStatus.buffer.write(flags, 20);
    await fixture.run();
    await result.check(computeSplatSemanticComponentsReference({...scene, neighborStatus: flags}));

    flags[2] = 0;
    neighborStatus.buffer.write(flags, 20);
    const overCapacity = scene.counts.slice();
    overCapacity[4] = scene.capacity + 1;
    counts.buffer.write(overCapacity, 16);
    await fixture.run();
    await result.check(computeSplatSemanticComponentsReference({...scene, counts: overCapacity}));

    counts.buffer.write(scene.counts, 16);
    const badEndpoint = scene.indices.slice();
    badEndpoint[5] = scene.counts.length;
    indices.buffer.write(badEndpoint, 12);
    await fixture.run();
    await result.check(computeSplatSemanticComponentsReference({...scene, indices: badEndpoint}));

    indices.buffer.write(scene.indices, 12);
    await fixture.run();
    await result.check(computeSplatSemanticComponentsReference(scene));
    expect(await readIntegers(labels.buffer, 4)).toEqual(Array.from(scene.labels));
    expect(await readIntegers(scores.buffer, 8)).toEqual(
      Array.from(new Uint32Array(sourceScores.buffer))
    );
    expect(await readIntegers(mean.buffer, 12)).toEqual(
      Array.from(new Uint32Array(sourceFeatures.buffer))
    );
  } finally {
    fixture.destroy();
  }
});

it('replays inclusive score cutoffs and distinguishes invalid cutoff and inherited incompleteness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeSemanticScoreFixture();
    const scores = fixture.view('float32', scene.scores, 16);
    const parameters = fixture.view(
      'float32',
      getGPUSplatSemanticComponentsParameterValues(scene),
      12
    );
    const inputComplete = fixture.view('uint32', Uint32Array.of(1), 8);
    const inputApproximation = fixture.view('uint32', Uint32Array.of(0), 4);
    const upstreamIncomplete = fixture.view('uint32', Uint32Array.of(0), 12);
    const result = makeOutput(fixture, scene.counts.length);
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'scores',
        input: {
          scores: scores.view,
          status: {
            complete: inputComplete.view,
            approximation: inputApproximation.view,
            inputIncomplete: upstreamIncomplete.view
          }
        },
        neighbors: {
          indices: fixture.view('uint32', scene.indices, 4).view,
          counts: fixture.view('uint32', scene.counts, 8).view,
          capacity: scene.capacity
        },
        parameters: parameters.view,
        maximumIterations: 8,
        output: result.output
      })
    );
    for (const [minimumSimilarity, upstreamComplete, approximation, incomplete] of [
      [0.5, 1, 0, 0],
      [0.25, 0, 0, 0],
      [0.25, 1, 1, 0],
      [0.25, 1, 0, 1],
      [NaN, 1, 0, 0],
      [-1, 1, 0, 0]
    ]) {
      parameters.buffer.write(Float32Array.of(minimumSimilarity), 12);
      inputComplete.buffer.write(Uint32Array.of(upstreamComplete), 8);
      inputApproximation.buffer.write(Uint32Array.of(approximation), 4);
      upstreamIncomplete.buffer.write(Uint32Array.of(incomplete), 12);
      await fixture.run();
      await result.check(
        computeSplatSemanticComponentsReference({
          ...scene,
          minimumSimilarity,
          inputComplete: upstreamComplete,
          inputLoss: [incomplete]
        })
      );
    }
    expect(await readIntegers(scores.buffer, 16)).toEqual(
      Array.from(new Uint32Array(scene.scores.buffer))
    );
  } finally {
    fixture.destroy();
  }
});

it('keeps complete codebook scores certified and inherits explicit loss on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 2;
    const inheritedLoss = fixture.view('uint32', Uint32Array.of(0), 4);
    const scoreComplete = fixture.view('uint32', Uint32Array.of(99), 8);
    const scoreIncomplete = fixture.view('uint32', Uint32Array.of(99), 12);
    const scoreApproximation = fixture.view('uint32', Uint32Array.of(99), 16);
    const decoded = {
      scores: fixture.view('float32', new Float32Array(rowCount), 4).view,
      validity: fixture.view('uint32', new Uint32Array(rowCount), 8).view,
      sourceIds: fixture.view('uint32', new Uint32Array(rowCount), 12).view,
      status: {
        complete: scoreComplete.view,
        inputIncomplete: scoreIncomplete.view,
        approximation: scoreApproximation.view
      }
    };
    fixture.graph.add(
      new GPUSplatCodebookQuery({
        rowCount,
        featureCount: 2,
        codebookCount: 1,
        codebook: fixture.view('float32', Float32Array.of(1, 0)).view,
        codes: fixture.view('uint32', Uint32Array.of(0)).view,
        query: fixture.view('float32', Float32Array.of(1, 0)).view,
        sourceIds: fixture.view('uint32', Uint32Array.of(42, 17)).view,
        inputStatus: {
          complete: fixture.view('uint32', Uint32Array.of(1)).view,
          inputIncomplete: inheritedLoss.view
        },
        output: decoded
      })
    );

    const scene = {
      mode: 'scores' as const,
      scores: Float32Array.of(1, 1),
      minimumSimilarity: 0.5,
      indices: Uint32Array.of(MISSING_COMPONENT, 0),
      counts: Uint32Array.of(0, 1),
      capacity: 1
    };
    const result = makeOutput(fixture, rowCount);
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'scores',
        input: decoded,
        neighbors: {
          indices: fixture.view('uint32', scene.indices).view,
          counts: fixture.view('uint32', scene.counts).view,
          capacity: scene.capacity
        },
        minimumSimilarity: scene.minimumSimilarity,
        maximumIterations: 8,
        output: result.output
      })
    );
    for (const loss of [0, 1, 0]) {
      inheritedLoss.buffer.write(Uint32Array.of(loss), inheritedLoss.view.byteOffset);
      await fixture.run();
      const status = await Promise.all(
        [scoreComplete, scoreIncomplete, scoreApproximation].map(({buffer, view}) =>
          readIntegers(buffer, view.byteOffset)
        )
      );
      expect(status.flat()).toEqual([1 - loss, loss, 1]);
      await result.check(
        computeSplatSemanticComponentsReference({
          ...scene,
          inputComplete: 1 - loss,
          inputLoss: [loss]
        }),
        {converged: 1, rounds: 2}
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('hooks edges listed in the second solver workgroup with all score inputs bound', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 257;
    const lastRow = 256;
    const counts = new Uint32Array(rowCount);
    counts[lastRow] = 1;
    const indices = new Uint32Array(rowCount).fill(MISSING_COMPONENT);
    indices[lastRow] = 0;
    const scene = {
      mode: 'scores' as const,
      scores: new Float32Array(rowCount).fill(0.5),
      minimumSimilarity: 0.5,
      mask: new Uint32Array(rowCount).fill(1),
      validity: new Uint32Array(rowCount).fill(1),
      neighborStatus: new Uint32Array(rowCount),
      capacity: 1,
      counts,
      indices
    };
    const result = makeOutput(fixture, rowCount);
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'scores',
        input: {
          scores: fixture.view('float32', scene.scores, 4).view,
          validity: fixture.view('uint32', scene.validity, 8).view
        },
        mask: fixture.view('uint32', scene.mask, 12).view,
        neighbors: {
          indices: fixture.view('uint32', indices, 4).view,
          counts: fixture.view('uint32', counts, 8).view,
          status: fixture.view('uint32', scene.neighborStatus, 12).view,
          capacity: scene.capacity
        },
        parameters: fixture.view('float32', Float32Array.of(scene.minimumSimilarity), 16).view,
        maximumIterations: 8,
        output: result.output
      })
    );
    const expected = computeSplatSemanticComponentsReference(scene);
    expect([expected.componentIds[0], expected.componentIds[lastRow]]).toEqual([0, 0]);
    expect([
      expected.componentSizes[0],
      expected.componentSizes[lastRow],
      expected.componentCount
    ]).toEqual([2, 2, 256]);
    await fixture.run();
    await result.check(expected, {converged: 1, rounds: 2});
  } finally {
    fixture.destroy();
  }
});

it('rejects either sign of subnormal cutoff and treats subnormal score words as missing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = makeSemanticSmallScoreFixture();
    const parameters = fixture.view('float32', Uint32Array.of(0x00000001), 12);
    const result = makeOutput(fixture, scene.counts.length);
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'scores',
        input: {scores: fixture.view('float32', scene.scores, 4).view},
        neighbors: {
          indices: fixture.view('uint32', scene.indices, 8).view,
          counts: fixture.view('uint32', scene.counts, 12).view,
          capacity: scene.capacity
        },
        parameters: parameters.view,
        maximumIterations: 8,
        output: result.output
      })
    );
    for (const cutoff of [0x00000001, 0x80000001, 0x00000000, 0x80000000, 0x00800000]) {
      const cutoffWords = Uint32Array.of(cutoff);
      parameters.buffer.write(cutoffWords, 12);
      await fixture.run();
      const minimumSimilarity = new Float32Array(cutoffWords.buffer)[0];
      await result.check(computeSplatSemanticComponentsReference({...scene, minimumSimilarity}), {
        converged: 1,
        rounds: 1
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes singletons with a zero budget, a partition at exhaustion, and stops on a fixed point', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const scene = {
      mode: 'labels' as const,
      labels: Uint32Array.of(7, 7, 7, 7),
      indices: Uint32Array.of(
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        2,
        1,
        0
      ),
      counts: Uint32Array.of(0, 0, 0, 3),
      capacity: 3
    };
    const input = {labels: fixture.view('uint32', scene.labels).view};
    const neighbors = {
      indices: fixture.view('uint32', scene.indices).view,
      counts: fixture.view('uint32', scene.counts).view,
      capacity: scene.capacity
    };
    const budgets = [0, 1, 8];
    const results = budgets.map(maximumIterations => {
      const result = makeOutput(fixture, scene.counts.length);
      fixture.graph.add(
        new GPUSplatSemanticComponents({
          id: `semantic-budget-${maximumIterations}`,
          mode: 'labels',
          input,
          neighbors,
          maximumIterations,
          output: result.output
        })
      );
      return result;
    });
    await fixture.run();
    const expected = computeSplatSemanticComponentsReference(scene);
    await results[0].check(
      {
        ...expected,
        componentIds: [0, 1, 2, 3],
        componentSizes: [1, 1, 1, 1],
        componentCount: 4,
        complete: 0
      },
      {converged: 0, rounds: 0}
    );
    // Row 3 hooks to row 2, then lowers parent[2] first to 1 and then to 0 in the same round.
    // Row 1 remains its own root until the next hook.
    await results[1].check(
      {
        ...expected,
        componentIds: [0, 1, 0, 0],
        componentSizes: [3, 1, 3, 3],
        componentCount: 2,
        complete: 0
      },
      {converged: 0, rounds: 1}
    );
    expect(expected.componentIds).toEqual([0, 0, 0, 0]);
    await results[2].check(expected, {converged: 1, rounds: 3});
  } finally {
    fixture.destroy();
  }
});

it('flattens a seeded non-flat parent forest into the original parent view', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const parents = fixture.view(
      'uint32',
      Uint32Array.of(0, 0, 1, 2, 3, 4, 5, 6, 7, 9, 9, MISSING_COMPONENT),
      8
    );
    const gate = createWGSLDispatchGate(fixture.graph, {
      id: 'seeded-forest-gate',
      operation: 'seeded-forest',
      shapes: [[parents.view.length, COMPONENT_WORKGROUP_SIZE]]
    });
    fixture.graph.add(
      createWGSLKernelNode(fixture.graph, {
        id: 'seeded-forest-arm',
        operation: 'seeded-forest',
        invocationCount: 1,
        bindings: [gate.binding],
        body: gate.armWGSL
      })
    );
    fixture.graph.add(
      getWeakComponentFlattenNodes(
        fixture.graph,
        'seeded-forest',
        'seeded-forest',
        parents.view,
        gate.getGate(0)
      )
    );
    await fixture.run();
    expect(await readIntegers(parents.buffer, 8)).toEqual([
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      9,
      9,
      MISSING_COMPONENT
    ]);
  } finally {
    fixture.destroy();
  }
});

it('publishes every status for an empty scene and still propagates the supplied certificate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const counts = new Uint32Array();
    const indices = new Uint32Array();
    const scores = new Float32Array();
    const inputComplete = fixture.view('uint32', Uint32Array.of(0), 8);
    const result = makeOutput(fixture, 0);
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'scores',
        input: {
          scores: fixture.view('float32', scores).view,
          status: {complete: inputComplete.view}
        },
        neighbors: {
          indices: fixture.view('uint32', indices).view,
          counts: fixture.view('uint32', counts).view,
          capacity: 1
        },
        output: result.output
      })
    );
    for (const certificate of [0, 1]) {
      inputComplete.buffer.write(Uint32Array.of(certificate), 8);
      await fixture.run();
      await result.check(
        computeSplatSemanticComponentsReference({
          mode: 'scores',
          scores,
          minimumSimilarity: 0.5,
          counts,
          indices,
          capacity: 1,
          inputComplete: certificate
        }),
        {converged: 1, rounds: 0}
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('consumes feature lifting directly and preserves its published words bit for bit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 5;
    const cameraParameters = fixture.view(
      'float32',
      getGPUSplatCameraParameterValues({
        kind: 'orthographic',
        viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        principalPoint: [0.5, 0.5],
        pixelSize: [1, 1],
        near: 0.25,
        far: 10
      })
    ).view;
    const sceneMask = Uint32Array.of(1, 1, 0, 1, 1);
    const mask = fixture.view('uint32', sceneMask).view;
    const rotations = fixture.view('float32', new Float32Array(rowCount * 4));
    rotations.buffer.write(
      Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)
    );
    const frame = new GPUSplatFrame({
      width: 1,
      height: 1,
      tileSize: 1,
      cameraKind: 'orthographic',
      cameraParameters,
      scene: {
        positions: fixture.view(
          'float32x3',
          Float32Array.of(0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0, 5)
        ).view,
        scales: fixture.view('float32x3', new Float32Array(rowCount * 3).fill(1)).view,
        rotations: fixture.graph.createDataView(rotations.view.buffer, {
          format: 'float32x4',
          length: rowCount
        }),
        opacities: fixture.view('float32', new Float32Array(rowCount).fill(0.25)).view,
        mask
      },
      output: {
        records: fixture.view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE))
          .view,
        tileOffsets: fixture.view('uint32', new Uint32Array(2)).view,
        sceneRows: fixture.view('uint32', new Uint32Array(rowCount)).view,
        status: {
          count: fixture.view('uint32', Uint32Array.of(0)).view,
          requiredCount: fixture.view('uint32', Uint32Array.of(0)).view,
          overflow: fixture.view('uint32', Uint32Array.of(0)).view
        }
      }
    });
    fixture.graph.add(frame);
    const values = fixture.view('float32', Float32Array.of(0.5, -1)).view;
    function addLifting(id: string) {
      const mean = fixture.view('float32', new Float32Array(rowCount * 2));
      const scores = fixture.view('float32', new Float32Array(rowCount));
      const labels = fixture.view('uint32', new Uint32Array(rowCount));
      const validity = fixture.view('uint32', new Uint32Array(rowCount));
      const weightSum = fixture.view('float32', new Float32Array(rowCount));
      const output = {
        mean: mean.view,
        scores: scores.view,
        labels: labels.view,
        validity: validity.view,
        weightSum: weightSum.view,
        status: {
          candidateOverflow: fixture.view('uint32', Uint32Array.of(99)).view,
          precisionCullCount: fixture.view('uint32', Uint32Array.of(99)).view,
          inputIncomplete: fixture.view('uint32', Uint32Array.of(99)).view,
          complete: fixture.view('uint32', Uint32Array.of(99)).view,
          approximation: fixture.view('uint32', Uint32Array.of(99)).view
        }
      };
      fixture.graph.add(
        new GPUSplatFeatureLifting({
          id,
          mode: 'feature',
          views: [{frame: frame.port, values}],
          featureCount: 2,
          query: values,
          output
        })
      );
      const readWords = () =>
        Promise.all(
          [mean, scores, labels, validity, weightSum].map(({buffer}) => readIntegers(buffer))
        );
      return {output, readWords};
    }
    const control = addLifting('semantic-control-lifting');
    const lifted = addLifting('semantic-component-lifting');
    const scene = {
      mode: 'labels' as const,
      labels: Uint32Array.of(1, 1, MISSING_COMPONENT, 1, 1),
      mask: sceneMask,
      counts: Uint32Array.of(0, 2, 1, 1, 0),
      capacity: 2,
      indices: Uint32Array.of(
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        0,
        2,
        3,
        MISSING_COMPONENT,
        4,
        MISSING_COMPONENT,
        MISSING_COMPONENT,
        MISSING_COMPONENT
      )
    };
    const result = makeOutput(fixture, rowCount);
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'labels',
        input: lifted.output,
        mask,
        neighbors: {
          counts: fixture.view('uint32', scene.counts).view,
          indices: fixture.view('uint32', scene.indices).view,
          capacity: scene.capacity
        },
        maximumIterations: 8,
        output: result.output
      })
    );
    await fixture.run();
    await result.check(computeSplatSemanticComponentsReference(scene));
    const liftedWords = await lifted.readWords();
    expect(liftedWords[2]).toEqual(Array.from(scene.labels));
    expect(liftedWords).toEqual(await control.readWords());
  } finally {
    fixture.destroy();
  }
});
