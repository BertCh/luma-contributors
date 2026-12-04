// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSplatSemanticComponents,
  type GPUSplatSemanticComponentsOutput
} from '../../../src/splat-analysis/feature-lifting/semantic-components/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {MISSING_COMPONENT} from './splat-semantic-components-reference';
import {
  COMPLETE_SEAM_COUNT,
  SEMANTIC_SEAM_PAGES,
  SEMANTIC_SEAM_PAIRS,
  computeSplatSemanticSeamsReference,
  concatenateSemanticPages,
  packSemanticNeighbors
} from './splat-semantic-seams-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;

function makeOutput(fixture: Fixture, rowCount: number) {
  const outputColumn = (length: number, offset: number) => {
    const column = fixture.view('uint32', new Uint32Array(length).fill(99), offset);
    return {
      ...column,
      read: async () => (await readIntegers(column.buffer, offset)).slice(0, length)
    };
  };
  const componentIds = outputColumn(rowCount, 20);
  const componentSizes = outputColumn(rowCount, 24);
  const statusColumns = {
    componentCount: outputColumn(1, 4),
    candidateOverflow: outputColumn(1, 8),
    inputIncomplete: outputColumn(1, 12),
    complete: outputColumn(1, 16),
    iterationCount: outputColumn(1, 20),
    converged: outputColumn(1, 24),
    iterationLimitReached: outputColumn(1, 28)
  };
  const output: GPUSplatSemanticComponentsOutput = {
    componentIds: componentIds.view,
    componentSizes: componentSizes.view,
    status: {
      componentCount: statusColumns.componentCount.view,
      candidateOverflow: statusColumns.candidateOverflow.view,
      inputIncomplete: statusColumns.inputIncomplete.view,
      complete: statusColumns.complete.view,
      iterationCount: statusColumns.iterationCount.view,
      converged: statusColumns.converged.view,
      iterationLimitReached: statusColumns.iterationLimitReached.view
    }
  };
  async function read() {
    const [ids, sizes, [count], [overflow], [incomplete], [complete], [rounds], [stable], [limit]] =
      await Promise.all([
        componentIds.read(),
        componentSizes.read(),
        statusColumns.componentCount.read(),
        statusColumns.candidateOverflow.read(),
        statusColumns.inputIncomplete.read(),
        statusColumns.complete.read(),
        statusColumns.iterationCount.read(),
        statusColumns.converged.read(),
        statusColumns.iterationLimitReached.read()
      ]);
    return {
      componentIds: ids,
      componentSizes: sizes,
      componentCount: count,
      candidateOverflow: overflow,
      inputIncomplete: incomplete,
      complete,
      iterationCount: rounds,
      converged: stable,
      iterationLimitReached: limit
    };
  }
  return {output, read};
}

function uploadPages(fixture: Fixture, pages: typeof SEMANTIC_SEAM_PAGES) {
  return pages.map(page => {
    const neighbors = packSemanticNeighbors(page.neighbors, page.capacity);
    return {
      input: {
        labels: fixture.view('uint32', Uint32Array.from(page.labels), 4).view,
        scores: fixture.view('float32', Float32Array.from(page.scores), 8).view,
        validity: fixture.view('uint32', Uint32Array.from(page.validity), 12).view
      },
      mask: fixture.view('uint32', Uint32Array.from(page.mask), 16).view,
      identities: fixture.view('uint32', Uint32Array.from(page.ids), 20),
      neighbors: {
        indices: fixture.view('uint32', neighbors.indices, 24).view,
        counts: fixture.view('uint32', neighbors.counts, 28).view,
        capacity: neighbors.capacity
      }
    };
  });
}

it.each([
  'labels',
  'scores'
] as const)('matches the concatenated one-page %s solver and the CPU walk with full and incomplete seams', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const initial = concatenateSemanticPages(
      SEMANTIC_SEAM_PAGES,
      SEMANTIC_SEAM_PAIRS,
      COMPLETE_SEAM_COUNT
    );
    // Replays only remove edges from this full fixture. Keep enough space for every retained edge.
    const flatCapacity = Math.max(1, ...initial.neighbors.map(links => links.length));
    const initialNeighbors = packSemanticNeighbors(initial.neighbors, flatCapacity);
    const pages = uploadPages(fixture, SEMANTIC_SEAM_PAGES);
    const pagePorts = pages.map(({identities, ...page}) => ({
      ...page,
      globalRowIds: identities.view
    }));
    const leftIds = fixture.view(
      'uint32',
      Uint32Array.from(SEMANTIC_SEAM_PAIRS, pair => pair[0]),
      4
    );
    const rightIds = fixture.view(
      'uint32',
      Uint32Array.from(SEMANTIC_SEAM_PAIRS, pair => pair[1]),
      8
    );
    const live = fixture.view('uint32', Uint32Array.of(COMPLETE_SEAM_COUNT), 12);
    const certificate = fixture.view('uint32', Uint32Array.of(1), 16);
    const seams = {
      leftIds: leftIds.view,
      rightIds: rightIds.view,
      status: {count: live.view, complete: certificate.view}
    };
    const cutoff = fixture.view('float32', Float32Array.of(0.5), 20);
    const fromPages = makeOutput(fixture, initial.ids.length);
    const settings = {maximumIterations: 12};
    const paged = {...settings, pages: pagePorts, seams, output: fromPages.output, id: 'paged'};
    fixture.graph.add(
      new GPUSplatSemanticComponents(
        mode === 'labels' ? {...paged, mode} : {...paged, mode, parameters: cutoff.view}
      )
    );

    const fromFlat = makeOutput(fixture, initial.ids.length);
    const indices = fixture.view('uint32', initialNeighbors.indices, 24);
    const counts = fixture.view('uint32', initialNeighbors.counts, 28);
    const single = {
      ...settings,
      id: 'flat',
      neighbors: {indices: indices.view, counts: counts.view, capacity: flatCapacity},
      mask: fixture.view('uint32', initial.mask, 8).view,
      input: {
        labels: fixture.view('uint32', initial.labels, 12).view,
        scores: fixture.view('float32', initial.scores, 16).view,
        validity: fixture.view('uint32', initial.validity, 20).view,
        status: {complete: certificate.view}
      },
      output: fromFlat.output
    };
    fixture.graph.add(
      new GPUSplatSemanticComponents(
        mode === 'labels' ? {...single, mode} : {...single, mode, parameters: cutoff.view}
      )
    );

    for (const [liveCount, seamComplete, minimumSimilarity] of [
      [COMPLETE_SEAM_COUNT, 1, 0.5],
      [COMPLETE_SEAM_COUNT - 1, 0, 0.5],
      [COMPLETE_SEAM_COUNT, 1, mode === 'scores' ? 0.75 : 0.5]
    ]) {
      const flat = concatenateSemanticPages(SEMANTIC_SEAM_PAGES, SEMANTIC_SEAM_PAIRS, liveCount);
      const flatNeighbors = packSemanticNeighbors(flat.neighbors, flatCapacity);
      indices.buffer.write(flatNeighbors.indices, 24);
      counts.buffer.write(flatNeighbors.counts, 28);
      live.buffer.write(Uint32Array.of(liveCount), 12);
      certificate.buffer.write(Uint32Array.of(seamComplete), 16);
      cutoff.buffer.write(Float32Array.of(minimumSimilarity), 20);
      await fixture.run();
      const [actual, legacy] = await Promise.all([fromPages.read(), fromFlat.read()]);
      const expected = computeSplatSemanticSeamsReference(
        SEMANTIC_SEAM_PAGES,
        SEMANTIC_SEAM_PAIRS,
        {mode, liveCount, seamComplete, minimumSimilarity}
      );

      const legacyInPageOrder = {
        componentIds: flat.ranks.map(rank => {
          const root = legacy.componentIds[rank];
          return root === MISSING_COMPONENT ? root : flat.ids[root];
        }),
        componentSizes: flat.ranks.map(rank => legacy.componentSizes[rank]),
        componentCount: legacy.componentCount,
        candidateOverflow: legacy.candidateOverflow,
        inputIncomplete: legacy.inputIncomplete,
        complete: legacy.complete
      };
      expect(legacyInPageOrder).toEqual(expected);
      expect(actual).toMatchObject({
        ...legacyInPageOrder,
        converged: 1,
        iterationLimitReached: 0
      });
      expect(legacy).toMatchObject({converged: 1, iterationLimitReached: 0});
      for (const iterationCount of [actual.iterationCount, legacy.iterationCount]) {
        expect(iterationCount).toBeGreaterThan(0);
        expect(iterationCount).toBeLessThanOrEqual(settings.maximumIterations);
      }
    }
    for (const [pageIndex, {identities}] of pages.entries()) {
      if (SEMANTIC_SEAM_PAGES[pageIndex].ids.length > 0) {
        expect(await readIntegers(identities.buffer, 20)).toEqual(
          SEMANTIC_SEAM_PAGES[pageIndex].ids
        );
      }
    }
    expect(await readIntegers(leftIds.buffer, 4)).toEqual(SEMANTIC_SEAM_PAIRS.map(pair => pair[0]));
    expect(await readIntegers(rightIds.buffer, 8)).toEqual(
      SEMANTIC_SEAM_PAIRS.map(pair => pair[1])
    );
  } finally {
    fixture.destroy();
  }
});

it('validates same-page, absent and ambiguous live endpoints and clears their evidence on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const pages = uploadPages(fixture, SEMANTIC_SEAM_PAGES);
    const left = fixture.view(
      'uint32',
      Uint32Array.from(SEMANTIC_SEAM_PAIRS, pair => pair[0]),
      4
    );
    const right = fixture.view(
      'uint32',
      Uint32Array.from(SEMANTIC_SEAM_PAIRS, pair => pair[1]),
      8
    );
    const count = fixture.view('uint32', Uint32Array.of(COMPLETE_SEAM_COUNT), 12);
    const requiredCount = fixture.view('uint32', Uint32Array.of(COMPLETE_SEAM_COUNT), 16);
    const overflow = fixture.view('uint32', Uint32Array.of(0), 20);
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0), 24);
    const inheritedComplete = fixture.view('uint32', Uint32Array.of(1), 28);
    const result = makeOutput(fixture, 9);
    const singletons = makeOutput(fixture, 9);
    const props = {
      mode: 'labels',
      maximumIterations: 12,
      pages: pages.map(({identities, ...page}, pageIndex) => ({
        ...page,
        input: {
          ...page.input,
          ...(pageIndex === 1 ? {status: {complete: inheritedComplete.view}} : {})
        },
        globalRowIds: identities.view
      })),
      seams: {
        leftIds: left.view,
        rightIds: right.view,
        status: {
          count: count.view,
          requiredCount: requiredCount.view,
          overflow: overflow.view,
          candidateOverflow: candidateOverflow.view
        }
      },
      output: result.output
    } as const;
    fixture.graph.add(new GPUSplatSemanticComponents(props));
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        ...props,
        id: 'zero-budget',
        maximumIterations: 0,
        output: singletons.output
      })
    );

    const options = {mode: 'labels', liveCount: COMPLETE_SEAM_COUNT} as const;
    const expected = computeSplatSemanticSeamsReference(
      SEMANTIC_SEAM_PAGES,
      SEMANTIC_SEAM_PAIRS,
      options
    );
    const badPairs = [[70, 12345], ...SEMANTIC_SEAM_PAIRS.slice(1, -1), [5, 0xfffffffe]] as const;
    left.buffer.write(
      Uint32Array.from(badPairs, pair => pair[0]),
      4
    );
    right.buffer.write(
      Uint32Array.from(badPairs, pair => pair[1]),
      8
    );
    count.buffer.write(Uint32Array.of(badPairs.length), 12);
    requiredCount.buffer.write(Uint32Array.of(badPairs.length), 16);
    await fixture.run();
    expect(await result.read()).toMatchObject(
      computeSplatSemanticSeamsReference(SEMANTIC_SEAM_PAGES, badPairs, {
        ...options,
        liveCount: badPairs.length
      })
    );

    const badPages = SEMANTIC_SEAM_PAGES.map((page, index) =>
      index === 2 ? {...page, ids: [70, 10, 55]} : page
    );
    // Both occurrences of 70 are on different pages from 5. Only ambiguity can raise seam loss.
    const ambiguousPairs = [[70, 5]] as const;
    left.buffer.write(Uint32Array.of(70), 4);
    right.buffer.write(Uint32Array.of(5), 8);
    count.buffer.write(Uint32Array.of(1), 12);
    requiredCount.buffer.write(Uint32Array.of(1), 16);
    pages[2].identities.buffer.write(Uint32Array.from(badPages[2].ids), 20);
    await fixture.run();
    expect(await result.read()).toMatchObject({
      ...computeSplatSemanticSeamsReference(badPages, ambiguousPairs, {...options, liveCount: 1}),
      candidateOverflow: 1,
      inputIncomplete: 1
    });
    pages[2].identities.buffer.write(Uint32Array.from(SEMANTIC_SEAM_PAGES[2].ids), 20);

    left.buffer.write(
      Uint32Array.from(SEMANTIC_SEAM_PAIRS, pair => pair[0]),
      4
    );
    right.buffer.write(
      Uint32Array.from(SEMANTIC_SEAM_PAIRS, pair => pair[1]),
      8
    );
    count.buffer.write(Uint32Array.of(COMPLETE_SEAM_COUNT - 1), 12);
    requiredCount.buffer.write(Uint32Array.of(COMPLETE_SEAM_COUNT), 16);
    await fixture.run();
    expect(await result.read()).toMatchObject(
      computeSplatSemanticSeamsReference(SEMANTIC_SEAM_PAGES, SEMANTIC_SEAM_PAIRS, {
        ...options,
        liveCount: COMPLETE_SEAM_COUNT - 1,
        requiredCount: COMPLETE_SEAM_COUNT
      })
    );
    count.buffer.write(Uint32Array.of(COMPLETE_SEAM_COUNT), 12);
    for (const [value, destination, offset] of [
      [1, overflow, 20],
      [1, candidateOverflow, 24],
      [0, inheritedComplete, 28]
    ] as const) {
      destination.buffer.write(Uint32Array.of(value), offset);
      await fixture.run();
      expect(await result.read()).toMatchObject({
        ...expected,
        candidateOverflow: value,
        inputIncomplete: 1 - value,
        complete: 0
      });
      destination.buffer.write(Uint32Array.of(1 - value), offset);
    }
    const tailByteOffset = COMPLETE_SEAM_COUNT * Uint32Array.BYTES_PER_ELEMENT;
    left.buffer.write(Uint32Array.of(60), 4 + tailByteOffset);
    right.buffer.write(Uint32Array.of(70), 8 + tailByteOffset);
    count.buffer.write(Uint32Array.of(SEMANTIC_SEAM_PAIRS.length + 1), 12);
    requiredCount.buffer.write(Uint32Array.of(SEMANTIC_SEAM_PAIRS.length), 16);
    await fixture.run();
    expect(await result.read()).toMatchObject({...expected, candidateOverflow: 1, complete: 0});

    count.buffer.write(Uint32Array.of(COMPLETE_SEAM_COUNT), 12);
    requiredCount.buffer.write(Uint32Array.of(COMPLETE_SEAM_COUNT), 16);
    await fixture.run();
    expect(await result.read()).toMatchObject(expected);
    expect(await singletons.read()).toEqual({
      componentIds: [900, 70, MISSING_COMPONENT, 60, 10, 55, 5, MISSING_COMPONENT, 0xfffffffe],
      componentSizes: [1, 1, 0, 1, 1, 1, 1, 0, 1],
      componentCount: 7,
      candidateOverflow: 0,
      inputIncomplete: 0,
      complete: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('rejects a removed seam loss view and reports contradictory seam counts on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const pages = uploadPages(fixture, [SEMANTIC_SEAM_PAGES[0], SEMANTIC_SEAM_PAGES[2]]);
    const leftIds = fixture.view('uint32', Uint32Array.of(70), 4).view;
    const rightIds = fixture.view('uint32', Uint32Array.of(60), 8).view;
    const count = fixture.view('uint32', Uint32Array.of(1), 12).view;
    const overflow = fixture.view('uint32', Uint32Array.of(1), 16);
    const requiredCount = fixture.view('uint32', Uint32Array.of(1), 20);
    const status: {count: typeof count; overflow?: typeof overflow.view} = {
      get count() {
        delete status.overflow;
        return count;
      },
      overflow: overflow.view
    };
    const result = makeOutput(fixture, 6);
    const props = {
      mode: 'labels',
      maximumIterations: 8,
      pages: pages.map(({identities, ...page}) => ({...page, globalRowIds: identities.view})),
      seams: {leftIds, rightIds},
      output: result.output
    } as const;
    expect(
      () =>
        new GPUSplatSemanticComponents({
          ...props,
          seams: {...props.seams, status}
        })
    ).toThrow('gpu-splat-semantic-components seams.status.overflow disappeared during capture');

    fixture.graph.add(
      new GPUSplatSemanticComponents({
        ...props,
        seams: {
          ...props.seams,
          status: {count, overflow: overflow.view, requiredCount: requiredCount.view}
        }
      })
    );
    for (const [overflowValue, required, candidateOverflow] of [
      [1, 1, 1],
      [0, 0, 1],
      [0, 1, 0]
    ]) {
      overflow.buffer.write(Uint32Array.of(overflowValue), 16);
      requiredCount.buffer.write(Uint32Array.of(required), 20);
      await fixture.run();
      expect(await result.read()).toMatchObject({
        componentIds: [10, 10, MISSING_COMPONENT, 10, 10, 55],
        componentSizes: [4, 4, 0, 4, 4, 1],
        componentCount: 2,
        candidateOverflow,
        inputIncomplete: 0,
        complete: 1 - candidateOverflow,
        converged: 1
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('rewrites empty batch words and checks whether any supplied seam is live', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const [{identities, ...page}] = uploadPages(fixture, [SEMANTIC_SEAM_PAGES[1]]);
    const input = fixture.view('uint32', Uint32Array.of(3), 4).view;
    const count = fixture.view('uint32', Uint32Array.of(1), 8);
    const result = makeOutput(fixture, 0);
    fixture.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'labels',
        pages: [{...page, globalRowIds: identities.view}],
        seams: {leftIds: input, rightIds: input, status: {count: count.view}},
        output: result.output
      })
    );
    for (const liveCount of [1, 0]) {
      count.buffer.write(Uint32Array.of(liveCount), 8);
      await fixture.run();
      expect(await result.read()).toEqual({
        componentIds: [],
        componentSizes: [],
        componentCount: 0,
        candidateOverflow: liveCount,
        inputIncomplete: 0,
        complete: 1 - liveCount,
        converged: 1,
        iterationCount: 0,
        iterationLimitReached: 0
      });
    }
  } finally {
    fixture.destroy();
  }
});
