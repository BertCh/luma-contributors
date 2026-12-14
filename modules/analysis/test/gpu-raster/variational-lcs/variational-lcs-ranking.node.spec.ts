// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  GPUVariationalHyperbolicLCS,
  VARIATIONAL_LCS_STATUS_FIELDS,
  type GPUVariationalHyperbolicLCSProps,
  type GPUVariationalHyperbolicLCSStatus
} from '../../../src/raster-analysis/variational-lcs/gpu-variational-hyperbolic-lcs';
import {
  getGPUVariationalLCSRankingParameterValues,
  RANKING_STATUS_FIELDS,
  type GPUVariationalLCSRanking,
  type GPUVariationalLCSRankingStatus
} from '../../../src/raster-analysis/variational-lcs/ranking/variational-lcs-ranking-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeLCSRankingReference,
  getCurveDistance,
  makeLCSParallelRankingFixture,
  makeLCSSaddleRankingFixture,
  rankLCSCurvesOnCPU
} from './variational-lcs-ranking-reference';

function createProps(seedCount = 6) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const words = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
  const floats = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const pairs = (name: string, length: number) =>
    createTransientView(graph, name, 'float32x2', length);
  const {grid} = makeLCSParallelRankingFixture();
  const cellCount = grid.width * grid.height;
  const ranking: GPUVariationalLCSRanking = {
    parameters: floats('ranking-parameters', 1),
    output: {
      positions: pairs('ranked-positions', 32),
      offsets: words('ranked-offsets', 7),
      sourceFeatureRows: words('ranked-source-rows', 6),
      scores: floats('ranked-scores', 6),
      status: Object.fromEntries(
        RANKING_STATUS_FIELDS.map(name => [name, words(`ranked-${name}`)])
      ) as GPUVariationalLCSRankingStatus
    }
  };
  const props: GPUVariationalHyperbolicLCSProps = {
    grid,
    seeds: pairs('seeds', seedCount),
    positions: pairs('endpoint-map', cellCount),
    parameters: floats('frame-parameters', 12),
    maximumIterations: 256,
    output: {
      eigenvalues: pairs('eigenvalues', cellCount),
      eigenvectors: createTransientView(graph, 'eigenvectors', 'float32x4', cellCount),
      conditionMask: words('condition-mask', cellCount),
      validity: words('condition-validity', cellCount),
      lines: {
        positions: pairs('positions', 32),
        offsets: words('offsets', 7),
        sourceFeatureRows: words('source-rows', 6)
      },
      status: Object.fromEntries(
        VARIATIONAL_LCS_STATUS_FIELDS.map(name => [name, words(name)])
      ) as GPUVariationalHyperbolicLCSStatus
    },
    ranking
  };
  return {graph, props, ranking, pairs, words, floats};
}

describe('variational LCS curve ranking', () => {
  const prefix = 'variational-hyperbolic-lcs ';

  it('refuses incompatible ranked ports, shapes, status fields and storage aliases', () => {
    const {props, ranking, pairs, words, floats} = createProps();
    const {output} = ranking;
    const cases: [Partial<GPUVariationalHyperbolicLCSProps>, string][] = [
      [
        {seeds: pairs('too-many-seeds', 129)},
        'seeds length with ranking must be an integer in [0, 128]'
      ],
      [
        {ranking: {...ranking, output: null!}},
        'ranking.output must supply positions, offsets, sourceFeatureRows, scores and status'
      ],
      [
        {ranking: {...ranking, output: {...output, status: null!}}},
        'ranking.output.status must supply the ranked cardinality and diagnostic scalars'
      ],
      [
        {ranking: {...ranking, parameters: floats('long-parameters', 2)}},
        'ranking.parameters must have 1 rows'
      ],
      [
        {
          ranking: {
            ...ranking,
            parameters: words('word-parameters') as unknown as GraphDataView<'float32'>
          }
        },
        'ranking.parameters must be packed, uint32-aligned float32'
      ],
      [
        {
          ranking: {
            ...ranking,
            output: {
              ...output,
              positions: floats(
                'flat-ranked-positions',
                64
              ) as unknown as GraphDataView<'float32x2'>
            }
          }
        },
        'ranking.output.positions must be packed, uint32-aligned float32x2'
      ],
      [
        {ranking: {...ranking, output: {...output, offsets: words('short-offsets', 6)}}},
        'ranking.output.offsets must have 7 rows'
      ],
      [
        {ranking: {...ranking, output: {...output, scores: floats('short-scores', 5)}}},
        'ranking.output.scores must have 6 rows'
      ],
      [
        {
          ranking: {
            ...ranking,
            output: {...output, sourceFeatureRows: words('long-source-rows', 129)}
          }
        },
        'ranking.output.sourceFeatureRows length must be an integer in [0, 128]'
      ],
      [
        {ranking: {...ranking, output: {...output, positions: pairs('long-positions', 65_665)}}},
        'ranking.output.positions length must be an integer in [0, 65664]'
      ],
      [
        {
          ranking: {
            ...ranking,
            output: {...output, status: {...output.status, complete: words('long-complete', 2)}}
          }
        },
        'ranking.output.status.complete must have 1 rows'
      ],
      [
        {
          ranking: {
            ...ranking,
            output: {
              ...output,
              status: {
                ...output.status,
                candidateOverflow: words('unsupported')
              } as GPUVariationalLCSRankingStatus
            }
          }
        },
        'ranking.output.status.candidateOverflow is unsupported'
      ]
    ];
    for (const [patch, message] of cases) {
      expect(() => new GPUVariationalHyperbolicLCS({...props, ...patch})).toThrow(prefix + message);
    }
    expect(
      () =>
        new GPUVariationalHyperbolicLCS({
          ...props,
          ranking: {...ranking, output: {...output, positions: props.output.lines.positions}}
        })
    ).toThrow(/variational-hyperbolic-lcs .*logical byte ranges must not overlap/);
  });

  it('packs one nonnegative finite float32 tolerance', () => {
    expect([...getGPUVariationalLCSRankingParameterValues()]).toEqual([0]);
    expect([...getGPUVariationalLCSRankingParameterValues({distanceTolerance: 0.125})]).toEqual([
      0.125
    ]);
    for (const distanceTolerance of [-1, NaN, Infinity, 1e40]) {
      expect(() => getGPUVariationalLCSRankingParameterValues({distanceTolerance})).toThrow(
        prefix + 'ranking.distanceTolerance must be a finite number in [0, Infinity]'
      );
    }
    expect(() => getGPUVariationalLCSRankingParameterValues({}, new Float32Array(0))).toThrow(
      prefix + 'ranking parameter destination length must be an integer in [1, 4294967295]'
    );
  });

  it('accepts cross-realm ranked status records and rejects caller fields below the root', () => {
    const {graph, props, ranking} = createProps();
    const {output} = ranking;
    const construct = (status: GPUVariationalLCSRankingStatus) =>
      new GPUVariationalHyperbolicLCS({
        ...props,
        ranking: {...ranking, output: {...output, status}}
      });
    const foreignStatus = (expression: string) =>
      runInNewContext(expression, {status: output.status}) as GPUVariationalLCSRankingStatus;
    try {
      const plain = foreignStatus('({...status})');
      expect(Object.getPrototypeOf(plain)).not.toBe(Object.prototype);
      const contributor = construct(plain);
      for (const name of RANKING_STATUS_FIELDS) {
        expect(contributor.props.ranking?.output.status[name]).toBe(output.status[name]);
      }

      const inherited = foreignStatus('Object.create({...status})');
      expect(construct(inherited).props.ranking?.output.status.complete).toBe(
        output.status.complete
      );
      const unknownOwn = foreignStatus('({...status, candidateOverflow: status.overflow})');
      expect(() => construct(unknownOwn)).toThrow(
        prefix + 'ranking.output.status.candidateOverflow is unsupported'
      );
      const unknownInherited = foreignStatus(`
        Object.assign(Object.create({get toString() { throw new Error('unexpected getter read'); }}), status)
      `);
      expect(() => construct(unknownInherited)).toThrow(
        prefix + 'ranking.output.status.toString is unsupported'
      );
    } finally {
      graph.device.destroy();
    }
  });

  it('captures ranked views and declares bounded kernels at the maximum shape', () => {
    const {graph, props, ranking, words} = createProps(128);
    const contributor = new GPUVariationalHyperbolicLCS(props);
    const originalCount = ranking.output.status.count;
    ranking.output.status.count = words('replacement-count');
    props.ranking = undefined;
    expect(contributor.props.ranking?.output.status.count).toBe(originalCount);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${prefix.trim()}-score-curves`)).toContain(
      'TRACE_WORD_STRIDE: u32 = 1028u'
    );
    expect(sources.get(`${prefix.trim()}-compare-curves`)).toContain('SEED_COUNT: u32 = 128u');
    expect(sources.get(`${prefix.trim()}-compare-curves`)).toContain(
      'secondSegments, orientation != 0u'
    );
  });

  it('checks both orientations and both breakpoint sets, then suppresses only against representatives', () => {
    const first = [
      [0, 0],
      [0.5, 0],
      [2, 0]
    ] as const;
    const reverse = [
      [2, 0],
      [0, 0]
    ] as const;
    const bowed = [
      [0, 0],
      [1, 0.5],
      [2, 0]
    ] as const;
    expect(getCurveDistance(first, reverse)).toBe(0);
    expect(getCurveDistance(reverse, bowed)).toBe(0.5);
    const tinyBow = [
      [-1, -1],
      [0, 2 ** -26],
      [1, 1]
    ] as const;
    expect(
      getCurveDistance(
        [
          [-1, -1],
          [1, 1]
        ],
        tinyBow
      )
    ).toBeGreaterThan(0);
    const boundaryCurve = Array.from({length: 8}, (_, column) => [column, 7] as const);
    expect(
      getCurveDistance(boundaryCurve, [
        [0, 0],
        [7, 0]
      ])
    ).toBe(7);
    const curves = [0, 0.125, 0.25].map((height, seedRow) => ({
      seedRow,
      points: [
        [0, height],
        [2, height]
      ] as const,
      normalStretchSquared: [5, 5]
    }));
    const ranked = rankLCSCurvesOnCPU(curves, 0.125);
    expect(ranked.map(curve => curve.seedRow)).toEqual([0, 2]);
  });

  it('uses the float32 score key before the seed-row tie break', () => {
    const points = [
      [0, 0],
      [2, 0]
    ] as const;
    const ranked = rankLCSCurvesOnCPU(
      [
        {seedRow: 0, points, normalStretchSquared: [4, 5]},
        {seedRow: 1, points, normalStretchSquared: [4 + 2 ** -24, 6]}
      ],
      0
    );
    expect(ranked.map(curve => curve.seedRow)).toEqual([0]);
    expect(ranked[0].score).toBe(4);
  });

  it('ranks parallel ridges by strength and collapses repeated and nearby seeds', () => {
    const reference = computeLCSRankingReference(makeLCSParallelRankingFixture(), 0.125);
    expect(
      reference.representatives.map(curve => [curve.seedRow, curve.score, curve.points.length])
    ).toEqual([
      [3, 16, 9],
      [0, 9, 9]
    ]);
  });

  it('uses the weakest part of the saddle trace instead of the stretch at the seed', () => {
    const reference = computeLCSRankingReference(makeLCSSaddleRankingFixture(), 0);
    expect(
      reference.representatives.map(curve => [curve.seedRow, curve.score, curve.points.length])
    ).toEqual([
      [2, 0.75 * (87 / 32) ** 2 + 0.25 * (91 / 32) ** 2, 8],
      [0, (87 / 32) ** 2, 9]
    ]);
  });
});
