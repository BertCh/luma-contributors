// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {maximizeVecchiaLogLikelihood} from '../../../src/gpu-spatial-analysis/spatial-interpolation/vecchia-fisher-fit';

describe('maximizeVecchiaLogLikelihood', () => {
  it.each([1, 2, 3])('checks a completed initial simplex with budget %i', async budget => {
    const evaluated: (readonly number[])[] = [];
    const result = await maximizeVecchiaLogLikelihood({
      initial: [0],
      maximumEvaluations: budget,
      evaluate: point => {
        evaluated.push(point);
        return 7;
      }
    });
    expect(evaluated).toEqual(budget === 1 ? [[0]] : [[0], [0.5]]);
    expect(result).toEqual({
      values: [0],
      logLikelihood: 7,
      evaluationCount: Math.min(2, budget),
      converged: budget >= 2,
      iterationLimitReached: budget < 2
    });
  });

  it('checks the simplex after a reflection spends the last evaluation', async () => {
    const scores = [7, 6.995, 0, 6.995];
    let evaluations = 0;
    const result = await maximizeVecchiaLogLikelihood({
      initial: [0, 0],
      maximumEvaluations: scores.length,
      evaluate: () => scores[evaluations++]
    });
    expect(evaluations).toBe(scores.length);
    expect(result).toEqual({
      values: [0, 0],
      logLikelihood: 7,
      evaluationCount: scores.length,
      converged: true,
      iterationLimitReached: false
    });
  });

  it.each([1, 2, 3, 4, 5, 6])('uses exactly %i evaluations on a rising objective', async budget => {
    const evaluated: {point: readonly number[]; value: number}[] = [];
    const result = await maximizeVecchiaLogLikelihood({
      initial: [0, 0],
      maximumEvaluations: budget,
      evaluate: point => {
        const value = point[0] + point[1];
        evaluated.push({point, value});
        return value;
      }
    });
    expect(evaluated).toHaveLength(budget);
    expect(result.evaluationCount).toBe(budget);
    expect(result.iterationLimitReached).toBe(true);
    expect(result.converged).toBe(false);
    const best = evaluated.reduce((previous, current) =>
      current.value > previous.value ? current : previous
    );
    expect(result.values).toEqual(best.point);
    expect(result.logLikelihood).toBe(best.value);
  });

  it.each([4, 5, 6])('limits a contraction and shrink to %i evaluations', async budget => {
    const expectedPoints = [
      [0, 0],
      [0.5, 0],
      [0, 0.5],
      [0.5, -0.5],
      [0.125, 0.25],
      [0.25, 0]
    ];
    const scores = [10, 2, 1, 0, 0, 20];
    const evaluated: (readonly number[])[] = [];
    const result = await maximizeVecchiaLogLikelihood({
      initial: [0, 0],
      maximumEvaluations: budget,
      evaluate: async point => {
        evaluated.push(point);
        return scores[evaluated.length - 1];
      }
    });
    expect(evaluated).toEqual(expectedPoints.slice(0, budget));
    expect(result.evaluationCount).toBe(budget);
    expect(result.values).toEqual(budget === 6 ? [0.25, 0] : [0, 0]);
    expect(result.logLikelihood).toBe(budget === 6 ? 20 : 10);
    expect(result.iterationLimitReached).toBe(true);
  });

  it.each([
    0,
    -1,
    1.5,
    NaN,
    Infinity,
    Number.MAX_SAFE_INTEGER + 1
  ])('rejects an invalid budget of %s before evaluating', async budget => {
    let evaluationCount = 0;
    await expect(
      maximizeVecchiaLogLikelihood({
        initial: [0, 0],
        maximumEvaluations: budget,
        evaluate: () => {
          evaluationCount++;
          return 0;
        }
      })
    ).rejects.toThrow(
      /^maximizeVecchiaLogLikelihood.*maximumEvaluations.*integer in \[1, 9007199254740991\]/
    );
    expect(evaluationCount).toBe(0);
  });
});
