// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const MISSING_RANK = 0xffffffff;

export function makeOrdinalPanel(
  rowCount: number,
  kind: 'cycle' | 'disconnected' | 'missing' | 'single',
  periodCount = 2
) {
  // Each period is a permutation for the cycle/disconnected cases. In the disconnected case
  // state zero is absorbing, and states 1 through rowCount - 1 form a separate closed cycle.
  const ranks = Uint32Array.from({length: rowCount * periodCount}, (_, index) => {
    const row = index % rowCount;
    const period = Math.floor(index / rowCount);
    if (kind === 'missing' || (kind === 'single' && row !== 0)) return MISSING_RANK;
    if (kind === 'single') return row;
    if (kind === 'disconnected') {
      return row === 0 ? 0 : 1 + ((row - 1 + period) % (rowCount - 1));
    }
    return (row + period) % rowCount;
  });
  const values = Float32Array.from(ranks, rank => (rank === MISSING_RANK ? NaN : rowCount - rank));
  return {values, ranks, rowCount, periodCount, stateCount: rowCount};
}

/** Alternate the even and odd adjacent pairs, creating bidirectional support along a line. */
export function makePivotTilePanel() {
  const rowCount = 258;
  const periodCount = 3;
  const ranks = Uint32Array.from({length: rowCount * periodCount}, (_, index) => {
    const row = index % rowCount;
    const period = Math.floor(index / rowCount);
    if (period === 0) return row;
    const firstSwap = row ^ 1;
    if (period === 1 || firstSwap === 0 || firstSwap === rowCount - 1) return firstSwap;
    return firstSwap % 2 === 0 ? firstSwap - 1 : firstSwap + 1;
  });
  const values = Float32Array.from(ranks, rank => rowCount - rank);
  return {values, ranks, rowCount, periodCount, stateCount: rowCount};
}

export function makeAveragePanel(kind: 'interpolated' | 'drains' | 'entered-only') {
  const rowCount = 33;
  const stateCount = 65;
  // The three declarations give the values and their independently enumerated doubled ranks:
  // all 33 tied; 31 tied plus two distinct lows; 31 tied plus two tied lows.
  const allTied = {values: new Array<number>(33).fill(-2), ranks: new Array<number>(33).fill(32)};
  const distinctLows = {
    values: [...new Array<number>(31).fill(0), -2, -4],
    ranks: [...new Array<number>(31).fill(30), 62, 64]
  };
  const tiedLows = {
    values: [...new Array<number>(31).fill(0), -4, -4],
    ranks: [...new Array<number>(31).fill(30), 63, 63]
  };
  const periods =
    kind === 'drains'
      ? [distinctLows, tiedLows, allTied, tiedLows]
      : kind === 'entered-only'
        ? [allTied, distinctLows]
        : [allTied, distinctLows, allTied];
  const values = Float32Array.from(periods.flatMap(period => period.values));
  if (kind === 'interpolated') {
    // Two endpoints of -2 reconstruct state 62 in the middle period.
    values[rowCount + 31] = NaN;
  }
  const ranks = Uint32Array.from(periods.flatMap(period => period.ranks));
  return {values, ranks, rowCount, periodCount: periods.length, stateCount};
}

/** Stationarity from P-transpose minus identity with the last equation replaced by sum(pi)=1. */
function solveStationary(
  states: number[],
  probabilities: Float64Array,
  stateCount: number
): number[] {
  const size = states.length;
  const equations = states.map((destination, equation) => [
    ...states.map((origin, column) =>
      equation === size - 1
        ? 1
        : probabilities[origin * stateCount + destination] - Number(equation === column)
    ),
    Number(equation === size - 1)
  ]);
  for (let column = 0; column < size; column++) {
    let best = column;
    for (let equation = column + 1; equation < size; equation++) {
      if (Math.abs(equations[equation][column]) > Math.abs(equations[best][column])) {
        best = equation;
      }
    }
    [equations[column], equations[best]] = [equations[best], equations[column]];
    const divisor = equations[column][column];
    if (Math.abs(divisor) < 1e-12)
      throw new Error('stationary oracle encountered a singular system');
    for (let entry = column; entry <= size; entry++) equations[column][entry] /= divisor;
    for (let equation = 0; equation < size; equation++) {
      if (equation === column) continue;
      const scale = equations[equation][column];
      for (let entry = column; entry <= size; entry++) {
        equations[equation][entry] -= scale * equations[column][entry];
      }
    }
  }
  return equations.map(equation => equation[size]);
}

/** Count known rank pairs, test directed reachability, then solve the constrained linear system. */
export function getRankDiagnosticsOracle(panel: ReturnType<typeof makeOrdinalPanel>) {
  const {ranks, rowCount, stateCount} = panel;
  const counts = new Uint32Array(stateCount ** 2);
  const rowTotals = new Uint32Array(stateCount);
  const statesSeen = new Set<number>();
  let ignored = 0;
  for (let index = 0; index < ranks.length - rowCount; index++) {
    const origin = ranks[index];
    const destination = ranks[index + rowCount];
    if (origin === MISSING_RANK || destination === MISSING_RANK) {
      ignored++;
    } else {
      counts[origin * stateCount + destination]++;
      rowTotals[origin]++;
      statesSeen.add(origin);
      statesSeen.add(destination);
    }
  }
  const stateSparsity = [
    rowTotals.filter(count => count > 0 && count < 5).length,
    rowTotals.filter(count => count === 0).length
  ];
  const probabilities = Float64Array.from(
    counts,
    (count, index) => count / (rowTotals[Math.floor(index / stateCount)] || 1)
  );

  const states = [...statesSeen].sort((first, second) => first - second);
  const steadyStates = new Array<number>(stateCount).fill(NaN);
  if (states.length === 0) {
    return {counts, rowTotals, ignored, probabilities, stateSparsity, steadyStates, converged: 1};
  }
  const connected = [false, true].every(reverse => {
    const visited = new Set([states[0]]);
    const pending = [states[0]];
    while (pending.length) {
      const state = pending.pop()!;
      for (const other of states) {
        const address = reverse ? other * stateCount + state : state * stateCount + other;
        if (counts[address] && !visited.has(other)) {
          visited.add(other);
          pending.push(other);
        }
      }
    }
    return visited.size === states.length;
  });
  const converged = Number(connected && states.every(state => rowTotals[state] > 0));
  if (converged) {
    steadyStates.fill(0);
    const solution = solveStationary(states, probabilities, stateCount);
    for (const [index, state] of states.entries()) steadyStates[state] = solution[index];
  }
  return {counts, rowTotals, ignored, probabilities, stateSparsity, steadyStates, converged};
}
