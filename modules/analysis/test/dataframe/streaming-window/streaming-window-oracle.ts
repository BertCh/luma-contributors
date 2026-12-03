// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type StreamingWindowObservation = readonly [time: bigint, value: number, keep?: boolean];

export type StreamingWindowFrame = {
  start: bigint;
  end: bigint;
  reset?: boolean;
  /** Optional raw reset word bypassing the parameter packer for a malformed-frame test. */
  resetWord?: number;
  groups: readonly (readonly StreamingWindowObservation[])[];
};

export type StreamingWindowStatistics = {
  count: number;
  sum: bigint;
  sumOfSquares: bigint;
  minimum: number;
  maximum: number;
  validity: number;
};

/** Full recomputation over accepted history. This never stores or subtracts a running statistic. */
export function replayStreamingWindowOracle(
  frames: readonly StreamingWindowFrame[],
  groupCount: number,
  batchCapacity: number,
  residentCapacity: number
): {
  groups: StreamingWindowStatistics[];
  status: {complete: number; candidateOverflow: number; validity: number};
}[] {
  const emptyHistory = () =>
    Array.from({length: groupCount}, () => [] as StreamingWindowObservation[]);
  let history = emptyHistory();
  let previous: StreamingWindowFrame | undefined;
  function rowsInWindow(
    rows: readonly StreamingWindowObservation[],
    {start, end}: StreamingWindowFrame
  ): StreamingWindowObservation[] {
    return rows.filter(([time, , keep = true]) => keep && time >= start && time <= end);
  }

  return frames.map(frame => {
    const resetWord = frame.resetWord ?? Number(frame.reset ?? false);
    const reset = resetWord === 1;
    let valid =
      (resetWord === 0 || reset) &&
      frame.start <= frame.end &&
      (reset || (!!previous && frame.start >= previous.start && frame.end >= previous.end));
    let candidateOverflow = false;
    if (valid) {
      const candidateHistory = reset ? emptyHistory() : history.map(rows => rows.slice());
      for (const [groupIndex, rows] of frame.groups.entries()) {
        if (rows.length > batchCapacity) {
          valid = false;
          continue;
        }
        if (rows.some(([time, , keep = true]) => keep && time > frame.end)) {
          valid = false;
        }
        candidateHistory[groupIndex].push(...rowsInWindow(rows, frame));
        if (rowsInWindow(candidateHistory[groupIndex], frame).length > residentCapacity) {
          candidateOverflow = true;
        }
      }
      if (valid && !candidateOverflow) {
        history = candidateHistory;
        previous = frame;
      }
    }
    return {
      groups: history.map(rows => {
        const values = previous ? rowsInWindow(rows, previous).map(([, value]) => value) : [];
        return {
          count: values.length,
          sum: values.reduce((total, value) => total + BigInt(value), 0n),
          sumOfSquares: values.reduce((total, value) => total + BigInt(value) ** 2n, 0n),
          minimum: values.length ? Math.min(...values) : 0,
          maximum: values.length ? Math.max(...values) : 0,
          validity: Number(values.length > 0)
        };
      }),
      status: {
        complete: Number(valid && !candidateOverflow),
        candidateOverflow: Number(candidateOverflow),
        validity: Number(valid)
      }
    };
  });
}
