// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type TaskKind = 'statistic' | 'classification';

type TaskResult = {
  /** The test oracle represents missing result rows as undefined. */
  rows: readonly (number | undefined)[];
  complete: boolean;
};

type CandidateResult = {
  result: TaskResult;
  encodedByteLength: number;
  approximate: boolean;
  complete?: boolean;
};

export function evaluateCodecChoices(
  kind: TaskKind,
  tolerance: number,
  reference: TaskResult,
  candidates: readonly CandidateResult[]
) {
  const packedTolerance = Math.fround(tolerance);
  const validTolerance =
    Number.isFinite(packedTolerance) &&
    packedTolerance >= 0 &&
    (kind !== 'classification' || packedTolerance <= 1);
  const toleranceUnits = validTolerance ? float32Units(packedTolerance) : 0n;
  const table = candidates.map(({result, encodedByteLength, complete}, index) => {
    const pairs =
      reference.complete && result.complete && complete !== false
        ? reference.rows
            .map((value, row) => [value, result.rows[row]] as const)
            .filter(pair => pair.some(value => value !== undefined))
        : [];
    const count = pairs.length;
    const mismatches = pairs.filter(([first, second]) => first !== second).length;
    const error =
      count === 0
        ? NaN
        : Math.fround(
            kind === 'classification'
              ? mismatches / count
              : Math.max(
                  ...pairs.map(([first, second]) =>
                    first === undefined || second === undefined
                      ? Infinity
                      : Math.abs(first - second)
                  )
                )
          );
    const passes =
      count !== 0 &&
      validTolerance &&
      (kind === 'classification'
        ? BigInt(mismatches) << 149n <= BigInt(count) * toleranceUnits
        : pairs.every(([first, second]) => {
            if (first === undefined || second === undefined) return false;
            const difference = float32Units(first) - float32Units(second);
            return difference >= -toleranceUnits && difference <= toleranceUnits;
          }));
    return {
      index,
      encodedByteLength,
      count,
      error,
      validity: Number(count > 0),
      withinTolerance: Number(passes)
    };
  });
  const winner = table
    .filter(row => row.withinTolerance === 1)
    .sort(
      (first, second) =>
        first.encodedByteLength - second.encodedByteLength || first.index - second.index
    )[0];
  return {
    table,
    selectedCandidateIndex: winner?.index ?? 0xffffffff,
    complete: Number(validTolerance && table.every(row => row.validity === 1)),
    validity: Number(Boolean(winner)),
    approximation: Number(winner !== undefined && candidates[winner.index].approximate)
  };
}

/** Exact signed multiples of the smallest binary32 subnormal, 2^-149. */
function float32Units(value: number): bigint {
  const bits = new Uint32Array(Float32Array.of(value).buffer)[0];
  const exponent = (bits >>> 23) & 255;
  const fraction = bits & 0x7fffff;
  const mantissa = BigInt(exponent === 0 ? fraction : fraction + 2 ** 23);
  const magnitude = mantissa << BigInt(Math.max(exponent - 1, 0));
  return bits >>> 31 ? -magnitude : magnitude;
}

export function getMaximumTaskResult(
  values: ArrayLike<number>,
  validity: ArrayLike<number>
): TaskResult {
  const present = Array.from(values).filter(
    (value, index) => validity[index] !== 0 && Number.isFinite(value)
  );
  return {rows: [present.length ? Math.max(...present) : undefined], complete: true};
}

export function classifyTaskResult(
  values: ArrayLike<number>,
  validity: ArrayLike<number>,
  threshold: number,
  retainOnlyAbove = false
): TaskResult {
  return {
    rows: Array.from(values, (value, index) =>
      validity[index] !== 0 && Number.isFinite(value) && (!retainOnlyAbove || value >= threshold)
        ? Number(value >= threshold)
        : undefined
    ),
    complete: true
  };
}
