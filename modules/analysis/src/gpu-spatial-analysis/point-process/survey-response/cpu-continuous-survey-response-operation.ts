// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../../analysis-core/operations/contributor-output-declarations';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  CONTINUOUS_SURVEY_RESPONSE_ID,
  MINIMUM_NORMAL_SURVEY_PROBABILITY,
  MISSING_SURVEY_ROW,
  SURVEY_RESPONSE_STATUS_FIELDS,
  type SurveyResponseStatusField,
  validateSurveyResponseShape
} from './continuous-survey-response-layout';
import {
  getSurveyResponseOperationLayout,
  type ContinuousSurveyResponseOperationProps
} from './gpu-continuous-survey-response-operation';

export type CPUContinuousSurveyResponseInputs = {
  provenance: Uint32Array;
  waveStatus: Uint32Array;
  strata: Uint32Array;
  mask: Uint32Array;
  frameIds?: Uint32Array;
  inclusionProbabilities?: Float32Array;
};

export type CPUContinuousSurveyResponseOutput = {
  sourceRows: Uint32Array;
  strata: Uint32Array;
  inclusionProbabilities: Float32Array;
  status: Record<SurveyResponseStatusField, Uint32Array>;
};

type SurveyResponseShape = Pick<
  ContinuousSurveyResponseOperationProps,
  'id' | 'waves' | 'capacity' | 'stratumCount' | 'outputCapacity'
>;

/**
 * Resolve the continuous survey's ordered response policy on resident CPU arrays.
 *
 * What differs from the GPU contributor:
 * - A set tracks finite identities and a map holds quotas, so the GPU's 1024-slot and
 *   64-stratum private-work bounds do not apply. Published indices and counts still fit uint32.
 */
export function computeContinuousSurveyResponseOnCPU(
  input: CPUContinuousSurveyResponseInputs,
  shape: SurveyResponseShape
): CPUContinuousSurveyResponseOutput {
  const {waves, capacity, stratumCount, outputCapacity} = shape;
  const id = shape.id ?? CONTINUOUS_SURVEY_RESPONSE_ID;
  const {provenance, waveStatus, strata, mask, frameIds, inclusionProbabilities} = input;
  validateSurveyResponseShape(
    id,
    shape,
    frameIds !== undefined,
    inclusionProbabilities !== undefined,
    'cpu'
  );
  const rowCount = waves * capacity;
  for (const [name, rows, expected] of [
    ['provenance', provenance, 4 * rowCount],
    ['waveStatus', waveStatus, 4 * waves],
    ['strata', strata, rowCount],
    ['mask', mask, rowCount]
  ] as const) {
    validateRequirement(
      id,
      rows?.length === expected,
      `${name} must have exactly ${expected} elements`
    );
  }
  for (const [name, rows, expected] of [
    ['frameIds', frameIds, rowCount],
    ['inclusionProbabilities', inclusionProbabilities, rowCount]
  ] as const) {
    if (rows !== undefined) {
      validateRequirement(
        id,
        rows?.length === expected,
        `${name} must have exactly ${expected} elements`
      );
    }
  }

  const output: CPUContinuousSurveyResponseOutput = {
    sourceRows: new Uint32Array(outputCapacity).fill(MISSING_SURVEY_ROW),
    strata: new Uint32Array(outputCapacity).fill(MISSING_SURVEY_ROW),
    inclusionProbabilities: new Float32Array(outputCapacity).fill(NaN),
    status: {
      count: Uint32Array.of(0),
      requiredCount: Uint32Array.of(0),
      overflow: Uint32Array.of(0),
      complete: Uint32Array.of(0),
      unresolvedCount: Uint32Array.of(0),
      inputIncomplete: Uint32Array.of(0)
    }
  };
  const {status} = output;
  const remaining = new Map<number, number>();
  const primaryUnits = new Set<string>();
  const roleOf = (row: number) => provenance[4 * row + 3];
  const unitOf = (row: number) => `${strata[row]}:${frameIds?.[row]}`;
  const isUsableWave = (wave: number): boolean => {
    const statusWord = 4 * wave;
    const [written, required, expectedRandomCount, flags] = waveStatus.subarray(
      statusWord,
      statusWord + 4
    );
    if (
      flags !== 0 ||
      written !== required ||
      written > capacity ||
      expectedRandomCount > written
    ) {
      return false;
    }
    let randomCount = 0;
    for (let slot = 0; slot < written; slot++) {
      const row = wave * capacity + slot;
      const role = roleOf(row);
      if (role === 2) continue;
      const stratum = strata[row];
      if (
        role !== (wave === 0 ? 0 : 1) ||
        stratum >= stratumCount ||
        frameIds?.[row] === MISSING_SURVEY_ROW
      ) {
        return false;
      }
      randomCount++;
      if (wave === 0 && frameIds) {
        const unit = unitOf(row);
        if (primaryUnits.has(unit)) return false;
        primaryUnits.add(unit);
      }
    }
    return randomCount === expectedRandomCount;
  };
  let usableWaveCount = 0;
  // An unreadable reserve could have supplied earlier matches, so keep the ordered prefix only.
  while (usableWaveCount < waves && isUsableWave(usableWaveCount)) usableWaveCount++;
  const inputIncomplete = usableWaveCount < waves;
  status.inputIncomplete[0] = Number(inputIncomplete);
  if (usableWaveCount === 0) return output;
  for (let row = 0; row < waveStatus[0]; row++) {
    if (roleOf(row) === 0) {
      const stratum = strata[row];
      remaining.set(stratum, (remaining.get(stratum) ?? 0) + 1);
    }
  }

  const selectedUnits = new Set<string>();
  let requiredCount = 0;
  for (let wave = 0; wave < usableWaveCount; wave++) {
    const written = waveStatus[4 * wave];
    for (let slot = 0; slot < written; slot++) {
      const row = wave * capacity + slot;
      const legacy = roleOf(row) === 2;
      if (legacy) {
        if (wave !== 0) continue;
      } else {
        const stratum = strata[row];
        const free = remaining.get(stratum) ?? 0;
        if (free === 0 || mask[row] === 0) continue;
        if (frameIds) {
          const unit = unitOf(row);
          if (selectedUnits.has(unit)) continue;
          selectedUnits.add(unit);
        }
        remaining.set(stratum, free - 1);
      }
      if (requiredCount < outputCapacity) {
        output.sourceRows[requiredCount] = row;
        if (!legacy) output.strata[requiredCount] = strata[row];
      }
      requiredCount++;
    }
  }

  const count = Math.min(requiredCount, outputCapacity);
  const overflow = requiredCount > outputCapacity;
  let unresolvedCount = 0;
  for (const free of remaining.values()) unresolvedCount += free;
  status.count[0] = count;
  status.requiredCount[0] = requiredCount;
  status.overflow[0] = Number(overflow);
  status.unresolvedCount[0] = unresolvedCount;
  status.complete[0] = Number(!overflow && !inputIncomplete && unresolvedCount === 0);
  if (inclusionProbabilities && !overflow && !(inputIncomplete && unresolvedCount > 0)) {
    for (let slot = 0; slot < count; slot++) {
      const probability = inclusionProbabilities[output.sourceRows[slot]];
      if (
        output.strata[slot] !== MISSING_SURVEY_ROW &&
        probability >= MINIMUM_NORMAL_SURVEY_PROBABILITY &&
        probability <= 1
      ) {
        output.inclusionProbabilities[slot] = probability;
      }
    }
  }
  return output;
}

/** Prefer this twin when the sampled wave records already reside on the CPU. */
export class CPUContinuousSurveyResponseOperation extends CPUAnalysisOperation {
  constructor(input: ContinuousSurveyResponseOperationProps) {
    const {id, shape, hasFrameIds, hasProbabilities, inputs, outputs} =
      getSurveyResponseOperationLayout(input, 'cpu');
    validateOperationGraphNames(
      id,
      inputs,
      Object.fromEntries(Object.entries(outputs).map(([port, output]) => [port, output.value]))
    );
    super({
      id,
      inputs,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs: rows}) {
        const output = computeContinuousSurveyResponseOnCPU(
          {
            provenance: getCPUOperationUint32Rows(id, rows, 'provenance', 'uint32x4'),
            waveStatus: getCPUOperationUint32Rows(id, rows, 'waveStatus', 'uint32x4'),
            strata: getCPUOperationUint32Rows(id, rows, 'strata'),
            mask: getCPUOperationUint32Rows(id, rows, 'mask'),
            frameIds: hasFrameIds ? getCPUOperationUint32Rows(id, rows, 'frameIds') : undefined,
            inclusionProbabilities: hasProbabilities
              ? getCPUOperationFloat32Rows(id, rows, 'inclusionProbabilities')
              : undefined
          },
          {...shape, id}
        );
        return {
          [outputs.sourceRows.value]: output.sourceRows,
          [outputs.selectedStrata.value]: output.strata,
          [outputs.selectedProbabilities.value]: output.inclusionProbabilities,
          ...Object.fromEntries(
            SURVEY_RESPONSE_STATUS_FIELDS.map(field => [outputs[field].value, output.status[field]])
          )
        };
      }
    });
  }
}
