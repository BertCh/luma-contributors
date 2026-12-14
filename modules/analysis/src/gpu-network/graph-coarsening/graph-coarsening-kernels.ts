// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {WGSLKernelProps} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUGraphCoarseningLevel} from './graph-coarsening-parameters';

export type CoarseningKernel<Parameters> = Omit<WGSLKernelProps<Parameters>, 'operation'>;
export type AddCoarseningKernel<Parameters> = (props: CoarseningKernel<Parameters>) => void;

export type CoarseningRoundInput = {
  topology: GPUGraphCoarseningLevel['topology'];
  nodeWeights: GraphDataView<'float32'>;
  edgeMinimum?: GraphDataView<'float32'>;
  edgeMaximum?: GraphDataView<'float32'>;
  diameterUpperBound?: GraphDataView<'float32'>;
};

const STATE_WORD = {
  INVALID_COUNT: 0,
  LIVE_NODE_COUNT: 1,
  TARGET_NODE_COUNT: 2,
  LEVEL_COUNT: 3,
  ITERATION_COUNT: 4,
  STALLED: 5,
  MATCHING_LIMIT_REACHED: 6,
  CANDIDATE_OVERFLOW: 7
} as const;

const STAGE_WORD = {
  PREVIOUS_COUNT: 0,
  ACCEPTED_PAIR_COUNT: 1,
  PAIR_LIMIT: 2,
  MATCH_ROUND_ENABLED: 3,
  ROUND_ACCEPTED_COUNT: 4,
  HAS_UNMATCHED_PAIR: 5,
  ROW_LIMIT_EXCEEDED: 6
} as const;

export const COARSENING_STATE_WORD_COUNT = Object.keys(STATE_WORD).length;
export const COARSENING_STAGE_WORD_COUNT = Object.keys(STAGE_WORD).length;
export const COARSENING_STATE_WGSL = Object.entries(STATE_WORD)
  .map(([name, word]) => `const ${name}: u32 = ${word}u;\n`)
  .join('');
export const COARSENING_STAGE_WGSL = Object.entries(STAGE_WORD)
  .map(([name, word]) => `const ${name}: u32 = ${word}u;\n`)
  .join('');

// The dispatch adapter names its borrowed view "state", including when it holds level state.
export const COARSENING_ROUND_PREDICATE = `state[stateOffset + ${STAGE_WORD.MATCH_ROUND_ENABLED}u] != 0u`;
export const COARSENING_CONTRACTION_PREDICATE = `state[stateOffset + ${STAGE_WORD.ACCEPTED_PAIR_COUNT}u] != 0u`;

export const CAN_MATCH_WGSL = `
fn canMatch() -> bool {
  return state[stateOffset + INVALID_COUNT] == 0u &&
    state[stateOffset + STALLED] == 0u &&
    state[stateOffset + MATCHING_LIMIT_REACHED] == 0u &&
    state[stateOffset + CANDIDATE_OVERFLOW] == 0u &&
    state[stateOffset + LIVE_NODE_COUNT] > state[stateOffset + TARGET_NODE_COUNT];
}
`;

export const COARSENING_MISSING = '0xffffffffu';

export const COARSENING_CHOICE_WGSL = `
const CHOICE_STRIDE: u32 = 2u;
const STRENGTH_WORD: u32 = 0u;
const NEIGHBOR_WORD: u32 = 1u;
const MISSING: u32 = ${COARSENING_MISSING};
`;
