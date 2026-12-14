// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUVariableStandardization} from '@luma-contributors/analysis/dataframe-analysis';
import {getExtent, getFraction} from '../../../statistics/numeric';
import type {ToolRun} from '../types';
import {bind, type ColumnStage, packColumnObservations, runPublishedColumn} from './column-graph';

export function runStandardize(input: ToolRun) {
  return runPublishedColumn(input, 'standardize', addStandardization);
}

export function packStandardizationInput(input: ToolRun) {
  const values = packColumnObservations(input);
  const [minimum, maximum] = getExtent(values);
  if (!(maximum > minimum)) throw new Error('Choose a field with different values.');
  // Population z-scores are invariant to this affine change of units. Pack close
  // values at large offsets without collapsing them to a single float32.
  return Float32Array.from(values, value =>
    Number.isFinite(value) ? getFraction(value, minimum, maximum) : NaN
  );
}

export const addStandardization: ColumnStage = ({graph, storage}, input, output, previous) => {
  // GPU ranks are half-integers within the workspace's row limit. They can
  // feed the reductions directly without repacking or losing distinct values.
  const values =
    previous ?? bind(graph, storage('values', packStandardizationInput(input)), 'float32');
  graph.add(
    new GPUVariableStandardization({
      values,
      method: 'z-score',
      variance: 'population',
      output
    })
  );
};
