// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import type {ReactNode} from 'react';
import {usePipeline, type PipelineOptions, type PipelineState} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {createDataframeSession} from './session';
import {selectionParameterKey} from './selection';
import type {DataframeInput, DataframeResult, DataframeSetup} from './types';

export type {ResidentSelection} from './selection';
export {AttributeTable, type AttributeTableProps} from './attribute-table';
export {createDataframeSession} from './session';
export type {
  DataframeSetup,
  DataframeInput,
  DataframeGroupColumn,
  DataframeOutputs,
  DataframeProfile,
  DataframeGroup,
  DataframeResult
} from './types';

export const dataframePipeline = definePipeline<DataframeSetup, DataframeInput, DataframeResult>({
  create: createDataframeSession,
  setupKey: setup => [
    setup.rowCount,
    setup.selectionQuery,
    setup.selectionField,
    setup.columnCount,
    setup.histogramBinCount,
    setup.groupCount,
    setup.variance,
    setup.percentileCount,
    Boolean(setup.masked),
    Boolean(setup.timeWindow),
    setup.statistics?.length,
    ...(setup.statistics ?? [])
  ],
  inputKey: input => [
    input.revision,
    ...selectionParameterKey(input.parameters),
    input.mask,
    input.groups,
    input.timestamps,
    input.window?.[0],
    input.window?.[1],
    input.columns.length,
    ...input.columns,
    input.domains?.length,
    ...Array.from({length: input.domains?.length ?? 0}, (_, column) => {
      const domain = input.domains?.[column];
      return [domain?.[0], domain?.[1]];
    }).flat(),
    ...(input.probabilities ?? [])
  ]
});

/** Inline arrays are supported. Only changes to the actual bindings or controls run the graph. */
export function useDataframe(
  setup: DataframeSetup,
  input: DataframeInput,
  options?: PipelineOptions
) {
  return usePipeline(dataframePipeline, setup, input, options);
}

export type DataframeProps = PipelineOptions & {
  setup: DataframeSetup;
  input: DataframeInput;
  children: (state: PipelineState<DataframeResult>) => ReactNode;
};

/** A single table subscription for any number of linked views. */
export function Dataframe({setup, input, children, ...options}: DataframeProps) {
  return children(useDataframe(setup, input, options));
}
