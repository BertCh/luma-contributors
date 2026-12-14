// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {flushSync} from 'react-dom';
import type {MapWorkspace} from '../controller';
import type {MapDataset, MapLayer} from '../session';

import {recordRuns} from './history';
import {executePipeline, workflowHistory} from './pipeline';
import type {ToolInput} from './types';
import {workflowOutputs, type WorkflowDocument} from './workflow-model';

export type MapRunProps = {
  workspace: MapWorkspace;
  onPublish: (datasets: MapDataset[], sourceId?: string, keepOpen?: boolean) => MapLayer[] | void;
  onFocusLayer?: (layer: MapLayer) => void;
  busy?: boolean;
};

export function useMapRuns(
  {workspace, onPublish, onFocusLayer, busy}: MapRunProps,
  input?: ToolInput
) {
  const controller = React.useRef<AbortController | null>(null);
  const [progress, setProgress] = React.useState('');
  const [status, setStatus] = React.useState('');
  const {layers, rows, active, setProcessing} = workspace;
  React.useLayoutEffect(() => () => controller.current?.abort(), [layers, rows, active, input]);

  function show(layer: MapLayer) {
    if (busy || controller.current) throw new Error('Wait for the current run to finish.');
    flushSync(() => {
      if (onFocusLayer) onFocusLayer(layer);
      else workspace.focusLayer(layer.id);
      setStatus('');
    });
  }

  async function run(
    source: ToolInput,
    model: WorkflowDocument,
    external?: AbortSignal,
    save = false
  ) {
    if (busy || controller.current) throw new Error('Wait for the current run to finish.');
    const task = new AbortController();
    controller.current = task;
    const signal = external ? AbortSignal.any([external, task.signal]) : task.signal;
    setStatus('');
    try {
      const results = await executePipeline(source, model, signal, setProgress);
      signal.throwIfAborted();
      const outputs = workflowOutputs(model, results);
      // A subsequent tool call can read the new map and history immediately.
      return flushSync(() => {
        const added = onPublish(outputs, source.layer.id, true) ?? [];
        const history = workflowHistory(model, results, layers, source, added);
        setProcessing(state => ({
          ...state,
          history: recordRuns(state.history, [...history].reverse()),
          workflow: save ? model : state.workflow
        }));
        setProgress('');
        setStatus('On map · ' + outputs.map(dataset => dataset.name).join(', '));
        return {
          layers: added.map(layer => ({layerId: layer.id, rowCount: layer.count})),
          steps: history.map(record => ({
            runId: record.id,
            toolId: record.toolId,
            ...(record.engine && {engine: record.engine}),
            outputId: record.outputId
          }))
        };
      });
    } catch (error) {
      const message = signal.aborted
        ? 'Run canceled.'
        : error instanceof Error
          ? error.message
          : String(error);
      setStatus(message);
      throw new Error(message);
    } finally {
      controller.current = null;
      setProgress('');
    }
  }

  return {
    run,
    show,
    status,
    progress,
    busy: busy || Boolean(progress),
    cancel: () => controller.current?.abort()
  };
}
export type MapRuns = ReturnType<typeof useMapRuns>;
