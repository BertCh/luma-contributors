// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import React from 'react';
import type {RecordedExecution} from './index';
import './execution-facts.css';

function formatTiming(value: number | undefined, unit: string): string {
  if (value === undefined) return 'Not recorded';
  return `${Object.is(value, -0) ? '-0' : String(value)} ${unit}`;
}

export function ExecutionFacts({execution}: {execution: RecordedExecution}) {
  const [selection, setSelection] = React.useState<number>();
  const commands = execution.graphs.flatMap(graph => graph.nodes);
  const initialSelection = commands.findIndex(node => node.source !== undefined);
  const selected = selection ?? Math.max(0, initialSelection);
  const node = commands[selected];
  if (!node) return <p>No execution commands recorded.</p>;

  const shader = execution.shaders.find(source => source.id === node.source);
  const timing = node.timing;
  let optionIndex = 0;

  return (
    <div className="meta-panel execution-facts">
      <div className="meta-panel__bar">
        <label className="execution-facts__picker">
          Command
          <select value={selected} onChange={event => setSelection(Number(event.target.value))}>
            {execution.graphs.map(graph => (
              <optgroup key={graph.id} label={graph.label}>
                {graph.nodes.map(command => (
                  <option key={command.id} value={optionIndex++}>
                    {command.id}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      </div>
      <div className="execution-facts__detail" aria-live="polite">
        <p className="meta-panel__title">{node.label}</p>
        <dl className="execution-facts__timings">
          <div>
            <dt>GPU duration</dt>
            <dd>{formatTiming(timing?.gpuTimeMs, 'ms')}</dd>
          </div>
          <div>
            <dt>GPU begin (relative)</dt>
            <dd>{formatTiming(timing?.gpuBegin, timing?.timebase ?? '')}</dd>
          </div>
          <div>
            <dt>GPU end (relative)</dt>
            <dd>{formatTiming(timing?.gpuEnd, timing?.timebase ?? '')}</dd>
          </div>
          <div>
            <dt>CPU encode time</dt>
            <dd>{formatTiming(timing?.cpuEncodeMs, 'ms')}</dd>
          </div>
          {timing?.outcome !== undefined && (
            <div>
              <dt>Execution outcome</dt>
              <dd>{timing.outcome}</dd>
            </div>
          )}
        </dl>
      </div>
      <div className="execution-facts__detail">
        {node.entryPoint !== undefined && (
          <p>
            Entry point <code>{node.entryPoint}</code>
          </p>
        )}
        {shader?.text === undefined ? (
          <p>WGSL source not recorded for this command.</p>
        ) : (
          <>
            <a
              download={`${node.id}.wgsl`}
              href={`data:text/plain;charset=utf-8,${encodeURIComponent(shader.text)}`}
            >
              Download WGSL
            </a>
            <pre className="meta-scroll" aria-label="Recorded WGSL">
              <code>{shader.text}</code>
            </pre>
          </>
        )}
      </div>
    </div>
  );
}
