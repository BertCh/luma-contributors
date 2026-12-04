// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PolygonLayer, TextLayer} from '@deck.gl/layers';
import type {SceneContext, SceneInstance} from '../scene';
import {
  createParallelWorldsExample,
  getParallelWorldsDeadlineValues
} from './parallel-worlds-compute';
import type {ParallelWorldsOptions} from './parallel-worlds-data';
import {getParallelWorldsDisplay, type ParallelWorldsDisplay} from './parallel-worlds-display';

type Cell = ParallelWorldsDisplay['cells'][number];
type Heading = ParallelWorldsDisplay['headings'][number];

export async function createParallelWorldsScene(
  context: SceneContext<ParallelWorldsOptions>
): Promise<SceneInstance<ParallelWorldsOptions>> {
  const {device, signal} = context;
  context.setStatus('Running three fire scenarios on WebGPU…');
  const example = await createParallelWorldsExample(device, {signal});
  try {
    let display: ParallelWorldsDisplay | undefined;
    let requestedDeadline = getParallelWorldsDeadlineValues(context.options.arrivalDeadline)[0];
    let updating = false;
    let destroyed = false;

    function showDisplay(next: ParallelWorldsDisplay): void {
      display = next;
      context.setReadout('eligibleWorlds', next.eligibleWorldCount);
      context.setReadout('omittedWorlds', next.omitted.join(', ') || 'None');
      context.setStatus(next.foldComplete ? '' : 'Deadline fold incomplete');
    }

    showDisplay(getParallelWorldsDisplay(await example.run(requestedDeadline)));

    async function updateDeadline(): Promise<void> {
      updating = true;
      try {
        while (!destroyed && !signal.aborted) {
          const deadline = requestedDeadline;
          try {
            const result = await example.run(deadline);
            if (destroyed || signal.aborted) return;
            if (deadline !== requestedDeadline) continue;
            showDisplay(getParallelWorldsDisplay(result));
          } catch (error) {
            if (destroyed || signal.aborted) return;
            if (deadline !== requestedDeadline) continue;
            context.setStatus(error instanceof Error ? error.message : String(error));
          }
          context.requestLayers();
          context.refreshTooltip();
          return;
        }
      } finally {
        updating = false;
      }
    }

    function changeDeadline(value: number): void {
      if (destroyed || signal.aborted) return;
      let deadline: number;
      try {
        deadline = getParallelWorldsDeadlineValues(value)[0];
      } catch (error) {
        context.setStatus(error instanceof Error ? error.message : String(error));
        return;
      }
      if (requestedDeadline === deadline) {
        if (display) context.setStatus(display.foldComplete ? '' : 'Deadline fold incomplete');
        return;
      }
      requestedDeadline = deadline;
      display = undefined;
      context.setStatus('Updating the deadline fold…');
      context.setReadout('eligibleWorlds', null);
      context.setReadout('omittedWorlds', null);
      context.requestLayers();
      context.refreshTooltip();
      if (!updating) void updateDeadline();
    }

    // The live option can change while the initial pipelines or readback are pending.
    changeDeadline(context.options.arrivalDeadline);
    return {
      getCompiledGraphs: () => [example.compiled],
      getTimingGraphs: () => [],
      // This small comparison runs on demand when the deadline changes.
      encode() {},
      getLayers() {
        const darkGround = context.ground() === 'dark';
        return [
          new PolygonLayer<Cell>({
            id: 'parallel-worlds-cells',
            data: display?.cells ?? [],
            getPolygon: cell => cell.polygon,
            getFillColor: cell => [...cell.color, 255],
            stroked: false,
            pickable: true
          }),
          new TextLayer<Cell>({
            id: 'parallel-worlds-values',
            data: display?.cells ?? [],
            getPosition: cell => cell.position,
            getText: cell => cell.label,
            getColor: cell => [...cell.textColor, 255],
            getSize: 13,
            getAlignmentBaseline: 'center',
            characterSet: 'auto',
            parameters: {depthCompare: 'always', depthWriteEnabled: false}
          }),
          new TextLayer<Heading>({
            id: 'parallel-worlds-headings',
            data: display?.headings ?? [],
            getPosition: heading => heading.position,
            getText: heading => heading.label,
            getColor: darkGround ? [246, 242, 233] : [25, 33, 45],
            getSize: 15,
            fontWeight: 700,
            getAlignmentBaseline: 'center',
            characterSet: 'auto',
            parameters: {depthCompare: 'always', depthWriteEnabled: false}
          })
        ];
      },
      setOption(_option, deadline) {
        changeDeadline(deadline);
      },
      onGroundChange: () => context.requestLayers(),
      getTooltip({info}) {
        const picked = info.object as Pick<Cell, 'panelIndex' | 'column'> | undefined;
        const cell =
          picked &&
          display?.cells.find(
            candidate =>
              candidate.panelIndex === picked.panelIndex && candidate.column === picked.column
          );
        if (!cell) return null;
        return {
          title: cell.heading,
          rows: [{label: `Cell ${cell.column}`, value: cell.detail, swatch: cell.color}],
          note: cell.note
        };
      },
      destroy() {
        destroyed = true;
        example.destroy();
      }
    };
  } catch (error) {
    example.destroy();
    throw error;
  }
}
