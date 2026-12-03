// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {binding, type LightGlueCommands} from './image-feature-match-lightglue-nodes';
import {LIGHTGLUE_WORKGROUP_SIZE} from './lightglue-kernels';

type Side = 0 | 1;

/** A LightGlue layer reuses one indirect command for each distinct per-token dispatch shape. */
export function createLightGlueDispatch<Parameters>(
  commands: LightGlueCommands<Parameters>,
  name: string,
  capacity: number,
  invocationsPerRow: readonly number[]
) {
  const shapes = [...new Set(invocationsPerRow)];
  const tripletWords = 3;
  const view = createTransientView(
    commands.graph,
    `${commands.id}-${name}`,
    'uint32',
    tripletWords * (shapes.length * 2 + 1),
    Buffer.STORAGE | Buffer.INDIRECT
  );
  const limit = commands.graph.device.limits.maxComputeWorkgroupsPerDimension;
  const getSlot = (side: Side, perRow: number) => {
    const slot = shapes.indexOf(perRow);
    if (slot < 0) throw new Error(`${commands.id}: missing LightGlue dispatch shape ${perRow}`);
    return 1 + side * shapes.length + slot;
  };
  function getCondition(slot: number) {
    return {
      condition: {
        id: `${commands.id}-${name}-${slot}`,
        source: 'gpu',
        mode: 'indirect',
        buffer: view.buffer,
        byteOffset: view.byteOffset + slot * tripletWords * 4
      },
      extraResources: [{buffer: view, usage: 'indirect'}]
    } as const;
  }
  function write(variable: string, firstCount: string, secondCount: string) {
    return [
      `writeLightGlueDispatch_${variable}(${variable}Offset, select(0u, 1u, ${firstCount} != 0u && ${secondCount} != 0u), 1u, 1u);`,
      ...[firstCount, secondCount].flatMap((count, side) =>
        shapes.map((perRow, shape) => {
          const groups = Math.ceil((capacity * perRow) / LIGHTGLUE_WORKGROUP_SIZE);
          const width = Math.min(groups, limit);
          const height = Math.min(Math.ceil(groups / width), limit);
          const position = (1 + side * shapes.length + shape) * tripletWords;
          return `writeLightGlueDispatch_${variable}(${variable}Offset + ${position}u, (${count} * ${perRow}u + ${LIGHTGLUE_WORKGROUP_SIZE - 1}u) / ${LIGHTGLUE_WORKGROUP_SIZE}u, ${width}u, ${height}u);`;
        })
      )
    ].join('\n  ');
  }
  return {
    view,
    bind: (variable: string) => binding(variable, view, 'read_write'),
    control: () => getCondition(0),
    forRows: (side: Side, perRow: number) => getCondition(getSlot(side, perRow)),
    write
  };
}

/** Write the indirect grid using the same static row and plane strides as the consuming kernel. */
export function getLightGlueDispatchWriter(variable: string) {
  return `
fn writeLightGlueDispatch_${variable}(position: u32, groups: u32, width: u32, height: u32) {
  ${variable}[position] = min(groups, width);
  ${variable}[position + 1u] = clamp((groups + width - 1u) / width, 1u, height);
  let plane = width * height;
  ${variable}[position + 2u] = max(1u, (groups + plane - 1u) / plane);
}`;
}
