// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  addRecipeCountNodes,
  createRecipeKernelNode,
  type RecipeBuilder
} from '../../recipes/recipe-utils';

type ProjectedRows = {
  positions: GraphDataView<'float32x2'>;
  validity: GraphDataView<'uint32'>;
};

/** A canonical extent with the seam at an endpoint accepts either spelling of that endpoint. */
export function normalizeLocalFrameSeam<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'> | GraphDataView<'uint32x4'>,
  seam: -180 | 180
): GraphDataView<'float32x2'> | GraphDataView<'uint32x4'> {
  const {graph} = builder;
  const floatInput = positions.format === 'float32x2';
  const normalized = floatInput
    ? createTransientView(graph, `${id}-internal-seam-positions`, 'float32x2', positions.length)
    : createTransientView(graph, `${id}-internal-seam-positions`, 'uint32x4', positions.length);
  const wordType = floatInput ? 'f32' : 'u32';
  // Raw binary64 ±180 has a zero low word and differs only in the high sign bit.
  const oppositeHighWord = seam === 180 ? '0xc0668000u' : '0x40668000u';
  builder.addGlue(
    'normalize-antimeridian',
    createRecipeKernelNode(graph, {
      id: `${id}-internal-seam`,
      operation: 'GPULocalFrameRecipe',
      invocationCount: positions.length,
      bindings: [
        {name: 'sourcePositions', view: positions, type: wordType, access: 'read'},
        {name: 'positions', view: normalized, type: wordType, access: 'read_write'}
      ],
      body: floatInput
        ? `let word = index * 2u;
let longitude = sourcePositions[sourcePositionsOffset + word];
positions[positionsOffset + word] = select(longitude, ${seam}.0, longitude == ${-seam}.0);
positions[positionsOffset + word + 1u] = sourcePositions[sourcePositionsOffset + word + 1u];`
        : `let word = index * 4u;
let longitudeLow = sourcePositions[sourcePositionsOffset + word];
let longitudeHigh = sourcePositions[sourcePositionsOffset + word + 1u];
let oppositeSeam = longitudeLow == 0u && longitudeHigh == ${oppositeHighWord};
positions[positionsOffset + word] = longitudeLow;
positions[positionsOffset + word + 1u] =
  select(longitudeHigh, longitudeHigh ^ 0x80000000u, oppositeSeam);
positions[positionsOffset + word + 2u] = sourcePositions[sourcePositionsOffset + word + 2u];
positions[positionsOffset + word + 3u] = sourcePositions[sourcePositionsOffset + word + 3u];`
    })
  );
  return normalized;
}

/** Publish the selected branch and combine its validity with the source row mask. */
export function addLocalFrameForwardStatus<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  projected: ProjectedRows,
  invalidCount: GraphDataView<'uint32'>,
  primary: ProjectedRows,
  secondary?: ProjectedRows,
  mask?: GraphDataView<'uint32'>
): void {
  const publishesRows = primary !== projected;
  addRecipeCountNodes(builder, {
    id: `${id}-internal-forward-count`,
    operation: 'GPULocalFrameRecipe',
    rowCount: projected.positions.length,
    bindings: [
      {name: 'primaryValidity', view: primary.validity, type: 'u32', access: 'read'},
      ...(secondary
        ? ([
            {name: 'secondaryPositions', view: secondary.positions, type: 'f32', access: 'read'},
            {name: 'secondaryValidity', view: secondary.validity, type: 'u32', access: 'read'}
          ] as const)
        : []),
      ...(mask ? ([{name: 'sourceMask', view: mask, type: 'u32', access: 'read'}] as const) : []),
      ...(publishesRows
        ? ([
            {name: 'primaryPositions', view: primary.positions, type: 'f32', access: 'read'},
            {name: 'positions', view: projected.positions, type: 'f32', access: 'read_write'},
            {name: 'validity', view: projected.validity, type: 'u32', access: 'read_write'}
          ] as const)
        : [])
    ],
    prelude: `let fromPrimary = primaryValidity[primaryValidityOffset + index] != 0u;
let valid = (fromPrimary${secondary ? ' || secondaryValidity[secondaryValidityOffset + index] != 0u' : ''})
  ${mask ? '&& sourceMask[sourceMaskOffset + index] != 0u' : ''};
${
  publishesRows
    ? `let word = index * 2u;
for (var component = 0u; component < 2u; component++) {
  let primaryValue = primaryPositions[primaryPositionsOffset + word + component];
  let value = ${
    secondary
      ? 'select(secondaryPositions[secondaryPositionsOffset + word + component], primaryValue, fromPrimary)'
      : 'primaryValue'
  };
  positions[positionsOffset + word + component] = select(0.0, value, valid);
}
validity[validityOffset + index] = u32(valid);`
    : ''
}`,
    counts: [{name: 'invalid', output: invalidCount, value: 'u32(!valid)'}]
  });
}

/** Publish aligned inverse rows only when all stages accepted the row. */
export function addLocalFrameInverseOutput<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  props: {
    inversePositions: GraphDataView<'float32x4'>;
    inverseValidity: GraphDataView<'uint32'>;
    forwardValidity: GraphDataView<'uint32'>;
    planarValidity?: GraphDataView<'uint32'>;
    positions: GraphDataView<'float32x4'>;
    validity: GraphDataView<'uint32'>;
    invalidCount: GraphDataView<'uint32'>;
  }
): void {
  addRecipeCountNodes(builder, {
    id: `${id}-internal-inverse-output`,
    operation: 'GPULocalFrameRecipe',
    rowCount: props.positions.length,
    bindings: [
      {name: 'inversePositions', view: props.inversePositions, type: 'f32', access: 'read'},
      {name: 'inverseValidity', view: props.inverseValidity, type: 'u32', access: 'read'},
      {name: 'forwardValidity', view: props.forwardValidity, type: 'u32', access: 'read'},
      ...(props.planarValidity
        ? [
            {
              name: 'planarValidity',
              view: props.planarValidity,
              type: 'u32',
              access: 'read'
            } as const
          ]
        : []),
      {name: 'positions', view: props.positions, type: 'f32', access: 'read_write'},
      {name: 'validity', view: props.validity, type: 'u32', access: 'read_write'}
    ],
    prelude: `let valid = forwardValidity[forwardValidityOffset + index] != 0u &&
  inverseValidity[inverseValidityOffset + index] != 0u${props.planarValidity ? ' &&\n  planarValidity[planarValidityOffset + index] != 0u' : ''};
let word = index * 4u;
for (var component = 0u; component < 4u; component++) {
  positions[positionsOffset + word + component] =
    select(0.0, inversePositions[inversePositionsOffset + word + component], valid);
}
validity[validityOffset + index] = u32(valid);`,
    counts: [{name: 'invalid', output: props.invalidCount, value: 'u32(!valid)'}]
  });
}
