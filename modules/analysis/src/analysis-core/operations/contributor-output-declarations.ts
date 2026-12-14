// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphVectorDescriptor} from '@luma.gl/graph/api';
import type {GPUContributorOperationOutput} from './gpu-contributor-operation';

/** Key validated contributor ports by graph destination for both GPU contracts and CPU twins. */
export function getContributorOutputDeclarations(
  outputs: Readonly<Record<string, GPUContributorOperationOutput>>
): Record<string, GPUGraphVectorDescriptor> {
  return Object.fromEntries(
    Object.values(outputs).map(({value, format, length}) => [
      value,
      Object.freeze({type: 'vector', format, length})
    ])
  );
}
