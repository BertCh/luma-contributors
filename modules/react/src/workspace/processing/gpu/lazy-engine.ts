// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';

type EngineDescription = Pick<ToolImplementation, 'contributors' | 'difference' | 'supports'> & {
  resident?: boolean;
};

export function lazyEngine(
  loadModule: () => Promise<{default: ToolImplementation | undefined}>,
  {resident, ...description}: EngineDescription
): ToolImplementation {
  let pending: Promise<ToolImplementation> | undefined;
  function load() {
    pending ??= loadModule().then(({default: implementation}) => {
      if (!implementation) throw new Error('The registered analysis engine has no implementation.');
      return implementation;
    });
    return pending;
  }

  return {
    ...description,
    load,
    async run(input) {
      input.signal.throwIfAborted();
      const implementation = await load();
      input.signal.throwIfAborted();
      return implementation.run(input);
    },
    ...(resident && {
      async resident(input) {
        input.signal.throwIfAborted();
        const implementation = await load();
        input.signal.throwIfAborted();
        if (!implementation.resident || implementation.supports?.(input) === false)
          throw new Error('This input is unavailable for a resident WebGPU preview.');
        return implementation.resident(input);
      }
    })
  };
}
