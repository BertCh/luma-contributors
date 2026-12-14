// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {LayerExtension, type Layer} from '@deck.gl/core';
import {useLayoutEffect, useMemo} from 'react';

type Retain = () => () => void;

export type RetainedAnalysisProps = {retainAnalysis?: Retain};

const FAMILY_SUFFIXES = {
  polygon: 'analysis',
  links: 'analysis-links',
  reachability: 'analysis-reachability',
  raster: 'analysis-raster'
} as const;

/** Keep each compatible layer family in its own Deck lifetime. */
export function getAnalysisLayerId(
  id: string,
  family: keyof typeof FAMILY_SUFFIXES = 'polygon'
): string {
  return `${id}-${FAMILY_SUFFIXES[family]}`;
}

/**
 * Hold the producer lease from the React commit through the Deck handoff. Once Deck consumes
 * the layer it holds its own reference until replacement/finalization. A pending descriptor
 * superseded by another React commit never needs a Deck reference. The producer or host must
 * keep the result alive until this native React commit.
 */
export function useRetainedAnalysis(retain?: Retain): Retain | undefined {
  const retainForLayer = useMemo(() => {
    if (!retain) return undefined;
    let references = 0;
    let release: (() => void) | undefined;
    return () => {
      if (!references) release = retain();
      references++;
      let held = true;
      return () => {
        if (!held) return;
        held = false;
        if (--references === 0) {
          const releaseProducer = release;
          release = undefined;
          releaseProducer?.();
        }
      };
    };
  }, [retain]);

  useLayoutEffect(() => retainForLayer?.(), [retainForLayer]);
  return retainForLayer;
}

// Deck transfers the same state object to replacement layers with matching IDs.
const bindings = new WeakMap<object, {retain: Retain; release: () => void}>();

/**
 * A layer can remain drawable after its React observer has released the session.
 * Deck IDs must differ when adding or removing the extension.
 */
export abstract class RetainedAnalysisExtension<Options = unknown> extends LayerExtension<Options> {
  static override extensionName = 'RetainedAnalysisExtension';

  override updateState(this: Layer<RetainedAnalysisProps>) {
    const retain = this.props.retainAnalysis;
    const previous = bindings.get(this.state);
    if (previous?.retain === retain) return;
    const release = retain?.();
    if (retain && release) bindings.set(this.state, {retain, release});
    else bindings.delete(this.state);
    previous?.release();
  }

  override finalizeState(this: Layer) {
    const binding = bindings.get(this.state);
    bindings.delete(this.state);
    binding?.release();
  }
}
