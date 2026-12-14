// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {INITIAL_HISTORY} from './navigation';
import type {Coordinate} from './projection';
import type {MapSelectionMode} from './selection';
import type {MapTool} from './toolbar';

function useInteractionState(active: string) {
  const previousLayer = React.useRef(active);
  const [history, setHistory] = React.useState(INITIAL_HISTORY);
  const [tool, setTool] = React.useState<MapTool>('pan');
  const [vertices, setVertices] = React.useState<Coordinate[]>([]);
  const [selectionMode, setSelectionMode] = React.useState<MapSelectionMode>('center');
  const [finished, setFinished] = React.useState(false);
  return {
    previousLayer,
    history,
    setHistory,
    tool,
    setTool,
    vertices,
    setVertices,
    selectionMode,
    setSelectionMode,
    finished,
    setFinished
  };
}

const Interaction = React.createContext<ReturnType<typeof useInteractionState> | null>(null);

/** Only committed interactions cross a renderer change. Pointer capture belongs to the old canvas. */
export function MapInteractionScope({
  active,
  children
}: {
  active: string;
  children: React.ReactNode;
}) {
  return (
    <Interaction.Provider value={useInteractionState(active)}>{children}</Interaction.Provider>
  );
}

export function useMapInteraction(active: string) {
  const local = useInteractionState(active);
  return React.useContext(Interaction) ?? local;
}
