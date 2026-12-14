// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

const panelErrorContexts = new WeakMap<
  object,
  {repetitions: number; profileResiduals?: GraphDataView<'float32'>}
>();

/** Private composition metadata for the nested spatial-error fit. */
export function withPanelErrorContext<Props extends object>(
  props: Props,
  repetitions: number,
  profileResiduals?: GraphDataView<'float32'>
): Props {
  panelErrorContexts.set(props, {repetitions, profileResiduals});
  return props;
}

/** Read composition metadata before the constructor snapshots its public props. */
export function getPanelErrorContext(props: object) {
  return panelErrorContexts.get(props);
}
