// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';

type PanelBoundaryProps = React.PropsWithChildren<{
  name: string;
  onClose: () => void;
}>;

export class PanelBoundary extends React.Component<PanelBoundaryProps, {failed: boolean}> {
  override state = {failed: false};

  static getDerivedStateFromError() {
    return {failed: true};
  }

  override render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="panel-error">
        <p role="alert">
          {this.props.name} could not open. Save your work before reloading the page to try again.
        </p>
        <button type="button" onClick={this.props.onClose}>
          Close {this.props.name}
        </button>
      </div>
    );
  }
}
