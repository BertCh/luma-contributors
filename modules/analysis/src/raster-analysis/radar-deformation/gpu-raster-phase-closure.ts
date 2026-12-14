// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  RasterCellKernel,
  type RasterCellOutput,
  type RasterCellProps
} from '../raster-grid/raster-cell-kernel';
import {PHASE_SUM_WGSL} from './radar-deformation-wgsl';

export type GPURasterPhaseClosureOutput = RasterCellOutput<'wrappedClosure' | 'closureCycles'>;
export type GPURasterPhaseClosureProps = RasterCellProps<
  'firstToSecondPhase' | 'secondToThirdPhase' | 'firstToThirdPhase',
  GPURasterPhaseClosureOutput
>;

/**
 * Differential phase of a consistently ordered interferogram triangle (radians).
 * The residual is in [−π, π). Interpret whole cycles only on already unwrapped
 * inputs. This diagnoses one triangle and does not identify a faulty edge.
 *
 * Compile-time: grid, band metadata and bindings. Per-frame: band contents.
 */
export class GPURasterPhaseClosure extends RasterCellKernel implements GPUCommandNodeProducer {
  constructor(props: GPURasterPhaseClosureProps) {
    super(props, {
      operation: 'GPURasterPhaseClosure',
      id: 'raster-phase-closure',
      inputs: ['firstToSecondPhase', 'secondToThirdPhase', 'firstToThirdPhase'],
      outputs: ['wrappedClosure', 'closureCycles'],
      helpers: PHASE_SUM_WGSL,
      body: /* wgsl */ `
        // Keep float32 edge spacing at or below 1/128 radian.
        let maximumPhase = 65536.0;
        if (abs(firstToSecondPhase) > maximumPhase ||
            abs(secondToThirdPhase) > maximumPhase ||
            abs(firstToThirdPhase) > maximumPhase) {
          return vec2f(getNaN());
        }
        let closure = sumPhases(firstToSecondPhase, secondToThirdPhase, -firstToThirdPhase);
        let pi = 3.141592653589793;
        let period = 2.0 * pi;
        var cycles = round(closure / period);
        var residual = closure - period * cycles;
        // Resolve half-period ties and quotients rounded onto a tie.
        if (residual >= pi) {
          residual -= period;
          cycles += 1.0;
        } else if (residual < -pi) {
          residual += period;
          cycles -= 1.0;
        }
        return vec2f(residual, cycles);
      `
    });
  }
}
