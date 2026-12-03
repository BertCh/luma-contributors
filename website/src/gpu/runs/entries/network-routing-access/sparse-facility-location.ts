// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSparseFacilityLocation,
  GPU_SPARSE_FACILITY_LOCATION_PARAMETER_LENGTH,
  getGPUSparseFacilityLocationParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {findParameter, snapToParameter} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {addFlaggedIds} from './shared/display';
import {parameters} from './sparse-facility-location.parameters';

const CUTOFF = findParameter(parameters, 'cutoffDistance');
const CANDIDATE_COLUMNS = [0, 6, 14, 16, 18, 19, 29, 31];
const DEMAND_COLUMNS = [5, 6, 7, 9, 10, 15, 16, 21, 27, 31];
const DEMAND_WEIGHTS = [2, 1, 1, 7, 4, 6, 2, 6, 5, 7];
const REST_CANDIDATE = 3;

export default defineOperationRun({
  parameters,
  caption: 'Large dots mark open sites. Lines connect served demand to its assigned site.',
  createInputs({world}) {
    // Spread the headless planted coverage fixture into two rows of demand for legibility.
    const scale = Math.min(world.width, 2) / 36;
    const project = (column: number) => world.width / 2 + (column - 15.5) * scale;
    const candidates = Float32Array.from(
      CANDIDATE_COLUMNS.flatMap(column => [project(column), 0.5])
    );
    const demands = Float32Array.from(
      DEMAND_COLUMNS.flatMap((column, index) => {
        const spread = (1.6 + (index % 3) * 0.65) * scale;
        return [project(column - 0.3), 0.5 - spread, project(column + 0.3), 0.5 + spread];
      })
    );
    const weights = Float32Array.from(DEMAND_WEIGHTS.flatMap(weight => [weight / 2, weight / 2]));
    const totalWeight = DEMAND_WEIGHTS.reduce((sum, weight) => sum + weight, 0);
    return {
      candidates,
      demands,
      weights,
      totalWeight,
      scale,
      index: createPointIndex(candidates),
      activeCandidate: REST_CANDIDATE,
      width: world.width
    };
  },
  build(builder, inputs, values) {
    const candidates = builder.upload('candidate-positions', 'float32x2', inputs.candidates);
    const demands = builder.upload('demand-positions', 'float32x2', inputs.demands);
    const weights = builder.upload('demand-weights', 'float32', inputs.weights);
    const packed = builder.allocate(
      'parameters',
      'float32',
      GPU_SPARSE_FACILITY_LOCATION_PARAMETER_LENGTH
    );
    const selected = builder.allocate('selected-facilities', 'uint32', candidates.length);
    const assignments = builder.allocate('assignments', 'uint32', demands.length);
    const coveredWeight = builder.allocate('covered-weight', 'float32', 1);
    const edgeCapacity = candidates.length * demands.length;
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUSparseFacilityLocation({
        candidatePositions: candidates.view,
        demandPositions: demands.view,
        demandWeights: weights.view,
        parameters: packed.view,
        gridSize: [12, 8],
        objective: 'maximum-coverage',
        maximumFacilityCount: values.maximumFacilityCount,
        maximumIterations: 4,
        output: {
          coverage: {
            offsets: builder.allocate('coverage-offsets', 'uint32', candidates.length + 1).view,
            demandRows: builder.allocate('coverage-demand-rows', 'uint32', edgeCapacity).view,
            distances: builder.allocate('coverage-distances', 'float32', edgeCapacity).view,
            weights: builder.allocate('coverage-weights', 'float32', edgeCapacity).view,
            status: {
              count: status('coverage-count'),
              requiredCount: status('coverage-required-count'),
              overflow: status('coverage-overflow')
            }
          },
          selectedFacilities: selected.view,
          assignments: assignments.view,
          assignedCosts: builder.allocate('assigned-costs', 'float32', demands.length).view,
          objective: builder.allocate('objective', 'float32', 1).view,
          coveredWeight: coveredWeight.view,
          status: {
            complete: status('complete'),
            invalidCount: status('invalid-count'),
            approximation: status('approximation'),
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached')
          }
        }
      })
    );
    const selectedIds = addFlaggedIds(builder, {
      id: 'selected',
      flags: selected,
      count: candidates.length
    });
    const assignmentLinks = builder.allocate('assignment-links', 'float32x4', demands.length);
    builder.graph.add(
      createWGSLKernelNode(builder.graph, {
        id: 'draw-facility-assignments',
        operation: 'display-sparse-facility-location',
        invocationCount: demands.length,
        bindings: [
          {name: 'demands', view: demands.view, type: 'f32', access: 'read'},
          {name: 'candidates', view: candidates.view, type: 'f32', access: 'read'},
          {name: 'assignments', view: assignments.view, type: 'u32', access: 'read'},
          {name: 'links', view: assignmentLinks.view, type: 'f32', access: 'read_write'}
        ],
        body: `
  let facility = assignments[assignmentsOffset + index];
  var segment = vec4f(-10.0);
  if (facility < ${candidates.length}u) {
    let site = candidatesOffset + 2u * facility;
    let demand = demandsOffset + 2u * index;
    segment = vec4f(demands[demand], demands[demand + 1u], candidates[site], candidates[site + 1u]);
  }
  let slot = linksOffset + 4u * index;
  links[slot] = segment.x;
  links[slot + 1u] = segment.y;
  links[slot + 2u] = segment.z;
  links[slot + 3u] = segment.w;`
      })
    );
    return {
      outputs: {candidates, demands, assignments, assignmentLinks, selectedIds, coveredWeight},
      update(current) {
        packed.write(
          getGPUSparseFacilityLocationParameterValues({
            bounds: [0, 0, inputs.width, 1],
            cutoffDistance: current.cutoffDistance * inputs.scale
          })
        );
      }
    };
  },
  rebuildOn: ['maximumFacilityCount'],
  interaction: {
    kind: 'reach',
    hint: 'stretch the cutoff',
    rest: ({inputs, toUnit}) =>
      toUnit([inputs.candidates[REST_CANDIDATE * 2], 0.5 + CUTOFF.default * inputs.scale]),
    resolve(pointer, {inputs, outputs, peek}) {
      const {candidates, index, scale, totalWeight} = inputs;
      const candidate = chooseSticky(index, pointer.x, pointer.y, inputs.activeCandidate, 0.03);
      inputs.activeCandidate = candidate;
      const anchor = [candidates[candidate * 2], candidates[candidate * 2 + 1]] as const;
      const distance = index.distanceTo(candidate, pointer.x, pointer.y);
      const cutoffDistance = snapToParameter(CUTOFF, distance / scale);
      const coveredWeight = peek(outputs.coveredWeight)?.[0];
      const served =
        coveredWeight === undefined
          ? ''
          : ` · ${Math.round((100 * coveredWeight) / totalWeight)}% served`;
      return {
        values: {cutoffDistance},
        glyphs: [{shape: 'ring', at: anchor, radius: cutoffDistance * scale, dashed: true}],
        readout: `cutoffDistance ${cutoffDistance}${served}`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {layer: 'dots', context: true, positions: outputs.demands, radius: 5},
    {layer: 'dots', context: true, positions: outputs.candidates, radius: 3.5},
    {layer: 'lines', segments: outputs.assignmentLinks, radius: 3.5, color: [...theme.ink, 0.48]},
    {layer: 'dots', positions: outputs.demands, values: outputs.assignments, radius: 9, fade: true},
    {
      layer: 'dots',
      positions: outputs.candidates,
      values: outputs.selectedIds,
      radius: 14,
      fade: true
    }
  ]
});
