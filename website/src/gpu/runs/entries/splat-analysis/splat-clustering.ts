// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatClustering joins nearby 3D centres. The north-up picture colors the retained
// components and traces the members of the cluster under the probe with a halo.

import {
  getGPUSplatClusteringParameterValues,
  GPU_SPLAT_CLUSTERING_NOISE_LABEL,
  GPUSplatClustering
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {addSplatMapPoints} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {createSplatSceneData, getWorldOfMap} from './_lib/scene';
import {
  addSplatGroupNeighbors,
  sampleSplatGroupsScene
} from './_lib/splat-outlier-detection-support';
import {parameters} from './splat-clustering.parameters';

const NOISE = GPU_SPLAT_CLUSTERING_NOISE_LABEL;
const SEARCH_RADIUS = 24;

export default defineOperationRun({
  parameters,
  caption:
    'Connected groups on a thinned synthetic mountain survey. Cluster colors repeat. ' +
    'Probe a nearby splat to see its group or noise label. Increase linkDistance to join groups.',
  createInputs({aspect}) {
    const data = sampleSplatGroupsScene(createSplatSceneData(aspect));
    const mapPoints = new Float32Array(data.count * 2);
    for (let row = 0; row < data.count; row++) {
      mapPoints.set(
        getWorldOfMap(data, data.positions[row * 3], data.positions[row * 3 + 1]),
        row * 2
      );
    }
    return {
      data,
      index: createPointIndex(mapPoints),
      selection: {
        row: -1,
        label: NOISE,
        build: -1,
        labels: null as ArrayLike<number> | null,
        positions: new Float32Array(mapPoints.length)
      }
    };
  },
  build(builder, {data}) {
    const uploaded = uploadSplatScene(builder, data);
    const neighbors = addSplatGroupNeighbors(builder, uploaded.scene, data, SEARCH_RADIUS, 64);
    const settings = builder.upload(
      'cluster-settings',
      'float32',
      getGPUSplatClusteringParameterValues()
    );
    const labels = builder.allocate('labels', 'uint32', data.count);
    const compactLabels = builder.allocate('compact-labels', 'uint32', data.count);
    const clusterSizes = builder.allocate('cluster-sizes', 'uint32', data.count);
    const rowStatus = builder.allocate('row-status', 'uint32', data.count);
    const status = allocateSplatStatus(builder, 'clustering', [
      'clusterCount',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'candidateOverflow'
    ]);
    builder.graph.add(
      new GPUSplatClustering({
        scene: uploaded.scene,
        neighbors,
        parameters: settings.view,
        output: {
          labels: labels.view,
          compactLabels: compactLabels.view,
          clusterSizes: clusterSizes.view,
          rowStatus: rowStatus.view,
          status: status.views
        }
      })
    );

    const points = addSplatMapPoints(builder, 'survey', data, uploaded.positions);
    const highlight = builder.allocate('cluster-highlight', 'float32x2', data.count);
    return {
      outputs: {...points, compactLabels, clusterSizes, highlight, ...status.buffers},
      update: values => settings.write(getGPUSplatClusteringParameterValues(values))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a cluster',
    rest({inputs: {data}, toUnit}) {
      return toUnit(getWorldOfMap(data, ...data.forests[3]));
    },
    resolve(pointer, {inputs, outputs, build, pixelSize, peek}) {
      const labels = peek(outputs.compactLabels);
      const positions = peek(outputs.positions);
      const sizes = peek(outputs.clusterSizes);
      const clusterCount = peek(outputs.clusterCount)?.[0];
      const loss = peek(outputs.candidateOverflow)?.[0] ? ' (candidate loss)' : '';
      const limit = peek(outputs.iterationLimitReached)?.[0] ? ' (round limit)' : '';
      const status = `${loss}${limit}`;
      if (!labels || !positions) {
        return {spotlight: null, readout: `clusterCount ${clusterCount ?? '…'}${status}`};
      }

      const {index, selection} = inputs;
      const {x, y} = pointer;
      const radius = 7 * pixelSize;
      const nearby = {
        ...index,
        nearest: (east: number, north: number) => index.nearest(east, north, radius)
      };
      const previous = selection.row;
      const stillNearby = previous >= 0 && index.distanceTo(previous, x, y) <= radius;
      const row = chooseSticky(nearby, x, y, stillNearby ? previous : -1);
      selection.row = row;
      if (row < 0) {
        return {
          glyphs: [{shape: 'crosshair', at: [x, y]}],
          readout: `No nearby splat${status}`
        };
      }

      const glyphs = [
        {shape: 'crosshair', at: [positions[row * 2], positions[row * 2 + 1]]}
      ] as const;
      const label = labels[row];
      if (label === NOISE) {
        return {glyphs, readout: `noise · clusterSizes ${sizes?.[row] ?? '…'}${status}`};
      }
      if (selection.label !== label || selection.labels !== labels || selection.build !== build) {
        // Gather the projected rows for the selected GPU label into a render-only buffer.
        let count = 0;
        for (let member = 0; member < labels.length; member++) {
          if (labels[member] !== label) continue;
          selection.positions[count * 2] = positions[member * 2];
          selection.positions[count * 2 + 1] = positions[member * 2 + 1];
          count++;
        }
        // Keep the drawing layer at fixed capacity so probing can reuse its model.
        selection.positions.fill(-2, count * 2);
        outputs.highlight.write(selection.positions);
        Object.assign(selection, {label, labels, build});
      }

      return {
        focus: label,
        glyphs,
        readout: `compact label ${label} · ${sizes?.[row] ?? '…'} splats${status}`
      };
    }
  },
  draw: ({outputs, interaction, theme}) => [
    {layer: 'dots', positions: outputs.positions, radius: 2.7, alpha: 0.65, context: true},
    {
      layer: 'dots',
      positions: outputs.highlight,
      alpha: typeof interaction.focus === 'number' ? 1 : 0,
      color: [...theme.ink, 0.8],
      radius: 6
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.compactLabels,
      range: [0, 15],
      fade: true,
      radius: 3.5
    }
  ]
});
