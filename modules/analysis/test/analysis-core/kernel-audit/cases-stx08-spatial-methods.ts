// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addContiguityOrderCorrelogramRecipe,
  getGPUConstrainedSingleLinkageRegionsParameterValues,
  GPUCategoryPairCounts,
  GPUGeographicalDetector,
  GPUConstrainedSingleLinkageRegions,
  GPURedcapSSDRegions,
  GPURedcapSSDForestCut,
  GPU_REDCAP_SSD_FOREST_CUT_PARAMETER_LENGTH,
  GPU_REDCAP_SSD_MAXIMUM_ROWS,
  GPU_REDCAP_SSD_PARAMETER_LENGTH,
  GPUSpatialEntropy,
  GPU_CATEGORY_PAIR_COUNTS_MAXIMUM_CATEGORY_COUNT,
  GPU_CONTIGUITY_ORDER_CORRELOGRAM_COLUMNS,
  GPU_GEOGRAPHICAL_DETECTOR_LAYOUT,
  GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS,
  GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_MAXIMUM_COMPONENT_ITERATIONS,
  GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_PARAMETER_LENGTH,
  GPU_SPATIAL_ENTROPY_LAYOUT,
  getGPURegionPartitionEvaluationMaximumRowCount,
  GPUHealpixCellAggregation,
  GPUHealpixPointToCell
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {KernelAuditCase} from './kernel-audit-context';

/** Cases of the first STX-08 group: geographical detector, constrained single-linkage regions, entropy, correlogram. */
export const STX08_SPATIAL_METHODS_AUDIT_CASES: readonly KernelAuditCase[] = [
  {
    exportName: 'GPUGeographicalDetector',
    name: 'every output, 1000 rows, 128 labels',
    build: ({graph, view}) => {
      graph.add(
        new GPUGeographicalDetector({
          values: view('float32', 1000),
          labels: view('uint32', 1000),
          labelCapacity: 128,
          output: {summary: view('float32', GPU_GEOGRAPHICAL_DETECTOR_LAYOUT.length)}
        })
      );
    }
  },
  {
    exportName: 'GPUGeographicalDetector',
    name: 'rows at the evaluation maximum, default label capacity limit',
    build: ({graph, view, maximumRows}) => {
      const rows = Math.min(
        getGPURegionPartitionEvaluationMaximumRowCount(graph.device),
        maximumRows(4)
      );
      graph.add(
        new GPUGeographicalDetector({
          values: view('float32', rows),
          labels: view('uint32', rows),
          labelCapacity: 4096,
          output: {summary: view('float32', GPU_GEOGRAPHICAL_DETECTOR_LAYOUT.length)}
        })
      );
    }
  },
  ...[1, GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS].map(
    (columnCount): KernelAuditCase => ({
      exportName: 'GPUConstrainedSingleLinkageRegions',
      name: `every output ${columnCount} columns at the maximum component iterations`,
      build: ({graph, view, weights}) => {
        const rows = 1000;
        graph.add(
          new GPUConstrainedSingleLinkageRegions({
            weights: weights(rows, 8),
            values: view('float32', rows * columnCount),
            columnCount,
            componentIterations:
              GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_MAXIMUM_COMPONENT_ITERATIONS,
            parameters: view('uint32', GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_PARAMETER_LENGTH),
            output: {
              labels: view('uint32', rows),
              regionCount: view('uint32', 1),
              status: {
                converged: view('uint32', 1),
                iterationLimitReached: view('uint32', 1),
                invalidCount: view('uint32', 1)
              }
            }
          })
        );
        // The packer is part of the surface; it must accept a valid count.
        getGPUConstrainedSingleLinkageRegionsParameterValues({regionCount: 8});
      }
    })
  ),
  {
    exportName: 'GPUConstrainedSingleLinkageRegions',
    name: 'rows and slots at the binding limit, 1 column',
    build: ({graph, view, maximumRows}) => {
      const rows = maximumRows(8);
      const slots = maximumRows(4);
      graph.add(
        new GPUConstrainedSingleLinkageRegions({
          weights: {
            offsets: view('uint32', rows + 1),
            neighbors: view('uint32', slots),
            weights: view('float32', slots)
          },
          values: view('float32', rows),
          parameters: view('uint32', GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_PARAMETER_LENGTH),
          output: {labels: view('uint32', rows)}
        })
      );
    }
  },
  ...(['single', 'average', 'complete', 'ward'] as const).map(
    (linkage): KernelAuditCase => ({
      exportName: 'GPURedcapSSDRegions',
      name: `${linkage} linkage, maximum rows and columns, all outputs`,
      build: ({graph, view, weights}) => {
        const rows = GPU_REDCAP_SSD_MAXIMUM_ROWS;
        const columnCount = GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS;
        graph.add(
          new GPURedcapSSDRegions({
            weights: {
              ...weights(rows, rows - 1),
              status: {
                overflow: view('uint32', 1),
                candidateOverflow: view('uint32', 1),
                complete: view('uint32', 1)
              }
            },
            values: view('float32', rows * columnCount),
            columnCount,
            linkage,
            constraint: linkage === 'complete' ? 'first-order' : 'full-order',
            parameters: view('uint32', GPU_REDCAP_SSD_PARAMETER_LENGTH),
            output: {
              labels: view('uint32', rows),
              regionCount: view('uint32', 1),
              objective: view('float32', 1),
              status: {
                complete: view('uint32', 1),
                inputIncomplete: view('uint32', 1),
                invalidCount: view('uint32', 1),
                unresolvedCount: view('uint32', 1)
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPURedcapSSDRegions',
    name: 'first-order single linkage, 257 rows and maximum columns, all outputs',
    build: ({graph, view, weights}) => {
      const rows = 257;
      const columnCount = GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS;
      graph.add(
        new GPURedcapSSDRegions({
          weights: {
            ...weights(rows, 2),
            status: {
              overflow: view('uint32', 1),
              candidateOverflow: view('uint32', 1),
              complete: view('uint32', 1)
            }
          },
          values: view('float32', rows * columnCount),
          columnCount,
          linkage: 'single',
          constraint: 'first-order',
          parameters: view('uint32', GPU_REDCAP_SSD_PARAMETER_LENGTH),
          output: {
            labels: view('uint32', rows),
            regionCount: view('uint32', 1),
            objective: view('float32', 1),
            status: {
              complete: view('uint32', 1),
              inputIncomplete: view('uint32', 1),
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPURedcapSSDForestCut',
    name: '257 rows and maximum columns, every forest status and output',
    build: ({graph, view}) => {
      const rows = 257;
      const columnCount = GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS;
      graph.add(
        new GPURedcapSSDForestCut({
          forest: {
            rowOrder: view('uint32', rows),
            parentPositions: view('uint32', rows),
            subtreeEnds: view('uint32', rows),
            status: {
              complete: view('uint32', 1),
              overflow: view('uint32', 1),
              candidateOverflow: view('uint32', 1),
              inputIncomplete: view('uint32', 1),
              unresolvedCount: view('uint32', 1)
            }
          },
          values: view('float32', rows * columnCount),
          columnCount,
          parameters: view('uint32', GPU_REDCAP_SSD_FOREST_CUT_PARAMETER_LENGTH),
          output: {
            labels: view('uint32', rows),
            regionCount: view('uint32', 1),
            objective: view('float32', 1),
            status: {
              complete: view('uint32', 1),
              inputIncomplete: view('uint32', 1),
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUCategoryPairCounts',
    name: `${GPU_CATEGORY_PAIR_COUNTS_MAXIMUM_CATEGORY_COUNT} categories, 1000 rows`,
    build: ({graph, view, weights}) => {
      const categoryCount = GPU_CATEGORY_PAIR_COUNTS_MAXIMUM_CATEGORY_COUNT;
      graph.add(
        new GPUCategoryPairCounts({
          weights: weights(1000, 8),
          categories: view('uint32', 1000),
          categoryCount,
          output: {
            pairCounts: view('uint32', categoryCount ** 2),
            categoryRowCounts: view('uint32', categoryCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUSpatialEntropy',
    name: 'every output at the maximum category count',
    build: ({graph, view, weights}) => {
      const categoryCount = GPU_CATEGORY_PAIR_COUNTS_MAXIMUM_CATEGORY_COUNT;
      graph.add(
        new GPUSpatialEntropy({
          weights: weights(1000, 8),
          categories: view('uint32', 1000),
          categoryCount,
          output: {
            summary: view('float32', GPU_SPATIAL_ENTROPY_LAYOUT.length),
            pairCounts: view('uint32', categoryCount ** 2)
          }
        })
      );
    }
  },
  {
    exportName: 'addContiguityOrderCorrelogramRecipe',
    name: 'four orders on 1000 rows with a mask',
    build: ({graph, view, weights}) => {
      const maximumOrder = 4;
      addContiguityOrderCorrelogramRecipe(graph, {
        weights: weights(1000, 4),
        values: view('float32', 1000),
        mask: view('uint32', 1000),
        maximumOrder,
        output: {
          correlogram: view(
            'float32',
            maximumOrder * GPU_CONTIGUITY_ORDER_CORRELOGRAM_COLUMNS.length
          ),
          incompleteOrders: view('uint32', maximumOrder)
        }
      });
    }
  },
  {
    exportName: 'GPUHealpixPointToCell',
    name: 'every output, mask, order 29 uniq',
    build: ({graph, view}) => {
      graph.add(
        new GPUHealpixPointToCell({
          order: 29,
          scheme: 'uniq',
          positions: view('float32x2', 1000),
          mask: view('uint32', 1000),
          output: {cells: view('uint32x2', 1000), validity: view('uint32', 1000)}
        })
      );
    }
  },
  {
    exportName: 'GPUHealpixCellAggregation',
    name: 'every output at order 29',
    build: ({graph, view}) => {
      graph.add(
        new GPUHealpixCellAggregation({
          order: 29,
          scheme: 'uniq',
          cells: view('uint32x2', 1000),
          mask: view('uint32', 1000),
          values: view('float32', 1000),
          cellCapacity: 512,
          output: {
            cells: view('uint32x2', 512),
            rowCount: view('uint32', 512),
            sum: view('float32', 512),
            minimum: view('float32', 512),
            maximum: view('float32', 512),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              invalidCount: view('uint32', 1)
            }
          }
        })
      );
    }
  }
];
