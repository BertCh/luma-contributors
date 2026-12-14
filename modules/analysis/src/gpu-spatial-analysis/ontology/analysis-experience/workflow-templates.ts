// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialAnalysisDataKind} from '../spatial-analysis-ontology';
import type {
  GPUAnalysisQuestion,
  GPUAnalysisFieldRoleSpec,
  GPUAnalysisRowSemantics
} from './analysis-experience-types';

/** A question, method and typed input requirements for planning an analysis. */
export type GPUAnalysisWorkflowTemplate = {
  readonly id: string;
  readonly question: GPUAnalysisQuestion;
  readonly title: string;
  readonly name: string;
  readonly method: string;
  readonly slots: readonly {
    readonly name: string;
    readonly label: string;
    readonly kind: GPUSpatialAnalysisDataKind;
    readonly rowSemantics?: readonly GPUAnalysisRowSemantics[];
    readonly fields: readonly GPUAnalysisFieldRoleSpec[];
  }[];
};

/** Host-independent descriptions. Execution and sample datasets belong to the consuming application. */
export const GPU_ANALYSIS_WORKFLOW_TEMPLATES: readonly GPUAnalysisWorkflowTemplate[] = [
  {
    id: 'density-surface',
    question: 'where-concentrated',
    title: 'Where are the points concentrated?',
    name: 'Density surface',
    method:
      'Each point spreads its weight over the surrounding area with a Gaussian kernel whose width is the bandwidth. The spread weights are added on a regular grid, and each cell holds intensity per square metre for geographic coordinates, or per squared coordinate unit for planar coordinates. The map shows a smooth surface whose peaks identify the greatest local summed weight; with unit weights this represents point concentration, and it does not test whether a peak is more than chance. By default the kernel is Gaussian and the grid covers only the extent of the points. Padding extends the evaluated grid; it does not correct boundary bias.',
    slots: [
      {
        name: 'points',
        label: 'Points',
        kind: 'points',
        rowSemantics: ['events'],
        fields: [
          {
            role: 'weight',
            label: 'Weight (optional)',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount'],
            required: false
          }
        ]
      }
    ]
  },
  {
    id: 'hot-spot-map',
    question: 'where-significant',
    title: 'Where are the significant hot and cold spots?',
    name: 'Hot spot map',
    method:
      'Points are counted (or a chosen value is summed) in the cells of a square lattice. For every cell the Getis-Ord Gi* statistic compares the total in the cell and its surrounding cells (by default the eight that touch it) with what the whole lattice would give by chance, which gives a z-score and a p-value. By default the p-values are adjusted for the number of cells tested with the Benjamini-Hochberg procedure. The map shows each cell as a hot spot or cold spot at 90, 95 or 99 percent, or as not significant.',
    slots: [
      {
        name: 'points',
        label: 'Points',
        kind: 'points',
        rowSemantics: ['events'],
        fields: [
          {
            role: 'value',
            label: 'Value to sum (optional)',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount'],
            required: false
          }
        ]
      }
    ]
  },
  {
    id: 'clusters-and-footprints',
    question: 'which-groups-or-regions',
    title: 'Which points form groups, and what area does each cover?',
    name: 'Clusters and footprints',
    method:
      'A point is a core point when at least the minimum number of points, itself included, lie within the search distance of it. Core points within reach of each other form one group, and points within reach of a core point but without enough neighbours of their own join a reachable group as border points. A border point reachable from multiple groups joins the group whose first core point occurs first in input order. Every other point is noise. The footprint of a group is the convex hull of its points, the smallest convex polygon that contains them all, with the number of points, the area and the perimeter. A group of fewer than three points, or of points on one line, has no footprint and is listed without one. The map colours each point by its group and marks the noise, and a second table lists the footprints.',
    slots: [
      {
        name: 'points',
        label: 'Points',
        kind: 'points',
        rowSemantics: ['events', 'objects'],
        fields: []
      }
    ]
  },
  {
    id: 'emerging-hot-spots',
    question: 'what-changed',
    title: 'How do hot spots change over time?',
    name: 'Emerging hot spots',
    method:
      'Points are counted in the cells of a lattice for each time period. Cells with no events in any period are excluded and reported with zero counts and null inference. Cells with at least one event are tested for hot and cold spots across all periods, including periods with zero events in the cell. The series of results determines the class shown on the map, such as new, consecutive, intensifying, persistent, diminishing, sporadic, oscillating or historical.',
    slots: [
      {
        name: 'points',
        label: 'Points with a time',
        kind: 'points',
        rowSemantics: ['events'],
        fields: [
          {
            role: 'time',
            label: 'Time',
            accepts: ['time', 'number', 'integer'],
            required: true
          }
        ]
      }
    ]
  },
  {
    id: 'period-comparison',
    question: 'what-changed',
    title: 'What changed between the earlier and the later points?',
    name: 'Change between two point sets',
    method:
      'The points of both sets are counted (or a chosen value is summed or averaged) in the cells of one square lattice laid over the coordinates, whose cell size is in the units of the coordinates (degrees for longitude and latitude). For each cell the later value is compared with the earlier one, giving the difference and the relative change; a cell with points in only one set is marked as appeared or disappeared. The map shows each cell coloured by its change. The two totals are not normalised: a later period that is longer, or reported more completely, shows an increase that is not a change in the process. It is a comparison of cell totals, not a significance test, and the two periods must already be two datasets.',
    slots: [
      {
        name: 'before',
        label: 'Earlier points',
        kind: 'points',
        fields: [
          {
            role: 'value',
            label: 'Value (needed to sum or average)',
            accepts: ['number', 'integer'],
            required: {
              parameter: 'statistic',
              equals: ['sum', 'mean']
            }
          }
        ]
      },
      {
        name: 'after',
        label: 'Later points',
        kind: 'points',
        fields: [
          {
            role: 'value',
            label: 'Value (the same column as in the earlier points)',
            accepts: ['number', 'integer'],
            required: {
              parameter: 'statistic',
              equals: ['sum', 'mean']
            }
          }
        ]
      }
    ]
  },
  {
    id: 'idw-surface',
    question: 'value-where-unmeasured',
    title: 'What is the value where nothing was measured?',
    name: 'Inverse distance weighted surface',
    method:
      'For the centre of each cell of a regular grid, the measured values of the nearest points within the search radius are averaged, with each value weighted by one over its distance raised to the power. A cell with fewer than the minimum number of measurements in reach is left empty. The map shows the interpolated surface; it gives no estimate of how sure each value is, and the surface cannot rise above the highest measurement or fall below the lowest.',
    slots: [
      {
        name: 'points',
        label: 'Measurements',
        kind: 'points',
        rowSemantics: ['surface-samples'],
        fields: [
          {
            role: 'value',
            label: 'Measured value',
            accepts: ['number', 'integer'],
            measurement: ['amount', 'rate'],
            required: true
          }
        ]
      }
    ]
  },
  {
    id: 'kriging-with-diagnostics',
    question: 'value-where-unmeasured',
    title: 'What is the value where nothing was measured, and how sure is it?',
    name: 'Kriging prediction, variance and diagnostics',
    method:
      'The variation of the measurements with the distance between them is summarised as an empirical variogram, and a spherical, exponential or Gaussian model is fitted to it, the best of the three being kept. The surface is then predicted by ordinary kriging with the fitted model, and each cell gets a prediction and a kriging variance. Each measurement is also predicted from the nearest others within the search radius (the same neighbourhood as the grid, not all the others), without refitting the model, to give a prediction error and a standardised error for it. The table gives the root mean square error and the mean error of those predictions, and two checks of the kriging variance: the mean standardised error, which should be near zero, and the root mean square standardised error, which should be near one. The result is flagged when the variogram is not well identified (range beyond the largest lag, almost no spatial structure) or the standardised errors are off. The map shows the surface and its uncertainty.',
    slots: [
      {
        name: 'points',
        label: 'Measurements',
        kind: 'points',
        rowSemantics: ['surface-samples'],
        fields: [
          {
            role: 'value',
            label: 'Measured value',
            accepts: ['number', 'integer'],
            measurement: ['amount', 'rate'],
            required: true
          }
        ]
      }
    ]
  },
  {
    id: 'count-by-area',
    question: 'how-much-per-area',
    title: 'How many, or how much, is in each area?',
    name: 'Count and summarise by area',
    method:
      'Each point is assigned to the polygon that contains it; points outside every polygon are counted and set aside. For each polygon the points are counted, or the chosen value is summed, averaged or reduced to its minimum or maximum. The map shows each area with its count or statistic, not a rate: areas of unequal size or population mostly show where the areas are large or the people live, so divide by area or population before comparing areas. Class breaks and colours come from the map styling.',
    slots: [
      {
        name: 'points',
        label: 'Points',
        kind: 'points',
        fields: [
          {
            role: 'value',
            label: 'Value (needed unless counting)',
            accepts: ['number', 'integer'],
            required: {
              parameter: 'statistic',
              equals: ['sum', 'mean', 'minimum', 'maximum']
            }
          }
        ]
      },
      {
        name: 'areas',
        label: 'Areas',
        kind: 'polygons',
        fields: []
      }
    ]
  },
  {
    id: 'distribution-by-zone',
    question: 'how-much-per-area',
    title: 'How do areas differ in what they contain?',
    name: 'Distribution by zone',
    method:
      'Each point is assigned to the polygon that contains it. For each polygon the values of its points are sorted and summarised by the median and the chosen quantiles (the quartiles by default), with the number of values. The map shows each area with those figures, so areas with the same average but a different spread can be told apart.',
    slots: [
      {
        name: 'points',
        label: 'Points with a value',
        kind: 'points',
        fields: [
          {
            role: 'value',
            label: 'Value',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount', 'rate', 'ordinal'],
            required: true
          }
        ]
      },
      {
        name: 'areas',
        label: 'Areas',
        kind: 'polygons',
        fields: []
      }
    ]
  },
  {
    id: 'straight-line-catchments',
    question: 'what-is-near-or-reachable',
    title: 'What does each facility serve, in a straight line?',
    name: 'Straight-line catchments',
    method:
      'A grid is laid over the facilities and the observations. Facilities snap to grid seed cells, and every cell is given to its nearest facility seed cell by straight-line distance. This approximates facility distance at the chosen resolution. Ties go to the first facility in input order; facilities sharing a seed cell leave later facilities with empty catchments. The observations are averaged per cell, and each catchment reports allocated cells, occupied cells that hold observations, and the mean of the occupied cell means. Without a value column each observation contributes one, so occupied cell means are one. These are cell figures, not observation figures: a catchment with 100 observations of 0 in one cell and one observation of 10 in each of ten other cells has a mean of 9.09, not 0.91. The default map shades facilities by allocated cell count; occupied cell count is separate, and meaningful value means require a value column. It does not follow roads.',
    slots: [
      {
        name: 'facilities',
        label: 'Facilities',
        kind: 'points',
        fields: []
      },
      {
        name: 'observations',
        label: 'Observations',
        kind: 'points',
        fields: [
          {
            role: 'value',
            label: 'Value (averaged per cell)',
            accepts: ['number', 'integer'],
            required: false
          }
        ]
      }
    ]
  },
  {
    id: 'cluster-and-outlier-map',
    question: 'where-significant',
    title: 'Where do similar values cluster, and where are the outliers?',
    name: 'Cluster and outlier map',
    method:
      'Each polygon is linked to the polygons that touch it at a corner or along an edge (queen contiguity, by default), and the links are given equal weight. Each polygon value is compared with the average of its neighbours as a local Moran statistic. The values are then shuffled among the polygons (999 times by default) to see how often chance gives a statistic as extreme, which gives a pseudo p-value. The map colours each polygon as high among highs, low among lows, high among lows or low among highs when its adjusted p-value is below the significance level, and leaves the rest unmarked. Benjamini-Hochberg correction is applied by default for testing many polygons; uncorrected and Bonferroni options are also available. Areas with no neighbour are not tested. For cases and a population, the rate cluster map also smooths small populations.',
    slots: [
      {
        name: 'areas',
        label: 'Areas with a value',
        kind: 'polygons',
        rowSemantics: ['objects'],
        fields: [
          {
            role: 'value',
            label: 'Value',
            accepts: ['number', 'integer'],
            measurement: ['rate'],
            required: true
          }
        ]
      }
    ]
  },
  {
    id: 'rate-cluster-map',
    question: 'where-significant',
    title: 'Where do rates cluster?',
    name: 'Rate cluster map',
    method:
      'The rate of each area is cases divided by population. Rates from small populations are shrunk toward the overall rate with empirical Bayes smoothing, areas that touch are linked with equal weight (queen contiguity, by default), and a local Moran statistic of the smoothed rate is computed for each area. The smoothed rates are then shuffled among the areas (999 times by default) to see how often chance gives a statistic as extreme, which gives a pseudo p-value, and by default the p-values are corrected for the number of areas tested with the Benjamini-Hochberg procedure. The map shows each area as a high or low cluster, an outlier or not significant; areas with no neighbour are not tested. In the bundled sample at engine-resolved defaults, the elevated block is recovered in 20 of 20 seeds, but the lone high-low outlier in only 12 of 20 (seed offsets 101 through 424 in steps of 17); smoothing and multiple-testing correction can leave an isolated contrast unmarked.',
    slots: [
      {
        name: 'areas',
        label: 'Areas with cases and population',
        kind: 'polygons',
        rowSemantics: ['objects'],
        fields: [
          {
            role: 'cases',
            label: 'Cases',
            accepts: ['number', 'integer'],
            measurement: ['count'],
            required: true
          },
          {
            role: 'population',
            label: 'Population',
            accepts: ['number', 'integer'],
            measurement: ['count'],
            required: true
          }
        ]
      }
    ]
  },
  {
    id: 'excess-risk',
    question: 'where-significant',
    title: 'Where is risk above expectation?',
    name: 'Excess risk and smoothed rates',
    method:
      'The expected cases of each area are its population times the overall rate, so that the expected cases add up to the observed ones. The raw excess risk is the observed cases over the expected ones, above one where there are more cases than the population explains; it is unstable where the expected cases are few, because one case moves it by a large share. The smoothed excess risk is the empirical Bayes smoothed rate over the overall rate, which shrinks small populations toward one, and the map shows it by default. The rate is also pooled with the areas that touch each area (queen contiguity, by default), adding their cases and their populations before dividing. It does not test whether an excess is more than chance.',
    slots: [
      {
        name: 'areas',
        label: 'Areas with cases and population',
        kind: 'polygons',
        rowSemantics: ['objects'],
        fields: [
          {
            role: 'cases',
            label: 'Cases',
            accepts: ['number', 'integer'],
            measurement: ['count'],
            required: true
          },
          {
            role: 'population',
            label: 'Population',
            accepts: ['number', 'integer'],
            measurement: ['count'],
            required: true
          }
        ]
      }
    ]
  },
  {
    id: 'regression-with-diagnostics',
    question: 'how-related',
    title: 'How does one variable relate to others, and is anything spatial left over?',
    name: 'Regression with spatial diagnostics',
    method:
      'A linear model of the response on the chosen predictors is fitted by ordinary least squares. The table gives each coefficient with its standard error, t statistic and p-value, the R squared and adjusted R squared, the corrected Akaike criterion, the condition number of the predictors, and tests of the normality of the residuals (Jarque-Bera) and of constant variance (Breusch-Pagan and Koenker-Bassett). The residual of each area is mapped, and the Moran statistic of the residuals, with a permutation p-value, says whether the residuals cluster in space, which means the model misses a spatial pattern. It does not show whether the relationship itself varies over space (no geographically weighted fit), and it does not fit a spatial lag or spatial error model.',
    slots: [
      {
        name: 'areas',
        label: 'Areas with several columns',
        kind: 'polygons',
        rowSemantics: ['objects'],
        fields: [
          {
            role: 'response',
            label: 'Response',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount', 'rate', 'ordinal'],
            required: true
          },
          {
            role: 'predictors',
            label: 'Predictors',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount', 'rate', 'ordinal'],
            required: true,
            multiple: {
              minimum: 1,
              maximum: 15
            }
          }
        ]
      }
    ]
  },
  {
    id: 'contiguity-correlogram',
    question: 'how-related',
    title: 'At what neighbourhood scale is there association?',
    name: 'Contiguity correlogram',
    method:
      'For each order of adjacency (neighbours, neighbours of neighbours, and so on) the areas at exactly that order are linked, and the global Moran statistic of the chosen value is computed with a normal-approximation p-value and a permutation p-value. The result is a table of Moran statistics by order, from which a chart of how association fades with the order can be drawn. Each order is tested on its own: no correction is made for testing several orders, so with many orders one significant order can be chance.',
    slots: [
      {
        name: 'areas',
        label: 'Areas with a value',
        kind: 'polygons',
        rowSemantics: ['objects'],
        fields: [
          {
            role: 'value',
            label: 'Value',
            accepts: ['number', 'integer'],
            measurement: ['rate', 'amount'],
            required: true
          }
        ]
      }
    ]
  },
  {
    id: 'change-of-support',
    question: 'prepare-data',
    title: 'How do I move values from one set of boundaries to another?',
    name: 'Areal interpolation',
    method:
      'Each source polygon is sampled on a regular grid of points. Every point falls in a target polygon or outside all of them, which gives the share of the source polygon in each target. A total (a count or an amount, such as residents) has its covered share transferred to the targets; total preservation requires complete target coverage of the sources; a rate is instead averaged with the shares as weights, never summed. Which of the two applies is chosen from what the value column measures (counts and amounts are totals, rates are averaged), and can be changed. The map shows the target polygons with the transferred value and the fraction of each target covered by sources. The shares come from sampling, so small slivers are approximate, and the transfer assumes the value is spread evenly inside each source polygon.',
    slots: [
      {
        name: 'sources',
        label: 'Source areas with a value',
        kind: 'polygons',
        rowSemantics: ['objects'],
        fields: [
          {
            role: 'value',
            label:
              'Value to transfer (a total such as residents is split between targets; a rate is averaged)',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount', 'rate'],
            required: true
          }
        ]
      },
      {
        name: 'targets',
        label: 'Target areas',
        kind: 'polygons',
        fields: []
      }
    ]
  },
  {
    id: 'dasymetric-redistribution',
    question: 'prepare-data',
    title: 'Where within each zone is the total likely to be?',
    name: 'Dasymetric redistribution',
    method:
      'Fractional source polygon coverage is weighted by a loaded ancillary density band. Extensive source totals are transferred to explicitly owned whole target cells. The zone default retains uncovered mass; a source ledger reports allocated and unallocated totals. Incomplete evidence suppresses derived values.',
    slots: [
      {
        name: 'sources',
        label: 'Source zones with extensive totals',
        kind: 'polygons',
        rowSemantics: ['objects'],
        fields: [
          {
            role: 'total',
            label: 'Extensive total',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount'],
            required: true
          }
        ]
      },
      {
        name: 'targets',
        label: 'Whole-cell target zones',
        kind: 'polygons',
        fields: []
      },
      {
        name: 'ancillary',
        label: 'Decoded planar ancillary density band',
        kind: 'surface',
        fields: []
      }
    ]
  },
  {
    id: 'drainage-network',
    question: 'shape-of-the-surface',
    title: 'Where does water go?',
    name: 'Drainage network and catchments',
    method:
      'Each cell of a complete planar elevation grid drains to its steepest downhill D8 neighbour. Depressions are filled and flats are routed by default. The recipe accumulates contributing cells, assigns stream order and traces connected stream reaches. Catchment cells and summaries are labelled by the terminal outlet or pit cell index; they are not separate catchments for each reach. Distances use the declared planar linear units.',
    slots: [
      {
        name: 'elevation',
        label: 'Elevation raster (selected numeric band)',
        kind: 'surface',
        fields: []
      }
    ]
  },
  {
    id: 'surface-preparation',
    question: 'prepare-data',
    title: 'Which gaps can be filled, and which remain?',
    name: 'Surface preparation',
    method:
      'Cells without data are filled from the cells around them, the filled cells are recorded so they can be told from measured ones, an optional rank filter removes isolated spikes, and the cells that could not be filled are counted. The map shows the prepared surface and the cells that remain empty.',
    slots: [
      {
        name: 'surface',
        label: 'Selected raster band with gaps',
        kind: 'surface',
        fields: []
      }
    ]
  },
  {
    id: 'zonal-exposure',
    question: 'how-much-per-area',
    title: 'What is in each zone, and who is exposed?',
    name: 'Zonal distribution and exposure',
    method:
      'Summarise a selected hazard band using explicit whole-cell zone ownership. Optionally sum population counts or densities above a threshold, using declared cell areas for densities. Report observed and total population, exposed share and coverage; missing hazard remains unknown.',
    slots: [
      {
        name: 'zones',
        label: 'zones',
        kind: 'polygons',
        rowSemantics: ['objects'],
        fields: []
      },
      {
        name: 'surface',
        label: 'surface',
        kind: 'surface',
        rowSemantics: ['surface-samples'],
        fields: []
      },
      {
        name: 'cells',
        label: 'cells',
        kind: 'attributes',
        fields: [
          {
            role: 'cell-index',
            label: 'Zero-based raster cell index',
            accepts: ['number', 'integer'],
            measurement: ['identifier'],
            required: true
          },
          {
            role: 'zone',
            label: 'Whole-cell zone ID (null for unassigned)',
            accepts: ['number', 'integer'],
            measurement: ['identifier'],
            required: true
          },
          {
            role: 'population',
            label: 'Population count or density',
            accepts: ['number', 'integer'],
            measurement: ['count', 'rate', 'amount'],
            required: {
              parameter: 'weightMeaning',
              equals: ['count', 'density']
            }
          },
          {
            role: 'cell-area',
            label: 'Cell area in the density denominator unit',
            accepts: ['number', 'integer'],
            measurement: ['amount'],
            required: {
              parameter: 'weightMeaning',
              equals: ['density']
            }
          }
        ]
      }
    ]
  },
  {
    id: 'regional-raster-change',
    question: 'what-changed',
    title: 'Where did it change?',
    name: 'Regional raster change',
    method:
      'Subtract two aligned calibrated planar raster bands on common observations. Assign whole cells to polygon zones by centre, then report arithmetic mean change, thresholded changed area and common-observation coverage of assigned grid cells. Missing observations remain unknown; differences are descriptive, not significance tests.',
    slots: [
      {
        name: 'before',
        label: 'Earlier decoded band',
        kind: 'surface',
        fields: []
      },
      {
        name: 'after',
        label: 'Later decoded band',
        kind: 'surface',
        fields: []
      },
      {
        name: 'zones',
        label: 'Zones in raster coordinates',
        kind: 'polygons',
        fields: []
      }
    ]
  },
  {
    id: 'landscape-metrics',
    question: 'shape-of-the-surface',
    title: 'How fragmented is it, and how isolated are the patches?',
    name: 'Landscape metrics',
    method:
      'Neighbouring cells of the same class are joined into patches, and the patch areas, edges and adjacency between classes are measured. These are summarised for each class and for the whole landscape, and the distance of each patch to the nearest patch of its class gives its isolation. The tables show the metrics by class and by patch.',
    slots: [
      {
        name: 'landcover',
        label: 'Selected land-cover raster band',
        kind: 'surface',
        fields: []
      }
    ]
  },
  {
    id: 'drive-time-catchments',
    question: 'what-is-near-or-reachable',
    title: 'How much demand can each facility reach within a travel cost?',
    name: 'Demand within reach of each facility',
    method:
      'The street lines are joined into a network at shared vertices and each facility and each demand point is snapped to the nearest street within the snap distance. For each facility the least network cost to every demand point is found by Dijkstra search, in metres of street length by default or in the cost taken from a street property when the cost mode is changed and the cost columns are mapped. Each demand point inside the maximum cost (1,000 cost units by default: metres for street length) adds its weight to the facility total, or a decayed share of it if a decay is chosen. The map shows each facility with its reachable demand. It gives one total per facility, not bands of travel time or catchment polygons.',
    slots: [
      {
        name: 'network',
        label: 'Street network',
        kind: 'network',
        fields: [
          {
            role: 'forward-cost',
            label: 'Cost along the street (needed for a cost property)',
            accepts: ['number', 'integer'],
            measurement: ['amount'],
            required: {
              parameter: 'costMode',
              equals: ['property']
            }
          },
          {
            role: 'reverse-cost',
            label: 'Cost against the street (optional)',
            accepts: ['number', 'integer'],
            measurement: ['amount'],
            required: false
          },
          {
            role: 'one-way',
            label: 'One-way restriction (optional)',
            accepts: ['category', 'text', 'boolean', 'integer'],
            measurement: ['nominal'],
            required: false
          }
        ]
      },
      {
        name: 'facilities',
        label: 'Facilities',
        kind: 'points',
        fields: []
      },
      {
        name: 'demand',
        label: 'Demand points',
        kind: 'points',
        fields: [
          {
            role: 'weight',
            label: 'Demand (optional)',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount'],
            required: false
          }
        ]
      }
    ]
  },
  {
    id: 'network-disruption',
    question: 'what-is-near-or-reachable',
    title: 'What does a closure cut off?',
    name: 'Network disruption',
    method:
      'Demand points route toward facilities on a directed network before and after a closure mask. Nodes and CSR arc slots remain stable. Cumulative accessibility sums the facility weights within a declared cost threshold, while cut-off flags distinguish loss of every directed path from a threshold change. Points snap to the nearest routing endpoint without a connector cost; unreachable pair costs and undefined differences are null.',
    slots: [
      {
        name: 'network',
        label: 'Street network',
        kind: 'network',
        fields: [
          {
            role: 'closure',
            label: 'Closed street (boolean or numeric 0/1)',
            accepts: ['boolean', 'integer', 'number'],
            required: true
          },
          {
            role: 'forward-cost',
            label: 'Forward routing cost',
            accepts: ['number', 'integer'],
            measurement: ['amount'],
            required: {
              parameter: 'costMode',
              equals: ['property']
            }
          },
          {
            role: 'reverse-cost',
            label: 'Reverse routing cost (empty uses forward)',
            accepts: ['number', 'integer'],
            measurement: ['amount'],
            required: false
          },
          {
            role: 'one-way',
            label: 'One-way restriction',
            accepts: ['boolean', 'category', 'integer', 'text'],
            required: false
          }
        ]
      },
      {
        name: 'facilities',
        label: 'Facilities',
        kind: 'points',
        rowSemantics: ['objects'],
        fields: [
          {
            role: 'weight',
            label: 'Facility opportunity weight (empty counts facilities)',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount'],
            required: false
          }
        ]
      },
      {
        name: 'demand',
        label: 'Demand points',
        kind: 'points',
        rowSemantics: ['objects', 'events'],
        fields: []
      }
    ]
  },
  {
    id: 'fleet-dwell',
    question: 'how-it-moves',
    title: 'Where do vehicles stop, and for how long?',
    name: 'Fleet dwell',
    method:
      'Stops are found in each track from its speed and time, each stop is assigned to the zone that contains it, and the stops are grouped by zone. The map shows each zone with its number of stops and the time spent.',
    slots: [
      {
        name: 'tracks',
        label: 'Tracks',
        kind: 'trajectories',
        fields: [
          {
            role: 'track',
            label: 'Track identifier (or feature ID)',
            accepts: ['number', 'category', 'text'],
            measurement: ['identifier', 'nominal'],
            required: false
          },
          {
            role: 'time',
            label: 'Timestamp (or embedded vertex time)',
            accepts: ['number', 'time', 'text'],
            required: false
          },
          {
            role: 'longitude',
            label: 'Native point horizontal coordinate',
            accepts: ['number'],
            required: false
          },
          {
            role: 'latitude',
            label: 'Native point vertical coordinate',
            accepts: ['number'],
            required: false
          }
        ]
      },
      {
        name: 'zones',
        label: 'Zones',
        kind: 'polygons',
        fields: []
      }
    ]
  },
  {
    id: 'track-quality',
    question: 'how-it-moves',
    title: 'Which observations need checking?',
    name: 'Track quality',
    method:
      'For each observation, the speeds of its adjacent steps (point-centred by default, so a displaced fix is flagged without its recovery fix; the arriving-step check is available) and the elapsed time gap are checked against explicit limits. All raw observations remain on the map, colored by whether they need checking, with independent flag bits and per-track counts, lengths, durations and maximum speeds. Turning angles and acceleration are not computed.',
    slots: [
      {
        name: 'tracks',
        label: 'Tracks',
        kind: 'trajectories',
        fields: [
          {
            role: 'track',
            label: 'Track identifier',
            accepts: ['number', 'category', 'text'],
            measurement: ['identifier', 'nominal'],
            required: true
          },
          {
            role: 'time',
            label: 'Timestamp',
            accepts: ['number', 'time', 'text'],
            required: true
          },
          {
            role: 'longitude',
            label: 'Native point horizontal coordinate',
            accepts: ['number'],
            required: false
          },
          {
            role: 'latitude',
            label: 'Native point vertical coordinate',
            accepts: ['number'],
            required: false
          }
        ]
      }
    ]
  },
  {
    id: 'cell-flow-topology',
    question: 'how-it-moves',
    title: 'Which neighbouring cells exchange flow?',
    name: 'Cell flow topology',
    method:
      'Check exact H3 OD keys, retain all original rows with validity, compute all valid cell totals and aggregate neighboring flows along their shared boundaries. Self and distant pairs affect totals without inferring routes.',
    slots: [
      {
        name: 'flows',
        label: 'Flows between cells',
        kind: 'attributes',
        fields: [
          {
            role: 'origin',
            label: 'Origin H3 cell',
            accepts: ['text', 'category'],
            required: true
          },
          {
            role: 'destination',
            label: 'Destination H3 cell',
            accepts: ['text', 'category'],
            required: true
          },
          {
            role: 'flow',
            label: 'Flow',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount'],
            required: true
          }
        ]
      }
    ]
  },
  {
    id: 'drive-time-bands',
    question: 'what-is-near-or-reachable',
    title: 'Who is within each drive-time band?',
    name: 'Drive-time bands',
    method:
      'Facilities and demand snap to street segments. Directed minimum travel times outward from all facilities classify each demand point once into disjoint bands with inclusive upper bounds. The band table counts demand and sums optional demand values, while map triangles show approximate buffered raster corridors. Travel times come from a declared time-cost property, not street length. This is separate from the reachable-demand total per facility.',
    slots: [
      {
        name: 'network',
        label: 'Street network',
        kind: 'network',
        fields: [
          {
            role: 'forward-cost',
            label: 'Street travel time',
            accepts: ['number', 'integer'],
            measurement: ['amount'],
            required: true
          },
          {
            role: 'reverse-cost',
            label: 'Reverse travel time (empty uses forward)',
            accepts: ['number', 'integer'],
            measurement: ['amount'],
            required: false
          },
          {
            role: 'one-way',
            label: 'One-way restriction',
            accepts: ['boolean', 'category', 'integer', 'text'],
            required: false
          }
        ]
      },
      {
        name: 'facilities',
        label: 'Facilities',
        kind: 'points',
        rowSemantics: ['objects'],
        fields: []
      },
      {
        name: 'demand',
        label: 'Demand points',
        kind: 'points',
        rowSemantics: ['objects', 'events'],
        fields: [
          {
            role: 'weight',
            label: 'Demand value (empty counts points)',
            accepts: ['number', 'integer'],
            measurement: ['count', 'amount'],
            required: false
          }
        ]
      }
    ]
  }
];
