import{d as e}from"./construction-snapshot-DoJVhTks.js";import{D as t}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as r,r as i}from"./pair-histogram-BBoOYX8Q.js";import{a,i as o,t as s,u as c}from"./pair-statistics-grid-CQCoViRy.js";import{n as l,t as u}from"./pair-statistics-fixed-point-unit-NgH0Lkr_.js";import{r as d,u as f}from"./wgsl-common-BKrfDSni.js";import{r as p}from"./pair-statistics-cell-neighbors-7Kj7pzJv.js";import{t as m}from"./quadrat-index-wgsl-D8LsrEQM.js";var h=`${m}
fn getPairLagIndex(lag: f32, maximum: f32, count: u32) -> u32 {
  return getQuadratIndex(lag, maximum, count);
}`;function g(t,r,i,o){let s=i.positions.length,c=i.lagCount*i.temporalLagCount,l=e(t,`${r}-legacy-rows`,`float32`,s*3),u=e(t,`${r}-legacy-sums`,`float32`,s*c),m=e(t,`${r}-legacy-counts`,`uint32`,s*c),g=e(t,`${r}-legacy-total-sums`,`float32`,c),v=e(t,`${r}-legacy-total-counts`,`uint32`,c*2);return[n(t,{id:`${r}-legacy-rows`,operation:`GPUCrossVariogram`,variant:`legacy-rows`,invocationCount:s,bindings:[{name:`values`,view:i.values,type:`f32`,access:`read`},...i.secondValues?[{name:`secondValues`,view:i.secondValues,type:`f32`,access:`read`}]:[],...i.times?[{name:`times`,view:i.times,type:`f32`,access:`read`}]:[],...i.mask?[{name:`mask`,view:i.mask,type:`u32`,access:`read`}]:[],{name:`rowTable`,view:l,type:`f32`,access:`read_write`}],declarations:d,body:`rowTable[rowTableOffset + index * 3u] = ${i.mask?`select(getNaN(), values[valuesOffset + index], mask[maskOffset + index] != 0u)`:`values[valuesOffset + index]`};
rowTable[rowTableOffset + index * 3u + 1u] = ${i.secondValues?`secondValues[secondValuesOffset + index]`:`values[valuesOffset + index]`};
rowTable[rowTableOffset + index * 3u + 2u] = ${i.times?`times[timesOffset + index]`:`0.0`};`}),n(t,{id:`${r}-legacy-pairs`,operation:`GPUCrossVariogram`,variant:`legacy-pairs`,invocationCount:s,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`rowTable`,view:l,type:`f32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`cellOffsets`,view:o.cellOffsets,type:`u32`,access:`read`},{name:`sortedRows`,view:o.sortedRows,type:`u32`,access:`read`},{name:`sums`,view:u,type:`f32`,access:`read_write`},{name:`counts`,view:m,type:`u32`,access:`read_write`}],declarations:`${a(i.gridSize,!0)}\n${f}\n${h}
const BINS: u32 = ${c}u;`,body:`var localSums: array<f32, BINS>;
var localCounts: array<u32, BINS>;
let lattice = readLattice();
let focus = index;
let focusX = positions[positionsOffset + 2u * focus];
let focusY = positions[positionsOffset + 2u * focus + 1u];
var focusKey = CELL_COUNT;
if (isPointValid(lattice, focusX, focusY) && isFiniteBits(rowTable[rowTableOffset + focus * 3u])) {
  focusKey = getCellRow(lattice, focusY) * lattice.columns + getCellColumn(lattice, focusX);
}
let maximumDistance = parameters[parametersOffset + 4u];
let maximumTime = parameters[parametersOffset + 5u];
if (lattice.valid && focusKey < CELL_COUNT) ${_(`focusKey`,`if (neighbor <= focus) { continue; }
let delta = vec2f(positions[positionsOffset + 2u * focus] - positions[positionsOffset + 2u * neighbor], positions[positionsOffset + 2u * focus + 1u] - positions[positionsOffset + 2u * neighbor + 1u]);
let distance = length(delta);
let time = abs(rowTable[rowTableOffset + focus * 3u + 2u] - rowTable[rowTableOffset + neighbor * 3u + 2u]);
if (!isFiniteBits(distance) || distance > maximumDistance || time > maximumTime) { continue; }
let spatialBin = getPairLagIndex(distance, maximumDistance, ${i.lagCount}u);
let temporalBin = getPairLagIndex(time, maximumTime, ${i.temporalLagCount}u);
let bin = spatialBin * ${i.temporalLagCount}u + temporalBin;
let difference = rowTable[rowTableOffset + focus * 3u] - rowTable[rowTableOffset + neighbor * 3u];
let secondDifference = rowTable[rowTableOffset + focus * 3u + 1u] - rowTable[rowTableOffset + neighbor * 3u + 1u];
localSums[bin] += 0.5 * difference * secondDifference;
localCounts[bin] += 1u;`)}
for (var bin = 0u; bin < BINS; bin++) {
  sums[sumsOffset + bin * ${s}u + focus] = localSums[bin];
  counts[countsOffset + bin * ${s}u + focus] = localCounts[bin];
}`}),...p(t,{id:`${r}-legacy-sums`,operation:`GPUCrossVariogram`,segmentCount:c,rowCount:s,input:u,output:g}),...p(t,{id:`${r}-legacy-counts`,operation:`GPUCrossVariogram`,segmentCount:c,rowCount:s,input:m,output:v,detectOverflow:!0}),n(t,{id:`${r}-legacy-finish`,operation:`GPUCrossVariogram`,variant:`legacy-finish`,invocationCount:c,bindings:[{name:`totalSums`,view:g,type:`f32`,access:`read`},{name:`totalCounts`,view:v,type:`u32`,access:`read`},{name:`semivariances`,view:i.output.semivariances,type:`f32`,access:`read_write`},{name:`pairCounts`,view:i.output.pairCounts,type:`u32`,access:`read_write`},{name:`status`,view:i.output.status,type:`u32`,access:`read_write`}],declarations:`${d}\n${f}`,body:`let count = totalCounts[totalCountsOffset + index];
let overflow = totalCounts[totalCountsOffset + ${c}u + index] != 0u;
let value = totalSums[totalSumsOffset + index] / f32(count);
semivariances[semivariancesOffset + index] = select(getNaN(), value, count > 0u && isFiniteBits(value) && !overflow);
pairCounts[pairCountsOffset + index] = count;
status[statusOffset + index] = select(select(select(2u, 0u, isFiniteBits(value)), 1u, count == 0u), 3u, overflow);`})]}function _(e,t){return`{
  // Literal initializers avoid the GPU back-end's constant-loop integer-array store loss.
  var cursorSlots = array<u32, 9>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
  var endSlots = array<u32, 9>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
  var activeCellCount = 0u;
  let focusColumn = i32(${e} % lattice.columns);
  let focusRow = i32(${e} / lattice.columns);
  let lastCellRow = min(focusRow + 1, i32(lattice.rows) - 1);
  let lastCellColumn = min(focusColumn + 1, i32(lattice.columns) - 1);
  for (var cellRow = max(focusRow - 1, 0); cellRow <= lastCellRow; cellRow++) {
    for (var cellColumn = max(focusColumn - 1, 0); cellColumn <= lastCellColumn; cellColumn++) {
      let cell = u32(cellRow) * lattice.columns + u32(cellColumn);
      let begin = cellOffsets[cellOffsetsOffset + cell];
      let end = cellOffsets[cellOffsetsOffset + cell + 1u];
      if (begin < end) {
        cursorSlots[activeCellCount] = begin;
        endSlots[activeCellCount] = end;
        activeCellCount++;
      }
    }
  }
  loop {
    var neighbor = 0xffffffffu;
    var selectedCell = 0xffffffffu;
    for (var cellIndex = 0u; cellIndex < activeCellCount; cellIndex++) {
      let cursor = cursorSlots[cellIndex];
      if (cursor < endSlots[cellIndex]) {
        let candidate = sortedRows[sortedRowsOffset + cursor];
        if (candidate < neighbor) {
          neighbor = candidate;
          selectedCell = cellIndex;
        }
      }
    }
    if (selectedCell == 0xffffffffu) { break; }
    cursorSlots[selectedCell]++;
    ${t}
  }
}`}var v=`GPUSpaceTimeVariogram`;function y(d,f,p,m=!1){let{positions:_,values:y,secondValues:b,times:x,mask:S,parameters:C,gridSize:w,output:T}=p;if(c(f,d.device,_.length),t(f,d,[_,y,b,x,S,C,...Object.values(T)]),m){let e=o(d,{id:f,operation:v,positions:_,parameters:C,gridSize:w,legacyLattice:!0,mask:S});return[...e.nodes,...g(d,f,p,e)]}let E=_.length,D=(p.lagCount+1)*(p.temporalLagCount+1),O=p.temporalLagCount+1,k=[],A=e(d,`${f}-complete-case`,`uint32`,E);k.push(n(d,{id:`${f}-complete-case`,operation:v,variant:`complete-case`,invocationCount:E,bindings:[{name:`positions`,view:_,type:`f32`,access:`read`},{name:`parameters`,view:C,type:`f32`,access:`read`},{name:`firstValues`,view:y,type:`f32`,access:`read`},...b?[{name:`secondValues`,view:b,type:`f32`,access:`read`}]:[],...x?[{name:`times`,view:x,type:`f32`,access:`read`}]:[],...S?[{name:`mask`,view:S,type:`u32`,access:`read`}]:[],{name:`completeCase`,view:A,type:`u32`,access:`read_write`}],declarations:a(w),body:`let included = ${S?`mask[maskOffset + index] != 0u`:`true`};
  let first = firstValues[firstValuesOffset + index];
  let second = ${b?`secondValues[secondValuesOffset + index]`:`first`};
  let time = ${x?`times[timesOffset + index]`:`0.0`};
  let position = positionsOffset + 2u * index;
  let point = vec2f(positions[position], positions[position + 1u]);
  let complete = included && isPointValid(readLattice(), point.x, point.y) && isFiniteValue(first) && isFiniteValue(second) && isFiniteValue(time);
  completeCase[completeCaseOffset + index] = select(0u, 1u, complete);`}));let j=o(d,{id:f,operation:v,positions:_,parameters:C,gridSize:w,values:y,mask:A});k.push(...j.nodes);let M=l(d,{id:f,operation:v,values:y,mask:A,statistics:j.statistics});k.push(...M.nodes);let N,P;if(b){let e=o(d,{id:`${f}-second`,operation:v,positions:_,parameters:C,gridSize:w,values:b,mask:A}),t=l(d,{id:`${f}-second`,operation:v,values:b,mask:A,statistics:e.statistics});k.push(...e.nodes,...t.nodes),N=e.statistics,P=t.unitVariance}let F=e(d,`${f}-scale`,`float32`,3);k.push(n(d,{id:`${f}-scale`,operation:v,variant:`scale`,invocationCount:1,bindings:[{name:`firstUnit`,view:M.unitVariance,type:`f32`,access:`read`},...P?[{name:`secondUnit`,view:P,type:`f32`,access:`read`}]:[],{name:`scale`,view:F,type:`f32`,access:`read_write`}],declarations:u,body:`let first = firstUnit[firstUnitOffset];
  let second = ${P?`secondUnit[secondUnitOffset]`:`first`};
  let firstPower = i32(firstUnit[firstUnitOffset + 1u]);
  let secondPower = ${P?`i32(secondUnit[secondUnitOffset + 1u])`:`firstPower`};
  // Unit exponents are multiples of 64, so their mean is exact.
  let unitPower = (firstPower + secondPower) / 2;
  let unit = sqrt(first) * sqrt(second);
  scale[scaleOffset] = getPairStatisticsFixedPointScale(unit, unitPower);
  scale[scaleOffset + 1u] = unit;
  scale[scaleOffset + 2u] = f32(unitPower);`}));let I=e(d,`${f}-row-table`,`float32`,E*3);k.push(n(d,{id:`${f}-row-table`,operation:v,variant:`row-table`,invocationCount:E,bindings:[{name:`firstStatistics`,view:j.statistics,type:`f32`,access:`read`},...N?[{name:`secondStatistics`,view:N,type:`f32`,access:`read`}]:[],...x?[{name:`times`,view:x,type:`f32`,access:`read`}]:[],{name:`rowTable`,view:I,type:`f32`,access:`read_write`}],declarations:s,body:`let first = firstStatistics[firstStatisticsOffset + index];
  let second = ${N?`secondStatistics[secondStatisticsOffset + index]`:`first`};
  let time = ${x?`times[timesOffset + index]`:`0.0`};
  let usable = isFiniteValue(first) && isFiniteValue(second) && isFiniteValue(time);
  rowTable[rowTableOffset + index * 3u] = select(getQuietNaN(index), first, usable);
  rowTable[rowTableOffset + index * 3u + 1u] = second;
  rowTable[rowTableOffset + index * 3u + 2u] = time;`}));let L=`${u}
const LAG_COUNT: u32 = ${p.lagCount}u;
const TEMPORAL_LAG_COUNT: u32 = ${p.temporalLagCount}u;
const TEMPORAL_CLASSES: u32 = ${O}u;
const LARGE_TERM_UNIT: f32 = 4096.0;`,R=r(d,{id:`${f}-histogram`,operation:v,positions:_,parameters:C,gridSize:w,sortedRows:j.sortedRows,cellOffsets:j.cellOffsets,slotCount:D,channelCount:5,pairOrder:`unordered`,extraBindings:[{name:`rowTable`,view:I,type:`f32`,access:`read`},{name:`scaleView`,view:F,type:`f32`,access:`read`}],declarations:`${L}\n${h}`,focusPrologue:`let focusBase = rowTableOffset + focus * 3u;
    let focusFirst = rowTable[focusBase];
    let focusSecond = rowTable[focusBase + 1u];
    let focusTime = rowTable[focusBase + 2u];
    let maximumTime = readParameter(5u);
    let scale = scaleView[scaleViewOffset];
    let unit = scaleView[scaleViewOffset + 1u];
    let unitPower = i32(scaleView[scaleViewOffset + 2u]);
    let focusUsable = isFiniteValue(focusFirst) && isFiniteValue(maximumTime) && maximumTime > 0.0;`,pairAction:`let otherBase = rowTableOffset + neighbor * 3u;
            let otherFirst = rowTable[otherBase];
            if (!focusUsable || !isFiniteValue(otherFirst)) { continue; }
            let timeLag = abs(rowTable[otherBase + 2u] - focusTime);
            if (timeLag > maximumTime) { continue; }
            let spatialClass = select(1u + getPairLagIndex(pairDistance, lattice.maximumDistance, LAG_COUNT), 0u, deltaX == 0.0 && deltaY == 0.0);
            let temporalClass = select(1u + getPairLagIndex(timeLag, maximumTime, TEMPORAL_LAG_COUNT), 0u, timeLag == 0.0);
            let bin = spatialClass * TEMPORAL_CLASSES + temporalClass;
            let amount = 0.5 * (rowTable[otherBase] - focusFirst) * (rowTable[otherBase + 1u] - focusSecond);
            let term = scalePairStatisticsAmount(amount, unit, unitPower, scale);
            accumulate(bin, 0u, 1u);
            accumulateScaled(bin, 1u, 3u, term);
            accumulateScaled(bin, 2u, 4u, -term);`});return k.push(...R.nodes),k.push(n(d,{id:`${f}-finish`,operation:v,variant:`finish`,invocationCount:D,bindings:[{name:`accumulators`,view:R.accumulators,type:`u32`,access:`read`},{name:`scaleView`,view:F,type:`f32`,access:`read`},{name:`semivariances`,view:T.semivariances,type:`f32`,access:`read_write`},{name:`pairCounts`,view:T.pairCounts,type:`u32`,access:`read_write`},{name:`status`,view:T.status,type:`u32`,access:`read_write`}],declarations:`${s}
${L}
${i(`accumulators`,5,``,D)}`,body:`let scale = scaleView[scaleViewOffset];
  let count = readPairAccumulator(index, 0u);
  let positive = readPairAccumulator(index, 1u) + readPairAccumulator(index, 3u) * LARGE_TERM_UNIT;
  let negative = readPairAccumulator(index, 2u) + readPairAccumulator(index, 4u) * LARGE_TERM_UNIT;
  let unit = scaleView[scaleViewOffset + 1u];
  let unitPower = i32(scaleView[scaleViewOffset + 2u]);
  let value = decodePairStatisticsAmount(positive - negative, unit, unitPower, scale) / max(count, 1.0);
  let finite = isFiniteValue(value);
  semivariances[semivariancesOffset + index] = select(getQuietNaN(index), value, count > 0.0 && finite);
  pairCounts[pairCountsOffset + index] = readPairCount(index, 0u);
  // A nonzero high word of the exact 64-bit pair count saturates the uint32 pairCounts output:
  // report it as status 3, as the cross variogram and marked point statistics do.
  let countSaturated = accumulators[accumulatorsOffset + index * 10u + 1u] != 0u;
  status[statusOffset + index] = select(select(select(2u, 0u, finite), 3u, readPairOverflow() || countSaturated), 1u, count == 0.0);`})),k}export{y as t};