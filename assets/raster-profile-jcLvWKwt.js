import{t as e}from"./raster-sampling-parameters-B3LIgu1b.js";import{r as t}from"./raster-storage-preflight-7PdhsIKy.js";import{l as n}from"./raster-algebra-utils-Dg4-pR1C.js";import{t as r}from"./common-BvC4CAOY.js";import{d as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-scan-DYqXBYCv.js";import{s as o,t as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as c,O as l,_ as u,f as d,l as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m,i as h,o as g,r as _,s as v}from"./raster-algebra-input-BHpCKD9G.js";import{a as y,i as b,n as x,r as S}from"./raster-sampling-utils-CWl-arZ5.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{n as T}from"./define-run-CmSjKmXo.js";import{n as E,t as D}from"./elevation-C-LlUnhk.js";import{c as O}from"./pointer-overlay-BrluZLp7.js";import{Kc as k}from"./entry-preview-BpX85BBF.js";import{r as A,t as j}from"./bands-B1XJ904f.js";function M(e){return Math.max(1,Math.ceil(e/256))}var N=`
var<workgroup> scanScratch: array<ScanState, 256>;
fn scanWorkgroup(lane: u32, value: ScanState) -> ScanState {
  scanScratch[lane] = value;
  workgroupBarrier();
  for (var spanLength = 1u; spanLength < 256u; spanLength = spanLength << 1u) {
    var leftValue = getIdentityScanState();
    if (lane >= spanLength) {
      leftValue = scanScratch[lane - spanLength];
    }
    workgroupBarrier();
    if (lane >= spanLength) {
      scanScratch[lane] = combineScanStates(leftValue, scanScratch[lane]);
    }
    workgroupBarrier();
  }
  return scanScratch[lane];
}
`;function P(e){let{writesAggregates:t,loadsItems:n}=e;return`
struct ScanState {
  flag: u32,
  sum: f32
}
fn getIdentityScanState() -> ScanState {
  return ScanState(0u, 0.0);
}
// Segmented sum: a flagged right operand starts a new segment and replaces the running sum.
fn combineScanStates(left: ScanState, right: ScanState) -> ScanState {
  var result = right;
  if (right.flag == 0u) {
    result.sum = left.sum + right.sum;
  }
  result.flag = left.flag | right.flag;
  return result;
}
fn loadAggregate(blockIndex: u32) -> ScanState {
  let base = aggregatesOffset + 2u * blockIndex;
  return ScanState(aggregates[base], bitcast<f32>(aggregates[base + 1u]));
}
${t?`fn storeAggregate(blockIndex: u32, value: ScanState) {
  let base = aggregatesOffset + 2u * blockIndex;
  aggregates[base] = value.flag;
  aggregates[base + 1u] = bitcast<u32>(value.sum);
}`:``}
${n?`// Number of lines whose first vertex is at or before the vertex (lines are sorted by offset).
fn countLinesStartedBy(vertex: u32) -> u32 {
  var low = 0u;
  var high = LINE_COUNT;
  loop {
    if (low >= high) {
      break;
    }
    let middle = (low + high) / 2u;
    if (getVertexBegin(middle) <= vertex) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}
// Edge length from the previous vertex; a line's first vertex (or one outside every line) starts
// a segment with distance 0.
fn getVertexScanState(vertex: u32) -> ScanState {
  let startedCount = countLinesStartedBy(vertex);
  if (startedCount == 0u || getVertexBegin(startedCount - 1u) == vertex) {
    return ScanState(1u, 0.0);
  }
  let currentX = linePositions[linePositionsOffset + 2u * vertex];
  let currentY = linePositions[linePositionsOffset + 2u * vertex + 1u];
  let deltaX = currentX - linePositions[linePositionsOffset + 2u * vertex - 2u];
  let deltaY = currentY - linePositions[linePositionsOffset + 2u * vertex - 1u];
  return ScanState(0u, sqrt(deltaX * deltaX + deltaY * deltaY));
}`:``}
${N}`}function F(e){let{writesAggregates:t,loadsItems:n}=e;return`
struct ScanState {
  flag: u32,
  hasValue: u32,
  firstValue: f32,
  lastValue: f32,
  gain: f32,
  loss: f32,
  minimum: f32,
  maximum: f32
}
fn getIdentityScanState() -> ScanState {
  return ScanState(0u, 0u, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
}
// Segmented profile monoid: a flagged right operand starts a new line and replaces the running
// state. The junction delta is the difference of the last finite value on the left and the first
// finite value on the right, exactly the consecutive finite pair of a serial walk.
fn combineScanStates(left: ScanState, right: ScanState) -> ScanState {
  var result = right;
  if (right.flag == 0u) {
    if (left.hasValue == 0u) {
      result = right;
    } else if (right.hasValue == 0u) {
      result = left;
    } else {
      let delta = right.firstValue - left.lastValue;
      result.firstValue = left.firstValue;
      result.gain = (left.gain + max(delta, 0.0)) + right.gain;
      result.loss = (left.loss + max(-delta, 0.0)) + right.loss;
      result.minimum = min(left.minimum, right.minimum);
      result.maximum = max(left.maximum, right.maximum);
    }
  }
  result.flag = left.flag | right.flag;
  return result;
}
fn loadAggregate(blockIndex: u32) -> ScanState {
  let base = aggregatesOffset + 8u * blockIndex;
  return ScanState(
    aggregates[base],
    aggregates[base + 1u],
    bitcast<f32>(aggregates[base + 2u]),
    bitcast<f32>(aggregates[base + 3u]),
    bitcast<f32>(aggregates[base + 4u]),
    bitcast<f32>(aggregates[base + 5u]),
    bitcast<f32>(aggregates[base + 6u]),
    bitcast<f32>(aggregates[base + 7u])
  );
}
${t?`fn storeAggregate(blockIndex: u32, value: ScanState) {
  let base = aggregatesOffset + 8u * blockIndex;
  aggregates[base] = value.flag;
  aggregates[base + 1u] = value.hasValue;
  aggregates[base + 2u] = bitcast<u32>(value.firstValue);
  aggregates[base + 3u] = bitcast<u32>(value.lastValue);
  aggregates[base + 4u] = bitcast<u32>(value.gain);
  aggregates[base + 5u] = bitcast<u32>(value.loss);
  aggregates[base + 6u] = bitcast<u32>(value.minimum);
  aggregates[base + 7u] = bitcast<u32>(value.maximum);
}`:``}
${n?`// Line of an emitted sample: the last line whose first sample row is at or before it.
fn findSampleLine(sample: u32) -> u32 {
  var low = 0u;
  var high = LINE_COUNT;
  loop {
    if (low >= high) {
      break;
    }
    let middle = (low + high) / 2u;
    if (sampleOffsets[sampleOffsetsOffset + middle] <= sample) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low - 1u;
}
fn getSampleScanState(sample: u32, line: u32) -> ScanState {
  var result = getIdentityScanState();
  if (sampleOffsets[sampleOffsetsOffset + line] == sample) {
    result.flag = 1u;
  }
  let value = sampleValues[sampleValuesOffset + sample];
  if (isFiniteValue(value)) {
    result.hasValue = 1u;
    result.firstValue = value;
    result.lastValue = value;
    result.minimum = value;
    result.maximum = value;
  }
  return result;
}
fn getEmittedSampleCount() -> u32 {
  return min(sampleOffsets[sampleOffsetsOffset + LINE_COUNT], SAMPLE_CAPACITY);
}`:``}
${N}`}function I(e){return`let lane = localInvocationIndex;
  ${e}
  let inclusive = scanWorkgroup(lane, itemState);
  if (lane == 255u) {
    storeAggregate(workgroupIndex, inclusive);
  }`}function L(){return`let lane = localInvocationIndex;
  let chunk = (BLOCK_COUNT + 255u) / 256u;
  let chunkBegin = min(lane * chunk, BLOCK_COUNT);
  let chunkEnd = min(chunkBegin + chunk, BLOCK_COUNT);
  var chunkTotal = getIdentityScanState();
  for (var chunkBlock = chunkBegin; chunkBlock < chunkEnd; chunkBlock++) {
    chunkTotal = combineScanStates(chunkTotal, loadAggregate(chunkBlock));
  }
  let inclusive = scanWorkgroup(lane, chunkTotal);
  var running = getIdentityScanState();
  if (lane > 0u) {
    running = scanScratch[lane - 1u];
  }
  for (var chunkBlock = chunkBegin; chunkBlock < chunkEnd; chunkBlock++) {
    let aggregate = loadAggregate(chunkBlock);
    storeAggregate(chunkBlock, running);
    running = combineScanStates(running, aggregate);
  }
  _ = inclusive;`}var R=`GPURasterProfile`,z=1<<24;function B(e){return d(e,16)}var V=class{id;props;lineCount;sampleCapacity;constructor(e){this.id=e.id??`raster-profile`,this.props=e;let{id:t}=this,{output:r}=e,i=b(t,e.grid,e.noDataValue);if(g(t,`values`,e.values,e.grid,i),e.mask&&y(t,`mask`,e.mask,`uint32`,i),y(t,`positions`,e.positions,`float32x2`,1),y(t,`lineOffsets`,e.lineOffsets,`uint32`,2),y(t,`parameters`,e.parameters,`float32`,12),!r?.status?.count||!r.status.overflow)throw Error(`${t} needs output.status.count and output.status.overflow`);this.lineCount=e.lineOffsets.length-1;let a=[r.samplePositions,r.sampleDistances,r.sampleValues,r.sampleLineIds,r.sampleCumulativeGain,r.sampleCumulativeLoss].filter(e=>e!==void 0),o=e.sampleCapacity??(a.length?Math.min(...a.map(e=>e.length)):void 0);if(o===void 0)throw Error(`${t} needs sampleCapacity when no sample column is provided`);u(t,`sampleCapacity`,o),this.sampleCapacity=o;for(let[e,n]of[[`samplePositions`,`float32x2`],[`sampleDistances`,`float32`],[`sampleValues`,`float32`],[`sampleLineIds`,`uint32`],[`sampleCumulativeGain`,`float32`],[`sampleCumulativeLoss`,`float32`]])r[e]&&y(t,`output.${e}`,r[e],n,o);for(let e of[`count`,`overflow`,`requiredCount`])r.status[e]&&y(t,`output.status.${e}`,r.status[e],`uint32`,1);r.lineSampleOffsets&&y(t,`output.lineSampleOffsets`,r.lineSampleOffsets,`uint32`,this.lineCount+1);for(let e of[`lineLengths`,`lineGains`,`lineLosses`,`lineMinimums`,`lineMaximums`])r[e]&&y(t,`output.${e}`,r[e],`float32`,this.lineCount);let{status:s,...c}=r;n(t,Object.fromEntries([...Object.entries(c).map(([e,t])=>[`output.${e}`,t]),...Object.entries(s).map(([e,t])=>[`output.status.${e}`,t])])),p(t,Object.fromEntries([...Object.entries(c).map(([e,t])=>[`output.${e}`,t]),...Object.entries(s).map(([e,t])=>[`output.status.${e}`,t])]),{...x(e.values),mask:e.mask,positions:e.positions,lineOffsets:e.lineOffsets,parameters:e.parameters})}getCommandNodes(e){l(this.id,`line count (lineOffsets.length - 1)`,this.lineCount,B(e.device));let n=this.props,u=!!(n.output.sampleCumulativeGain||n.output.sampleCumulativeLoss||n.output.lineGains||n.output.lineLosses||n.output.lineMinimums||n.output.lineMaximums),d=!!(n.output.sampleValues||u),p=!!(d||n.output.samplePositions||n.output.sampleDistances||n.output.sampleLineIds);d&&v(e,this.id,[n.values],n.grid),t(e,this.id,[d?n.mask:void 0,n.positions,n.lineOffsets,n.parameters,...f(n.output)],{"vertex distances":n.positions.length*4,"sample counts and offsets":(this.lineCount+1)*4,"sample positions":p&&!n.output.samplePositions?this.sampleCapacity*8:0,"sample values":d&&!n.output.sampleValues?this.sampleCapacity*4:0,"vertex scan states":M(n.positions.length)*2*4,"sample scan states":u?M(this.sampleCapacity)*8*4:0,"line summaries":n.output.lineGains||n.output.lineLosses||n.output.lineMinimums||n.output.lineMaximums?this.lineCount*16:0,"truncation status":4});let{id:g,props:y,lineCount:b,sampleCapacity:x}=this,{output:T}=y;c(g,e,[...h(y.values),y.mask,y.positions,y.lineOffsets,y.parameters,...Object.values({...T,status:void 0}),...Object.values(T.status)]);let E=y.positions.length,D=r(Math.floor(4294967295/(b+1)),1,z),O=[],k=i(e,`${g}-vertex-distances`,`float32`,E),A=i(e,`${g}-sample-counts`,`uint32`,b+1),j=i(e,`${g}-sample-offsets`,`uint32`,b+1),N=i(e,`${g}-truncated`,`uint32`,1),V=`const LINE_COUNT: u32 = ${b}u;
const VERTEX_COUNT: u32 = ${E}u;
const SAMPLE_CAPACITY: u32 = ${x}u;
const MAXIMUM_PER_LINE: u32 = ${D}u;
fn getVertexBegin(line: u32) -> u32 {
  return min(lineOffsets[lineOffsetsOffset + line], VERTEX_COUNT);
}
fn getVertexEnd(line: u32, vertexBegin: u32) -> u32 {
  return max(min(lineOffsets[lineOffsetsOffset + line + 1u], VERTEX_COUNT), vertexBegin);
}`,H=M(E),U=i(e,`${g}-vertex-aggregates`,`uint32`,H*2),W=e=>[{name:`linePositions`,view:y.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:y.lineOffsets,type:`u32`,access:`read`},{name:`aggregates`,view:U,type:`u32`,access:e}];if(O.push(s(e,{id:`${g}-truncated-fill`,operation:R,view:N,type:`u32`,value:`0u`}),o(e,{id:`${g}-measure`,operation:R,variant:`measure`,bindings:W(`read_write`),invocationCount:H*256,guardIndex:!1,workgroupSize:256,declarations:`${V}
${P({writesAggregates:!0,loadsItems:!0})}`,body:I(`var itemState = getIdentityScanState();
  if (index < VERTEX_COUNT) {
    itemState = getVertexScanState(index);
  }`)}),o(e,{id:`${g}-measure-carries`,operation:R,variant:`measure-carries`,bindings:[W(`read_write`)[2]],invocationCount:256,guardIndex:!1,workgroupSize:256,declarations:`const BLOCK_COUNT: u32 = ${H}u;
${P({writesAggregates:!0,loadsItems:!1})}`,body:L()}),o(e,{id:`${g}-measure-distances`,operation:R,variant:`measure-distances`,bindings:[...W(`read`),{name:`vertexDistances`,view:k,type:`f32`,access:`read_write`}],invocationCount:H*256,guardIndex:!1,workgroupSize:256,declarations:`${V}
${P({writesAggregates:!1,loadsItems:!0})}`,body:`var itemState = getIdentityScanState();
  if (index < VERTEX_COUNT) {
    itemState = getVertexScanState(index);
  }
  let prefix = scanWorkgroup(localInvocationIndex, itemState);
  let result = combineScanStates(loadAggregate(workgroupIndex), prefix);
  if (index < VERTEX_COUNT) {
    vertexDistances[vertexDistancesOffset + index] = result.sum;
  }`}),o(e,{id:`${g}-sample-counts`,operation:R,variant:`sample-counts`,bindings:[{name:`lineOffsets`,view:y.lineOffsets,type:`u32`,access:`read`},{name:`params`,view:y.parameters,type:`f32`,access:`read`},{name:`vertexDistances`,view:k,type:`f32`,access:`read`},{name:`sampleCounts`,view:A,type:`u32`,access:`read_write`},{name:`truncated`,view:N,type:`atomic<u32>`,access:`read_write`}],invocationCount:b+1,declarations:V,body:`if (index >= LINE_COUNT) {
    sampleCounts[sampleCountsOffset + index] = 0u;
    return;
  }
  let vertexBegin = getVertexBegin(index);
  let vertexEnd = getVertexEnd(index, vertexBegin);
  var count = 0u;
  if (vertexEnd > vertexBegin) {
    let distance = vertexDistances[vertexDistancesOffset + vertexEnd - 1u];
    count = 1u;
    if (distance > 0.0) {
      let spacing = params[paramsOffset + 10u];
      var segments = u32(min(ceil(distance / spacing), f32(MAXIMUM_PER_LINE)));
      if (segments > 0u && f32(segments - 1u) * spacing >= distance) {
        segments -= 1u;
      }
      if (f32(segments) * spacing < distance) {
        segments += 1u;
      }
      count = segments + 1u;
      if (count > MAXIMUM_PER_LINE) {
        count = MAXIMUM_PER_LINE;
        atomicMax(&truncated[truncatedOffset], 1u);
      }
    }
  }
  sampleCounts[sampleCountsOffset + index] = count;`})),O.push(...new a({id:`${g}-scan`,input:A,output:j}).getCommandNodes(e)),p){let t=T.samplePositions??i(e,`${g}-sample-positions`,`float32x2`,x),n=[{name:`linePositions`,view:y.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:y.lineOffsets,type:`u32`,access:`read`},{name:`vertexDistances`,view:k,type:`f32`,access:`read`},{name:`sampleOffsets`,view:j,type:`u32`,access:`read`},{name:`params`,view:y.parameters,type:`f32`,access:`read`},{name:`positionsOut`,view:t,type:`f32`,access:`read_write`}];if(T.sampleDistances&&n.push({name:`distancesOut`,view:T.sampleDistances,type:`f32`,access:`read_write`}),T.sampleLineIds&&n.push({name:`lineIdsOut`,view:T.sampleLineIds,type:`u32`,access:`read_write`}),O.push(o(e,{id:`${g}-locate`,operation:R,variant:`locate`,bindings:n,invocationCount:x,declarations:`${V}
${w}`,body:`let total = sampleOffsets[sampleOffsetsOffset + LINE_COUNT];
  if (index >= total) {
    positionsOut[positionsOutOffset + 2u * index] = getNaN();
    positionsOut[positionsOutOffset + 2u * index + 1u] = getNaN();
    ${T.sampleDistances?`distancesOut[distancesOutOffset + index] = getNaN();`:``}
    ${T.sampleLineIds?`lineIdsOut[lineIdsOutOffset + index] = 0xffffffffu;`:``}
    return;
  }
  var low = 0u;
  var high = LINE_COUNT;
  loop {
    if (low >= high) {
      break;
    }
    let middle = (low + high) / 2u;
    if (sampleOffsets[sampleOffsetsOffset + middle] <= index) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let line = low - 1u;
  let vertexBegin = getVertexBegin(line);
  let vertexEnd = getVertexEnd(line, vertexBegin);
  let firstSample = sampleOffsets[sampleOffsetsOffset + line];
  let sampleCount = sampleOffsets[sampleOffsetsOffset + line + 1u] - firstSample;
  let localSample = index - firstSample;
  let lastVertex = vertexEnd - 1u;
  let length = vertexDistances[vertexDistancesOffset + lastVertex];
  var distance = length;
  var positionX = linePositions[linePositionsOffset + 2u * lastVertex];
  var positionY = linePositions[linePositionsOffset + 2u * lastVertex + 1u];
  if (localSample + 1u < sampleCount) {
    distance = min(f32(localSample) * params[paramsOffset + 10u], length);
    var searchLow = vertexBegin + 1u;
    var searchHigh = vertexEnd;
    loop {
      if (searchLow >= searchHigh) {
        break;
      }
      let middle = (searchLow + searchHigh) / 2u;
      if (vertexDistances[vertexDistancesOffset + middle] <= distance) {
        searchLow = middle + 1u;
      } else {
        searchHigh = middle;
      }
    }
    let segmentStart = searchLow - 1u;
    if (segmentStart < lastVertex) {
      let startDistance = vertexDistances[vertexDistancesOffset + segmentStart];
      let endDistance = vertexDistances[vertexDistancesOffset + segmentStart + 1u];
      let t = (distance - startDistance) / (endDistance - startDistance);
      let startX = linePositions[linePositionsOffset + 2u * segmentStart];
      let startY = linePositions[linePositionsOffset + 2u * segmentStart + 1u];
      let endX = linePositions[linePositionsOffset + 2u * segmentStart + 2u];
      let endY = linePositions[linePositionsOffset + 2u * segmentStart + 3u];
      positionX = startX + (endX - startX) * t;
      positionY = startY + (endY - startY) * t;
    }
  }
  positionsOut[positionsOutOffset + 2u * index] = positionX;
  positionsOut[positionsOutOffset + 2u * index + 1u] = positionY;
  ${T.sampleDistances?`distancesOut[distancesOutOffset + index] = distance;`:``}
  ${T.sampleLineIds?`lineIdsOut[lineIdsOutOffset + index] = line;`:``}`})),d){let n=_(e,`${g}-source`,y.values,y.grid);O.push(...n.nodes);let r=T.sampleValues??i(e,`${g}-sample-values`,`float32`,x),a=[{name:`raster`,view:n.values,type:`f32`,access:`read`}];if(y.mask&&a.push({name:`validity`,view:y.mask,type:`u32`,access:`read`}),a.push({name:`samplePositions`,view:t,type:`f32`,access:`read`},{name:`params`,view:y.parameters,type:`f32`,access:`read`},{name:`valuesOut`,view:r,type:`f32`,access:`read_write`}),O.push(o(e,{id:`${g}-sample`,operation:R,variant:`sample`,bindings:a,invocationCount:x,declarations:S({width:y.grid.width,height:y.grid.height,noDataValue:m(y.values)?void 0:y.noDataValue,hasValidity:!!y.mask}),body:`valuesOut[valuesOutOffset + index] = sampleRaster(
    samplePositions[samplePositionsOffset + 2u * index],
    samplePositions[samplePositionsOffset + 2u * index + 1u]
  );`})),u){let t=M(x),n=i(e,`${g}-sample-aggregates`,`uint32`,t*8),a=!!(T.lineGains||T.lineLosses||T.lineMinimums||T.lineMaximums),s=a?i(e,`${g}-line-summaries`,`float32`,4*b):void 0,c=`const LINE_COUNT: u32 = ${b}u;
const SAMPLE_CAPACITY: u32 = ${x}u;
${w}
${C}`,l=e=>[{name:`sampleOffsets`,view:j,type:`u32`,access:`read`},{name:`sampleValues`,view:r,type:`f32`,access:`read`},{name:`aggregates`,view:n,type:`u32`,access:e}],u=`var itemState = getIdentityScanState();
  var line = 0u;
  let isActive = index < getEmittedSampleCount();
  if (isActive) {
    line = findSampleLine(index);
    itemState = getSampleScanState(index, line);
  }`,d=l(`read`),f=[[`cumulativeGainOut`,T.sampleCumulativeGain],[`cumulativeLossOut`,T.sampleCumulativeLoss],[`lineSummaries`,s]];for(let[e,t]of f)t&&d.push({name:e,view:t,type:`f32`,access:`read_write`});if(O.push(o(e,{id:`${g}-cumulative-blocks`,operation:R,variant:`cumulative-blocks`,bindings:l(`read_write`),invocationCount:t*256,guardIndex:!1,workgroupSize:256,declarations:`${c}
${F({writesAggregates:!0,loadsItems:!0})}`,body:I(u)}),o(e,{id:`${g}-cumulative-carries`,operation:R,variant:`cumulative-carries`,bindings:[l(`read_write`)[2]],invocationCount:256,guardIndex:!1,workgroupSize:256,declarations:`const BLOCK_COUNT: u32 = ${t}u;
${F({writesAggregates:!0,loadsItems:!1})}`,body:L()}),o(e,{id:`${g}-cumulative`,operation:R,variant:`cumulative`,bindings:d,invocationCount:t*256,guardIndex:!1,workgroupSize:256,declarations:`${c}
${F({writesAggregates:!1,loadsItems:!0})}`,body:`${u}
  let prefix = scanWorkgroup(localInvocationIndex, itemState);
  let result = combineScanStates(loadAggregate(workgroupIndex), prefix);
  if (isActive) {
    ${T.sampleCumulativeGain?`cumulativeGainOut[cumulativeGainOutOffset + index] = result.gain;`:``}
    ${T.sampleCumulativeLoss?`cumulativeLossOut[cumulativeLossOutOffset + index] = result.loss;`:``}
    ${a?`// The last emitted sample of a line holds the line totals.
    if (min(sampleOffsets[sampleOffsetsOffset + line + 1u], SAMPLE_CAPACITY) == index + 1u) {
      let summaryBase = lineSummariesOffset + 4u * line;
      lineSummaries[summaryBase] = result.gain;
      lineSummaries[summaryBase + 1u] = result.loss;
      lineSummaries[summaryBase + 2u] = select(getNaN(), result.minimum, result.hasValue != 0u);
      lineSummaries[summaryBase + 3u] = select(getNaN(), result.maximum, result.hasValue != 0u);
    }`:``}
  }`})),s){let t=[{name:`sampleOffsets`,view:j,type:`u32`,access:`read`},{name:`lineSummaries`,view:s,type:`f32`,access:`read`}];for(let[e,n]of[[`lineGainsOut`,T.lineGains],[`lineLossesOut`,T.lineLosses],[`lineMinimumsOut`,T.lineMinimums],[`lineMaximumsOut`,T.lineMaximums]])n&&t.push({name:e,view:n,type:`f32`,access:`read_write`});O.push(o(e,{id:`${g}-summaries`,operation:R,variant:`summaries`,bindings:t,invocationCount:b,declarations:`const SAMPLE_CAPACITY: u32 = ${x}u;
${w}`,body:`let firstSample = min(sampleOffsets[sampleOffsetsOffset + index], SAMPLE_CAPACITY);
  let endSample = min(sampleOffsets[sampleOffsetsOffset + index + 1u], SAMPLE_CAPACITY);
  let hasSamples = endSample > firstSample;
  let summaryBase = lineSummariesOffset + 4u * index;
  ${T.lineGains?`lineGainsOut[lineGainsOutOffset + index] = select(0.0, lineSummaries[summaryBase], hasSamples);`:``}
  ${T.lineLosses?`lineLossesOut[lineLossesOutOffset + index] = select(0.0, lineSummaries[summaryBase + 1u], hasSamples);`:``}
  ${T.lineMinimums?`lineMinimumsOut[lineMinimumsOutOffset + index] = select(getNaN(), lineSummaries[summaryBase + 2u], hasSamples);`:``}
  ${T.lineMaximums?`lineMaximumsOut[lineMaximumsOutOffset + index] = select(getNaN(), lineSummaries[summaryBase + 3u], hasSamples);`:``}`}))}}}}if(T.lineSampleOffsets||T.lineLengths){let t=[{name:`sampleOffsets`,view:j,type:`u32`,access:`read`},{name:`lineOffsets`,view:y.lineOffsets,type:`u32`,access:`read`},{name:`vertexDistances`,view:k,type:`f32`,access:`read`}];T.lineSampleOffsets&&t.push({name:`lineSampleOffsetsOut`,view:T.lineSampleOffsets,type:`u32`,access:`read_write`}),T.lineLengths&&t.push({name:`lineLengthsOut`,view:T.lineLengths,type:`f32`,access:`read_write`}),O.push(o(e,{id:`${g}-finish-lines`,operation:R,variant:`finish-lines`,bindings:t,invocationCount:b+1,declarations:V,body:`${T.lineSampleOffsets?`lineSampleOffsetsOut[lineSampleOffsetsOutOffset + index] = min(sampleOffsets[sampleOffsetsOffset + index], SAMPLE_CAPACITY);`:``}
  if (index < LINE_COUNT) {
    let vertexBegin = getVertexBegin(index);
    let vertexEnd = getVertexEnd(index, vertexBegin);
    var length = 0.0;
    if (vertexEnd > vertexBegin) {
      length = vertexDistances[vertexDistancesOffset + vertexEnd - 1u];
    }
    ${T.lineLengths?`lineLengthsOut[lineLengthsOutOffset + index] = length;`:``}
  }`}))}let G=[{name:`sampleOffsets`,view:j,type:`u32`,access:`read`},{name:`truncated`,view:N,type:`u32`,access:`read`},{name:`countOut`,view:T.status.count,type:`u32`,access:`read_write`},{name:`overflowOut`,view:T.status.overflow,type:`u32`,access:`read_write`}];return T.status.requiredCount&&G.push({name:`totalOut`,view:T.status.requiredCount,type:`u32`,access:`read_write`}),O.push(o(e,{id:`${g}-finish-counts`,operation:R,variant:`finish-counts`,bindings:G,invocationCount:1,declarations:`const LINE_COUNT: u32 = ${b}u;
const SAMPLE_CAPACITY: u32 = ${x}u;`,body:`let total = sampleOffsets[sampleOffsetsOffset + LINE_COUNT];
  countOut[countOutOffset] = min(total, SAMPLE_CAPACITY);
  overflowOut[overflowOutOffset] = select(0u, 1u, total > SAMPLE_CAPACITY || truncated[truncatedOffset] != 0u);
  ${T.status.requiredCount?`totalOut[totalOutOffset] = total;`:``}`})),O}},H=[`nearest`,`bilinear`,`bicubic`],U=1500,W=[.05,.04,.5,.3],G=2.2,K=T({parameters:k,rebuildOn:[`gridWidth`],caption:`A raster and three lines in; samples along each line and their profile out.`,createInputs:async({world:e})=>({world:e,sampleElevation:await E(),anchor:[.04*e.width,.5],end:[.96*e.width,.55]}),build(t,n,r){let{grid:i,columns:a,rows:o}=A(n.world,r.gridWidth),s=t.upload(`raster`,`float32`,D(n.sampleElevation(a,o).elevation)),c=t.allocate(`line-positions`,`float32x2`,2),l=t.upload(`line-offsets`,`uint32`,Uint32Array.of(0,2)),u=t.allocate(`parameters`,`float32`,12),d=t.allocate(`count`,`uint32`,1),f=t.allocate(`overflow`,`uint32`,1),p=t.allocate(`required-count`,`uint32`,1),m=t.allocate(`sample-positions`,`float32x2`,U),h=t.allocate(`sample-distances`,`float32`,U),g=t.allocate(`sample-values`,`float32`,U);return t.graph.add(new V({grid:i,values:s.view,positions:c.view,lineOffsets:l.view,sampleCapacity:U,parameters:u.view,output:{status:{count:d.view,overflow:f.view,requiredCount:p.view},samplePositions:m.view,sampleDistances:h.view,sampleValues:g.view}})),{outputs:{raster:s,samplePositions:m,sampleDistances:h,sampleValues:g,count:d,columns:a,rows:o},update:t=>{c.write(Float32Array.from([...n.anchor,...n.end])),u.write(e({spacing:t.spacing,method:H[Math.round(t.method)]},i))}}},interaction:{kind:`drag`,hint:`drag the profile line`,rest:[.96,.45],resolve:(e,{inputs:t,outputs:n,world:r,peek:i})=>{t.end=[e.x,e.y];let a=i(n.count),o=i(n.sampleValues),s=0;if(a&&o){let e=1/0,t=-1/0;for(let n=0;n<a[0];n++)e=Math.min(e,o[n]),t=Math.max(t,o[n]);s=t-e}let c=Math.hypot(t.end[0]-t.anchor[0],t.end[1]-t.anchor[1]);return{rerun:!0,glyphs:[{shape:`line`,from:t.anchor,to:t.end},{shape:`crosshair`,at:t.end},{shape:`box`,minimum:[r.width*W[0],r.height*W[1]],maximum:[r.width*W[2],r.height*W[3]]}],readout:`length ${O(c)} | ${a?a[0]:`-`} samples | relief ${O(s)}`}}},draw:({outputs:e})=>[j(e,e.raster,{ramp:`sequential`,range:[0,1],alpha:.8}),{layer:`dots`,positions:e.samplePositions,values:e.sampleValues,count:U,radius:4,range:[0,1],ramp:`diverging`},{layer:`chart`,kind:`scatter`,values:e.sampleValues,xValues:e.sampleDistances,xRange:[0,G],range:[0,1],color:[1,1,1,.95],radius:3,rectangle:W}]});export{K as default};