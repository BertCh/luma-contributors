import{r as e}from"./geometry-storage-validation-B30NLr5Y.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{C as a,_ as o,j as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as u}from"./validate-outline-output-passes-BsmPd4Rg.js";import{s as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as f,s as p}from"./line-segmentize-kernels-D9Xa50ky.js";import{i as m,n as h,r as g,t as _}from"./line-geometry-output-BS32bX2j.js";import{n as v}from"./define-run-CmSjKmXo.js";import{d as y,s as b}from"./pointer-overlay-BrluZLp7.js";import{a as x,c as S,f as C,l as w,n as T,r as E}from"./lines-Dx6x66hs.js";import{Wf as D}from"./entry-preview-BpX85BBF.js";function O(e,t){return d(e,{id:`${t.id}-metadata-prepare`,operation:`GPULineSmooth`,variant:`metadata-prepare`,invocationCount:t.positions.length,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`rowMeasures`,view:t.rowMeasures,type:`f32`,access:`read`},{name:`destination`,view:t.destination,type:`u32`,access:`read_write`}],declarations:`const LINE_COUNT: u32 = ${t.lineOffsets.length-1}u;
const CLOSED: bool = ${t.closed};
fn point(row: u32) -> vec2f { return vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]); }`,body:`var low = 0u; var high = LINE_COUNT;
while (high - low > 1u) { let middle = low + (high - low) / 2u; if (lineOffsets[lineOffsetsOffset + middle] <= index) { low = middle; } else { high = middle; } }
let first = lineOffsets[lineOffsetsOffset + low];
let last = min(lineOffsets[lineOffsetsOffset + low + 1u], (arrayLength(&positions) - positionsOffset) / 2u);
var total = 0.0;
if (last > first) {
  total = rowMeasures[rowMeasuresOffset + last - 1u];
  if (CLOSED) { total += length(point(first) - point(last - 1u)); }
}
let base = destinationOffset + index * 4u;
destination[base] = index - first;
destination[base + 1u] = 0u;
destination[base + 2u] = bitcast<u32>(rowMeasures[rowMeasuresOffset + index]);
destination[base + 3u] = bitcast<u32>(total);`})}function k(e,t){let{output:n}=t;return d(e,{id:`${t.id}-metadata-publish`,operation:`GPULineSmooth`,variant:`metadata-publish`,invocationCount:n.positions.length,bindings:[{name:`metadata`,view:t.metadata,type:`u32`,access:`read`},{name:`lineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`outputOffsets`,view:n.lineOffsets,type:`u32`,access:`read`},{name:`smoothStarts`,view:t.smoothStarts,type:`u32`,access:`read`},...n.sourceRows?[{name:`sourceRows`,view:n.sourceRows,type:`u32`,access:`read_write`}]:[],...n.measures?[{name:`measures`,view:n.measures,type:`f32`,access:`read_write`}]:[]],declarations:`const LINE_COUNT: u32 = ${t.lineOffsets.length-1}u;
const CLOSED: bool = ${t.closed};
const SCALE: u32 = ${2**t.iterationCount}u;`,body:`let lineCount = LINE_COUNT;
var sourceRow = 0xffffffffu; var measure = 0.0;
if (index < outputOffsets[outputOffsetsOffset + lineCount]) {
  var low = 0u; var high = lineCount;
  while (high - low > 1u) { let middle = low + (high - low) / 2u; if (outputOffsets[outputOffsetsOffset + middle] <= index) { low = middle; } else { high = middle; } }
  let base = metadataOffset + index * 4u;
  sourceRow = lineOffsets[lineOffsetsOffset + low] + metadata[base];
  measure = bitcast<f32>(metadata[base + 2u]);
  let smoothCount = smoothStarts[smoothStartsOffset + low + 1u] - smoothStarts[smoothStartsOffset + low];
  let first = outputOffsets[outputOffsetsOffset + low];
  let firstMeasure = bitcast<f32>(metadata[metadataOffset + first * 4u + 2u]);
  if (CLOSED && smoothCount > 0u && (measure < firstMeasure || index - first == smoothCount * SCALE)) { measure += bitcast<f32>(metadata[base + 3u]); }
}
${n.sourceRows?`sourceRows[sourceRowsOffset + index] = sourceRow;`:``}
${n.measures?`measures[measuresOffset + index] = measure;`:``}`})}function A(e,t){let n=t.lineOffsets.length-1;return d(e,{id:t.id,operation:t.operation,variant:`smooth-prepare`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`smoothCounts`,view:t.smoothCounts,type:`u32`,access:`read_write`},{name:`plainCounts`,view:t.plainCounts,type:`u32`,access:`read_write`},{name:`smoothFlags`,view:t.smoothFlags,type:`u32`,access:`read_write`}],invocationCount:n+1,declarations:`const LINE_COUNT: u32 = ${n}u;
const ROW_COUNT: u32 = ${t.positions.length}u;
const CLOSED: bool = ${t.closed};

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`,body:`var smoothCount = 0u;
  var plainCount = 0u;
  if (index < LINE_COUNT) {
    let start = min(lineOffsets[lineOffsetsOffset + index], ROW_COUNT);
    let end = min(max(lineOffsets[lineOffsetsOffset + index + 1u], start), ROW_COUNT);
    let count = end - start;
    var effectiveCount = count;
    if (CLOSED && count >= 2u && all(getPosition(start) == getPosition(end - 1u))) {
      effectiveCount = count - 1u;
    }
    let smoothable = select(count >= 2u, effectiveCount >= 3u, CLOSED);
    smoothCount = select(0u, effectiveCount, smoothable);
    plainCount = select(count, 0u, smoothable);
  }
  smoothCounts[smoothCountsOffset + index] = smoothCount;
  plainCounts[plainCountsOffset + index] = plainCount;
  smoothFlags[smoothFlagsOffset + index] = select(0u, 1u, smoothCount > 0u);`})}var j=`
fn getLevelOffset(line: u32, scale: u32, withClosing: bool) -> u32 {
  var offset = smoothStarts[smoothStartsOffset + line] * scale + plainStarts[plainStartsOffset + line];
  if (withClosing) {
    offset += getClosingStart(line);
  }
  return offset;
}
`;function M(e,t){let n=t.closed,r=[{name:`source`,view:t.source,type:t.metadata?`u32`:`f32`,access:`read`},{name:`lineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`smoothStarts`,view:t.smoothStarts,type:`u32`,access:`read`},{name:`plainStarts`,view:t.plainStarts,type:`u32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`destination`,view:t.destination,type:t.metadata?`u32`:`f32`,access:`read_write`},{name:`levelState`,view:t.levelState,type:`u32`,access:`read`}];n&&t.smoothFlagStarts&&r.push({name:`smoothFlagStarts`,view:t.smoothFlagStarts,type:`u32`,access:`read`});let i=t.destination.length;return d(e,{id:t.id,operation:t.operation,variant:t.metadata?`smooth-level-metadata`:`smooth-level`,bindings:r,invocationCount:i,declarations:`const LINE_COUNT: u32 = ${t.lineCount}u;
const CAPACITY: u32 = ${i}u;
const CLOSED: bool = ${t.closed};

fn getClosingStart(line: u32) -> u32 {
  ${n?`return smoothFlagStarts[smoothFlagStartsOffset + line];`:`return 0u;`}
}
${j}

fn getSource(row: u32) -> ${t.metadata?`vec4f`:`vec2f`} {
  ${t.metadata?`let base = sourceOffset + 4u * row; return vec4f(0.0, bitcast<f32>(source[base + 1u]), bitcast<f32>(source[base + 2u]), bitcast<f32>(source[base + 3u]));`:`return vec2f(source[sourceOffset + 2u * row], source[sourceOffset + 2u * row + 1u]);`}
}`,body:`// The level lives in a GPU word, so no pipeline depends on the level (rule 12).
  let currentLevel = levelState[levelStateOffset];
  let IS_FIRST_LEVEL = currentLevel == 0u;
  let WITH_CLOSING = CLOSED && currentLevel + 1u == levelState[levelStateOffset + 1u];
  let SOURCE_LENGTH = (arrayLength(&source) - sourceOffset) / ${t.metadata?4:2}u;
  let sourceScale = 1u << currentLevel;
  let destinationScale = sourceScale << 1u;
  let total = getLevelOffset(LINE_COUNT, destinationScale, WITH_CLOSING);
  if (index >= total) {
    return;
  }
  // Largest line whose destination offset is at most index.
  var low = 0u;
  var high = LINE_COUNT;
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (getLevelOffset(middle, destinationScale, WITH_CLOSING) <= index) {
      low = middle;
    } else {
      high = middle;
    }
  }
  let line = low;
  let local = index - getLevelOffset(line, destinationScale, WITH_CLOSING);
  let smoothCount = smoothStarts[smoothStartsOffset + line + 1u] - smoothStarts[smoothStartsOffset + line];
  var sourceStart = getLevelOffset(line, sourceScale, false);
  if (IS_FIRST_LEVEL) {
    sourceStart = lineOffsets[lineOffsetsOffset + line];
  }
  var vertex: ${t.metadata?`vec4f`:`vec2f`};
  ${t.metadata?`var sourceRow = 0u;`:``}
  if (smoothCount == 0u) {
    // Copied line.
    if (sourceStart + local >= SOURCE_LENGTH) {
      return;
    }
    vertex = getSource(sourceStart + local);
    ${t.metadata?`sourceRow = source[sourceOffset + 4u * (sourceStart + local)];`:``}
  } else {
    let count = smoothCount * sourceScale;
    let ratio = parameters[parametersOffset];
    var edge = 0u;
    var isSecond = false;
    var copyRow = 0xffffffffu;
    if (CLOSED) {
      let wrapped = select(local, 0u, local == 2u * count);
      edge = wrapped / 2u;
      isSecond = (wrapped & 1u) == 1u;
    } else if (local == 0u) {
      copyRow = 0u;
    } else if (local == 2u * count - 1u) {
      copyRow = count - 1u;
    } else {
      edge = (local - 1u) / 2u;
      isSecond = ((local - 1u) & 1u) == 1u;
    }
    if (copyRow != 0xffffffffu) {
      if (sourceStart + copyRow >= SOURCE_LENGTH) {
        return;
      }
      vertex = getSource(sourceStart + copyRow);
      ${t.metadata?`sourceRow = source[sourceOffset + 4u * (sourceStart + copyRow)];`:``}
    } else {
      let nextEdge = select(edge + 1u, 0u, edge + 1u == count);
      if (sourceStart + max(edge, nextEdge) >= SOURCE_LENGTH) {
        return;
      }
      let start = getSource(sourceStart + edge);
      var end = getSource(sourceStart + nextEdge);
      ${t.metadata?`let startRow = source[sourceOffset + 4u * (sourceStart + edge)];
      let endRow = source[sourceOffset + 4u * (sourceStart + nextEdge)];
      var rowDistance = endRow - startRow;
      let wrapped = CLOSED && (endRow < startRow || (endRow == startRow && end.y < start.y));
      if (wrapped) { rowDistance = smoothCount - startRow + endRow; end.z += start.w; }
      end.y += f32(rowDistance);`:``}
      let weight = select(ratio, 1.0 - ratio, isSecond);
      vertex = start * (1.0 - weight) + end * weight;
      ${t.metadata?`vertex.w = start.w;
      let advance = u32(floor(vertex.y));
      sourceRow = startRow + advance;
      vertex.y -= f32(advance);
      if (CLOSED && sourceRow >= smoothCount) { sourceRow -= smoothCount; vertex.z -= vertex.w; }`:``}
    }
  }
  if (index < CAPACITY) {
    ${t.metadata?`destination[destinationOffset + 4u * index] = sourceRow;
    destination[destinationOffset + 4u * index + 1u] = bitcast<u32>(vertex.y);
    destination[destinationOffset + 4u * index + 2u] = bitcast<u32>(vertex.z);
    destination[destinationOffset + 4u * index + 3u] = bitcast<u32>(vertex.w);`:`destination[destinationOffset + 2u * index] = vertex.x;
    destination[destinationOffset + 2u * index + 1u] = vertex.y;`}
  }`})}function N(e,t){let n=[{name:`smoothStarts`,view:t.smoothStarts,type:`u32`,access:`read`},{name:`plainStarts`,view:t.plainStarts,type:`u32`,access:`read`}];return t.closed&&t.smoothFlagStarts&&n.push({name:`smoothFlagStarts`,view:t.smoothFlagStarts,type:`u32`,access:`read`}),n.push({name:`outputLineOffsets`,view:t.outputLineOffsets,type:`u32`,access:`read_write`},{name:`overflowOut`,view:t.overflow,type:`u32`,access:`read_write`}),t.vertexCount&&n.push({name:`vertexCountOut`,view:t.vertexCount,type:`u32`,access:`read_write`}),t.requiredVertexCount&&n.push({name:`totalOut`,view:t.requiredVertexCount,type:`u32`,access:`read_write`}),d(e,{id:t.id,operation:t.operation,variant:`smooth-publish`,bindings:n,invocationCount:t.lineCount+1,declarations:`const LINE_COUNT: u32 = ${t.lineCount}u;
const CAPACITY: u32 = ${t.capacity}u;
const SCALE: u32 = ${2**t.iterationCount}u;

fn getClosingStart(line: u32) -> u32 {
  ${t.closed?`return smoothFlagStarts[smoothFlagStartsOffset + line];`:`return 0u;`}
}
${j}`,body:`let total = getLevelOffset(LINE_COUNT, SCALE, true);
  outputLineOffsets[outputLineOffsetsOffset + index] = min(getLevelOffset(index, SCALE, true), CAPACITY);
  if (index == 0u) {
    overflowOut[overflowOutOffset] = select(0u, 1u, total > CAPACITY);
    ${t.vertexCount?`vertexCountOut[vertexCountOutOffset] = min(total, CAPACITY);`:``}
    ${t.requiredVertexCount?`totalOut[totalOutOffset] = total;`:``}
  }`})}function P(e,t){return d(e,{id:t.id,operation:t.operation,variant:t.reset?`smooth-level-reset`:`smooth-level-advance`,bindings:[{name:`levelState`,view:t.levelState,type:`u32`,access:`read_write`}],invocationCount:1,body:t.reset?`levelState[levelStateOffset] = 0u; levelState[levelStateOffset + 1u] = ${t.iterationCount??1}u;`:`levelState[levelStateOffset] = levelState[levelStateOffset] + 1u;`})}var F=`GPULineSmooth`,I=2147483647,L=1073741823,R=4294967295;function z(e={},t=new Float32Array(4)){if(t.length<4)throw Error(`Line smooth target must hold 4 elements`);let n=e.ratio??.25;if(!(n>0&&n<=.5))throw Error(`Line smooth ratio must be in (0, 0.5]`);return t.set([n,0,0,0]),t}var B=class{id;props;spatialContext;closed;constructor(n){let i=r(n,[`id`,`positions`,`lineOffsets`,`spatialContext`,`iterationCount`,`closed`,`parameters`,`output`]);n=Object.freeze({...i,output:_(i.id??`line-smooth`,i.output,{writesApproximation:!1})}),this.id=n.id??`line-smooth`,this.props=n,this.closed=n.closed??!1,this.spatialContext=t(this.id,n.spatialContext);let{id:a}=this,{iterationCount:l}=n;o(a,`iterationCount`,l,1,10),s(n.positions,[`float32x2`],`${a} positions`);let d=n.positions.length;if(d<1)throw Error(`${a} needs at least one position`);if(s(n.lineOffsets,[`uint32`],`${a} lineOffsets`),n.lineOffsets.length<2)throw Error(`${a} lineOffsets needs two rows`);let f=n.lineOffsets.length-1;if(o(a,`positions.length * 2^iterationCount + lineCount`,d*2**l+f,1,R),s(n.parameters,[`float32`],`${a} parameters`),n.parameters.length<4)throw Error(`${a} parameters must hold 4 float32 values`);m(a,n.output,f),o(a,`output.positions.length`,n.output.positions.length,1,I),(n.output.sourceRows||n.output.measures)&&o(a,`metadata row count`,Math.max(d,n.output.positions.length),1,L),u(a,{positions:n.output.positions,lineOffsets:n.output.lineOffsets,...n.output.status,sourceRows:n.output.sourceRows,measures:n.output.measures,sourceLineIndices:n.output.sourceLineIndices},[[`lineOffsets`,`overflow`,`vertexCount`,`requiredVertexCount`],[`count`,`requiredCount`],[`lineOffsets`,`sourceRows`,`measures`],[`positions`],[`sourceLineIndices`]]),o(a,`level position count`,n.output.positions.length+Number(this.closed&&n.iterationCount>1),1,I),(n.output.sourceRows||n.output.measures)&&o(a,`level metadata row count`,n.output.positions.length+Number(this.closed&&n.iterationCount>1),1,L),e(a,[n.output.lineOffsets],[n.output.sourceRows,n.output.measures]),c(a,g(n.output),[n.positions,n.lineOffsets,n.parameters])}getCommandNodes(e){let{props:t,id:r,closed:s}=this,{output:c,iterationCount:u}=t;l(e,r,{positions:t.positions,lineOffsets:t.lineOffsets,parameters:t.parameters,...Object.fromEntries(g(c).map((e,t)=>[`output.${t}`,e]))});let m=c.positions.length+Number(s&&u>1),_=!!(c.sourceRows||c.measures);for(let[n,i]of Object.entries({lineColumnsAndScan:t.lineOffsets.length*4,inputCopy:t.positions.length*8,levelPositions:m*8,..._?{inputMetadata:t.positions.length*16,levelMetadata:m*16,sourceMeasures:t.positions.length*4}:{}}))a(e.device,r,n,i,`split lines or reduce output capacity`),o(r,`${n} byteLength`,i,1,e.device.limits.maxBufferSize);let v=t.lineOffsets.length-1,y=c.positions.length,b=t=>n(e,`${r}-${t}`,`uint32`,v+1),x=b(`smooth-counts`),S=b(`plain-counts`),C=b(`smooth-flags`),w=b(`smooth-starts`),T=b(`plain-starts`),E=s?b(`smooth-flag-starts`):void 0,D=[A(e,{id:`${r}-prepare`,operation:F,positions:t.positions,lineOffsets:t.lineOffsets,closed:s,smoothCounts:x,plainCounts:S,smoothFlags:C}),...new i({id:`${r}-smooth-scan`,input:x,output:w}).getCommandNodes(e),...new i({id:`${r}-plain-scan`,input:S,output:T}).getCommandNodes(e)];E&&D.push(...new i({id:`${r}-flag-scan`,input:C,output:E}).getCommandNodes(e));let j=n(e,`${r}-input-copy`,`float32x2`,t.positions.length),I=[0,1].map(t=>n(e,`${r}-level-${t}`,`float32x2`,m)),L=n(e,`${r}-level-state`,`uint32`,2),R=(t,n,i)=>d(e,{id:`${r}-${t}`,operation:F,variant:`copy-positions`,invocationCount:i.length,bindings:[{name:`source`,view:n,type:`f32`,access:`read`},{name:`destination`,view:i,type:`f32`,access:`read_write`}],body:`destination[destinationOffset + index * 2u] = source[sourceOffset + index * 2u]; destination[destinationOffset + index * 2u + 1u] = source[sourceOffset + index * 2u + 1u];`});D.push(R(`copy-input`,t.positions,j));let z=_?[0,1].map(t=>n(e,`${r}-metadata-${t}`,`uint32x4`,m)):[],B=_?n(e,`${r}-input-metadata`,`uint32x4`,t.positions.length):void 0;if(B){let i=n(e,`${r}-source-measures`,`float32`,t.positions.length);D.push(p(e,{id:r,operation:F,positions:t.positions,lineOffsets:t.lineOffsets,coordinateSystem:`planar`,radius:1,rowMeasures:i})),D.push(O(e,{id:r,positions:t.positions,lineOffsets:t.lineOffsets,rowMeasures:i,destination:B,closed:s}))}D.push(P(e,{id:`${r}-level-reset`,operation:F,levelState:L,iterationCount:u,reset:!0}));let V=j;for(let n=0;n<u;n++){let i=n===u-1,a=I[n%2];if(D.push(M(e,{id:`${r}-level-${n}`,operation:F,level:n,levelState:L,isFinal:i,closed:s,lineCount:v,source:V,lineOffsets:t.lineOffsets,smoothStarts:w,plainStarts:T,smoothFlagStarts:E,parameters:t.parameters,destination:a})),B){let a=z[n%2];D.push(M(e,{id:`${r}-metadata-level-${n}`,operation:F,level:n,levelState:L,isFinal:i,closed:s,lineCount:v,source:B,destination:a,metadata:!0,lineOffsets:t.lineOffsets,smoothStarts:w,plainStarts:T,smoothFlagStarts:E,parameters:t.parameters})),B=a}i||D.push(P(e,{id:`${r}-level-${n}-advance`,operation:F,levelState:L,reset:!1})),V=a}return D.push(N(e,{id:`${r}-publish`,operation:F,iterationCount:u,closed:s,lineCount:v,smoothStarts:w,plainStarts:T,smoothFlagStarts:E,capacity:y,outputLineOffsets:c.lineOffsets,overflow:c.status.overflow,vertexCount:c.status.vertexCount,requiredVertexCount:c.status.requiredVertexCount}),h(e,{id:r,operation:F,output:c,lineCapacity:v})),D.push(R(`copy-output`,V,c.positions)),B&&D.push(k(e,{id:r,metadata:B,lineOffsets:t.lineOffsets,smoothStarts:w,output:c,closed:s,iterationCount:u})),c.sourceLineIndices&&D.push(f(e,{id:`${r}-source-line-indexs`,operation:F,sourceLineIndices:c.sourceLineIndices})),D}},V=v({parameters:D,caption:`Chaikin corner cutting: coarse polylines (muted) and their smoothed output.`,createInputs:({random:e,world:t})=>S(e,t,3,7),build(e,t,n){let r=e.upload(`positions`,`float32x2`,t.positions),i=e.upload(`line-offsets`,`uint32`,t.lineOffsets),a=x(e,`smoothed`,4e3,t.lineCount),o=e.allocate(`smooth-parameters`,`float32`,4);e.graph.add(new B({positions:r.view,lineOffsets:i.view,iterationCount:n.iterationCount,parameters:o.view,output:a.output}));let s=E(e,`smoothed`,a.positions,a.lineOffsets);return{outputs:{original:e.upload(`original`,`float32x4`,w(t.positions,t.lineOffsets,!1)),originalPoints:e.upload(`original-points`,`float32x2`,t.positions),...s},update:e=>o.write(z({ratio:e.ratio}))}},rebuildOn:[`iterationCount`],interaction:{kind:`reach`,hint:`slide along an edge`,rest:({inputs:e,toUnit:t})=>{let n=b(D,`ratio`).default,r=e.lineOffsets[0]+2,i=e.positions;return t([i[r*2]+(i[r*2+2]-i[r*2])*n,i[r*2+1]+(i[r*2+3]-i[r*2+1])*n])},resolve(e,{inputs:t,values:n}){let r=C(t,e.x,e.y);if(!r)return{};let i=y(b(D,`ratio`),Math.min(r.fraction,1-r.fraction)),a=t.positions,o=a[r.row*2],s=a[r.row*2+1],c=a[r.row*2+2],l=a[r.row*2+3],u=[o+(c-o)*i,s+(l-s)*i],d=[c+(o-c)*i,l+(s-l)*i];return{values:{ratio:i},glyphs:[{shape:`line`,from:u,to:d,dashed:!0},{shape:`ring`,at:r.fraction<.5?u:d,radius:.02},{shape:`dot`,at:r.fraction<.5?d:u}],readout:`ratio ${i.toFixed(2)} · ${n.iterationCount} iterations`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.original},{layer:`dots`,context:!0,positions:e.originalPoints,radius:5},{layer:`lines`,segments:e.segments,color:T,radius:3.2}]});export{V as default};