import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,D as o,F as s,I as c,N as l,_ as u,h as d,i as f,j as p,r as m,v as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as y,t as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{i as w,n as T}from"./raster-grid-metadata-DO6MhI3g.js";var E=4294967295;function D(e){let n=r(e,[`id`,`grid`,`tileWidth`,`tileHeight`,`halo`,`receptiveFieldRadius`]),i=n.id??`tiled-inference`,a=E;t(i,!!n.grid,`grid must supply raster metadata`),t(i,Array.isArray(n.grid.affine),`grid.affine must contain six finite values`),t(i,n.grid.levelZeroOrigin===void 0||Array.isArray(n.grid.levelZeroOrigin),`grid.levelZeroOrigin must contain two finite coordinates`);let o=T(n.grid);u(i,`grid.width`,o.width,1,a),u(i,`grid.height`,o.height,1,a),t(i,o.affine.length===6&&Array.from(o.affine).every(Number.isFinite),`grid.affine must contain six finite values`);let s=o.affine[0]*o.affine[4]-o.affine[1]*o.affine[3];t(i,Number.isFinite(s)&&s!==0,`grid.affine must have a finite nonzero determinant`),o.level!==void 0&&u(i,`grid.level`,o.level,0,2**53-1),o.levelZeroOrigin!==void 0&&t(i,o.levelZeroOrigin.length===2&&Array.from(o.levelZeroOrigin).every(Number.isFinite),`grid.levelZeroOrigin must contain two finite coordinates`),t(i,o.pixelInterpretation===`point`||o.pixelInterpretation===`area`,`grid.pixelInterpretation must be area or point`),u(i,`tileWidth`,n.tileWidth,1,a),u(i,`tileHeight`,n.tileHeight,1,a),u(i,`halo`,n.halo,0,Math.floor((Math.min(n.tileWidth,n.tileHeight)-1)/2));let{halo:c}=n,l=n.receptiveFieldRadius??0;u(i,`receptiveFieldRadius`,l,0,a);let d=Math.min(c,l),f=n.tileWidth-2*c,p=n.tileHeight-2*c,m=Math.min(o.width,n.tileWidth),h=Math.min(o.height,n.tileHeight),g=o.width-m,_=o.height-h,v=Math.ceil(g/f)+1,y=Math.ceil(_/p)+1,b=v*y;u(i,`grid tile count`,b,1,2**53-1);function x(e){let n=w(o,e);return t(i,Number.isFinite(n.affine[2])&&Number.isFinite(n.affine[5]),`grid.affine must give finite tile and window origins`),n}return Object.freeze({grid:o,strideX:f,strideY:p,tileWidth:m,tileHeight:h,tileColumns:v,tileRows:y,tileCount:b,contextGuard:d,getTile(e){u(i,`tile index`,e,0,b-1);let t=e%v,n=Math.floor(e/v),r=Math.min(t*f,g),a=Math.min(n*p,_),o=Object.freeze([r,a,r+m,a+h]);return Object.freeze({index:e,column:t,row:n,bounds:o,grid:x(o)})},getWindow(e=[0,0,o.width,o.height]){let[t,n,r,a]=e;u(i,`outputBounds.left`,t,0,o.width-1),u(i,`outputBounds.top`,n,0,o.height-1),u(i,`outputBounds.right`,r,t+1,o.width),u(i,`outputBounds.bottom`,a,n+1,o.height);let s=Object.freeze([t,n,r,a]),[c,l]=O(t,r,m,f,g,v,d),[b,S]=O(n,a,h,p,_,y,d),C=Object.freeze([Math.min(c*f,g),Math.min(b*p,_),Math.min(l*f,g)+m,Math.min(S*p,_)+h]);return Object.freeze({inputBounds:C,outputBounds:s,inputGrid:x(C),outputGrid:x(s),tileCount:(l-c+1)*(S-b+1),tileBounds:Object.freeze([c,b,l+1,S+1])})}})}function O(e,t,n,r,i,a,o){return a===1?[0,0]:[Math.min(a-1,Math.max(0,Math.floor((e-n+o)/r)+1)),t>i+o?a-1:Math.max(0,Math.floor((t-o-1)/r))]}var k=`GPUTiledInference`;function A(e,t,n){return y(e,{id:t,operation:k,variant:`reset-prediction`,invocationCount:n.length,bindings:[{name:`prediction`,view:n,type:`f32`,access:`read_write`}],declarations:C,body:`prediction[predictionOffset + index] = getNaN();`})}function j(e,t,n,r,i,a,o,s){let{width:c,height:l}=o.grid,u=c*l,d=n.scale??1,f=n.offset??0,p=n.calibration?.length===4,m=!p&&n.noDataValue!==void 0&&Number.isFinite(n.noDataValue),h=!n.calibration&&(d!==1||f!==0),g=[{name:`sourceValues`,view:n.storage.values,type:`f32`,access:`read`},{name:`tileInput`,view:r,type:`f32`,access:`read_write`},{name:`tileValidity`,view:i,type:`u32`,access:`read_write`}];n.validity&&g.push({name:`sourceValidity`,view:n.validity,type:`u32`,access:`read`}),n.calibration&&g.push({name:`bandCalibration`,view:n.calibration,type:`f32`,access:`read`});let _=n.calibration?`raw * bandCalibration[bandCalibrationOffset] + bandCalibration[bandCalibrationOffset + 1u]`:h?`raw * BAND_SCALE + BAND_OFFSET`:void 0;return y(e,{id:t,operation:k,variant:`extract`,invocationCount:u,bindings:g,constants:{TILE_WIDTH:c,SOURCE_WIDTH:s.inputGrid.width,SOURCE_LEFT:o.bounds[0]-s.inputBounds[0],SOURCE_TOP:o.bounds[1]-s.inputBounds[1],CHANNEL_OFFSET:a*u,...m?{NO_DATA:Math.fround(n.noDataValue)}:{},...h?{BAND_SCALE:Math.fround(d),BAND_OFFSET:Math.fround(f)}:{}},declarations:`
${S}
override TILE_WIDTH: u32;
override SOURCE_WIDTH: u32;
override SOURCE_LEFT: u32;
override SOURCE_TOP: u32;
override CHANNEL_OFFSET: u32;
${m?`override NO_DATA: f32;`:``}
${h?`override BAND_SCALE: f32; override BAND_OFFSET: f32;`:``}`,body:`
let sourceIndex = (SOURCE_TOP + index / TILE_WIDTH) * SOURCE_WIDTH + SOURCE_LEFT + index % TILE_WIDTH;
let raw = sourceValues[sourceValuesOffset + sourceIndex];
var value = 0.0;
var valid = false;
if (isFiniteValue(raw)
  ${p?`&& (bandCalibration[bandCalibrationOffset + 3u] == 0.0 || raw != bandCalibration[bandCalibrationOffset + 2u])`:``}
  ${m?`&& raw != NO_DATA`:``}
  ${n.validity?`&& sourceValidity[sourceValidityOffset + sourceIndex] != 0u`:``}) {
  let calibrated = ${_??`raw`};
  valid = isFiniteValue(calibrated);
  value = select(0.0, calibrated, valid);
}
tileInput[tileInputOffset + CHANNEL_OFFSET + index] = value;
tileValidity[tileValidityOffset + CHANNEL_OFFSET + index] = u32(valid);`})}var M={linear:`fraction`,cosine:`pow(sin(1.5707963267948966 * fraction), 2.0)`,gaussian:`exp(-4.0 * (1.0 - fraction) * (1.0 - fraction))`};function N(e,t,n,r,i,a,o,s,c,l,u,d,f){let[p,m,h,g]=o.bounds,[_,v,b,C]=s.outputBounds,w=Math.max(p,_),T=Math.max(m,v),E=Math.min(h,b)-w,D=Math.min(g,C)-T,O=c>l&&u!==`none`,A=p>0||m>0||h<d||g<f,j=[{internal:p>0,distance:`tileColumn`},{internal:h<d,distance:`TILE_WIDTH - 1u - tileColumn`},{internal:m>0,distance:`tileRow`},{internal:g<f,distance:`${o.grid.height-1}u - tileRow`}].filter(e=>e.internal);return y(e,{id:t,operation:k,variant:`stitch-${u}`,invocationCount:E*D,bindings:[{name:`prediction`,view:n,type:`f32`,access:`read`},{name:`mosaic`,view:r.values,type:`f32`,access:`read_write`},{name:`correction`,view:i,type:`f32`,access:`read_write`},{name:`weightSum`,view:r.weightSum,type:`f32`,access:`read_write`}],constants:{INTERSECTION_WIDTH:E,TILE_WIDTH:o.grid.width,TILE_LEFT:w-p,TILE_TOP:T-m,WINDOW_WIDTH:s.outputGrid.width,WINDOW_LEFT:w-_,WINDOW_TOP:T-v,TILE_CELL_COUNT:o.grid.width*o.grid.height,WINDOW_CELL_COUNT:s.outputGrid.width*s.outputGrid.height,CHANNEL_COUNT:a},declarations:`
${S}
${x}
override INTERSECTION_WIDTH: u32;
override TILE_WIDTH: u32;
override TILE_LEFT: u32;
override TILE_TOP: u32;
override WINDOW_WIDTH: u32;
override WINDOW_LEFT: u32;
override WINDOW_TOP: u32;
override TILE_CELL_COUNT: u32;
override WINDOW_CELL_COUNT: u32;
override CHANNEL_COUNT: u32;

// Recover the correction from integer significands. A float-only error transform can be
// reassociated to zero by the shader compiler, losing the small term before cancellation.
fn addWithRoundingCorrection(left: f32, right: f32) -> vec2<f32> {
  let sum = left + right;
  return vec2<f32>(sum, getAdditionRoundingError(left, right, sum));
}
${A&&O?`
fn getEdgeWeight(distance: u32) -> f32 {
  if (distance >= ${c}u) { return 1.0; }
  let fraction = f32(distance - ${l}u + 1u) / f32(${c-l+1}u);
  return ${M[u]};
}`:``}`,body:`
let column = index % INTERSECTION_WIDTH;
let row = index / INTERSECTION_WIDTH;
let tileColumn = TILE_LEFT + column;
let tileRow = TILE_TOP + row;
${l>0?j.map(({distance:e})=>`if ((${e}) < ${l}u) { return; }`).join(`
`):``}
var weight = 1.0;
${O?j.map(({distance:e})=>`weight = weight * getEdgeWeight(${e});`).join(`
`):``}
if (weight <= 0.0) { return; }
let tileIndex = tileRow * TILE_WIDTH + tileColumn;
let windowIndex = (WINDOW_TOP + row) * WINDOW_WIDTH + WINDOW_LEFT + column;
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  if (!isFiniteValue(prediction[predictionOffset + channel * TILE_CELL_COUNT + tileIndex])) {
    return;
  }
}
let previousWeight = weightSum[weightSumOffset + windowIndex];
let combinedWeight = previousWeight + weight;
let incomingFraction = weight / combinedWeight;
let previousFraction = previousWeight / combinedWeight;
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  let value = prediction[predictionOffset + channel * TILE_CELL_COUNT + tileIndex];
  let destination = channel * WINDOW_CELL_COUNT + windowIndex;
  if (previousWeight == 0.0) {
    mosaic[mosaicOffset + destination] = value;
    correction[correctionOffset + destination] = 0.0;
  } else {
    let previous = mosaic[mosaicOffset + destination];
    let previousCorrection = correction[correctionOffset + destination];
    let valueBits = bitcast<u32>(value);
    let previousBits = bitcast<u32>(previous);
    // Bypass arithmetic for equal predictions, preserving a seam-free model's exact float bits.
    if (valueBits == previousBits) {
      correction[correctionOffset + destination] = previousCorrection * previousFraction;
    } else {
      // With the same sign, anchor the update at the value with the larger weight.
      // Across zero, calculate both ratios directly to avoid cancellation in a complement.
      var terms: vec2<f32>;
      var deltaCorrection = 0.0;
      if (((valueBits ^ previousBits) & 0x80000000u) == 0u) {
        if (weight <= previousWeight) {
          let delta = addWithRoundingCorrection(value, -previous);
          terms = vec2<f32>(previous, delta.x * incomingFraction);
          deltaCorrection = delta.y * incomingFraction;
        } else {
          let delta = addWithRoundingCorrection(previous, -value);
          terms = vec2<f32>(value, delta.x * previousFraction);
          deltaCorrection = delta.y * previousFraction;
        }
      } else {
        terms = vec2<f32>(previous * previousFraction, value * incomingFraction);
      }
      let updated = addWithRoundingCorrection(terms.x, terms.y);
      let carry = updated.y + (deltaCorrection + previousCorrection * previousFraction);
      let normalized = addWithRoundingCorrection(updated.x, carry);
      mosaic[mosaicOffset + destination] = normalized.x;
      correction[correctionOffset + destination] = normalized.y;
    }
  }
}
weightSum[weightSumOffset + windowIndex] = combinedWeight;`})}function P(e,t,n,r,i,a){let o=[{name:`mosaic`,view:n.values,type:`f32`,access:`read_write`},{name:`correction`,view:r,type:`f32`,access:`read`},{name:`weightSum`,view:n.weightSum,type:`f32`,access:`read`},{name:`validity`,view:n.validity,type:`u32`,access:`read_write`}];return n.labels&&o.push({name:`labels`,view:n.labels,type:`u32`,access:`read_write`}),y(e,{id:t,operation:k,variant:`finalize`,invocationCount:i,bindings:o,constants:{CELL_COUNT:i,CHANNEL_COUNT:a},declarations:`
${C}
override CELL_COUNT: u32;
override CHANNEL_COUNT: u32;`,body:`
if (weightSum[weightSumOffset + index] == 0.0) {
  for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
    mosaic[mosaicOffset + channel * CELL_COUNT + index] = getNaN();
  }
  validity[validityOffset + index] = 0u;
  ${n.labels?`labels[labelsOffset + index] = 0xffffffffu;`:``}
  return;
}
validity[validityOffset + index] = 1u;
${n.labels?`var bestChannel = 0u; var bestValue = 0.0;`:``}
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  let destination = channel * CELL_COUNT + index;
  let low = correction[correctionOffset + destination];
  var value = mosaic[mosaicOffset + destination];
  if (low != 0.0) {
    value += low;
    mosaic[mosaicOffset + destination] = value;
  }
  ${n.labels?`if (channel == 0u || value > bestValue) {
    bestChannel = channel;
    bestValue = value;
  }`:``}
}
${n.labels?`labels[labelsOffset + index] = bestChannel;`:``}`})}function F(e,t,n,r,i,a,o,s,c){let l=[{name:`tileCount`,view:n.tileCount,value:r},{name:`batchCount`,view:n.batchCount,value:i},{name:`budgetLimitedBatchCount`,view:n.budgetLimitedBatchCount,value:a},{name:`complete`,view:n.complete,value:Number(o)},{name:`approximation`,view:n.approximation,value:Number(s)}];return y(e,{id:t,operation:k,variant:`batch-status`,invocationCount:1,bindings:l.map(({name:e,view:t})=>({name:e,view:t,type:`u32`,access:`read_write`})),declarations:l.map(({name:e})=>`override ${e}Value: u32;`).join(`
`),constants:Object.fromEntries(l.map(({name:e,value:t})=>[`${e}Value`,t])),body:l.map(({name:e})=>`${e}[${e}Offset] ${e===`approximation`&&c?`|=`:`=`} ${e}Value;`).join(`
`)})}var I=Float32Array.BYTES_PER_ELEMENT,L=256,R=e.STORAGE|e.COPY_SRC|e.COPY_DST,z=R|e.INDIRECT,B=new WeakMap,V=[`none`,`linear`,`cosine`,`gaussian`],H=[`tileCount`,`batchCount`,`budgetLimitedBatchCount`,`complete`,`approximation`],U=class{id;plan;window;tileByteLength;correctionByteLength;tilesPerBatch;batchCount;graphPartitionCount;estimatedCommandNodeCount;input;output;model;scratchByteLengths;inputTileLength;predictionTileLength;halo;blend;rasterWidth;rasterHeight;views;outputViews;graphPartitionIndex;correction;firstBatch;endBatch;byteLimitedTilesPerBatch;constructor(e){let n=r(e,[`id`,`grid`,`tileWidth`,`tileHeight`,`halo`,`input`,`outputBounds`,`blend`,`maximumTileBatchByteLength`,`graphPartition`,`model`,`output`]),a=n.id??`tiled-inference`,o=n.blend??`cosine`;t(a,V.includes(o),`blend must be none, linear, cosine or gaussian`),t(a,Array.isArray(n.input),`input must be an array of packed float32 raster bands`),u(a,`input.length`,n.input.length,1,384),t(a,!!n.model,`model must supply a tile adapter`);let s=r(n.model,[`predictionChannelCount`,`receptiveFieldRadius`,`tileOriginAlignment`,`approximateTiling`,`maximumCommandNodeCount`,`scratchByteLengths`,`addTileToGraph`]);u(a,`model.predictionChannelCount`,s.predictionChannelCount,1,384),u(a,`model.receptiveFieldRadius`,s.receptiveFieldRadius,0,E);let l=s.tileOriginAlignment??[1,1];t(a,Array.isArray(l)&&l.length===2,`model.tileOriginAlignment must contain two positive integer multiples`);let[f,p]=l;u(a,`model.tileOriginAlignment[0]`,f,1,E),u(a,`model.tileOriginAlignment[1]`,p,1,E),t(a,s.approximateTiling===void 0||typeof s.approximateTiling==`boolean`,`model.approximateTiling must be boolean`);let v=D({...n,receptiveFieldRadius:s.receptiveFieldRadius}),y=v.getWindow(n.outputBounds);u(a,`model.maximumCommandNodeCount`,s.maximumCommandNodeCount,1,m),t(a,typeof s.addTileToGraph==`function`,`model.addTileToGraph must be a function`);let b=s.scratchByteLengths??[];t(a,Array.isArray(b),`model.scratchByteLengths must be an array of buffer sizes`),u(a,`model.scratchByteLengths.length`,b.length,0,L);let x=Object.freeze(Array.from(b));for(let[e,n]of x.entries())u(a,`model.scratchByteLengths[${e}]`,n,I,E*I),t(a,n%I===0,`model.scratchByteLengths[${e}] must be a multiple of four bytes`);let S=v.tileWidth*v.tileHeight,C=S*n.input.length,w=S*s.predictionChannelCount,T=y.inputGrid.width*y.inputGrid.height,O=y.outputGrid.width*y.outputGrid.height,k=O*s.predictionChannelCount;for(let[e,t]of Object.entries({"input tile element count":C,"prediction tile element count":w,"input window cell count":T,"output window prediction element count":k}))u(a,e,t,1,E);let A=k*I,j=(2*C+w)*I+x.reduce((e,t)=>e+t,0);u(a,`maximumTileBatchByteLength`,n.maximumTileBatchByteLength,j+A,2**53-1);let M=Math.floor((n.maximumTileBatchByteLength-A)/j),N=n.input.length+2+s.maximumCommandNodeCount;h(`${a} model.maximumCommandNodeCount (one tile)`,N+3);let P=Math.min(y.tileCount,M,Math.floor((m-3)/N)),F=Math.ceil(y.tileCount/P),R=Math.floor((m-2)/(P*N+1)),z=Math.ceil(F/R),B=n.graphPartition?.index??0;u(a,`graphPartition.index`,B,0,z-1);let U=B*R,G=Math.min(F,U+R),ee=G-U,te=Math.min(y.tileCount,G*P)-U*P,ne=Number(U===0)+Number(G===F)+ee+te*N,K=Array.from(n.input,(e,n)=>{let i=`input[${n}]`;t(a,!!e,`${i} must supply a float32 raster band`);let{id:o,format:s,storage:c,validity:l,scale:u,offset:f,noDataValue:p,calibration:m}=r(e,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`,`calibration`]);t(a,s===`float32`&&c?.kind===`buffer`,`${i} must be a buffer-backed float32 raster band`);let{values:h}=r(c,[`values`]);return W(a,`${i}.storage.values`,h,`float32`,T),l!==void 0&&W(a,`${i}.validity`,l,`uint32`,T),m!==void 0&&(t(a,d(m)&&(m.length===2||m.length===4),`${i}.calibration must have 2 or 4 rows`),W(a,`${i}.calibration`,m,`float32`,m.length)),u!==void 0&&_(a,`${i}.scale`,u),f!==void 0&&_(a,`${i}.offset`,f),p!==void 0&&!Number.isNaN(p)&&_(a,`${i}.noDataValue`,p),{id:o,format:s,storage:{kind:`buffer`,values:h},validity:l,scale:u,offset:f,noDataValue:p,calibration:m}});t(a,!!n.output,`output must supply caller-owned mosaic and status views`);let q=r(n.output,[`values`,`weightSum`,`validity`,`labels`,`status`]);t(a,!!q.status,`output.status must supply the five named scalar views`);let J=i(a,q.status,H),Y={...q,status:J};W(a,`output.values`,Y.values,`float32`,k),W(a,`output.weightSum`,Y.weightSum,`float32`,O),W(a,`output.validity`,Y.validity,`uint32`,O),Y.labels!==void 0&&W(a,`output.labels`,Y.labels,`uint32`,O);for(let e of H)W(a,`output.status.${e}`,J[e],`uint32`,1);let X=n.graphPartition?.correction;if(n.graphPartition!==void 0&&W(a,`graphPartition.correction`,X,`float32`,k),z>1&&X)for(let[e,n]of Object.entries({"graphPartition.correction":X,"output.values":Y.values,"output.weightSum":Y.weightSum,"output.status.approximation":J.approximation}))t(a,!n.buffer.transient,`${e} must be imported across partitions`);let Z=Object.fromEntries(K.flatMap((e,t)=>[[`input[${t}].storage.values`,e.storage.values],[`input[${t}].validity`,e.validity],[`input[${t}].calibration`,e.calibration]])),Q={"output.values":Y.values,"output.weightSum":Y.weightSum,"output.validity":Y.validity,"output.labels":Y.labels,"graphPartition.correction":X,...Object.fromEntries(H.map(e=>[`output.status.${e}`,J[e]]))};g(a,Q,Z);let $=new Map;for(let[e,n]of Object.entries(Q)){if(!n)continue;let r=c(n),i=$.get(r);t(a,i===void 0,`${e} must use a distinct buffer from ${i}`),$.set(r,e)}this.id=a,this.plan=v,this.window=y,this.tileByteLength=j,this.correctionByteLength=A,this.tilesPerBatch=P,this.batchCount=F,this.graphPartitionCount=z,this.estimatedCommandNodeCount=ne,this.input=K,this.output=Y,this.model={...s,scratchByteLengths:x,tileOriginAlignment:[f,p]},this.scratchByteLengths=x,this.inputTileLength=C,this.predictionTileLength=w,this.halo=n.halo,this.blend=o,this.rasterWidth=v.grid.width,this.rasterHeight=v.grid.height,this.views={...Z,...Q},this.outputViews=Q,this.graphPartitionIndex=B,this.correction=X,this.firstBatch=U,this.endBatch=G,this.byteLimitedTilesPerBatch=M}getCommandNodes(e){let{id:r,input:i,output:s,model:l,plan:d,window:p}=this;t(r,this.graphPartitionCount===1||this.correction!==void 0,`graphPartition is required for this window's ${this.graphPartitionCount} command graphs`),o(r,e,Object.values(this.views)),v(e,r,this.views);for(let[t,n]of[[`tile input`,this.inputTileLength*I],[`tile validity`,this.inputTileLength*I],[`tile prediction`,this.predictionTileLength*I],[`window correction`,this.correctionByteLength],...this.scratchByteLengths.map((e,t)=>[`model.scratchByteLengths[${t}]`,e])])a(e.device,r,t,n,`reduce tile dimensions, output window dimensions or model scratch`),u(r,`${t} byteLength (device.limits.maxBufferSize)`,n,1,e.device.limits.maxBufferSize);u(r,`batch status storage binding count`,H.length,1,e.device.limits.maxStorageBuffersPerShaderStage);let m=new Map(Object.entries(this.outputViews).flatMap(([e,t])=>t?[[c(t),e]]:[])),h=B.get(e);h||(h=new Map,B.set(e,h));let g=h.get(r)??0;h.set(r,g+1);let _=g===0?``:`-retry-${g}`,y=this.correction??n(e,`${r}-correction${_}`,`float32`,this.correctionByteLength/I,R),x=Math.min(this.tilesPerBatch,p.tileCount-this.firstBatch*this.tilesPerBatch),S=Array.from({length:x},(t,i)=>{let a=`${r}-slot-${i}${_}`;return{input:n(e,`${a}-input`,`float32`,this.inputTileLength,R),validity:n(e,`${a}-validity`,`uint32`,this.inputTileLength,R),prediction:n(e,`${a}-prediction`,`float32`,this.predictionTileLength,R),scratch:Object.freeze(this.scratchByteLengths.map((t,r)=>n(e,`${a}-scratch-${r}`,`uint32`,t/I,z)))}}),C=d.contextGuard,[w,T]=l.tileOriginAlignment??[1,1],E=(C<l.receptiveFieldRadius||l.approximateTiling===!0)&&(d.tileColumns>1||d.tileRows>1),D=[],O;if(this.firstBatch===0){let t=b(e,{id:`${r}-reset-weight-sum`,operation:k,view:s.weightSum,type:`f32`,value:`0.0`});D.push(t),O=t.id}let[M,L,V]=p.tileBounds,U=V-M;for(let t=this.firstBatch;t<this.endBatch;t++){let n=t*this.tilesPerBatch,a=Math.min(n+this.tilesPerBatch,p.tileCount),o=O;for(let t=n;t<a;t++){let a=M+t%U,c=L+Math.floor(t/U),h=d.getTile(c*d.tileColumns+a);E||=h.bounds[0]%w!==0||h.bounds[1]%T!==0;let g=`${r}-tile-${h.index}`,_=S[t-n],v=i.map((t,n)=>j(e,`${g}-extract-${n}`,t,_.input,_.validity,n,h,p)),b=A(e,`${g}-reset-prediction`,_.prediction);if(O!==void 0)for(let e of[...v,b])e.dependsOn=[O];let x=Object.freeze({..._,id:g,tile:h,inputChannelCount:i.length,predictionChannelCount:l.predictionChannelCount}),{addTileToGraph:k}=l,P=f(e,()=>k(e,x));u(r,`model.addTileToGraph command node count for tile ${h.index}`,P.length,1,l.maximumCommandNodeCount),G(r,P,x,m);let F=[...v.map(e=>e.id),b.id];for(let e of P)e.dependsOn=[...e.dependsOn??[],...F];let I=N(e,`${g}-stitch`,_.prediction,s,y,l.predictionChannelCount,h,p,this.halo,C,this.blend,this.rasterWidth,this.rasterHeight);I.dependsOn=P.map(e=>e.id),o!==void 0&&I.dependsOn.unshift(o),D.push(...v,b,...P,I),o=I.id}let c=t+1===this.batchCount;if(c){let t=P(e,`${r}-finalize`,s,y,p.outputGrid.width*p.outputGrid.height,l.predictionChannelCount);t.dependsOn=[o],D.push(t),o=t.id}let h=F(e,`${r}-batch-${t}`,s.status,a,t+1,Math.ceil(a/this.byteLimitedTilesPerBatch)-1,c,E,this.graphPartitionIndex>0);h.dependsOn=[o],h.publication={id:h.id,completeness:c?`complete`:`partial`},D.push(h),O=h.id}let W=new Set;for(let e of D)t(r,!W.has(e.id),`duplicate expanded command node ID "${e.id}"`),W.add(e.id);return D}};function W(n,r,i,a,o){l(n,r,i,o),p(i,[a],`${n} ${r}`,n),t(n,(i.buffer.usage&e.STORAGE)!==0,`${r} buffer usage must include Buffer.STORAGE`)}function G(n,r,i,a){let o=new Set([i.prediction.buffer,...i.scratch.map(e=>e.buffer)]);function c(e,r){t(n,e.graph===i.input.buffer.graph,`model.addTileToGraph buffer ${e.id} must belong to the target graph`);let c=e.defaultBuffer?s(e.defaultBuffer):e,l=a.get(c);t(n,l===void 0,`model.addTileToGraph buffer ${e.id} must not alias ${l}`),t(n,o.has(e)||r&&(!e.transient||e===i.input.buffer||e===i.validity.buffer),`model.addTileToGraph buffer ${e.id} must be the read-only tile input or validity, a read-only import, or supplied prediction or scratch`)}for(let i of r){t(n,i.type!==`render`&&!i.publication,`model.addTileToGraph node ${i.id} must be compute or copy without a publication boundary`);for(let e of i.resources??[])t(n,`buffer`in e,`model.addTileToGraph node ${i.id} must use only buffer resources`),c(d(e.buffer)?e.buffer.buffer:e.buffer,e.usage===`storage-read`||e.usage===`uniform`||e.usage===`copy-source`||e.usage===`indirect`);for(let e of i.retainedBuffers??[])c(e,!0);if(i.condition?.source===`gpu`){let{buffer:r,byteOffset:a=0}=i.condition;c(r,!0),t(n,(r.usage&e.INDIRECT)!==0,`model.addTileToGraph buffer ${r.id} for node.condition must include Buffer.INDIRECT`),u(n,`model.addTileToGraph ${i.id} node.condition.byteOffset`,a,0,r.byteLength-3*I),t(n,a%I===0,`model.addTileToGraph ${i.id} node.condition.byteOffset must be a multiple of four bytes`)}}}export{D as n,U as t};