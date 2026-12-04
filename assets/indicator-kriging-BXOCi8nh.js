import{b as e,s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{rt as r}from"./dist-DkmyNt-b.js";import{b as i,s as a}from"./spatial-context-DmS4L1rK.js";import{n as o}from"./construction-snapshot-DoJVhTks.js";import{C as s,D as c,N as l,O as u,P as d,_ as f,j as p,v as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as _,i as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as y}from"./graph-chunk-groups-Dy8Uitqd.js";import{f as b,p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{n as C,t as w}from"./gpu-local-kriging-Bf116M9X.js";import{t as T}from"./interpolation-sample-index-DcTGK2Bb.js";import{l as E,n as D,r as O}from"./prediction-covariance-DcPzDAd4.js";import{n as k}from"./define-run-CmSjKmXo.js";import{B as A,V as j}from"./pointer-overlay-BrluZLp7.js";import{gm as M}from"./entry-preview-BpX85BBF.js";import{t as N}from"./grid-B-XGTu83.js";function P(e){return`
let observationBits = values[valuesOffset + index];
let threshold = parameters[parametersOffset + THRESHOLD_INDEX];
// Check the storage word before floating-point operations can flush a subnormal to zero.
let magnitudeBits = observationBits & 0x7fffffffu;
let zeroOrNormal = magnitudeBits == 0u || magnitudeBits >= 0x00800000u;
let usable = zeroOrNormal && isFiniteValueBits(observationBits)${e?` && mask[maskOffset + index] != 0u`:``};
let observationWord = observationsOffset + 4u * index;
observations[observationWord] = select(0.0, 1.0, usable && bitcast<f32>(observationBits) <= threshold);
observations[observationWord + 1u] = 0.0;
observations[observationWord + 2u] = 0.0;
observations[observationWord + 3u] = select(0.0, 1.0, usable);
`}var F=`
let outputIndex = index * THRESHOLD_COUNT + THRESHOLD_INDEX;
let prediction = predictions[predictionsOffset + 4u * index];
let valid = solveStatus[solveStatusOffset + index] == 0u && isFiniteValue(prediction);
rawProbabilities[rawProbabilitiesOffset + outputIndex] = select(getNaN(), prediction, valid);
validity[validityOffset + outputIndex] = select(0u, 1u, valid);
`,I=`
let queryStart = index * THRESHOLD_COUNT;
var blockSums: array<f32, THRESHOLD_COUNT>;
var blockSizes: array<u32, THRESHOLD_COUNT>;
var groupCount = 0u;
var previousThreshold = 0.0;
for (var lane = 0u; lane < THRESHOLD_COUNT; lane++) {
  if (validity[validityOffset + queryStart + lane] == 0u) { continue; }
  let threshold = parameters[parametersOffset + lane];
  // Power-of-two scale keeps the sum of up to 15 finite float32 predictions representable.
  let scaledProbability = rawProbabilities[rawProbabilitiesOffset + queryStart + lane] * 0.0625;
  if (groupCount > 0u && threshold == previousThreshold) {
    blockSums[groupCount - 1u] += scaledProbability;
    blockSizes[groupCount - 1u] += 1u;
  } else {
    blockSums[groupCount] = scaledProbability;
    blockSizes[groupCount] = 1u;
    groupCount += 1u;
    previousThreshold = threshold;
  }
}

// Pool adjacent violators only after complete tied groups have been formed. Each lane has
// unit weight, so group and merged weights are the numbers of valid lanes they contain.
var blockCount = 0u;
for (var groupIndex = 0u; groupIndex < groupCount; groupIndex++) {
  let groupSum = blockSums[groupIndex];
  let groupSize = blockSizes[groupIndex];
  blockSums[blockCount] = groupSum;
  blockSizes[blockCount] = groupSize;
  blockCount += 1u;
  for (var merge = 0u; merge < THRESHOLD_COUNT && blockCount > 1u; merge++) {
    let rightBlock = blockCount - 1u;
    let leftBlock = rightBlock - 1u;
    let leftMean = blockSums[leftBlock] / f32(blockSizes[leftBlock]);
    let rightMean = blockSums[rightBlock] / f32(blockSizes[rightBlock]);
    if (leftMean <= rightMean) { break; }
    blockSums[leftBlock] += blockSums[rightBlock];
    blockSizes[leftBlock] += blockSizes[rightBlock];
    blockCount -= 1u;
  }
}

// Clamp the fitted means after pooling to obtain the box-constrained projection.
var blockIndex = 0u;
var laneInBlock = 0u;
for (var lane = 0u; lane < THRESHOLD_COUNT; lane++) {
  let outputIndex = queryStart + lane;
  var probability = getNaN();
  if (validity[validityOffset + outputIndex] != 0u) {
    let blockMean = blockSums[blockIndex] / f32(blockSizes[blockIndex]);
    probability = clamp(blockMean, 0.0, 0.0625) * 16.0;
    laneInBlock += 1u;
    if (laneInBlock == blockSizes[blockIndex]) {
      blockIndex += 1u;
      laneInBlock = 0u;
    }
  }
  values[valuesOffset + outputIndex] = probability;
}
`,L=`
rawProbabilities[rawProbabilitiesOffset + index] = getNaN();
values[valuesOffset + index] = getNaN();
validity[validityOffset + index] = 0u;
`,R=4294967232,z=2**-126,B=D(1,1);function V(e,t,n){f(e,`queries.length`,t,0,R/4);let r=t*n;return f(e,`queries.length * thresholds.length`,r,0,R),r}function H(e,t){f(e,`positions.length`,t,0,R/4)}function U(e,t,r){f(e,`thresholds.length`,t?.length,1,15);let i=t.length;return n(e,r?.length===i,`covariance.length must equal thresholds.length (${i})`),i}function W(e,t,r){let i=U(e,t,r),a=new Float32Array(i*(1+B)),s=-1/0;for(let c=0;c<i;c++){let l=t[c],u=`thresholds[${c}]`;g(e,u,l),a[c]=l;let d=Math.abs(a[c]);n(e,d===0||d>=z,`${u} must encode as zero or have float32 magnitude of at least 2^-126`),n(e,l>=s,`${u} must be at least the preceding threshold`),s=l;let f=`covariance[${c}]`,p=r[c];n(e,p!=null,`${f} must be a supplied variogram model`);let m=o(p,[`model`,`range`,`sill`,`nugget`,`smoothness`]);E(m,e,f);let h=Math.fround(m.sill+(m.nugget??0)),_=Math.fround(Math.fround(m.sill)+Math.fround(m.nugget??0));n(e,Number.isFinite(h)&&Number.isFinite(_)&&h>0&&_>0,`${f}.sill plus ${f}.nugget must be positive and finite after float32 encoding`);let v=i+c*B;O({covariance:m},a.subarray(v,v+B))}return a}var G=32,K=64,q=class{id;estimatedCommandNodeCount;positions;observations;mask;queries;spatialContext;output;neighborCount;thresholdCount;outputLength;parameterState;constructor(e){let t=o(e,[`id`,`spatialContext`,`positions`,`observations`,`mask`,`queries`,`thresholds`,`covariance`,`neighborCount`,`output`]),r=t.id??`indicator-kriging`;this.id=r,this.positions=t.positions,this.observations=t.observations,this.mask=t.mask,this.queries=t.queries,n(r,t.output!=null,`output must supply three packed views`),this.output=o(t.output,[`rawProbabilities`,`values`,`validity`]),this.spatialContext=Y(r,t.spatialContext),this.neighborCount=J(r,t.neighborCount);let i=W(r,t.thresholds,t.covariance);this.parameterState={values:i,buffers:new Set},this.thresholdCount=i.length/(1+B);let a={id:r,contributor:`GPUIndicatorKriging`};p(this.positions,[`float32x2`],a,`positions`),p(this.observations,[`float32`],a,`observations`),p(this.queries,[`float32x2`],a,`queries`),H(r,this.positions.length),l(r,`observations`,this.observations,this.positions.length),this.mask!==void 0&&(p(this.mask,[`uint32`],a,`mask`),l(r,`mask`,this.mask,this.positions.length)),this.outputLength=V(r,this.queries.length,this.thresholdCount),p(this.output.rawProbabilities,[`float32`],a,`output.rawProbabilities`),p(this.output.values,[`float32`],a,`output.values`),p(this.output.validity,[`uint32`],a,`output.validity`),l(r,`output.rawProbabilities`,this.output.rawProbabilities,this.outputLength),l(r,`output.values`,this.output.values,this.outputLength),l(r,`output.validity`,this.output.validity,this.outputLength);let{rawProbabilities:s,values:c,validity:u}=this.output,f={"output.rawProbabilities":s,"output.values":c,"output.validity":u};v(r,f),h(r,f,{positions:this.positions,observations:this.observations,mask:this.mask,queries:this.queries}),d(r,{"output.values":c},{"output.rawProbabilities":s,"output.validity":u});let g=T+2*K;this.estimatedCommandNodeCount=this.outputLength===0?0:this.positions.length===0?1:2+this.thresholdCount*(2+g),m(r,this.estimatedCommandNodeCount)}setThresholdModels(e,t){n(this.id,e?.length===this.thresholdCount,`thresholds.length must remain ${this.thresholdCount}`);let r=W(this.id,e,t);for(let e of this.parameterState.buffers)e.write(r);this.parameterState.values=r}getCommandNodes(e){let{id:n,positions:i,observations:a,mask:o,queries:l,output:d,thresholdCount:f}=this,p={"output.rawProbabilities":d.rawProbabilities,"output.values":d.values,"output.validity":d.validity},m={positions:i,observations:a,mask:o,queries:l,...p};if(c(n,e,Object.values(m)),this.outputLength===0)return[];_(e,n,i.length===0?p:m);let{rawProbabilities:h,values:g,validity:v}=d,T={name:`rawProbabilities`,view:h,type:`f32`,access:`read_write`},E={name:`values`,view:g,type:`f32`,access:`read_write`},D={name:`validity`,view:v,type:`u32`,access:`read_write`},O={operation:`GPUIndicatorKriging`,workgroupSize:G};if(i.length===0)return[t(e,{...O,id:`${n}-empty`,variant:`empty`,invocationCount:this.outputLength,bindings:[T,E,D],declarations:S,body:L})];let k=l.length;y(e,n,6,G);for(let[t,r]of Object.entries({"positions.length (indicator observation scratch)":i.length*16,"queries.length (local prediction scratch)":k*16,"queries.length (local status scratch)":k*4,"thresholds.length (parameter scratch)":this.parameterState.values.byteLength}))s(e.device,n,t,r,`reduce the packed input or threshold count`),u(n,`${t} byteLength`,r,e.device.limits.maxBufferSize);let A=this.createScratch(e,`observations`,`float32x4`,i.length),j=this.createScratch(e,`predictions`,`float32x4`,k),M=this.createScratch(e,`solve-status`,`uint32`,k),N=this.createScratch(e,`parameters`,`float32`,this.parameterState.values.length,r.STORAGE|r.COPY_DST),R={name:`parameters`,view:N,type:`f32`,access:`read`},{nodes:z}=C(e,n,this.parameterState,{destination:N,operation:O.operation,nodeId:`${n}-upload-parameters`,sourceId:`${n}-internal-parameter-source`}),V=`const THRESHOLD_COUNT: u32 = ${f}u;`,H=`override THRESHOLD_INDEX: u32;`;for(let r=0;r<f;r++){let s=`${n}-internal-threshold-${r}`,c={THRESHOLD_INDEX:r};z.push(t(e,{...O,id:`${s}-encode`,variant:`encode-indicator`,invocationCount:i.length,bindings:[{name:`values`,view:a,type:`u32`,access:`read`},R,{name:`observations`,view:A,type:`f32`,access:`read_write`},...o?[{name:`mask`,view:o,type:`u32`,access:`read`}]:[]],declarations:`${b}\n${H}`,constants:c,body:P(!!o)}));let u=new w({id:s,spatialContext:this.spatialContext,positions:i,observations:A,supports:l,mode:`ordinary`,neighborCount:this.neighborCount,parameters:e.createDataView(N.buffer,{format:`float32`,length:B,byteOffset:(f+r*B)*4}),output:{values:j,status:M}});z.push(...u.getCommandNodes(e)),z.push(t(e,{...O,id:`${s}-collect`,variant:`collect-probability`,invocationCount:k,bindings:[{name:`predictions`,view:j,type:`f32`,access:`read`},{name:`solveStatus`,view:M,type:`u32`,access:`read`},T,D],declarations:`${S}\n${x}\n${V}\n${H}`,constants:c,body:F}))}return z.push(t(e,{...O,id:`${n}-project`,variant:`project-cdf`,invocationCount:k,bindings:[{...T,access:`read`},{...D,access:`read`},E,R],declarations:`${S}\n${V}`,body:I})),z}createScratch(t,n,r,i,a){return e(t,`${this.id}-internal-${n}`,r,i,{usage:a})}};function J(e,t=16){return f(e,`neighborCount`,t,1,32),t}function Y(e,t){return i(e,t,{...a,measure:`distance`})}var X=[0,1,2],Z=1;function Q(e){return[.2,e,2].map(e=>({model:`spherical`,range:e,sill:1}))}var $=k({parameters:M,caption:`Corrected probability of exceeding 1 from three synthetic observations.`,createInputs({world:e}){let t=N(e,32),n=.1*e.width,r=.52*e.height,i=.32*e.width;return{grid:t,queries:t.centers.map((e,t)=>(e-(t%2==0?n:r))/i),samplePositions:Float32Array.of(0,0,1,0,2,0),drawingPositions:Float32Array.of(n,r,n+i,r,n+2*i,r),observations:Float32Array.of(2,0,2)}},build(e,n,{range:r,neighborCount:i}){let a=n.grid.columns*n.grid.rows,o=a*X.length,s=e.upload(`observations`,`float32`,n.observations),c=e.allocate(`raw-probabilities`,`float32`,o),l=e.allocate(`corrected-probabilities`,`float32`,o),u=e.allocate(`exceedance`,`float32`,a),d=new q({positions:e.upload(`sample-positions`,`float32x2`,n.samplePositions).view,observations:s.view,queries:e.upload(`query-positions`,`float32x2`,n.queries).view,thresholds:X,covariance:Q(r),neighborCount:i,output:{rawProbabilities:c.view,values:l.view,validity:e.allocate(`validity`,`uint32`,o).view}});e.graph.add(d),e.graph.add({getCommandNodes:e=>[t(e,{id:`display-exceedance`,operation:`indicator-kriging-display`,invocationCount:a,bindings:[{name:`packedProbabilities`,view:l.view,type:`f32`,access:`read`},{name:`exceedanceSurface`,view:u.view,type:`f32`,access:`read_write`}],body:`let lane = index * ${X.length}u + ${Z}u;
let probability = packedProbabilities[packedProbabilitiesOffset + lane];
exceedanceSurface[exceedanceSurfaceOffset + index] = 1.0 - probability;`})]});let f=r;return{outputs:{raw:c,exceedance:u,observations:s,positions:e.upload(`drawing-positions`,`float32x2`,n.drawingPositions)},update({range:e}){f!==e&&(d.setThresholdModels(X,Q(e)),f=e)}}},rebuildOn:[`neighborCount`],interaction:{kind:`probe`,hint:`compare a cell`,rest:[.9,.48],resolve(e,{inputs:{grid:t},outputs:n,peek:r}){let i=A(t.columns,t.rows,t.window,e.x,e.y),a=j(t.columns,t.rows,t.window,i.column,i.row),o=r(n.raw)?.[i.index*X.length+Z],s=r(n.exceedance)?.[i.index];return{glyphs:[{shape:`crosshair`,at:a}],readout:o===void 0||s===void 0?`P(Z > 1) · reading cell`:Number.isFinite(o)&&Number.isFinite(s)?`P(Z > 1) · ${(1-o).toFixed(2)} → ${s.toFixed(2)}`:`P(Z > 1) · invalid solve`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.exceedance,columns:e.grid.columns,rows:e.grid.rows,range:[0,1],smoothing:!0},{layer:`dots`,context:!0,positions:t.positions,values:t.observations,range:[0,2],radius:5}]});export{$ as default};