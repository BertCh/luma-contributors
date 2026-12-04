import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,g as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{A as o,C as s,N as c,O as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as m,r as h}from"./neural-gemm-wgsl-iCGShDUy.js";import{t as g}from"./neural-kernel-D38m0asm.js";import{a as _}from"./raster-grid-metadata-DO6MhI3g.js";import{t as v}from"./raster-binding-validation-DX5ukTOn.js";import{a as y,n as b,r as x,t as S}from"./gpu-fft2d-CUYMhBAd.js";import{d as C,s as w,t as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as E,r as D}from"./wgsl-common-BKrfDSni.js";import{t as O}from"./gpu-neural-mat-mul-BDyfHU_6.js";import{t as k}from"./gpu-raster-grid-Czdi1kaA.js";import{n as A}from"./define-run-CmSjKmXo.js";import{t as j}from"./bands-B1XJ904f.js";import{a as M,o as N,r as P,s as F}from"./gestures-1xRYRQUE.js";import{Os as I}from"./entry-preview-BpX85BBF.js";function L(e,t,n){return`
let spatialIndex = index % ${e}u;
let channel = index / ${e}u;
let value = hidden[hiddenOffset + spatialIndex * ${t}u + channel];
packed[packedOffset + 2u * index] = value;
packed[packedOffset + 2u * index + 1u] = 0.0;
${n?`if (index == 0u && denseComplete[denseCompleteOffset] == 0u) {
  atomicAnd(&complete[completeOffset], 0u);
}`:``}
`}function R(e,t){let{width:n,height:r,cellCount:i,hiddenChannelCount:a}=e,{modeCountX:o,modeCountY:s,negativeRowModeCount:c}=t,l=r-c;return`
let frequency = index % ${i}u;
let outputChannel = index / ${i}u;
let column = frequency % ${n}u;
let row = frequency / ${n}u;

// Strictly negative x frequencies use the conjugate of (-x, -y). Both x boundary
// columns (DC and Nyquist) are handled directly. After inversion the real part
// projects those two columns onto their Hermitian component.
let mirrored = column > ${n/2}u;
let storedColumn = select(column, ${n}u - column, mirrored);
let storedRow = select(row, (${r}u - row) % ${r}u, mirrored);
let selfConjugate = (storedColumn == 0u || storedColumn == ${n/2}u) &&
                   (storedRow == 0u || storedRow == ${r/2}u);
var mixed = vec2f(0.0);
var finite = isFiniteValue(spectrum[spectrumOffset + 2u * index]) &&
             isFiniteValue(spectrum[spectrumOffset + 2u * index + 1u]);
if (storedColumn < ${o}u && (storedRow < ${s}u || storedRow >= ${l}u)) {
  var rowSlot = storedRow;
  if (storedRow >= ${l}u) {
    rowSlot = ${s}u + storedRow - ${l}u;
  }
  let modeSlot = rowSlot * ${o}u + storedColumn;
  let storedFrequency = storedRow * ${n}u + storedColumn;
  // The contraction is over at most MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT (64) channels.
  for (var inputChannel = 0u; inputChannel < ${a}u; inputChannel++) {
    let valueIndex = spectrumOffset + 2u * (inputChannel * ${i}u + storedFrequency);
    let weightIndex = spectralWeightsOffset +
      2u * ((modeSlot * ${a}u + inputChannel) * ${a}u + outputChannel);
    let valueReal = spectrum[valueIndex];
    let valueImaginary = spectrum[valueIndex + 1u];
    let weightReal = spectralWeights[weightIndex];
    let weightImaginary = spectralWeights[weightIndex + 1u];
    finite = finite && isFiniteValue(weightReal) && isFiniteValue(weightImaginary);
    // Check this product before it can overflow. Its contribution is discarded by the
    // real projection, but the complex transform requires float32 intermediates.
    let maximumFinite = bitcast<f32>(0x7f7fffffu);
    if (selfConjugate && abs(valueReal) >= 1.0 &&
        abs(weightImaginary) > maximumFinite / abs(valueReal)) {
      finite = false;
      continue;
    }
    mixed += vec2f(
      valueReal * weightReal - valueImaginary * weightImaginary,
      valueReal * weightImaginary + valueImaginary * weightReal
    );
  }
}
if (!finite || !isFiniteValue(mixed.x) || !isFiniteValue(mixed.y)) {
  atomicAnd(&complete[completeOffset], 0u);
}
filtered[filteredOffset + 2u * index] = mixed.x;
filtered[filteredOffset + 2u * index + 1u] = select(mixed.y, -mixed.y, mirrored);
`}function z(e,t){return`
let spatialIndex = index / ${t}u;
let channel = index % ${t}u;
let inverseIndex = inverseOffset + 2u * (channel * ${e}u + spatialIndex);
let preactivation = inverse[inverseIndex] + skipValues[skipValuesOffset + index];
let value = activate(preactivation);
if (!isFiniteValue(inverse[inverseIndex + 1u]) || !isFiniteValue(preactivation) ||
    !isFiniteValue(value) || (index == 0u && denseComplete[denseCompleteOffset] == 0u)) {
  atomicAnd(&complete[completeOffset], 0u);
}
hidden[hiddenOffset + index] = value;
`}var B=`GPUFourierNeuralOperator`;function V(e,n,r,i){let{input:a,output:o,weights:s}=i,{complete:c,approximation:l}=o.status,{width:u,height:d,cellCount:f,hiddenLength:p,inputLength:m,outputLength:h,inputChannelCount:g,hiddenChannelCount:_,outputChannelCount:v}=r,y=t(e,`${n}-lifted`,`float32`,p),b=t(e,`${n}-next`,`float32`,p),x=t(e,`${n}-skipped`,`float32`,p),k=t(e,`${n}-projected`,`float32`,h),A=t(e,`${n}-dense-complete`,`uint32`,1),j=t(e,`${n}-packed`,`float32x2`,p),M=t(e,`${n}-spectrum`,`float32x2`,p),N=C(`complete`,c,`atomic`),P=C(`denseComplete`,A),F={width:u,height:d,batchCount:_},I=[T(e,{id:`${n}-initialize`,operation:B,view:c,type:`u32`,value:`1u`}),w(e,{id:`${n}-check-input`,operation:B,invocationCount:m,workgroupSize:64,declarations:E,bindings:[C(`inputs`,a.values),...a.validity?[C(`inputValidity`,a.validity)]:[],N],body:`
let value = inputs[inputsOffset + index];
${a.validity?`let missingInput = index % ${g}u == 0u &&
  inputValidity[inputValidityOffset + index / ${g}u] == 0u;`:`let missingInput = false;`}
if (missingInput || !isFiniteValue(value)) { atomicAnd(&complete[completeOffset], 0u); }
`})],V=(t,n,r,i,a,o)=>{I.push(w(e,{id:`${t}-check-weights`,operation:B,invocationCount:a*o,workgroupSize:64,declarations:E,bindings:[C(`affineWeights`,i.weights),C(`bias`,i.bias),N],body:`
let invalidBias = index < ${o}u && !isFiniteValue(bias[biasOffset + index]);
if (invalidBias || !isFiniteValue(affineWeights[affineWeightsOffset + index])) {
  atomicAnd(&complete[completeOffset], 0u);
}
`}),...new O({id:t,device:e.device,rowCount:f,innerWidth:a,columnCount:o,left:n,right:{format:`float32`,values:i.weights},bias:i.bias,output:{values:r,status:{complete:A}}}).getCommandNodes(e))};V(`${n}-lift`,a.values,y,s.lifting,g,_);let H=y,U=b;for(let[t,i]of r.layers.entries()){let a=`${n}-layer-${t}`,o=s.layers[t],c=t===0;I.push(w(e,{id:`${a}-pack`,operation:B,invocationCount:p,workgroupSize:64,bindings:[C(`hidden`,H),C(`packed`,j,`read_write`),...c?[P,N]:[]],body:L(f,_,c)}),...new S({...F,id:`${a}-forward`,input:j,output:M}).getCommandNodes(e),w(e,{id:`${a}-mix`,operation:B,invocationCount:p,workgroupSize:64,declarations:E,bindings:[C(`spectrum`,M),C(`spectralWeights`,o.spectralWeights),C(`filtered`,j,`read_write`),N],body:R(r,i)}),...new S({...F,id:`${a}-inverse`,input:j,output:M,direction:`inverse`}).getCommandNodes(e)),V(`${a}-skip`,H,x,o.skip,_,_),I.push(w(e,{id:`${a}-activate`,operation:B,invocationCount:p,workgroupSize:64,declarations:`${E}\n${i.activationWGSL}`,bindings:[C(`inverse`,M),C(`skipValues`,x),P,C(`hidden`,U,`read_write`),N],body:z(f,_)})),[H,U]=[U,H]}return V(`${n}-project`,H,k,s.projection,_,v),I.push(w(e,{id:`${n}-finalize-status`,operation:B,invocationCount:1,bindings:[P,C(`complete`,c,`read_write`),C(`approximation`,l,`read_write`)],body:`
let usable = complete[completeOffset] & denseComplete[denseCompleteOffset];
complete[completeOffset] = usable;
approximation[approximationOffset] = usable;
`}),w(e,{id:`${n}-publish`,operation:B,invocationCount:h,workgroupSize:64,declarations:D,bindings:[C(`projected`,k),C(`complete`,c),C(`values`,o.values,`read_write`),C(`validity`,o.validity,`read_write`)],body:`
let usable = complete[completeOffset];
values[valuesOffset + index] = select(getNaN(), projected[projectedOffset + index], usable != 0u);
if (index < ${f}u) { validity[validityOffset + index] = usable; }
`})),I}var H=268435456;function U(t,n){let{grid:i,inputChannelCount:a,hiddenChannelCount:s,outputChannelCount:c,layers:d}=r(n,[`grid`,`inputChannelCount`,`hiddenChannelCount`,`outputChannelCount`,`layers`]);e(t,!!i,`grid must supply width and height`);let{width:f,height:p}=r(i,[`width`,`height`]);for(let[e,n]of[[`grid.width`,f],[`grid.height`,p]])o(t,e,n,x,b);for(let[e,n]of[[`inputChannelCount`,a],[`hiddenChannelCount`,s],[`outputChannelCount`,c]])u(t,e,n,1,64);e(t,Array.isArray(d),`layers must be an array`),u(t,`layers.length`,d.length,1,8);let m=Array.from(d,(n,i)=>{e(t,!!n,`layers[${i}] must supply a layer shape`);let{modeCountX:a,modeCountY:o,activation:c}=r(n,[`modeCountX`,`modeCountY`,`activation`]),d=`layers[${i}]`;u(t,`${d}.modeCountX`,a,1,f/2+1),u(t,`${d}.modeCountY`,o,1,p/2+1);let m=h(`${t} ${d}`,c),_=o-1-Number(o===p/2+1),v=o+_,y=v*a*s*s*2;return l(t,`weights.${d}.spectralWeights element count`,y,g),{modeCountX:a,modeCountY:o,negativeRowModeCount:_,retainedRowModeCount:v,spectralWeightCount:y,activationWGSL:m}}),_=f*p,v=_*s,S=_*a,C=_*c,w=y(f,p,s),T=4*(3*v+C+1)+2*w.complexBufferByteLength+2*m.length*(w.scratchBufferByteLength+w.parameterBufferByteLength);return l(t,`scratchByteLength`,T,H),{width:f,height:p,inputChannelCount:a,hiddenChannelCount:s,outputChannelCount:c,cellCount:_,hiddenLength:v,inputLength:S,outputLength:C,transformStatistics:w,layers:m}}var W=class{id;estimatedCommandNodeCount;plan;bindings;views;constructor(t){let n=r(t,[`id`,`grid`,`inputChannelCount`,`hiddenChannelCount`,`outputChannelCount`,`layers`]),i=n.id??`fourier-neural-operator`;this.id=i,e(i,!!n.grid,`grid must supply raster metadata`);let a=r(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`]);e(i,Array.isArray(a.affine),`grid.affine must contain six finite values`);let o=U(i,{...n,grid:a});_(i,a),this.plan=o;let s=G(i,o,t),{input:c,weights:l,output:u}=s,d={},m={};d[`input.values`]=q(i,`input.values`,c.values,`float32`,o.inputLength),c.validity!==void 0&&(d[`input.validity`]=q(i,`input.validity`,c.validity,`uint32`,o.cellCount));let h=(e,t,n,r)=>{d[`${e}.weights`]=q(i,`${e}.weights`,t.weights,`float32`,n*r),d[`${e}.bias`]=q(i,`${e}.bias`,t.bias,`float32`,r)},{hiddenChannelCount:g,inputChannelCount:v,outputChannelCount:y}=o;h(`weights.lifting`,l.lifting,v,g);for(let[e,t]of l.layers.entries()){let n=`weights.layers[${e}]`;d[`${n}.spectralWeights`]=q(i,`${n}.spectralWeights`,t.spectralWeights,`float32`,o.layers[e].spectralWeightCount),h(`${n}.skip`,t.skip,g,g)}h(`weights.projection`,l.projection,g,y),m[`output.values`]=q(i,`output.values`,u.values,`float32`,o.outputLength),m[`output.validity`]=q(i,`output.validity`,u.validity,`uint32`,o.cellCount);for(let e of[`complete`,`approximation`]){let t=`output.status.${e}`;m[t]=q(i,t,u.status[e],`uint32`,1)}p(i,m,d);for(let[e,t]of Object.entries(m)){let n=Object.fromEntries(Object.entries(m).filter(([t])=>t!==e));p(i,{[e]:t},n)}this.views={...d,...m},this.bindings=s,this.estimatedCommandNodeCount=12+o.layers.length*(7+2*o.transformStatistics.dispatchCountPerEncode),f(i,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:r,plan:i,views:o}=this,{device:c}=t,{limits:u}=c;a(t,r,o),v(t,r,i.width,i.height,i.hiddenChannelCount);for(let[t,i]of Object.entries(o)){let a=i.byteOffset-n(i)*Uint32Array.BYTES_PER_ELEMENT;e(r,a%u.minStorageBufferOffsetAlignment===0,`${t} binding offset must be a multiple of ${u.minStorageBufferOffsetAlignment}`),l(r,`${t} buffer byteLength`,i.buffer.byteLength,u.maxBufferSize)}for(let[e,t]of[[`hidden tensor scratch`,i.hiddenLength*4],[`projection scratch`,i.outputLength*4],[`dense status scratch`,4]])s(c,r,e,t,`reduce the grid or channel count`),l(r,`${e} byteLength (maxBufferSize)`,t,u.maxBufferSize);l(r,`workgroupSize.x`,64,u.maxComputeWorkgroupSizeX),l(r,`workgroupSize.z`,1,u.maxComputeWorkgroupSizeZ),l(r,`storage buffer count`,5,u.maxStorageBuffersPerShaderStage),l(r,`bind group count`,1,u.maxBindGroups),l(r,`bindings per bind group`,5,u.maxBindingsPerBindGroup);let d=u.maxComputeWorkgroupsPerDimension**3,f=Math.max(i.inputLength,i.hiddenLength,i.outputLength);l(r,`tensor dispatch workgroup count`,Math.ceil(f/64),d);for(let e of[i.hiddenChannelCount,i.outputChannelCount]){let t=m(i.cellCount,e,u.maxComputeWorkgroupStorageSize);l(r,`affine workgroup storage bytes`,t.workgroupStorageBytes,u.maxComputeWorkgroupStorageSize),l(r,`affine dispatch workgroup count`,Math.ceil(i.cellCount/t.tileRows)*Math.ceil(e/t.tileColumns),d)}let p=Math.max(i.inputChannelCount*i.hiddenChannelCount,i.hiddenChannelCount**2,i.hiddenChannelCount*i.outputChannelCount);return l(r,`affine weight check workgroup count`,Math.ceil(p/64),d),V(t,r,i,this.bindings)}};function G(t,n,a){let{input:o,weights:s,output:c}=r(a,[`input`,`weights`,`output`]);e(t,!!o,`input must supply values`),e(t,!!s,`weights must supply lifting, layers and projection`),e(t,!!c,`output must supply values, validity and status`);let l=r(o,[`values`,`validity`]),{lifting:u,layers:d,projection:f}=r(s,[`lifting`,`layers`,`projection`]),{values:p,validity:m,status:h}=r(c,[`values`,`validity`,`status`]);e(t,typeof h==`object`&&!!h,`output.status must supply complete and approximation`);let g=i(t,h,[`complete`,`approximation`]);return e(t,Array.isArray(d)&&d.length===n.layers.length,`weights.layers must contain ${n.layers.length} layers`),{input:l,weights:{lifting:K(t,`weights.lifting`,u),layers:Array.from(d,(n,i)=>{let a=`weights.layers[${i}]`;e(t,!!n,`${a} must supply spectralWeights and skip`);let{spectralWeights:o,skip:s}=r(n,[`spectralWeights`,`skip`]);return{spectralWeights:o,skip:K(t,`${a}.skip`,s)}}),projection:K(t,`weights.projection`,f)},output:{values:p,validity:m,status:g}}}function K(t,n,i){return e(t,!!i,`${n} must supply weights and bias`),r(i,[`weights`,`bias`])}function q(e,t,n,r,i){return d(n,[r],`${e} ${t}`,e),c(e,t,n,i),n}var J={columns:64,rows:32},Y=J.columns*J.rows,X=A({parameters:I,rebuildOn:[`layers[0].modeCountX`,`layers[0].modeCountY`],caption:`Swipe from a synthetic periodic field to inference with illustrative weights.`,createInputs({world:e}){let{columns:t,rows:n}=J;return{grid:k({width:t,height:n,cellSize:[e.width/t,e.height/n],origin:[0,e.height]}),field:Float32Array.from({length:Y},(e,r)=>{let i=2*Math.PI*(r%t)/t,a=2*Math.PI*Math.floor(r/t)/n;return .36*Math.sin(i+a)+.18*Math.cos(2*i+a)+.24*Math.cos(3*i-a)+.22*Math.sin(i+2*a)+.24*Math.sin(4*i)+.22*Math.cos(3*a)+.14*Math.sin(7*i-6*a)})}},build(e,{grid:t,field:n},r){let i=r[`layers[0].modeCountX`],a=r[`layers[0].modeCountY`],o=new Float32Array((2*a-1)*i*2);for(let e=0;e<2*a-1;e++){let t=e<a?e:e-(2*a-1);for(let n=0;n<i;n++)o[2*(e*i+n)]=.88/(1+.025*(t**2+n**2))}let s=e.upload(`input-field`,`float32`,n),c=e.allocate(`prediction`,`float32`,Y),l=(t,n)=>({weights:e.upload(`${t}-weight`,`float32`,Float32Array.of(n)).view,bias:e.upload(`${t}-bias`,`float32`,Float32Array.of(0)).view});return e.graph.add(new W({grid:t,inputChannelCount:1,hiddenChannelCount:1,outputChannelCount:1,layers:[{modeCountX:i,modeCountY:a,activation:`identity`}],input:{values:s.view},weights:{lifting:l(`lifting`,1),layers:[{spectralWeights:e.upload(`spectral-weights`,`float32`,o).view,skip:l(`skip`,.12)}],projection:l(`projection`,1)},output:{values:c.view,validity:e.allocate(`validity`,`uint32`,Y).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{source:s,prediction:c}}},interaction:{kind:`swipe`,hint:`compare periodic fields`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let{index:a,column:o,row:s}=P(J,r,e),c=i(n.prediction)?.[a],l=c===void 0?`Input | Prediction`:`Input ${t.field[a].toFixed(2)} | Pred ${c.toFixed(2)}`;return F(e,l,[{shape:`dot`,at:M(J,r,o,s)}])}},draw({outputs:e,interaction:t,world:n}){let r=N(t,n),i={range:[-1.35,1.35],ramp:`diverging`,smoothing:!0};return[j(J,e.source,{...i,context:!0}),j(J,e.prediction,{...i,clip:{side:`right`,x:r}})]}});export{X as default};