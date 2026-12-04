import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t}from"./gpu-adam-step-DXERoAHf.js";import{n,r,t as i}from"./gpu-representation-error-report-BLaGGh1F.js";import{i as a,o}from"./fitting-utils-gmvZEPcI.js";import{C as s,O as c,P as l,_ as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m,c as h,n as g,o as _,r as v,s as y,t as b}from"./gpu-raster-neural-field-DGlb1Bh0.js";import{b as x}from"./spatial-context-DmS4L1rK.js";import{n as S}from"./temporal-context-xddVhAJD.js";import{d as C,n as w,r as T}from"./construction-snapshot-DoJVhTks.js";import{a as E,i as D}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as O,i as k,u as A}from"./raster-band-utils-CSuUYOxG.js";import{n as j}from"./raster-grid-metadata-DO6MhI3g.js";import{t as M}from"./gpu-reduction-3lRYdrui.js";import{t as N}from"./gpu-dense-network-BZMaqTP6.js";import{s as P,t as F,u as I}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as L,r as R}from"./wgsl-common-BKrfDSni.js";import{n as ee}from"./define-run-CmSjKmXo.js";import{c as te}from"./pointer-overlay-BrluZLp7.js";import{Qc as ne}from"./entry-preview-BpX85BBF.js";var re=`raster-neural-tile-codec`,ie=64,ae=64,oe=4096,se=2**20,ce=2,le=32,ue=16,de=2143289344,fe=2139095040,pe=536870912;function me(e,t,n,r=1){return he(re,e,t,n,r).layout}function he(t,n,r,i,a){e(t,Array.isArray(n?.affine),`grid.affine must contain six finite values`);let o=y(t,n);u(t,`tileSize`,i,2,ie),u(t,`haloSize`,a,1,Math.floor(i/2));let s=Math.ceil(n.width/i),l=Math.ceil(n.height/i),d=s*l;c(t,`tileCount`,d,ae);let f=_(t,r);u(t,`model.bandCount`,f.bandCount,1,1),c(t,`model.hiddenWidths.length`,f.model.hiddenWidths.length,ce);for(let[e,n]of f.model.hiddenWidths.entries())c(t,`model.hiddenWidths[${e}]`,n,le);c(t,`model.encoding.frequencyCount`,f.frequencyCount,ue);let{parameterCount:p,controlCount:m,frequencyValueCount:h}=f.layout,g=1+Math.ceil(p/4),v=d*g,b=Math.ceil(o/32),x=4*o,S=4*(v+b+m+h);return{layout:Object.freeze({tileColumnCount:s,tileRowCount:l,tileCount:d,parameterCount:p,denseControlCount:m,frequencyValueCount:h,modelWordsPerTile:g,modelWordCount:v,validityWordCount:b,sourceByteLength:x,encodedByteLength:S,ratio:x/S}),field:f,tiles:Array.from({length:d},(e,t)=>{let r=t%s*i,o=Math.floor(t/s)*i,c=Math.min(i,n.width-r),l=Math.min(i,n.height-o),u=Math.max(0,r-a),d=Math.max(0,o-a);return{index:t,predecessor:r>0?t-1:o>0?t-s:void 0,core:{column:r,row:o,width:c,height:l},halo:{column:u,row:d,width:Math.min(n.width,r+c+a)-u,height:Math.min(n.height,o+l+a)-d}}}),cellCount:o}}function ge(e,t,n,r){let{field:i,layout:o,tiles:s}=t,{parameterCount:l}=o,u=r+1,d=3*(29+14*i.layers.length+1)*Math.ceil(u/2),f=i.layers.reduce((e,t)=>e+t.width,0),p=Math.max(i.layout.featureCount,...i.layers.map(e=>e.width)),m=i.denseLayout.layers.reduce((e,t)=>e+t.inputWidth*t.width,0),h=new Set(s.map(e=>e.halo.width*e.halo.height)),g=0;for(let t of h){let r=Math.min(n,t),o=Math.ceil(r/256),s=14*t+5*l+2*d,h=r*(16+2*i.layout.featureCount+12*f)+(2*o+3)*l+256;c(e,`maximumIterations and batchSize logical fit scratch byteLength`,4*(s+u*h),pe),c(e,`maximumIterations and batchSize fit multiplyAccumulateCount`,r*u*(4*m+4*i.frequencyCount),a),g=Math.max(g,2*t,r*p,o*l,d)}return g}function _e(e,t,n,r){if(u(e,`resolution.width`,n,1,oe),u(e,`resolution.height`,r,1,oe),c(e,`resolution cell count`,n*r,se),n===t.width&&r===t.height)return t;let i=t.width/n,a=t.height/r,o=t.pixelInterpretation===`point`?(i-1)/2:0,s=t.pixelInterpretation===`point`?(a-1)/2:0,[l,d,f,p,m,h]=t.affine,g={width:n,height:r,pixelInterpretation:t.pixelInterpretation,coordinateReferenceSystem:t.coordinateReferenceSystem,affine:[l*i,d*a,f+o*l+s*d,p*i,m*a,h+o*p+s*m]};return y(e,g,`outputGrid`),g}function ve(e,t,n){let r=(e,t,n)=>Math.ceil((2*e*n-t)/(2*t))+0,i=r(e.column,t.width,n.width),a=r(e.row,t.height,n.height);return{column:i,row:a,width:r(e.column+e.width,t.width,n.width)-i,height:r(e.row+e.height,t.height,n.height)-a}}function ye(e,t,n,r,i){let a=r.width/i.width,o=r.height/i.height;return Float32Array.of(2*a/e,0,2*((n.column+.5)*a-t.core.column)/e-1,0,2*o/e,2*((n.row+.5)*o-t.core.row)/e-1)}var z=`
const EMPTY_HEADER = ${de}u;
const FAILED_HEADER = ${fe}u;
fn usableModel(header: u32) -> bool {
  return header == 0u || (header >= 0x00800000u && header < 0x7f800000u);
}
`,B=z+`
fn readSignedWeight(modelStart: u32, parameterIndex: u32) -> i32 {
  let word = models[modelsOffset + modelStart + 1u + parameterIndex / 4u];
  let octet = i32((word >> (8u * (parameterIndex % 4u))) & 255u);
  return octet - select(0, 256, octet >= 128);
}
fn restoreWeight(signedWeight: i32, magnitude: f32) -> f32 {
  // Divide the integer first: an encoded magnitude near float32 max cannot overflow this product.
  return (f32(signedWeight) / 127.0) * magnitude;
}
`,be=`
  let header = models[modelsOffset + MODEL_START];
  var word = 0u;
  if (header != 0u && usableModel(header)) {
    let magnitude = bitcast<f32>(header);
    for (var lane = 0u; lane < 4u; lane++) {
      let parameterIndex = index * 4u + lane;
      if (parameterIndex < PARAMETER_COUNT) {
        let weightBits = bitcast<u32>(weights[weightsOffset + parameterIndex]);
        let magnitudeBits = weightBits & 0x7fffffffu;
        // Give subnormal weights the same zero code on devices with and without flush to zero.
        if (magnitudeBits >= 0x00800000u) {
          let scaled = min(127.0, (bitcast<f32>(magnitudeBits) / magnitude) * 127.0);
          let absoluteCode = i32(floor(scaled + 0.5));
          let signedCode = select(absoluteCode, -absoluteCode, (weightBits >> 31u) != 0u);
          word |= (bitcast<u32>(signedCode) & 255u) << (8u * lane);
        }
      }
    }
  }
  models[modelsOffset + MODEL_START + 1u + index] = word;
`,xe=`
override WINDOW_COLUMN: u32;
override WINDOW_ROW: u32;
override WINDOW_WIDTH: u32;
override DESTINATION_WIDTH: u32;

fn tileCell(index: u32) -> vec2<u32> {
  return vec2<u32>(WINDOW_COLUMN + index % WINDOW_WIDTH, WINDOW_ROW + index / WINDOW_WIDTH);
}
`,Se=`
override SOURCE_WIDTH: u32;
override SOURCE_HEIGHT: u32;
override DESTINATION_HEIGHT: u32;

fn sourceCenterNumerator(indexOnAxis: u32, sourceLength: u32) -> u32 {
  return (2u * indexOnAxis + 1u) * sourceLength;
}

fn sourceCellIsValid(cell: vec2<u32>) -> bool {
  let column = sourceCenterNumerator(cell.x, SOURCE_WIDTH) / (2u * DESTINATION_WIDTH);
  let row = sourceCenterNumerator(cell.y, SOURCE_HEIGHT) / (2u * DESTINATION_HEIGHT);
  let sourceCell = row * SOURCE_WIDTH + column;
  return ((maskWords[maskWordsOffset + sourceCell / 32u] >> (sourceCell % 32u)) & 1u) != 0u;
}
`,Ce=`
override HALO_SIZE: u32;
override CORE_COLUMN: u32;
override CORE_ROW: u32;
override CORE_END_COLUMN: u32;
override CORE_END_ROW: u32;

fn tileWeight(cell: u32, start: u32, end: u32, extent: u32, outputLength: u32) -> f32 {
  // Subtract exactly before converting to float, so even the smallest positive weight is counted.
  let denominator = i32(2u * outputLength);
  let position = i32(sourceCenterNumerator(cell, extent));
  let fadeSpan = i32(2u * HALO_SIZE) * denominator;
  var numerator = fadeSpan;
  if (start > 0u) {
    numerator = min(numerator, position - i32(start - HALO_SIZE) * denominator);
  }
  if (end < extent) {
    numerator = min(numerator, i32(end + HALO_SIZE) * denominator - position);
  }
  return f32(max(0, numerator)) / f32(fadeSpan);
}
`,we=`
fn timeIntervalIsUsable() -> bool {
  let lowerTime = parameters[parametersOffset];
  let upperTime = parameters[parametersOffset + 1u];
  let queryTime = parameters[parametersOffset + 2u];
  let span = upperTime - lowerTime;
  return isFiniteValue(lowerTime) && isFiniteValue(upperTime) && isFiniteValue(queryTime)
    && isFiniteValue(span) && span >= bitcast<f32>(0x00800000u)
    && queryTime >= lowerTime && queryTime <= upperTime;
}
`,Te=`GPURasterNeuralTileCodec`;function V(e,t){return{name:e,view:t,type:t.format===`float32`?`f32`:`u32`,access:`read`}}function H(e,t){return{...V(e,t),access:`read_write`}}function U(e,t){return{name:e,view:t,type:`atomic<u32>`,access:`read_write`}}function W(e,t){return P(e,{...t,operation:Te})}function G(e,t,n){return F(e,{id:t,operation:Te,view:n,type:n.format===`float32`?`f32`:`u32`,value:n.format===`float32`?`0.0`:`0u`})}function Ee(e,t,n,r,i,a,o){let s=ye(o,n,r,i,a),c=C(e,`${t}-grid-parameters`,`float32`,s.length),l=W(e,{id:`${t}-initialize-grid`,variant:`normalized-tile-affine`,invocationCount:1,bindings:[H(`grid`,c)],body:Array.from(s,(e,t)=>`grid[gridOffset + ${t}u] = ${I(e)};`).join(`
`)});return{grid:{...a,width:r.width,height:r.height},gridParameters:c,node:l}}function De(e,t,n,r,i){let{grid:a,output:o}=n,{encoded:s,reconstruction:c,status:l}=o,{cellCount:u,tiles:d}=r,f=k(e,`${t}-source`,n.band,a,`reuse-canonical`),p=f.band.storage.values,m=f.band.validity,h=C(e,`${t}-summary`,`uint32`,4),g=[...f.nodes,G(e,`${t}-reset-fit`,h),W(e,{id:`${t}-encode-validity`,variant:`bit-pack-nodata`,invocationCount:s.validity.length,bindings:[V(`bandValues`,p),V(`bandValidity`,m),H(`validity`,s.validity)],declarations:L+`override CELL_COUNT: u32;`,constants:{CELL_COUNT:u},body:`var word = 0u;
  for (var lane = 0u; lane < 32u; lane++) {
    let cell = index * 32u + lane;
    if (cell < CELL_COUNT && bandValidity[bandValidityOffset + cell] != 0u
        && isFiniteValue(bandValues[bandValuesOffset + cell])) {
      word |= 1u << lane;
    }
  }
  validity[validityOffset + index] = word;`})];for(let i of d)g.push(...Oe(e,`${t}-fit-${i.index}`,n,r,i,p,h));let _=K(e,`${t}-round-trip`,n,r,a,a,n.tileSize,n.haloSize??1,s,c.values,c.validity);return g.push(..._.nodes,...i.getCommandNodes(e)),g.push(W(e,{id:`${t}-fit-status`,variant:`aggregate-tile-training-status`,invocationCount:1,bindings:[V(`summary`,h),H(`iterations`,l.iterationCount),H(`limited`,l.iterationLimitReached),H(`invalid`,l.invalidCount),H(`converged`,l.converged)],body:`let exhausted = summary[summaryOffset + 1u];
  let failures = summary[summaryOffset + 2u];
  iterations[iterationsOffset] = summary[summaryOffset];
  limited[limitedOffset] = exhausted;
  invalid[invalidOffset] = failures;
  converged[convergedOffset] = u32(summary[summaryOffset + 3u] > 0u && failures == 0u && exhausted == 0u);`})),g.push(W(e,{id:`${t}-encode-status`,variant:`certify-packed-round-trip`,invocationCount:1,bindings:[V(`summary`,h),V(`fault`,_.fault),V(`reportComplete`,o.error.status.complete),V(`reportCounts`,o.error.global.counts),H(`complete`,l.complete),H(`approximation`,l.approximation)],body:`complete[completeOffset] = u32(summary[summaryOffset + 2u] == 0u && fault[faultOffset] == 0u
    && reportComplete[reportCompleteOffset] == 1u
    && reportCounts[reportCountsOffset + 2u] == 0u && reportCounts[reportCountsOffset + 3u] == 0u);
  approximation[approximationOffset] = 1u;`})),g}function Oe(e,t,n,r,i,a,o){let{layout:s}=r,c=n.grid,{initialWeights:l,warmStart:u,output:d,maximumIterations:f}=n,{encoded:p}=d,{halo:m}=i,h=Ee(e,t,i,m,c,c,n.tileSize),g=m.width*m.height,_=C(e,`${t}-values`,`float32`,g),v=C(e,`${t}-validity`,`uint32`,g),y=C(e,`${t}-has-samples`,`uint32`,1),x=C(e,`${t}-weights`,`float32`,s.parameterCount),S=C(e,`${t}-magnitudes`,`uint32`,s.parameterCount),w=C(e,`${t}-maximum`,`uint32`,1),T={complete:C(e,`${t}-complete`,`uint32`,1),approximation:C(e,`${t}-approximation`,`uint32`,1),iterationCount:C(e,`${t}-iterations`,`uint32`,1),converged:C(e,`${t}-converged`,`uint32`,1),iterationLimitReached:C(e,`${t}-limited`,`uint32`,1),invalidCount:C(e,`${t}-invalid`,`uint32`,1)},E=[h.node,W(e,{id:`${t}-crop`,variant:`gather-clipped-training-halo`,invocationCount:g,bindings:[V(`bandValues`,a),V(`maskWords`,p.validity),H(`values`,_),H(`validity`,v)],declarations:`override SOURCE_START: u32; override SOURCE_WIDTH: u32; override WINDOW_WIDTH: u32;`,constants:{SOURCE_START:m.row*c.width+m.column,SOURCE_WIDTH:c.width,WINDOW_WIDTH:m.width},body:`let cell = SOURCE_START + (index / WINDOW_WIDTH) * SOURCE_WIDTH + index % WINDOW_WIDTH;
  values[valuesOffset + index] = bandValues[bandValuesOffset + cell];
  validity[validityOffset + index] = (maskWords[maskWordsOffset + cell / 32u] >> (cell % 32u)) & 1u;`}),...new M({id:`${t}-has-data`,input:v,output:y,operation:`max`}).getCommandNodes(e)],D=u?.kind===`previous`?i.index:i.predecessor,O=u?.kind===`previous`?u.models:u?.kind===`neighbor`&&D!==void 0?p.models:void 0,k=l;if(O&&D!==void 0){k=C(e,`${t}-seed`,`float32`,s.parameterCount);let n=C(e,`${t}-invalid-seed-bytes`,`uint32`,s.parameterCount),r=C(e,`${t}-invalid-seed`,`uint32`,1),i=D*s.modelWordsPerTile;E.push(W(e,{id:`${t}-validate-warm-start`,variant:`check-active-warm-start-bytes`,invocationCount:s.parameterCount,bindings:[V(`models`,O),H(`invalidBytes`,n)],declarations:B+`override MODEL_START: u32;`,constants:{MODEL_START:i},body:`invalidBytes[invalidBytesOffset + index] = u32(readSignedWeight(MODEL_START, index) == -128);`}),...new M({id:`${t}-invalid-warm-start`,input:n,output:r,operation:`max`}).getCommandNodes(e)),E.push(W(e,{id:`${t}-warm-start`,variant:`dequantize-seed-or-use-cold-start`,invocationCount:s.parameterCount,bindings:[V(`models`,O),V(`invalidSeed`,r),V(`initialWeights`,l),H(`weights`,k)],declarations:B+`override MODEL_START: u32;`,constants:{MODEL_START:i},body:`let header = models[modelsOffset + MODEL_START];
  var value = initialWeights[initialWeightsOffset + index];
  if (usableModel(header) && invalidSeed[invalidSeedOffset] == 0u) {
    value = restoreWeight(readSignedWeight(MODEL_START, index), bitcast<f32>(header));
  }
  weights[weightsOffset + index] = value;`}))}E.push(...new b({id:`${t}-field`,mode:`fit`,grid:h.grid,gridParameters:h.gridParameters,spatialContext:n.spatialContext,model:r.field.model,denseControls:n.denseControls,frequencies:n.frequencies,initialWeights:k,adamParameters:n.adamParameters,minibatchParameters:n.minibatchParameters,maximumIterations:f,batchSize:Math.min(n.batchSize??4096,g),bands:[{id:`${t}-band`,format:`float32`,storage:{kind:`buffer`,values:_},validity:v}],output:{weights:x,status:T,lossHistory:C(e,`${t}-loss`,`float32`,f+1)}}).getCommandNodes(e));let A=i.index*s.modelWordsPerTile;return E.push(W(e,{id:`${t}-absolute-weights`,variant:`float-magnitude-words`,invocationCount:s.parameterCount,bindings:[V(`weights`,x),H(`magnitudes`,S)],body:`magnitudes[magnitudesOffset + index] = bitcast<u32>(weights[weightsOffset + index]) & 0x7fffffffu;`}),...new M({id:`${t}-maximum-weight`,input:S,output:w,operation:`max`}).getCommandNodes(e),W(e,{id:`${t}-publish-model-header`,variant:`model-magnitude-and-fit-summary`,invocationCount:1,bindings:[V(`hasSamples`,y),V(`fitComplete`,T.complete),V(`maximum`,w),V(`iterations`,T.iterationCount),V(`limited`,T.iterationLimitReached),H(`models`,p.models),H(`summary`,o)],declarations:z+`override MODEL_START: u32;`,constants:{MODEL_START:A},body:`let nonempty = hasSamples[hasSamplesOffset] != 0u;
  let largest = maximum[maximumOffset];
  let usable = fitComplete[fitCompleteOffset] == 1u && largest < FAILED_HEADER;
  var header = EMPTY_HEADER;
  if (nonempty) {
    header = select(FAILED_HEADER, select(0u, largest, largest >= 0x00800000u), usable);
    summary[summaryOffset] = max(summary[summaryOffset], iterations[iterationsOffset]);
    summary[summaryOffset + 1u] |= u32(usable && limited[limitedOffset] != 0u);
    summary[summaryOffset + 2u] += u32(!usable);
    summary[summaryOffset + 3u] += 1u;
  }
  models[modelsOffset + MODEL_START] = header;`}),W(e,{id:`${t}-pack`,variant:`four-signed-weights-per-word`,invocationCount:s.modelWordsPerTile-1,bindings:[V(`weights`,x),H(`models`,p.models)],declarations:z+`override MODEL_START: u32; override PARAMETER_COUNT: u32;`,constants:{MODEL_START:A,PARAMETER_COUNT:s.parameterCount},body:be})),E}function K(e,t,n,r,i,a,o,s,c,l,u){let d=a.width*a.height,f=C(e,`${t}-blend`,`float32`,2*d),p=C(e,`${t}-fault`,`uint32`,1),m=[G(e,`${t}-reset-blend`,f),G(e,`${t}-reset-fault`,p)];for(let l of r.tiles){let u=ve(l.halo,i,a);if(!u.width||!u.height)continue;let d=`${t}-tile-${l.index}`,_=Ee(e,d,l,u,i,a,o),{parameterCount:v,modelWordsPerTile:y}=r.layout,b=l.index*y,x=u.width*u.height,S=C(e,`${d}-weights`,`float32`,v),w=C(e,`${d}-predictions`,`float32`,x),T=C(e,`${d}-complete`,`uint32`,1),E=C(e,`${d}-coordinates`,`float32`,2*x),D=n.frequencies?C(e,`${d}-features`,`float32`,r.field.layout.featureCount*x):E,O=C(e,`${d}-blend-weights`,`float32`,x),k=C(e,`${d}-requested-cells`,`uint32`,x),A=C(e,`${d}-first-requested`,`uint32`,1),j={WINDOW_COLUMN:u.column,WINDOW_ROW:u.row,WINDOW_WIDTH:u.width,DESTINATION_WIDTH:a.width};m.push(_.node,W(e,{id:`${d}-classify`,variant:`classify-requested-halo-cells`,invocationCount:x,bindings:[V(`maskWords`,c.validity),H(`tileWeights`,O),H(`candidates`,k)],declarations:xe+Se+Ce,constants:{...j,HALO_SIZE:s,SOURCE_WIDTH:i.width,SOURCE_HEIGHT:i.height,DESTINATION_HEIGHT:a.height,CORE_COLUMN:l.core.column,CORE_ROW:l.core.row,CORE_END_COLUMN:l.core.column+l.core.width,CORE_END_ROW:l.core.row+l.core.height},body:`let cell = tileCell(index);
  var weight = 0.0;
  if (sourceCellIsValid(cell)) {
    let horizontal = tileWeight(cell.x, CORE_COLUMN, CORE_END_COLUMN, SOURCE_WIDTH, DESTINATION_WIDTH);
    let vertical = tileWeight(cell.y, CORE_ROW, CORE_END_ROW, SOURCE_HEIGHT, DESTINATION_HEIGHT);
    weight = horizontal * vertical;
  }
  tileWeights[tileWeightsOffset + index] = weight;
  candidates[candidatesOffset + index] = select(0xffffffffu, index, weight > 0.0);`}),...new M({id:`${d}-pick-requested-cell`,input:k,output:A,operation:`min`}).getCommandNodes(e),W(e,{id:`${d}-coordinates`,variant:`substitute-requested-coordinate-for-inactive-rows`,invocationCount:x,bindings:[V(`grid`,_.gridParameters),V(`tileWeights`,O),V(`firstRequested`,A),H(`coordinates`,E)],declarations:`override WINDOW_WIDTH: u32;`,constants:{WINDOW_WIDTH:u.width},body:`let first = firstRequested[firstRequestedOffset];
  var coordinate = vec2<f32>(0.0);
  if (first != 0xffffffffu) {
    let cell = select(first, index, tileWeights[tileWeightsOffset + index] > 0.0);
    let column = f32(cell % WINDOW_WIDTH);
    let row = f32(cell / WINDOW_WIDTH);
    coordinate = vec2<f32>(
      column * grid[gridOffset] + row * grid[gridOffset + 1u] + grid[gridOffset + 2u],
      column * grid[gridOffset + 3u] + row * grid[gridOffset + 4u] + grid[gridOffset + 5u]);
  }
  coordinates[coordinatesOffset + 2u * index] = coordinate.x;
  coordinates[coordinatesOffset + 2u * index + 1u] = coordinate.y;`}),W(e,{id:`${d}-restore`,variant:`unpack-signed-weights`,invocationCount:v,bindings:[V(`models`,c.models),H(`weights`,S)],declarations:B+R+`override MODEL_START: u32;`,constants:{MODEL_START:b},body:`let header = models[modelsOffset + MODEL_START];
  var value = 0.0;
  if (usableModel(header)) {
    let signedWeight = readSignedWeight(MODEL_START, index);
    if (signedWeight == -128) { value = getNaN(); }
    else { value = restoreWeight(signedWeight, bitcast<f32>(header)); }
  }
  weights[weightsOffset + index] = value;`})),n.frequencies&&m.push(W(e,{id:`${d}-fourier`,variant:`shared-neural-field-fourier-features`,invocationCount:x*r.field.frequencyCount,bindings:[V(`coordinates`,E),V(`frequencies`,n.frequencies),H(`features`,D)],declarations:L+R,body:g(r.field.frequencyCount,h)})),m.push(...new N({id:`${d}-network`,rowCount:x,inputWidth:r.field.layout.featureCount,layers:r.field.layers,inputs:D,parameters:S,controls:n.denseControls,output:{predictions:w,status:{complete:T}}}).getCommandNodes(e),W(e,{id:`${d}-blend`,variant:`feather-overlapping-halos`,invocationCount:w.length,bindings:[V(`models`,c.models),V(`complete`,T),V(`predictions`,w),V(`tileWeights`,O),H(`blended`,f),U(`fault`,p)],declarations:z+xe+`override MODEL_START: u32;`,constants:{...j,MODEL_START:b},body:`let weight = tileWeights[tileWeightsOffset + index];
  if (weight == 0.0) { return; }
  if (!usableModel(models[modelsOffset + MODEL_START]) || complete[completeOffset] != 1u) {
    atomicOr(&fault[faultOffset], 1u);
    return;
  }
  let cell = tileCell(index);
  let entry = blendedOffset + 2u * (cell.y * DESTINATION_WIDTH + cell.x);
  let priorWeight = blended[entry + 1u];
  let totalWeight = priorWeight + weight;
  let value = predictions[predictionsOffset + index];
  if (priorWeight == 0.0) { blended[entry] = value; }
  else if (value != blended[entry]) {
    blended[entry] = blended[entry] * (priorWeight / totalWeight) + value * (weight / totalWeight);
  }
  blended[entry + 1u] = totalWeight;`}))}return m.push(W(e,{id:`${t}-raster`,variant:`restore-nodata-on-output-grid`,invocationCount:d,bindings:[V(`blended`,f),V(`maskWords`,c.validity),H(`values`,l),...u?[H(`validity`,u)]:[],U(`fault`,p)],declarations:L+R+Se+`override DESTINATION_WIDTH: u32;`,constants:{SOURCE_WIDTH:i.width,SOURCE_HEIGHT:i.height,DESTINATION_WIDTH:a.width,DESTINATION_HEIGHT:a.height},body:`let expected = sourceCellIsValid(vec2<u32>(index % DESTINATION_WIDTH, index / DESTINATION_WIDTH));
  let value = blended[blendedOffset + 2u * index];
  let weight = blended[blendedOffset + 2u * index + 1u];
  let valid = expected && weight > 0.0 && isFiniteValue(value);
  if (expected && !valid) { atomicOr(&fault[faultOffset], 1u); }
  values[valuesOffset + index] = select(getNaN(), value, valid);
  ${u?`validity[validityOffset + index] = u32(valid);`:``}`})),{nodes:m,fault:p}}function ke(e,t,n,r,i){let{grid:a,encoded:o,tileSize:s,haloSize:c=1,temporal:l,output:u}=n,d=i.width*i.height,f=l?C(e,`${t}-lower-values`,`float32`,d):u.values,p=K(e,`${t}-lower`,n,r,a,i,s,c,o,f,l?void 0:u.validity),{status:m}=u;if(!l)return[...p.nodes,W(e,{id:`${t}-certificate`,variant:`slice-certificate`,invocationCount:1,bindings:[V(`fault`,p.fault),H(`complete`,m.complete),H(`approximation`,m.approximation)],body:`complete[completeOffset] = u32(fault[faultOffset] == 0u);
  approximation[approximationOffset] = 1u;`})];let h=C(e,`${t}-upper-values`,`float32`,d),g=K(e,`${t}-upper`,n,r,a,i,s,c,l.upper,h),_=C(e,`${t}-time-fault`,`uint32`,1);return[...p.nodes,...g.nodes,G(e,`${t}-reset-time-fault`,_),Ae(e,t,l.parameters,f,h,_,u),W(e,{id:`${t}-certificate`,variant:`temporal-certificate`,invocationCount:1,bindings:[V(`parameters`,l.parameters),V(`lowerFault`,p.fault),V(`upperFault`,g.fault),V(`publicationFault`,_),H(`complete`,m.complete),H(`approximation`,m.approximation)],declarations:L+we,body:`let queryTime = parameters[parametersOffset + 2u];
  let atLower = queryTime == parameters[parametersOffset];
  let atUpper = queryTime == parameters[parametersOffset + 1u];
  complete[completeOffset] = u32(timeIntervalIsUsable() && publicationFault[publicationFaultOffset] == 0u
    && (atUpper || lowerFault[lowerFaultOffset] == 0u) && (atLower || upperFault[upperFaultOffset] == 0u));
  approximation[approximationOffset] = 1u;`})]}function Ae(e,t,n,r,i,a,o){return W(e,{id:`${t}-interpolate`,variant:`linear-time-interpolation`,invocationCount:o.values.length,bindings:[V(`parameters`,n),V(`lowerValues`,r),V(`upperValues`,i),H(`values`,o.values),H(`validity`,o.validity),U(`fault`,a)],declarations:L+R+we,body:`var value = getNaN();
  if (timeIntervalIsUsable()) {
    let lowerTime = parameters[parametersOffset];
    let upperTime = parameters[parametersOffset + 1u];
    let queryTime = parameters[parametersOffset + 2u];
    let lowerValue = lowerValues[lowerValuesOffset + index];
    let upperValue = upperValues[upperValuesOffset + index];
    if (queryTime == lowerTime) { value = lowerValue; }
    else if (queryTime == upperTime) { value = upperValue; }
    else if (isFiniteValue(lowerValue) && isFiniteValue(upperValue)) {
      let span = upperTime - lowerTime;
      let lowerWeight = (upperTime - queryTime) / span;
      let upperWeight = (queryTime - lowerTime) / span;
      value = lowerValue;
      if (lowerValue != upperValue) {
        value = lowerValue * lowerWeight + upperValue * upperWeight;
      }
      if (!isFiniteValue(value)) { atomicOr(&fault[faultOffset], 1u); }
    }
  }
  let valid = isFiniteValue(value);
  values[valuesOffset + index] = select(getNaN(), value, valid);
  validity[validityOffset + index] = u32(valid);`})}var q=[`complete`,`approximation`],je=[...q,`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`],Me=2**18,Ne=24,Pe=class{id;layout;outputGrid;estimatedCommandNodeCount;props;plan;views;report;largestScratchByteLength;constructor(t){let r=w(t,[`id`,`mode`,`grid`,`spatialContext`,`model`,`tileSize`,`haloSize`,`denseControls`,`frequencies`]),a=r.id??`raster-neural-tile-codec`;this.id=a,e(a,r.mode===`encode`||r.mode===`decode`,`mode must be encode or decode`);let s=x(a,r.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`,`none`]});e(a,!!r.grid,`grid must supply dimensions and an affine`);let m=w(r.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(a,Array.isArray(m.affine),`grid.affine must contain six finite values`);let h=m.levelZeroOrigin;e(a,h===void 0||Array.isArray(h)&&h.length===2&&h.every(Number.isFinite),`grid.levelZeroOrigin must contain two finite coordinates`);let g=j(m),{tileSize:_,haloSize:y=1}=r,b=he(a,g,r.model,_,y),{layout:S,field:C,cellCount:T,tiles:E}=b;this.plan=b,this.layout=S;let k={...r,id:a,grid:g,tileSize:_,haloSize:y,spatialContext:s,model:C.model};o(a,`denseControls`,k.denseControls,`float32`,S.denseControlCount),e(a,!!k.frequencies==!!S.frequencyValueCount,`frequencies is required for fourier and must be omitted for siren`),k.frequencies&&o(a,`frequencies`,k.frequencies,`float32`,S.frequencyValueCount);let M={denseControls:k.denseControls,frequencies:k.frequencies},N={},P=0;if(r.mode===`encode`){let r=w(t,[`band`,`initialWeights`,`minibatchParameters`,`adamParameters`,`batchSize`,`maximumIterations`,`warmStart`,`errorParameters`,`output`]),{maximumIterations:s,batchSize:c=v}=r;u(a,`maximumIterations`,s,1,128),u(a,`batchSize`,c,1,v),e(a,!!r.band,`band must be a float32 buffer band`);let d=w(r.band,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(a,!!d.storage,`band must be a float32 buffer band`);let f=O(d);e(a,f.format===`float32`&&f.storage.kind===`buffer`,`band must be a float32 buffer band`);let m=Object.freeze({...f,format:f.format,storage:f.storage});A(m,g,`${a} band`),o(a,`band.storage.values`,m.storage.values,`float32`,T),m.validity&&o(a,`band.validity`,m.validity,`uint32`,T),m.scale!==void 0&&p(a,`band.scale`,m.scale),m.offset!==void 0&&p(a,`band.offset`,m.offset),m.noDataValue!==void 0&&!Number.isNaN(m.noDataValue)&&p(a,`band.noDataValue`,m.noDataValue),o(a,`initialWeights`,r.initialWeights,`float32`,S.parameterCount),o(a,`minibatchParameters`,r.minibatchParameters,`uint32`,3),o(a,`adamParameters`,r.adamParameters,`float32`,6);let h=Le(a,r.warmStart,S);Object.assign(M,{"band.storage.values":m.storage.values,"band.validity":m.validity,initialWeights:r.initialWeights,minibatchParameters:r.minibatchParameters,adamParameters:r.adamParameters,errorParameters:r.errorParameters,"warmStart.models":h?.kind===`previous`?h.models:void 0}),e(a,!!r.output,`output must supply encoded, reconstruction, error and status`);let y=w(r.output,[`encoded`,`reconstruction`,`error`,`status`]),x=Y(a,`output.encoded`,y.encoded,S),D=Ie(a,`output.reconstruction`,y.reconstruction,T),j=J(a,y.status,je),F=ze(a,y.error);l(a,{"output.reconstruction.values":D.values,"output.reconstruction.validity":D.validity},{"output.encoded.validity":x.validity}),l(a,{"output.status.complete":j.complete,"output.status.approximation":j.approximation},{"output.error.status.complete":F.status.complete,"output.error.global.counts":F.global.counts}),this.report=new i({id:`${a} error report`,grid:{width:g.width,height:g.height,affine:[1,0,0,0,1,0],pixelInterpretation:`area`},tileSize:_,reference:m,parameters:r.errorParameters,reconstructed:{id:`${a}-reconstruction`,format:`float32`,validity:D.validity,storage:{kind:`buffer`,values:D.values}},output:F}),Object.assign(N,{"output.encoded.models":x.models,"output.encoded.validity":x.validity,"output.reconstruction.values":D.values,"output.reconstruction.validity":D.validity,...Be(F)});for(let e of je)N[`output.status.${e}`]=j[e];let I=Object.freeze({encoded:x,reconstruction:D,status:j,error:F});this.props=Object.freeze({...k,...r,mode:`encode`,band:m,batchSize:c,warmStart:h,output:I}),this.outputGrid=g;let L=195+(s+1)*(29+14*C.layers.length);this.estimatedCommandNodeCount=8+this.report.estimatedCommandNodeCount+E.length*(L+Ne+8+Fe(C.layers.length)),P=Math.max(ge(a,b,c,s),S.tileCount*n)}else{let e=w(t,[`encoded`,`resolution`,`temporal`,`output`]),n=e.resolution&&w(e.resolution,[`width`,`height`]),r=n?_e(a,g,n.width,n.height):g;this.outputGrid=r===g?g:j(r);let i=Y(a,`encoded`,e.encoded,S),o=Re(a,e.temporal,S),s=o?2:1;Object.assign(M,{"encoded.models":i.models,"encoded.validity":i.validity,"temporal.upper.models":o?.upper.models,"temporal.upper.validity":o?.upper.validity,"temporal.parameters":o?.parameters});let c=Ie(a,`output`,e.output,this.outputGrid.width*this.outputGrid.height),l=J(a,e.output.status,q);N[`output.values`]=c.values,N[`output.validity`]=c.validity;for(let e of q)N[`output.status.${e}`]=l[e];let u=Object.freeze({...c,status:l});this.props=Object.freeze({...k,...e,mode:`decode`,encoded:i,resolution:n,temporal:o,output:u}),this.estimatedCommandNodeCount=5+s*(3+E.length*Fe(C.layers.length))}d(a,this.estimatedCommandNodeCount),D(a,N),f(a,N,M),this.views={...M,...N};let F=Math.max(...E.map(e=>{let t=ve(e.halo,g,this.outputGrid);return t.width*t.height}));c(a,`resolution cells per halo window`,F,Me);let I=Math.max(C.layout.featureCount,...C.model.hiddenWidths,2);this.largestScratchByteLength=4*Math.max(2*this.outputGrid.width*this.outputGrid.height,F*I,P)}getCommandNodes(e){let{id:t,props:r,plan:i,report:a}=this;E(e,t,this.views);let{limits:o}=e.device;for(let[e,n]of Object.entries(this.views))n&&c(t,`${e} buffer byteLength`,n.buffer.byteLength,o.maxBufferSize);return s(e.device,t,`largest scratch binding`,this.largestScratchByteLength,`reduce resolution, tileSize, batchSize or model width`),c(t,`largest scratch buffer byteLength`,this.largestScratchByteLength,o.maxBufferSize),u(t,`maxComputeWorkgroupSizeX`,o.maxComputeWorkgroupSizeX,256,4294967295),u(t,`maxComputeWorkgroupSizeY`,o.maxComputeWorkgroupSizeY,16,4294967295),u(t,`maxComputeInvocationsPerWorkgroup`,o.maxComputeInvocationsPerWorkgroup,256,4294967295),u(t,`maxStorageBuffersPerShaderStage`,o.maxStorageBuffersPerShaderStage,r.mode===`encode`?8:6,4294967295),u(t,`maxComputeWorkgroupStorageSize`,o.maxComputeWorkgroupStorageSize,r.mode===`encode`?Math.max(2048,4*n*64):2048,4294967295),r.mode===`encode`?(u(t,`maxComputeWorkgroupsPerDimension`,o.maxComputeWorkgroupsPerDimension,65535,4294967295),De(e,t,r,i,a)):ke(e,t,r,i,this.outputGrid)}};function Fe(e){return 16+2*e}function J(t,n,r){e(t,!!n&&typeof n==`object`,`output.status must supply ${r.join(`, `)}`);let i=T(t,n,r),a=r;for(let e of a)o(t,`output.status.${e}`,i[e],`uint32`,1);return i}function Y(t,n,r,i){e(t,!!r,`${n} must supply models and validity`);let a=w(r,[`models`,`validity`]);return o(t,`${n}.models`,a.models,`uint32`,i.modelWordCount),o(t,`${n}.validity`,a.validity,`uint32`,i.validityWordCount),a}function Ie(t,n,r,i){e(t,!!r,`${n} must supply values and validity`);let a=w(r,[`values`,`validity`]);return o(t,`${n}.values`,a.values,`float32`,i),o(t,`${n}.validity`,a.validity,`uint32`,i),a}function Le(t,n,r){if(n===void 0)return;let i=n?.kind;if(e(t,i===`neighbor`||i===`previous`,`warmStart.kind must be neighbor or previous`),i===`neighbor`)return Object.freeze({kind:i});let a=n.models;return o(t,`warmStart.models`,a,`uint32`,r.modelWordCount),Object.freeze({kind:i,models:a})}function Re(t,n,r){if(n===void 0)return;e(t,!!n,`temporal must supply upper, parameters and temporalContext`);let{upper:i,parameters:a,temporalContext:s}=w(n,[`upper`,`parameters`,`temporalContext`]);e(t,!!s,`temporal.temporalContext must describe float32-relative times`);let c=w(s,[`encoding`,`epoch`,`unit`,`timeZone`,`axis`]),l=c.axis?.kind===`regular`?Object.freeze({kind:`regular`,step:typeof c.axis.step==`object`?Object.freeze({...c.axis.step}):c.axis.step}):c.axis&&w(c.axis,[`kind`]),u=S(t,Object.freeze({...c,axis:l}),{encodings:[`float32-relative`]});return o(t,`temporal.parameters`,a,`float32`,3),Object.freeze({upper:Y(t,`temporal.upper`,i,r),parameters:a,temporalContext:u})}function ze(t,n){e(t,!!n,`output.error must supply tiles, global and status`);let{tiles:r,global:i,status:a}=w(n,[`tiles`,`global`,`status`]);return e(t,!!(r&&i&&a),`output.error must supply tiles, global and status`),Object.freeze({tiles:w(r,[`metrics`,`counts`,`diagnostics`]),global:w(i,[`metrics`,`counts`,`diagnostics`]),status:T(t,a,[`complete`,`validity`,`invalidCount`],`output.error.status`)})}function Be(e){return{"output.error.tiles.metrics":e.tiles.metrics,"output.error.tiles.counts":e.tiles.counts,"output.error.tiles.diagnostics":e.tiles.diagnostics,"output.error.global.metrics":e.global.metrics,"output.error.global.counts":e.global.counts,"output.error.global.diagnostics":e.global.diagnostics,"output.error.status.complete":e.status.complete,"output.error.status.validity":e.status.validity,"output.error.status.invalidCount":e.status.invalidCount}}var X={width:24,height:16,affine:[1,0,0,0,-1,16],pixelInterpretation:`area`},Z={width:72,height:48},Q=X.width*X.height,$={bandCount:1,hiddenWidths:[],encoding:{kind:`fourier`,frequencyCount:4}},Ve={ramp:`sequential`,range:[0,1],alpha:1},He=ee({parameters:ne,rebuildOn:[`tileSize`,`maximumIterations`],caption:`The codec fits seeded illustrative weights to a synthetic raster. Swipe to compare the source and finer decode. RMSE is measured on the source grid.`,createInputs(){let e=Float32Array.from({length:Q},(e,t)=>{let n=t%X.width/(X.width-1),r=Math.floor(t/X.width)/(X.height-1)-.43-.19*Math.sin(5*n);return .16+.17*n+.58*Math.exp(-25*r**2)}),t=m($,{seed:[92,19],frequencyScale:.42});return{samples:e,...t,initialWeights:t.initialWeights.map(e=>e*.1)}},build(e,n,{tileSize:i,maximumIterations:a}){let o=me(X,$,i,2),s=e.upload(`source`,`float32`,n.samples),c=(t,n)=>e.upload(t,`float32`,n).view,l=t=>e.allocate(t,`uint32`,1).view,u=e=>({complete:l(`${e}-complete`),approximation:l(`${e}-approximation`)}),d=(t,n)=>({metrics:e.allocate(`${t}-metrics`,`float32x4`,n),counts:e.allocate(`${t}-counts`,`uint32x4`,n),diagnostics:e.allocate(`${t}-diagnostics`,`uint32x4`,n)}),f=e=>({metrics:e.metrics.view,counts:e.counts.view,diagnostics:e.diagnostics.view}),p={grid:X,model:$,tileSize:i,haloSize:2,denseControls:c(`dense-controls`,n.denseControls),frequencies:n.frequencies&&c(`frequencies`,n.frequencies)},m={models:e.allocate(`models`,`uint32`,o.modelWordCount).view,validity:e.allocate(`packed-validity`,`uint32`,o.validityWordCount).view},h=d(`global`,1);e.graph.add(new Pe({...p,mode:`encode`,maximumIterations:a,warmStart:{kind:`neighbor`},band:{id:`source`,format:`float32`,storage:{kind:`buffer`,values:s.view}},initialWeights:c(`initial-weights`,n.initialWeights),minibatchParameters:e.upload(`minibatch`,`uint32`,n.minibatchParameters).view,adamParameters:c(`adam`,t({learningRate:.055})),errorParameters:c(`error-parameters`,r({dataRange:1,tolerance:.1})),output:{encoded:m,reconstruction:{values:e.allocate(`reconstruction`,`float32`,Q).view,validity:e.allocate(`reconstruction-validity`,`uint32`,Q).view},error:{tiles:f(d(`tiles`,o.tileCount)),global:f(h),status:{complete:l(`error-complete`),validity:l(`error-validity`),invalidCount:l(`error-invalid`)}},status:{...u(`encode`),iterationCount:l(`iterations`),iterationLimitReached:l(`limit`),converged:l(`converged`),invalidCount:l(`invalid`)}}}));let g=Z.width*Z.height,_=e.allocate(`decoded`,`float32`,g);return e.graph.add(new Pe({...p,mode:`decode`,encoded:m,resolution:Z,output:{values:_.view,validity:e.allocate(`decoded-validity`,`uint32`,g).view,status:u(`decode`)}})),{outputs:{source:s,decoded:_,global:h,ratio:o.ratio}}},interaction:{kind:`swipe`,hint:`compare the decode`,rest:[.4,.5],resolve(e,{outputs:t,peek:n}){let r=n(t.global.metrics),i=n(t.global.diagnostics),a=`${te(t.ratio,1)}×`;return{curtain:e.x,glyphs:[{shape:`curtain`,x:e.x}],readout:r&&i?.[2]?`${a} · RMSE ${te(r[1],3)}`:a}}},draw:({outputs:e,interaction:t,world:n})=>{let r=t.curtain??n.width*.4,i={...Ve,layer:`raster`,values:e.source,columns:X.width,rows:X.height};return[{...i,context:!0},{...i,clip:{side:`left`,x:r}},{...Ve,layer:`raster`,values:e.decoded,columns:Z.width,rows:Z.height,smoothing:!0,clip:{side:`right`,x:r}}]}});export{He as default};