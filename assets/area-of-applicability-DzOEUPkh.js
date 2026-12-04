import{i as e}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as a}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{D as o,N as s,_ as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./regression-output-dispatches-BS2cuspK.js";import{r as f,u as p}from"./wgsl-common-BKrfDSni.js";import{t as m}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as h}from"./define-run-CmSjKmXo.js";import{a as g,p as _}from"./inputs-whB07slW.js";import{c as v}from"./pointer-overlay-BrluZLp7.js";import{li as y}from"./entry-preview-BpX85BBF.js";var b=65536,x=`GPUAreaOfApplicability`,S=`
fn scalePredictor(value: f32, scale: f32) -> f32 {
  if (scale == 1.0) { return value; }
  return value * scale;
}`,C=class{id;rows;queryRows;props;constructor(e){let t=r(e,[`id`,`training`,`query`,`predictorCount`,`weights`,`mask`,`crossValidation`,`output`]);e=Object.freeze({...t,output:r(t.output,[`trainDissimilarity`,`queryDissimilarity`,`applicable`,`summary`,`status`]),...t.crossValidation?{crossValidation:r(t.crossValidation,[`folds`,`training`,`foldCount`])}:{}}),this.props=e,this.id=e.id??`area-of-applicability`;let{id:n}=this,i=e.predictorCount;c(n,`predictorCount`,i,1,16),l(e.training,[`float32`],`${n} training`),l(e.query,[`float32`],`${n} query`),this.rows=e.training.length/i,this.queryRows=e.query.length/i,c(n,`training rows`,this.rows,2,b),c(n,`query rows`,this.queryRows,1),e.weights&&(l(e.weights,[`float32`],`${n} weights`),s(n,`weights`,e.weights,i)),e.mask&&(l(e.mask,[`uint32`],`${n} mask`),s(n,`mask`,e.mask,this.rows));let a=e.crossValidation;a&&(c(n,`crossValidation.foldCount`,a.foldCount,1,64),l(a.folds,[`uint32`],`${n} crossValidation.folds`),s(n,`crossValidation.folds`,a.folds,this.rows),l(a.training,[`uint32`],`${n} crossValidation.training`),s(n,`crossValidation.training`,a.training,a.foldCount*this.rows));let{output:o}=e;for(let[e,t,r,i]of[[`trainDissimilarity`,o.trainDissimilarity,`float32`,this.rows],[`queryDissimilarity`,o.queryDissimilarity,`float32`,this.queryRows],[`applicable`,o.applicable,`uint32`,this.queryRows],[`summary`,o.summary,`float32`,6],[`status`,o.status,`uint32`,1]])l(t,[r],`${n} output.${e}`),s(n,`output.${e}`,t,i);d(this.id,o,[[`summary`,`status`],{read:[`summary`],write:[`trainDissimilarity`]},{read:[`summary`],write:[`queryDissimilarity`,`applicable`]}]),u(n,Object.values(o),this.getInputViews())}getInputViews(){let{props:e}=this;return[e.training,e.query,e.weights,e.mask,e.crossValidation?.folds,e.crossValidation?.training].filter(e=>e!==void 0)}getCommandNodes(r){let{id:s,props:c,rows:l,queryRows:u}=this,d=c.predictorCount,h=c.crossValidation,{output:g}=c;t(r,s,{...Object.fromEntries(this.getInputViews().map((e,t)=>[`input ${t}`,e])),...g}),e(r.device,s,{"training row scratch, keys and published sort/scan scratch":l,"feature moments":3*d,"scaled training":l*d,"scaled query":u*d}),o(s,r,[...this.getInputViews(),...Object.values(g)]);let _=(e,t,i)=>n(r,`${s}-${e}`,t,i),v=_(`row-valid`,`uint32`,l),y=_(`moments`,`float32`,3*d),b=_(`scaled`,`float32`,l*d),C=_(`scaled-query`,`float32`,u*d),w=_(`nearest`,`float32`,l),T=_(`mean`,`float32`,l),E=_(`keys`,`uint32`,l),D=_(`indices`,`uint32`,l),O=a(r,{id:`${s}-sort`,operation:x,indices:D,indicesAreIdentity:!0,keys:[{view:E,keyBits:32}]}),k=c.weights?[{name:`weights`,view:c.weights,type:`f32`,access:`read`}]:[],A=e=>c.weights?`weights[weightsOffset + ${e}]`:`1.0`,j=2**(60-Math.ceil(Math.log2(l)/2));return[i(r,{id:`${s}-valid`,operation:x,variant:`usable-rows`,invocationCount:l,bindings:[{name:`training`,view:c.training,type:`f32`,access:`read`},...c.mask?[{name:`mask`,view:c.mask,type:`u32`,access:`read`}]:[],{name:`rowValid`,view:v,type:`u32`,access:`read_write`}],declarations:p,body:`var valid = ${c.mask?`mask[maskOffset + index] != 0u`:`true`};
  for (var column = 0u; column < ${d}u; column++) {
    valid = valid && isFiniteBits(training[trainingOffset + index * ${d}u + column]);
  }
  rowValid[rowValidOffset + index] = select(0u, 1u, valid);`}),i(r,{id:`${s}-moments`,operation:x,variant:`moments`,invocationCount:d,bindings:[{name:`training`,view:c.training,type:`f32`,access:`read`},{name:`rowValid`,view:v,type:`u32`,access:`read`},{name:`moments`,view:y,type:`f32`,access:`read_write`}],declarations:`${m}\n${S}`,body:`var count = 0.0;
  var origin = 0.0;
  var maximumMagnitude = 0.0;
  let runtimeZero = rowValid[rowValidOffset] >> 1u;
  for (var row = 0u; row < ${l}u; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let value = training[trainingOffset + row * ${d}u + index];
      if (count == 0.0) { origin = value; }
      count += 1.0;
      maximumMagnitude = max(maximumMagnitude, abs(value));
    }
  }
  // 2^-80 is exact and reduces even the largest finite f32 below 2^48.
  var scale = select(1.0, ${2**-80}, maximumMagnitude > ${j}.0);
  // Below 2^-32, squared differences between adjacent values can approach underflow.
  // Bring the largest magnitude into [2^-25, 2^-24) to leave room on both sides.
  if (maximumMagnitude > 0.0 && maximumMagnitude < ${2**-32}) {
    scale = ldexp(1.0, -24i - frexp(maximumMagnitude).exp);
  }
  origin = scalePredictor(origin, scale);
  var sum = 0.0;
  for (var row = 0u; row < ${l}u; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let value = scalePredictor(training[trainingOffset + row * ${d}u + index], scale);
      sum += getRoundedDifference(value, origin, runtimeZero);
    }
  }
  let centeredMean = sum / count;
  var squares = 0.0;
  for (var row = 0u; row < ${l}u; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let value = scalePredictor(training[trainingOffset + row * ${d}u + index], scale);
      let centered = getRoundedDifference(value, origin, runtimeZero);
      let deviation = getRoundedDifference(centered, centeredMean, runtimeZero);
      squares += deviation * deviation;
    }
  }
  let moment = momentsOffset + index * 3u;
  moments[moment] = origin + centeredMean;
  moments[moment + 1u] = select(0.0, sqrt(squares / (count - 1.0)), count > 1.0);
  moments[moment + 2u] = scale;`}),i(r,{id:`${s}-scale`,operation:x,variant:`standardize-training`,invocationCount:l*d,bindings:[{name:`training`,view:c.training,type:`f32`,access:`read`},{name:`moments`,view:y,type:`f32`,access:`read`},...k,{name:`scaled`,view:b,type:`f32`,access:`read_write`}],declarations:S,body:`let column = index % ${d}u;
  let moment = momentsOffset + column * 3u;
  let deviation = scalePredictor(training[trainingOffset + index], moments[moment + 2u]) - moments[moment];
  let standardized = deviation / moments[moment + 1u];
  scaled[scaledOffset + index] = ${A(`column`)} * standardized;`}),i(r,{id:`${s}-scale-query`,operation:x,variant:`standardize-query`,invocationCount:u*d,bindings:[{name:`query`,view:c.query,type:`f32`,access:`read`},{name:`moments`,view:y,type:`f32`,access:`read`},...k,{name:`scaledQuery`,view:C,type:`f32`,access:`read_write`}],declarations:S,body:`let column = index % ${d}u;
  let moment = momentsOffset + column * 3u;
  let deviation = scalePredictor(query[queryOffset + index], moments[moment + 2u]) - moments[moment];
  let standardized = deviation / moments[moment + 1u];
  scaledQuery[scaledQueryOffset + index] = ${A(`column`)} * standardized;`}),i(r,{id:`${s}-training-distances`,operation:x,variant:`training-distances`,invocationCount:l,bindings:[{name:`scaled`,view:b,type:`f32`,access:`read`},{name:`rowValid`,view:v,type:`u32`,access:`read`},...h?[{name:`testFolds`,view:h.folds,type:`u32`,access:`read`},{name:`trainingMasks`,view:h.training,type:`u32`,access:`read`}]:[],{name:`nearest`,view:w,type:`f32`,access:`read_write`},{name:`mean`,view:T,type:`f32`,access:`read_write`}],declarations:`${f}\n${p}`,body:`var nearestSquared = 3.4e38;
  var found = false;
  var total = 0.0;
  var others = 0.0;
  let usable = rowValid[rowValidOffset + index] != 0u;
  ${h?`let testFold = testFolds[testFoldsOffset + index];
  let scored = testFold < ${h.foldCount}u;`:`let scored = true;`}
  if (usable) {
    for (var row = 0u; row < ${l}u; row++) {
      if (row == index || rowValid[rowValidOffset + row] == 0u) { continue; }
      var squared = 0.0;
      for (var column = 0u; column < ${d}u; column++) {
        let difference = scaled[scaledOffset + index * ${d}u + column] - scaled[scaledOffset + row * ${d}u + column];
        squared += difference * difference;
      }
      total += sqrt(squared);
      others += 1.0;
      ${h?`if (scored && trainingMasks[trainingMasksOffset + min(testFold, ${h.foldCount-1}u) * ${l}u + row] != 0u && isFiniteBits(squared) && (!found || squared < nearestSquared)) {`:`if (isFiniteBits(squared) && (!found || squared < nearestSquared)) {`}
        nearestSquared = squared;
        found = true;
      }
    }
  }
  nearest[nearestOffset + index] = select(getNaN(), sqrt(nearestSquared), usable && scored && found);
  mean[meanOffset + index] = select(getNaN(), total / others, usable && others > 0.0);`}),i(r,{id:`${s}-mean-distance`,operation:x,variant:`mean-distance`,invocationCount:1,bindings:[{name:`mean`,view:T,type:`f32`,access:`read`},{name:`rowValid`,view:v,type:`u32`,access:`read`},{name:`moments`,view:y,type:`f32`,access:`read`},{name:`summary`,view:g.summary,type:`f32`,access:`read_write`},{name:`status`,view:g.status,type:`u32`,access:`read_write`}],declarations:`${p}\n${f}`,body:`var total = 0.0;
  var count = 0.0;
  var usable = 0.0;
  for (var row = 0u; row < ${l}u; row++) {
    usable += f32(rowValid[rowValidOffset + row]);
    let value = mean[meanOffset + row];
    if (isFiniteBits(value)) {
      total += value;
      count += 1.0;
    }
  }
  var code = 0u;
  if (usable < 2.0) { code |= 1u; }
  for (var column = 0u; column < ${d}u; column++) {
    if (!(moments[momentsOffset + column * 3u + 1u] > 0.0)) { code |= 2u; }
  }
  let meanDistance = select(getNaN(), total / count, count > 0.0 && code == 0u);
  for (var element = 0u; element < 6u; element++) {
    summary[summaryOffset + element] = getNaN();
  }
  summary[summaryOffset] = meanDistance;
  summary[summaryOffset + 2u] = usable;
  status[statusOffset] = code;`}),i(r,{id:`${s}-training-index`,operation:x,variant:`training-index`,invocationCount:l,bindings:[{name:`nearest`,view:w,type:`f32`,access:`read`},{name:`summary`,view:g.summary,type:`f32`,access:`read`},{name:`trainDissimilarity`,view:g.trainDissimilarity,type:`f32`,access:`read_write`},{name:`keys`,view:E,type:`u32`,access:`read_write`},{name:`indices`,view:D,type:`u32`,access:`read_write`}],declarations:`${p}\n${f}`,body:`let meanDistance = summary[summaryOffset];
  let value = nearest[nearestOffset + index] / meanDistance;
  let valid = isFiniteBits(value) && meanDistance > 0.0;
  trainDissimilarity[trainDissimilarityOffset + index] = select(getNaN(), value, valid);
  keys[keysOffset + index] = select(0xffffffffu, bitcast<u32>(value), valid);
  indices[indicesOffset + index] = index;`}),...O.nodes,i(r,{id:`${s}-threshold`,operation:x,variant:`threshold`,invocationCount:1,bindings:[{name:`sortedKeys`,view:O.sortedPrimaryKeys,type:`u32`,access:`read`},{name:`summary`,view:g.summary,type:`f32`,access:`read_write`},{name:`status`,view:g.status,type:`u32`,access:`read_write`}],declarations:f,body:`var scoredCount = 0u;
  for (var row = 0u; row < ${l}u; row++) {
    if (sortedKeys[sortedKeysOffset + row] != 0xffffffffu) { scoredCount++; }
  }
  summary[summaryOffset + 3u] = f32(scoredCount);
  if (scoredCount == 0u) {
    status[statusOffset] = status[statusOffset] | 4u;
  } else {
    let span = f32(scoredCount - 1u);
    var quartiles = vec2f(0.0, 0.0);
    for (var which = 0u; which < 2u; which++) {
      let position = span * select(0.25, 0.75, which == 1u);
      let lowerIndex = u32(floor(position));
      let upperIndex = min(lowerIndex + 1u, scoredCount - 1u);
      let lowerValue = bitcast<f32>(sortedKeys[sortedKeysOffset + lowerIndex]);
      let upperValue = bitcast<f32>(sortedKeys[sortedKeysOffset + upperIndex]);
      quartiles[which] = lowerValue + (position - floor(position)) * (upperValue - lowerValue);
    }
    let maximum = bitcast<f32>(sortedKeys[sortedKeysOffset + scoredCount - 1u]);
    summary[summaryOffset + 1u] = min(quartiles.y + 1.5 * (quartiles.y - quartiles.x), maximum);
    summary[summaryOffset + 4u] = quartiles.x;
    summary[summaryOffset + 5u] = quartiles.y;
  }`}),i(r,{id:`${s}-query`,operation:x,variant:`query-index`,invocationCount:u,bindings:[{name:`query`,view:c.query,type:`f32`,access:`read`},{name:`scaled`,view:b,type:`f32`,access:`read`},{name:`scaledQuery`,view:C,type:`f32`,access:`read`},{name:`rowValid`,view:v,type:`u32`,access:`read`},{name:`summary`,view:g.summary,type:`f32`,access:`read`},{name:`queryDissimilarity`,view:g.queryDissimilarity,type:`f32`,access:`read_write`},{name:`applicable`,view:g.applicable,type:`u32`,access:`read_write`}],declarations:`${p}\n${f}`,body:`var complete = true;
  for (var column = 0u; column < ${d}u; column++) {
    complete = complete && isFiniteBits(query[queryOffset + index * ${d}u + column]);
  }
  var nearestSquared = 3.4e38;
  var found = false;
  if (complete) {
    for (var row = 0u; row < ${l}u; row++) {
      if (rowValid[rowValidOffset + row] == 0u) { continue; }
      var squared = 0.0;
      for (var column = 0u; column < ${d}u; column++) {
        let difference = scaledQuery[scaledQueryOffset + index * ${d}u + column] - scaled[scaledOffset + row * ${d}u + column];
        squared += difference * difference;
      }
      if (isFiniteBits(squared) && (!found || squared < nearestSquared)) {
        nearestSquared = squared;
        found = true;
      }
    }
  }
  let meanDistance = summary[summaryOffset];
  let value = sqrt(nearestSquared) / meanDistance;
  let valid = complete && found && isFiniteBits(value) && meanDistance > 0.0;
  queryDissimilarity[queryDissimilarityOffset + index] = select(getNaN(), value, valid);
  applicable[applicableOffset + index] = select(0u, 1u, valid && value <= summary[summaryOffset + 1u]);`})]}},w=2,T=[0,3],E=1,D=4294967295;async function O(e){let{world:t}=e,n=await g(e.world,_(e,65536,180)),r=[];for(let e=0;e<n.rows;e+=w)for(let t=0;t<n.columns;t+=w)r.push(e*n.columns+t);return{...n,world:t,trainingPixels:Uint32Array.from(r),box:{x:t.width*.3,y:.45}}}function k(e){return[e.red,e.nearInfrared,e.shortwaveInfrared,e.green,e.blue,e.shortwaveInfrared2]}function A(e){return e.discRadius/100*.5}function j(e,t){let n=t%e.columns,r=Math.floor(t/e.columns);return[(n+.5)*e.cellSize,e.world.height-(r+.5)*e.cellSize]}function M(e,t){let n=A(t);return Uint32Array.from(e.trainingPixels,t=>{let[r,i]=j(e,t);return+(Math.hypot(r-e.box.x,i-e.box.y)<=n)})}var N=h({parameters:y,caption:`Dissimilarity index and area of applicability of Sentinel-2 bands for training pixels in a disc around the pointer; no cross-validation folds, so the threshold is tight.`,createInputs:O,build(e,t,n){let r=n.predictorCount,i=k(t).slice(0,r),a=t.columns*t.rows,o=new Float32Array(a*r),s=new Float32Array(t.trainingPixels.length*r);for(let e=0;e<a;e++)i.forEach((t,n)=>o[e*r+n]=t[e]);t.trainingPixels.forEach((e,t)=>{s.set(o.subarray(e*r,(e+1)*r),t*r)});let c=e.allocate(`mask`,`uint32`,t.trainingPixels.length),l=e.allocate(`weights`,`float32`,r),u=e.allocate(`query-dissimilarity`,`float32`,a),d=e.allocate(`applicable`,`uint32`,a),f=e.allocate(`summary`,`float32`,6);return e.graph.add(new C({training:e.upload(`training`,`float32`,s).view,query:e.upload(`query`,`float32`,o).view,predictorCount:r,weights:l.view,mask:c.view,output:{trainDissimilarity:e.allocate(`train-dissimilarity`,`float32`,t.trainingPixels.length).view,queryDissimilarity:u.view,applicable:d.view,summary:f.view,status:e.allocate(`status`,`uint32`,1).view}})),{outputs:{queryDissimilarity:u,applicable:d,summary:f,red:e.upload(`red`,`float32`,t.red)},update:e=>{c.write(M(t,e)),l.write(Float32Array.from({length:r},(t,n)=>n===0?e.weights:1))}}},rebuildOn:[`predictorCount`],buildCache:5,async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.applicable.buffer.readAsync(),i=new Uint32Array(r.buffer,r.byteOffset,e.columns*e.rows);return{outside:n(`outside`,`uint32`,Uint32Array.from(i,e=>e===1?D:E))}},interaction:{kind:`place`,hint:`move the fieldwork`,rest:({inputs:e,toUnit:t})=>t([e.box.x,e.box.y]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=A(r);t.box={x:e.x,y:e.y};let o=[{shape:`ring`,at:[e.x,e.y],radius:a}],s=i(n.summary),c=i(n.applicable),l=`training radius ${r.discRadius}%`;if(s&&c){let e=0;for(let t of c)e+=+(t===1);l=`${v(s[2],0)} samples · threshold ${v(s[1],2)} · ${v(e/c.length*100,0)}% inside`}return{rerun:!0,glyphs:o,readout:l,spotlight:null}}},draw:({inputs:e,outputs:t,extra:n})=>[{layer:`raster`,context:!0,ramp:`grey`,values:t.red,columns:e.columns,rows:e.rows},{layer:`raster`,values:t.queryDissimilarity,columns:e.columns,rows:e.rows,ramp:`sequential`,range:T,alpha:.8},...n?[{layer:`raster`,values:n.outside,columns:e.columns,rows:e.rows,alpha:.6,categories:[[.2,.2,.2],[.95,.6,.1]]}]:[]]});export{N as default};