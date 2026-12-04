import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,c as n,d as r,f as i,l as a,n as o,o as s,p as c,s as l,t as u,u as d}from"./conformal-Dx0vWZHz.js";import{i as f}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as m}from"./construction-snapshot-DoJVhTks.js";import{s as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as g,N as _,j as v,w as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as b}from"./regression-output-dispatches-BS2cuspK.js";import{r as x,u as S}from"./wgsl-common-BKrfDSni.js";import{u as C}from"./spatial-weights-loss-CW3ZOBX8.js";import{n as w}from"./define-run-CmSjKmXo.js";import{M as T,N as E,c as D}from"./pointer-overlay-BrluZLp7.js";import{a as O}from"./surface-DkZ_rHAp.js";import{ii as k}from"./entry-preview-BpX85BBF.js";var A=2**-20,j=class{id;queryRows;props;constructor(t){t=i(t),this.props=t,this.id=t.id??`geo-conformal-prediction-intervals`;let{id:n}=this;e(n,!t.neighbors.status?.requiredCount,`neighbors.status.requiredCount cannot be checked by this interval contract; verify requiredCount fits the slot capacity, omit that port, and supply overflow and candidateOverflow loss flags`);let r=t.neighbors.status;for(let t of[`converged`,`iterationLimitReached`,`unresolvedCount`])e(n,!r||Reflect.get(r,t)===void 0,`neighbors.status.${t} cannot be checked by this interval contract; verify the neighbor lists are complete and omit this port`);this.queryRows=t.query.predictions.length,c(n,t.calibration,t.query,1,this.queryRows),v(t.neighbors.offsets,[`uint32`],`${n} neighbors.offsets`),_(n,`neighbors.offsets`,t.neighbors.offsets,this.queryRows+1),v(t.neighbors.indices,[`uint32`],`${n} neighbors.indices`),v(t.neighbors.weights,[`float32`],`${n} neighbors.weights`),_(n,`neighbors.weights`,t.neighbors.weights,t.neighbors.indices.length),s(n,t.parameters,t.output,this.queryRows);let a=C(n,[t.neighbors],!0);b(this.id,t.output,[[`intervals`,`status`]]),y(n,Object.values(t.output),[...d(t.calibration,t.query),t.neighbors.offsets,t.neighbors.indices,t.neighbors.weights,...a,t.parameters])}getCommandNodes(e){let{id:n,props:r,queryRows:i}=this,{neighbors:o}=r,s=C(n,[o],!0),c=[`overflow`,`candidateOverflow`,`complete`].filter(e=>o.status?.[e]);p(e,n,{...Object.fromEntries(d(r.calibration,r.query).map((e,t)=>[`input ${t}`,e])),neighborOffsets:o.offsets,neighborIndices:o.indices,neighborWeights:o.weights,...Object.fromEntries(s.map((e,t)=>[`loss ${t}`,e])),parameters:r.parameters,...r.output}),f(e.device,n,{"conformal calibration scores and keys":r.calibration.observations.length,"conformal neighbor scores and weights":o.indices.length}),g(n,e,[...d(r.calibration,r.query),o.offsets,o.indices,o.weights,...s,r.parameters,...Object.values(r.output)]);let u=r.calibration.observations.length,_=a(e,n,r.calibration,1),v=o.indices.length,y=m(e,`${n}-entry-scores`,`float32`,v),b=m(e,`${n}-entry-weights`,`uint32`,v);return[..._.nodes,h(e,{id:`${n}-entries`,operation:`GPUGeoConformalPredictionIntervals`,variant:`neighbor-scores`,invocationCount:v,bindings:[{name:`scoreKeys`,view:_.scoreKeys,type:`u32`,access:`read`},{name:`foldKeys`,view:_.views.foldKeys,type:`u32`,access:`read`},{name:`neighborIndices`,view:o.indices,type:`u32`,access:`read`},{name:`neighborWeights`,view:o.weights,type:`u32`,access:`read`},{name:`entryScores`,view:y,type:`f32`,access:`read_write`},{name:`entryWeights`,view:b,type:`u32`,access:`read_write`}],declarations:S,body:`let row = neighborIndices[neighborIndicesOffset + index];
  let weightBits = neighborWeights[neighborWeightsOffset + index];
  let usable = row < ${u}u && foldKeys[foldKeysOffset + min(row, ${u-1}u)] == 0u && weightBits > 0u && weightBits < 0x7f800000u;
  entryScores[entryScoresOffset + index] = select(0.0, bitcast<f32>(scoreKeys[scoreKeysOffset + min(row, ${u-1}u)]), usable);
  entryWeights[entryWeightsOffset + index] = select(0u, weightBits, usable);`}),h(e,{id:`${n}-intervals`,operation:`GPUGeoConformalPredictionIntervals`,variant:`weighted-quantile`,invocationCount:i,bindings:[{name:`parameters`,view:r.parameters,type:`u32`,access:`read`},{name:`entryScores`,view:y,type:`f32`,access:`read`},{name:`entryWeights`,view:b,type:`u32`,access:`read`},{name:`neighborOffsets`,view:o.offsets,type:`u32`,access:`read`},{name:`queryPredictions`,view:r.query.predictions,type:`f32`,access:`read`},...r.query.scales?[{name:`queryScales`,view:r.query.scales,type:`f32`,access:`read`}]:[],{name:`intervals`,view:r.output.intervals,type:`f32`,access:`read_write`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],declarations:`${S}
${x}
${t}
${l}
fn getMassWeight(bits: u32, exponent: i32) -> f32 {
  if (bits == 0u) { return 0.0; }
  if (exponent == 128i) {
    // A subnormal is mantissa*2^-149; decode it through an exact integer, never
    // through subnormal float arithmetic that may flush on the device.
    if ((bits & 0x7f800000u) == 0u) { return f32(bits) * 4.76837158203125e-7; }
    return bitcast<f32>(bits + 0x40000000u);
  }
  if (exponent == -64i) {
    if (bits >= 0x20800000u) { return bitcast<f32>(bits - 0x20000000u); }
    return bitcast<f32>(bits) * 5.421010862427522e-20;
  }
  return bitcast<f32>(bits);
}`,body:`let miscoverage = bitcast<f32>(parameters[parametersOffset]);
  let selfWeightBits = parameters[parametersOffset + 1u] & 0x7fffffffu;
  let scale = ${r.query.scales?`queryScales[queryScalesOffset + index]`:`1.0`};
  let prediction = queryPredictions[queryPredictionsOffset + index];
  let first = neighborOffsets[neighborOffsetsOffset + index];
  let available = neighborOffsets[neighborOffsetsOffset + index + 1u] - first;
  let used = min(available, 256u);
  var code = select(0u, 16u, available > used);
  var maximumWeightBits = selfWeightBits;
  var usable = 0u;
  var equalWeights = selfWeightBits > 0u && selfWeightBits < 0x7f800000u;
  for (var entry = 0u; entry < used; entry++) {
    let weight = entryWeights[entryWeightsOffset + first + entry];
    maximumWeightBits = max(maximumWeightBits, weight);
    usable += u32(weight > 0u);
    equalWeights = equalWeights && (weight == 0u || weight == selfWeightBits);
  }
  // Common powers of two bound large sums and lift uniformly tiny inputs into
  // normal arithmetic, without a reciprocal or subnormal float comparison.
  var massExponent = 0i;
  if (maximumWeightBits >= 0x5f800000u) { massExponent = -64i; }
  else if (maximumWeightBits > 0u && maximumWeightBits < 0x1f800000u) { massExponent = 128i; }
  var total = getMassWeight(selfWeightBits, massExponent);
  for (var entry = 0u; entry < used; entry++) {
    total += getMassWeight(entryWeights[entryWeightsOffset + first + entry], massExponent);
  }
  var lower = getNaN();
  var upper = getNaN();
  if (!(isFiniteBits(prediction) && isFiniteBits(scale) && scale > 0.0)) {
    code |= 4u;
  } else if (usable == 0u) {
    code |= 8u;
  } else {
    // The smallest score whose cumulative weight reaches the level; ties count together.
    var level = 0.0;
    var equalWeightRank = 0u;
    if (equalWeights) {
      let ranks = getConformalPredictionRanks(usable, miscoverage);
      equalWeightRank = ranks.y;
    } else {
      level = (1.0 - miscoverage) * total * (1.0 - ${A});
    }
    var best = getInfinity();
    for (var candidate = 0u; candidate < used; candidate++) {
      if (entryWeights[entryWeightsOffset + first + candidate] == 0u) { continue; }
      let candidateScore = entryScores[entryScoresOffset + first + candidate];
      if (candidateScore >= best) { continue; }
      var cumulative = 0.0;
      var cumulativeCount = 0u;
      for (var other = 0u; other < used; other++) {
        if (entryScores[entryScoresOffset + first + other] <= candidateScore) {
          let weight = entryWeights[entryWeightsOffset + first + other];
          cumulative += getMassWeight(weight, massExponent);
          cumulativeCount += u32(weight > 0u);
        }
      }
      if (select(cumulative >= level, cumulativeCount >= equalWeightRank, equalWeights)) {
        best = candidateScore;
      }
    }
    let width = scale * best;
    lower = prediction - width;
    upper = prediction + width;
    if (best >= getInfinity()) {
      code |= 3u;
    }
  }
  intervals[intervalsOffset + index * 2u] = lower;
  intervals[intervalsOffset + index * 2u + 1u] = upper;
  status[statusOffset + index] = code;`}),...s.length?[h(e,{id:`${n}-input-completeness`,operation:`GPUGeoConformalPredictionIntervals`,variant:`input-completeness`,invocationCount:i,bindings:[...c.map(e=>({name:e,view:o.status[e],type:`u32`,access:`read`})),{name:`intervals`,view:r.output.intervals,type:`f32`,access:`read_write`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],declarations:x,body:`if (${c.map(e=>`${e}[${e}Offset] ${e===`complete`?`==`:`!=`} 0u`).join(` || `)}) {
  intervals[intervalsOffset + index * 2u] = getNaN();
  intervals[intervalsOffset + index * 2u + 1u] = getNaN();
  status[statusOffset + index] = (status[statusOffset + index] & ~3u) | 32u;
}`})]:[]]}},M=64,N=[0,3.5];function P({random:e,world:t}){let n=u(e,t),{calibration:r,test:i}=n,a=new Uint32Array(i.count*M),o=new Float32Array(i.count*M);for(let e=0;e<i.count;e++){let t=i.positions[e*2],n=i.positions[e*2+1];Array.from({length:r.count},(e,i)=>({other:i,distance:Math.hypot(r.positions[i*2]-t,r.positions[i*2+1]-n)})).sort((e,t)=>e.distance-t.distance).slice(0,M).forEach((t,n)=>{a[e*M+n]=t.other,o[e*M+n]=t.distance})}let s=e=>[Math.floor(Math.min(...e)*4)/4,Math.ceil(Math.max(...e)*4)/4],c=E(i.positions),l=Float32Array.from(n.calibration.observations,(e,t)=>Math.abs(e-n.calibration.predictions[t])/n.calibration.scales[t]).sort(),d=c.nearest(n.mapWidth*.5,t.height*.5);return{...n,sortedScores:l,nearestRows:a,nearestDistances:o,index:c,restRow:d,focus:{row:-1,key:``},predictionRange:s(i.predictions),valueRange:s(i.observations)}}function F(e,t){return Math.exp(-.5*(e/t)**2)}function I(e,t,n){let{panel:r,valueRange:i,predictionRange:a}=e,o=Math.min(Math.max(n,i[0]),i[1]);return[r.x0+(t-a[0])/(a[1]-a[0])*(r.x1-r.x0),r.y0+(o-i[0])/(i[1]-i[0])*(r.y1-r.y0)]}function L(e,t,n){return I(e,e.test.predictions[t],n)}var R=w({parameters:k,caption:`Localized conformal intervals of a Helene rainfall forecast; hover a station to see its weighted neighbours.`,createInputs:P,build(e,t){let{calibration:n,test:i}=t,a=e.allocate(`parameters`,`float32`,4),o=e.allocate(`offsets`,`uint32`,i.count+1),s=e.allocate(`indices`,`uint32`,i.count*M),c=e.allocate(`weights`,`float32`,i.count*M),l=e.allocate(`intervals`,`float32`,i.count*2);return e.graph.add(new j({calibration:{observations:e.upload(`calibration-observations`,`float32`,n.observations).view,predictions:e.upload(`calibration-predictions`,`float32`,n.predictions).view,scales:e.upload(`calibration-scales`,`float32`,n.scales).view},query:{predictions:e.upload(`test-predictions`,`float32`,i.predictions).view,scales:e.upload(`test-scales`,`float32`,i.scales).view},neighbors:{offsets:o.view,indices:s.view,weights:c.view},parameters:a.view,output:{intervals:l.view,status:e.allocate(`status`,`uint32`,i.count).view}})),{outputs:{intervals:l,calibrationPositions:e.upload(`calibration-positions`,`float32x2`,n.positions),testPositions:e.upload(`test-positions`,`float32x2`,i.positions),focusPositions:e.allocate(`focus-positions`,`float32x2`,M),focusWeights:e.allocate(`focus-weights`,`float32`,M)},update:e=>{let n=e.neighborCount,l=Uint32Array.from({length:i.count+1},(e,t)=>t*n),u=new Uint32Array(i.count*M),d=new Float32Array(i.count*M);for(let r=0;r<i.count;r++)for(let i=0;i<n;i++)u[r*n+i]=t.nearestRows[r*M+i],d[r*n+i]=F(t.nearestDistances[r*M+i],e.bandwidth);o.write(l),s.write(u),c.write(d),a.write(r({miscoverage:e.miscoverage}))}}},async afterRun({inputs:e,outputs:t,upload:n}){let{test:r}=e,i=await t.intervals.buffer.readAsync(),a=new Float32Array(i.buffer,i.byteOffset,r.count*2).slice(),s=[],c=[],l=new Uint32Array(r.count);for(let t=0;t<r.count;t++){let n=a[t*2],i=a[t*2+1];c.push(...I(e,r.predictions[t],r.observations[t])),Number.isNaN(n)||Number.isNaN(i)||(l[t]=+(r.observations[t]<n||r.observations[t]>i),Number.isFinite(n)&&Number.isFinite(i)&&s.push(...L(e,t,n),...L(e,t,i)))}return{widths:n(`widths`,`float32`,o(a,r.count)),bars:n(`bars`,`float32x4`,Float32Array.from(s.length>0?s:[0,0,0,0])),barCount:s.length/4,observed:n(`observed`,`float32x2`,Float32Array.from(c)),missed:n(`missed`,`uint32`,l)}},interaction:{kind:`probe`,hint:`hover a station`,rest:({inputs:e,toUnit:t})=>t([e.test.positions[e.restRow*2],e.test.positions[e.restRow*2+1]]),resolve(e,{inputs:t,outputs:r,values:i,build:a,peek:o}){let s=T(t.index,e.x,e.y,t.focus.row);if(s<0)return{};let{test:c,calibration:l}=t,u=i.neighborCount,d=c.positions[s*2],f=c.positions[s*2+1],p=`${s}|${u}|${i.bandwidth}|${a}`,m=[{shape:`ring`,at:[d,f],radius:.02}],h=new Float32Array(128),g=new Float32Array(M),_=0;for(let e=0;e<u;e++){let n=t.nearestRows[s*M+e],r=F(t.nearestDistances[s*M+e],i.bandwidth),a=[l.positions[n*2],l.positions[n*2+1]];h.set(a,e*2),g[e]=r,_+=r,r>.02&&m.push({shape:`line`,from:[d,f],to:a})}t.focus.key!==p&&(r.focusPositions.write(h),r.focusWeights.write(g),t.focus.key=p),t.focus.row=s,m.push(O(t.panel));let v=o(r.intervals),y=`station ${s} · k ${u} · weight ${D(_,1)}`;if(v){let e=v[s*2],r=v[s*2+1];if(m.push({shape:`ring`,at:I(t,c.predictions[s],c.observations[s]),radius:.015}),Number.isFinite(e)&&Number.isFinite(r)){let a=t.sortedScores,o=n(a.length,i.miscoverage).upperRank,l=o<=a.length?c.scales[s]*a[o-1]:NaN;y=`±${D((r-e)/2,2)} here, ±${D(l,2)} global · station ${s}`,m.push({shape:`line`,from:L(t,s,e),to:L(t,s,r)},{shape:`dot`,at:L(t,s,e)},{shape:`dot`,at:L(t,s,r)})}else y=`unbounded: too few neighbours · k ${u}`}return{focus:s,glyphs:m,readout:y}}},draw:({outputs:e,extra:t,values:n,interaction:r})=>[{layer:`dots`,context:!0,positions:e.calibrationPositions,radius:2.5,alpha:.5},...t?[{layer:`dots`,positions:e.testPositions,values:t.widths,ramp:`sequential`,range:N,radius:5},{layer:`lines`,context:!0,segments:t.bars,count:t.barCount,radius:1},{layer:`dots`,positions:t.observed,values:t.missed,categories:[[.55,.65,.8],[.95,.5,.15]],radius:2.5},...typeof r?.focus==`number`&&r.focus>=0?[{layer:`dots`,positions:e.focusPositions,values:e.focusWeights,count:n.neighborCount,ramp:`sequential`,range:[0,1],radius:5,sizeByValue:!0}]:[]]:[]]});export{R as default};