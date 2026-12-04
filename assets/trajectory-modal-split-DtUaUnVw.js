import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,f as r,i,l as a,n as o,r as s,t as c,u as l}from"./movement-_Ltf_jN0.js";import{C as u,D as d,N as f,_ as p,j as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as g,n as _}from"./construction-snapshot-DoJVhTks.js";import{i as v,n as y,r as b}from"./trajectory-binding-validation-wnXxmVgH.js";import{a as x,b as S,h as C}from"./spatial-context-DmS4L1rK.js";import{p as w,r as T}from"./wgsl-common-BKrfDSni.js";import{s as E,u as D}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as O,f as k,p as A}from"./trajectory-metrics-kernels-BoQp61qN.js";import{a as j,o as M}from"./trajectory-common-pdQAJP1C.js";import{t as N}from"./geodesic-wgsl-BfTTZBab.js";import{a as P}from"./movement-common-CynR-2Ys.js";import{n as F}from"./define-run-CmSjKmXo.js";import{l as I,s as L,u as R}from"./pointer-overlay-BrluZLp7.js";import{r as z}from"./units-Boef4ppn.js";import{f as B}from"./entry-preview-BpX85BBF.js";var V=`
// Round every nonnegative path-sum addition to nearest-even using integer guard/round/sticky
// bits. Metal cannot reassociate this into a different reduction or keep an intermediate sum.
fn modalAddLength(first:f32,second:f32)->f32 {
  let firstBits=bitcast<u32>(first); let secondBits=bitcast<u32>(second);
  let larger=max(firstBits,secondBits); let smaller=min(firstBits,secondBits);
  if(smaller==0u || larger>=0x7f800000u){return bitcast<f32>(larger);}
  let largerBiased=larger>>23u; let smallerBiased=smaller>>23u;
  var exponent=max(largerBiased,1u);
  let gap=exponent-max(smallerBiased,1u);
  let largerSignificand=(larger&0x7fffffu)|select(0u,0x800000u,largerBiased!=0u);
  let smallerSignificand=(smaller&0x7fffffu)|select(0u,0x800000u,smallerBiased!=0u);
  let expanded=smallerSignificand<<3u;
  var aligned=expanded;
  if(gap>=28u){aligned=1u;} else if(gap>0u){aligned=(expanded>>gap)|select(0u,1u,(expanded&((1u<<gap)-1u))!=0u);}
  var summed=(largerSignificand<<3u)+aligned;
  if(summed>=0x8000000u){summed=(summed>>1u)|(summed&1u);exponent++;}
  var significand=summed>>3u;
  let remainder=summed&7u;
  if(remainder>4u || (remainder==4u && (significand&1u)!=0u)){significand++;}
  if(significand>=0x1000000u){significand=significand>>1u;exponent++;}
  if(exponent>=255u){return bitcast<f32>(exponent<<23u);}
  if(significand<0x800000u){exponent=0u;}
  return bitcast<f32>((exponent<<23u)|(significand&0x7fffffu));
}

fn modalProduct(first: u32, second: u32) -> vec2<u32> {
  let firstHigh=first>>12u; let firstLow=first&4095u;
  let secondHigh=second>>12u; let secondLow=second&4095u;
  let middle=firstHigh*secondLow+firstLow*secondHigh;
  let lower=firstLow*secondLow+((middle&4095u)<<12u);
  let upper=firstHigh*secondHigh+(middle>>12u)+(lower>>24u);
  return vec2<u32>((lower&0xffffffu)|(upper<<24u),upper>>8u);
}
fn modalSignificand(bits:u32)->u32 { return (bits&0x7fffffu)|select(0u,0x800000u,(bits&0x7f800000u)!=0u); }
fn modalExponent(bits:u32)->i32 { let biased=(bits>>23u)&255u; return select(-149,i32(biased)-150,biased!=0u); }
fn modalSpeedBelowBound(length:f32,duration:f32,bound:f32)->bool {
  if(bound<=0.0){return false;}
  let lengthBits=bitcast<u32>(length);
  let durationBits=bitcast<u32>(duration);
  let boundBits=bitcast<u32>(bound);
  let lengthSignificand=modalSignificand(lengthBits);
  if(lengthSignificand==0u){return true;}
  let product=modalProduct(modalSignificand(durationBits),modalSignificand(boundBits));
  let lengthTop=31u-countLeadingZeros(lengthSignificand);
  var productTop=31u-countLeadingZeros(product.x);
  if(product.y!=0u){productTop=63u-countLeadingZeros(product.y);}
  let lengthOrder=modalExponent(lengthBits)+i32(lengthTop);
  let productOrder=modalExponent(durationBits)+modalExponent(boundBits)+i32(productTop);
  if(lengthOrder!=productOrder){return lengthOrder<productOrder;}
  let normalizedLength=lengthSignificand<<(31u-lengthTop);
  var productHigh=0u;
  var productLow=0u;
  if(productTop>=32u){
    let shift=63u-productTop;
    productHigh=(product.y<<shift)|(product.x>>(32u-shift));
    productLow=product.x<<shift;
  } else {productHigh=product.x<<(31u-productTop);}
  return normalizedLength<productHigh || (normalizedLength==productHigh && productLow!=0u);
}`;function H(t,n){p(t,`modeCount`,n.modeCount),e(t,n.unknownModePolicy===void 0||n.unknownModePolicy===`last-bin`||n.unknownModePolicy===`exclude`,`unknownModePolicy must be last-bin or exclude; received ${n.unknownModePolicy}`);let r=n.modeSpeedUpperBoundsFloat32;if(!r)return;e(t,r.length===n.modeCount,`modeSpeedUpperBoundsFloat32 must hold modeCount = ${n.modeCount} values; received ${r.length}`);let i=r.map(Math.fround);return e(t,r.every((e,t)=>Number.isFinite(i[t])||e===1/0&&t===r.length-1),`modeSpeedUpperBoundsFloat32 must contain finite float32 values, with positive Infinity only at the end; received ${r}`),e(t,i.every((e,t)=>t===0||e>i[t-1]),`modeSpeedUpperBoundsFloat32 must be strictly ascending after float32 encoding; received ${r}`),Object.freeze(i)}var U=`GPUModalSplit`,W=Object.freeze({...x,measure:`distance`}),G=class{id;props;spatialContext;constructor(t){let n=_(t,[`id`,`positions`,`timestamps`,`temporalContext`,`trackOffsets`,`spatialContext`,`triplegs`,`modes`,`modeSpeedUpperBoundsFloat32`,`unknownModePolicy`,`modeCount`,`metric`,`output`]),r=_(n.triplegs,[`tracks`,`startRows`,`endRows`,`status`]),i=H(n.id??`modal-split`,n),a={...n,temporalContext:M(n.temporalContext),triplegs:{...r,status:_(r.status,[`count`,`overflow`,`candidateOverflow`])},output:_(n.output,[`modalSplit`,`predictedModes`]),modeSpeedUpperBoundsFloat32:i};this.id=a.id??`modal-split`,this.props=a;let o=this.id;this.spatialContext=S(o,a.spatialContext,W);let{positions:s,timestamps:c,trackOffsets:l,triplegs:u,output:d,modes:g,modeSpeedUpperBoundsFloat32:v,modeCount:y}=a;for(let[t,n]of Object.entries(u.status))n&&(m(n,[`uint32`],`${o} triplegs.status.${t}`),e(o,n.length>=1,`triplegs.status.${t} must contain at least one row`));m(s,[`float32x2`],`${o} positions`),m(c,[`float32`,`uint32x2`],`${o} timestamps`),j(o,c,a.temporalContext),m(l,[`uint32`],`${o} trackOffsets`),f(o,`timestamps`,c,s.length),m(u.tracks,[`uint32`],`${o} triplegs.tracks`),m(u.startRows,[`uint32`],`${o} triplegs.startRows`),m(u.endRows,[`uint32`],`${o} triplegs.endRows`);let x=u.tracks.length;f(o,`triplegs.startRows`,u.startRows,x),f(o,`triplegs.endRows`,u.endRows,x),p(o,`modeCount`,y),e(o,l.length>=1,`trackOffsets must contain at least one terminal row`);let C=l.length-1;m(d.modalSplit,[`float32`],`${o} output.modalSplit`),f(o,`output.modalSplit`,d.modalSplit,C*y),e(o,[`count`,`distance`,`duration`].includes(a.metric),`metric must be 'count', 'distance' or 'duration'`),v||(e(o,!!g,`modes or modeSpeedUpperBoundsFloat32 is required`),m(g,[`uint32`],`${o} modes`),f(o,`modes`,g,x)),d.predictedModes&&(m(d.predictedModes,[`uint32`],`${o} output.predictedModes`),f(o,`output.predictedModes`,d.predictedModes,x)),b(this.id,this.getUsedProps().output),v&&h(o,[d.modalSplit],[d.predictedModes]),h(o,[d.modalSplit,d.predictedModes],[s,c,l,u.tracks,u.startRows,u.endRows,u.status.count,u.status.overflow,u.status.candidateOverflow,v?void 0:g])}getUsedProps(){let{props:e}=this;return{...e,modes:e.modeSpeedUpperBoundsFloat32?void 0:e.modes,output:{...e.output,predictedModes:e.output.predictedModes}}}getCommandNodes(e){let{id:t,props:n}=this,{positions:r,trackOffsets:i,triplegs:a,output:o,modeCount:s,modeSpeedUpperBoundsFloat32:c}=n;d(t,e,[r,n.timestamps,i,a.tracks,a.startRows,a.endRows,a.status.count,a.status.overflow,a.status.candidateOverflow,c?void 0:n.modes,o.modalSplit,o.predictedModes]);let l=a.tracks.length,f=i.length-1;u(e.device,t,`output.modalSplit`,f*s*4,`reduce modeCount or the track count`),y(e,this.id,this.getUsedProps()),v(e,t,{"tripleg track offsets":(f+1)*4});let p=C(this.spatialContext),m=[a.status.overflow,a.status.candidateOverflow].flatMap((e,t)=>e?[{name:`triplegLoss${t}`,view:e,type:`u32`,access:`read`}]:[]),h=m.map(e=>`${e.name}[${e.name}Offset] != 0u`).join(` || `)||`false`,_=k(n),b=g(e,`${t}-tripleg-offsets`,`uint32`,f+1),x=c?o.predictedModes??g(e,`${t}-modes`,`uint32`,l):n.modes,S=[P(e,{id:`${t}-offsets`,operation:U,tracks:a.tracks,count:a.status.count,offsets:b,capacity:l,trackCount:f})],j=`${V}\n${p===void 0?``:N}
fn position(row: u32) -> vec2<f32> { return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]); }
fn stepDistance(row: u32) -> f32 {
  return ${p===void 0?`length(position(row) - position(row - 1u))`:`geodesicHaversineDistance(position(row - 1u), position(row), ${D(p)})`};
}
fn triplegLength(start: u32, end: u32) -> f32 {
  var summed = 0.0;
  for (var row = start + 1u; row < end; row++) { summed = modalAddLength(summed, stepDistance(row)); }
  return summed;
}`;if(c){let i=c.map(e=>Number.isFinite(e)?D(e):`3.402823466e+38`).join(`, `);S.push(E(e,{id:`${t}-predict`,operation:U,variant:_,invocationCount:l,bindings:[{name:`positions`,view:r,type:`f32`,access:`read`},...O(n),{name:`starts`,view:a.startRows,type:`u32`,access:`read`},{name:`ends`,view:a.endRows,type:`u32`,access:`read`},{name:`total`,view:a.status.count,type:`u32`,access:`read`},{name:`modes`,view:x,type:`u32`,access:`read_write`}],declarations:`${j}\n${A(_)}\n${w}\nconst SPEED_BREAKS = array<f32, ${s}>(${i});\nconst MISSING_MODE: u32 = 0xffffffffu;`,body:`var mode = 0u;
  if (index < min(total[totalOffset], ${l}u)) {
    let start = starts[startsOffset + index];
    let end = ends[endsOffset + index];
    let duration = timeDifferenceRows(end - 1u, start);
    // No speed (no time passed, or a non-finite length): no class.
    mode = MISSING_MODE;
    if (duration > 0.0 && isFiniteValue(duration)) {
      let pathLength = triplegLength(start, end);
      if (isFiniteValue(pathLength)) {
        // The last class has no upper bound: a speed at or above every break stays in it.
        mode = ${s-1}u;
        for (var candidate = 0u; candidate < ${s}u; candidate++) {
          if (modalSpeedBelowBound(pathLength, duration, SPEED_BREAKS[candidate])) { mode = candidate; break; }
        }
      }
    }
  }
  modes[modesOffset + index] = mode;`}))}return!c&&o.predictedModes&&S.push(E(e,{id:`${t}-no-predictions`,operation:U,invocationCount:l,bindings:[{name:`predicted`,view:o.predictedModes,type:`u32`,access:`read_write`}],body:`predicted[predictedOffset + index] = 0xffffffffu;`})),S.push(E(e,{id:`${t}-aggregate`,operation:U,variant:`${n.metric}-${_}`,invocationCount:f,bindings:[{name:`positions`,view:r,type:`f32`,access:`read`},...O(n),{name:`starts`,view:a.startRows,type:`u32`,access:`read`},{name:`ends`,view:a.endRows,type:`u32`,access:`read`},{name:`modes`,view:x,type:`u32`,access:`read`},{name:`offsets`,view:b,type:`u32`,access:`read`},{name:`modalSplit`,view:o.modalSplit,type:`f32`,access:`read_write`}],declarations:`${j}\n${A(_)}`,body:`for (var mode = 0u; mode < ${s}u; mode++) {
    modalSplit[modalSplitOffset + index * ${s}u + mode] = 0.0;
  }
  for (var row = offsets[offsetsOffset + index]; row < offsets[offsetsOffset + index + 1u]; row++) {
    // The missing key 0xffffffff is in no class; any other out-of-range mode counts as the last.
    if (modes[modesOffset + row] == 0xffffffffu${n.unknownModePolicy===`exclude`?` || modes[modesOffset + row] >= ${s}u`:``}) { continue; }
    let mode = min(modes[modesOffset + row], ${s-1}u);
    let start = starts[startsOffset + row];
    let end = ends[endsOffset + row];
    let value = ${n.metric===`count`?`1.0`:n.metric===`distance`?`triplegLength(start, end)`:`timeDifferenceRows(end - 1u, start)`};
    modalSplit[modalSplitOffset + index * ${s}u + mode] += value;
  }`})),m.length&&S.push(E(e,{id:`${t}-suppress-incomplete`,operation:U,invocationCount:Math.max(o.modalSplit.length,c?x.length:0),bindings:[...m,{name:`modalSplit`,view:o.modalSplit,type:`f32`,access:`read_write`},...c?[{name:`modes`,view:x,type:`u32`,access:`read_write`}]:[]],declarations:T,body:`if (${h}) {
    if (index < ${o.modalSplit.length}u) { modalSplit[modalSplitOffset + index] = getNaN(); }
    ${c?`if (index < ${x.length}u) { modes[modesOffset + index] = 0xffffffffu; }`:``}
  }`})),S}},K=8,q=3,J=[`count`,`distance`,`duration`],Y={distanceThreshold:.006,timeThreshold:12,maximumGap:0},X=.4,Z=4294967295;function Q(e){return Float32Array.from(e,(e,t)=>t%2==1?X+e*.6:e)}var $=F({parameters:B,caption:`Eight Bay vessel tracks. Triplegs are colored by the mode their average speed falls in; bars (slow, medium, fast) add up the metric per track. Distances and speeds are approximate: the frame stretches x and y differently.`,createInputs:({world:e})=>{let t=s(e,K),n=Q(t.positions);return{...t,displayPositions:n,displaySegments:i(n,t.trackOffsets)}},build(e,t,i){let a=l(e,t),s=o(e,t,a),u=c(e,t,a,s),d=e.allocate(`modal-split`,`float32`,t.trackCount*q),f=e.allocate(`predicted-modes`,`uint32`,512);return e.graph.add(new G({positions:a.positions.view,timestamps:a.timestamps.view,trackOffsets:a.trackOffsets.view,triplegs:{tracks:u.triplegTracks.view,startRows:u.triplegStartRows.view,endRows:u.triplegEndRows.view,status:{count:u.triplegCount.view,overflow:u.triplegOverflow.view,candidateOverflow:u.triplegCandidateOverflow.view}},modeSpeedUpperBoundsFloat32:[i.slowBreak,Math.max(i.fastBreak,i.slowBreak+.001),1/0],modeCount:q,metric:J[i.metric],output:{modalSplit:d.view,predictedModes:f.view}})),{outputs:{segments:e.upload(`display-segments`,`float32x4`,t.displaySegments),positions:e.upload(`display-positions`,`float32x2`,t.displayPositions),triplegCount:u.triplegCount,triplegOverflow:u.triplegOverflow,triplegCandidateOverflow:u.triplegCandidateOverflow,triplegStartRows:u.triplegStartRows,triplegEndRows:u.triplegEndRows,modalSplit:d,predictedModes:f},update:()=>{n(s,Y),u.parameters.write(r({maximumGap:0,activityMinimumDuration:40}))}}},rebuildOn:[`slowBreak`,`fastBreak`,`metric`],buildCache:6,async afterRun({inputs:e,outputs:n,upload:r}){let[i,o,s,c,l,u,d]=await Promise.all([a(n.triplegCount),a(n.triplegStartRows),a(n.triplegEndRows),a(n.predictedModes),t(n.modalSplit),a(n.triplegOverflow),a(n.triplegCandidateOverflow)]),f=!!(u[0]||d[0]),p=new Uint32Array(e.rowCount).fill(Z),m=[];for(let e=0;!f&&e<Math.min(i[0],o.length);e++)for(let t=o[e];t<s[e];t++)p[t]=c[e],t+1<s[e]&&m.push(t,t+1);let h=Array.from({length:q},(t,n)=>r(`mode-${n}`,`float32`,Float32Array.from({length:e.trackCount},(e,t)=>l[t*q+n])));return{incomplete:f,labels:r(`mode-labels`,`uint32`,p),edges:r(`tripleg-edges`,`uint32x2`,Uint32Array.from(m.length?m:[0,0])),columns:h,maximum:Math.max(1e-6,...Array.from(l).filter(Number.isFinite))}},interaction:{kind:`pad`,hint:`slow break across, fast break up`,rest:()=>[I(L(B,`slowBreak`),.012),1-I(L(B,`fastBreak`),.03)],resolve(e,{inputs:t,values:n,outputs:r,peek:i}){let a=R(L(B,`slowBreak`),e.unitX),o=R(L(B,`fastBreak`),1-e.unitY);return{settle:{slowBreak:a,fastBreak:o},readout:i(r.triplegOverflow)?.[0]||i(r.triplegCandidateOverflow)?.[0]?`Incomplete tripleg table; modal split unavailable`:`modeSpeedUpperBoundsFloat32 [${z(a,t.metersPerUnit)}, ${z(o,t.metersPerUnit)}] · ${J[n.metric]}`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>[{layer:`lines`,context:!0,segments:t.segments,count:e.segmentCount},...n&&!n.incomplete?[{layer:`segments`,nodes:t.positions,edges:n.edges,values:n.labels,radius:3.5},...n.columns.map((e,t)=>({layer:`chart`,kind:`bars`,values:e,range:[0,n.maximum],rectangle:[.04+t*.32,.05,.3+t*.32,.3],color:[...r.categories[t],1]}))]:[]]});export{$ as default};