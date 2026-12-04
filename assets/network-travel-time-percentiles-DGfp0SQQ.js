import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{o as t,s as n,t as r}from"./network-view-utils-Byx8CXxa.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{m as o,s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as c}from"./wgsl-common-BKrfDSni.js";import{N as l,O as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as h,n as g,r as _}from"./gpu-network-time-routing-fISsr6zm.js";import{t as v}from"./network-optimization-bindings-BSRseo5d.js";import{n as y}from"./define-run-CmSjKmXo.js";import{r as b}from"./network-kernels-CKhA4CDm.js";import{d as x,i as S,m as C,n as w,p as T,r as E,v as D}from"./roads-B18-dw0U.js";import{Ep as O}from"./entry-preview-BpX85BBF.js";function k(e,t){let{numerator:n,denominator:r}=A(e),i=n*BigInt(t),a=100n*r;return Number((i+a-1n)/a)}function A(e){let t=/^(\d+)(?:\.(\d+))?(?:e([+-]?\d+))?$/.exec(String(e));if(!t)throw Error(`Percentile ${e} has no decimal representation`);let[,n,r=``,i=`0`]=t,a=BigInt(`${n}${r}`),o=r.length-Number(i);return o>=0?{numerator:a,denominator:10n**BigInt(o)}:{numerator:a*10n**BigInt(-o),denominator:1n}}var j=`
fn getClockSignificand(magnitude: u32) -> u32 {
  return (magnitude & 0x7fffffu) | select(0u, 0x800000u, magnitude >= 0x800000u);
}

// Keep discarded bits as a sticky low bit. The callers reserve three bits below the significand.
fn shiftClockRightWithSticky(value: u32, count: u32) -> u32 {
  if (count == 0u) { return value; }
  if (count >= 32u) { return select(0u, 1u, value != 0u); }
  return (value >> count) | select(0u, 1u, (value & ((1u << count) - 1u)) != 0u);
}

fn packClockWord(signBit: u32, extended: u32, effectiveExponent: u32) -> u32 {
  if (extended == 0u) { return signBit; }
  var magnitude = extended;
  var exponent = effectiveExponent;
  if (magnitude >= 0x8000000u) {
    magnitude = shiftClockRightWithSticky(magnitude, 1u);
    exponent++;
  } else {
    // Cancellation can lower the leading bit. Stop at the subnormal scale.
    let leftShift = min(countLeadingZeros(magnitude) - 5u, exponent - 1u);
    magnitude <<= leftShift;
    exponent -= leftShift;
  }
  var significand = magnitude >> 3u;
  let remainder = magnitude & 7u;
  if (remainder > 4u || (remainder == 4u && (significand & 1u) != 0u)) { significand++; }
  if (significand >= 0x1000000u) {
    significand >>= 1u;
    exponent++;
  }
  if (exponent >= 255u) { return signBit | 0x7f800000u; }
  let encodedExponent = select(exponent, 0u, significand < 0x800000u);
  return signBit | (encodedExponent << 23u) | (significand & 0x7fffffu);
}

fn getScheduledDepartureWord(firstWord: u32, stepWord: u32, departureIndex: u32) -> u32 {
  // The router rejects the negative sentinel. Use it for any nonfinite clock result.
  let invalidDeparture = 0xbf800000u;
  let firstMagnitude = firstWord & 0x7fffffffu;
  let stepMagnitude = stepWord & 0x7fffffffu;
  if (max(firstMagnitude, stepMagnitude) >= 0x7f800000u) { return invalidDeparture; }

  // The index is at most 59, so its exact product with a 24-bit significand fits in u32.
  let stepSign = stepWord & 0x80000000u;
  let product = getClockSignificand(stepMagnitude) * departureIndex;
  var offsetWord = stepSign;
  if (product != 0u) {
    let drop = 8u - min(8u, countLeadingZeros(product));
    var extended = product;
    if (drop > 3u) { extended = shiftClockRightWithSticky(product, drop - 3u); }
    else { extended <<= 3u - drop; }
    offsetWord = packClockWord(stepSign, extended, max(1u, stepMagnitude >> 23u) + drop);
  }
  let offsetMagnitude = offsetWord & 0x7fffffffu;
  if (offsetMagnitude >= 0x7f800000u) { return invalidDeparture; }

  let firstIsLarger = firstMagnitude >= offsetMagnitude;
  let largerWord = select(offsetWord, firstWord, firstIsLarger);
  let larger = max(firstMagnitude, offsetMagnitude);
  let smaller = min(firstMagnitude, offsetMagnitude);
  let exponent = max(1u, larger >> 23u);
  let gap = exponent - max(1u, smaller >> 23u);
  let expanded = getClockSignificand(larger) << 3u;
  let aligned = shiftClockRightWithSticky(getClockSignificand(smaller) << 3u, gap);
  let oppositeSigns = ((firstWord ^ offsetWord) & 0x80000000u) != 0u;
  let sum = select(expanded + aligned, expanded - aligned, oppositeSigns);
  if (sum == 0u && oppositeSigns) { return 0u; }

  let departureWord = packClockWord(largerWord & 0x80000000u, sum, exponent);
  // Classify negative subnormals by bits before any device can flush them to zero.
  if (departureWord > 0x80000000u || departureWord == 0x7f800000u) { return invalidDeparture; }
  return departureWord;
}
`,M=`GPUNetworkTravelTimePercentiles`,N=8,P=64,F=2,I=4,L=class{id;props;estimatedCommandNodeCount;constructor(t){let r=R(t);this.id=r.id??`network-travel-time-percentiles`,this.props=r,n(this.id,r.output);let{id:i}=this;g(i,r),this.estimatedCommandNodeCount=2+r.departureCount,p(i,2+2*r.departureCount),d(i,`departureCount`,r.departureCount,1,60),d(i,`percentiles rows`,r.percentiles.length,1,16),d(i,`vertexCount`,r.vertexCount),e(i,r.percentiles.every((e,t)=>Number.isFinite(e)&&e>0&&e<=100&&(t===0||e>=r.percentiles[t-1])),`percentiles must be ascending numbers in (0, 100]`),f(r.window,[`float32`],`${i} window`),f(r.initialState,[`uint32`],`${i} initialState`),f(r.output.travelTimes,[`float32`],`${i} output.travelTimes`),l(i,`window`,r.window,F),l(i,`initialState`,r.initialState,1),l(i,`output.travelTimes`,r.output.travelTimes,r.vertexCount*r.percentiles.length),r.output.reachedCounts&&(f(r.output.reachedCounts,[`uint32`],`${i} output.reachedCounts`),l(i,`output.reachedCounts`,r.output.reachedCounts,r.vertexCount)),r.output.status&&(f(r.output.status,[`uint32`],`${i} output.status`),l(i,`output.status`,r.output.status,2*r.departureCount)),m(i,Object.values(r.output),[r.stateVertices,r.transitions,r.costs,r.initialState,r.window])}getCommandNodes(e){let{id:n,props:a}=this,{output:l,departureCount:d}=a,f=`${n}-routing-0`;t(n,e,[a.stateVertices,a.transitions,a.costs,a.initialState,a.window,...Object.values(l)]),v(e,f,{"view 0":a.stateVertices,"view 1":a.transitions,"view 2":a.costs}),v(e,n,{window:a.window,initialState:a.initialState,...l});let{maxStorageBuffersPerShaderStage:p,maxBufferSize:m}=e.device.limits;if(p<N)throw Error(`GPUNetworkTimeRouting: kernel ${f} binds ${N} storage buffers, more than the device limit of ${p}`);o(e,{id:f,operation:`GPUNetworkTimeRouting`,invocationCount:P,workgroupSize:P,bindings:[]});let g=Math.max(d,2);o(e,{id:`${n}-window`,operation:M,invocationCount:g,bindings:[]}),o(e,{id:`${n}-percentiles`,operation:M,invocationCount:a.vertexCount,bindings:[]});let _=a.stateVertices.length,y=r(_),b={departures:d*64*4,arrivals:d*y*4,predecessors:_*4,summaries:d*64*4,endpoints:8};t(n,e,[],b);for(let[e,t]of Object.entries(b))u(n,`${e} byteLength`,t,m,`maxBufferSize`);let x=i(e,`${n}-departures`,`float32`,d*64),S=i(e,`${n}-arrivals`,`float32`,d*y),C=i(e,`${n}-predecessors`,`uint32`,_),w=i(e,`${n}-summaries`,`uint32`,d*64),T=i(e,`${n}-endpoints`,`uint32`,2),E=(t,n,r)=>e.createDataView(t.buffer,{format:t.format,length:r,byteOffset:t.byteOffset+n*t.byteStride,byteStride:t.byteStride,rowByteLength:t.rowByteLength}),D=a.schedule?`u32`:`f32`,O=a.schedule?`getScheduledDepartureWord(window[windowOffset], window[windowOffset + 1u], index)`:`window[windowOffset] + f32(index) * window[windowOffset + 1u]`,A=[s(e,{id:`${n}-window`,operation:M,variant:`departure-window`,invocationCount:g,bindings:[{name:`window`,view:a.window,type:D,access:`read`},{name:`initialState`,view:a.initialState,type:`u32`,access:`read`},{name:`departures`,view:x,type:D,access:`read_write`},{name:`endpoints`,view:T,type:`u32`,access:`read_write`}],declarations:a.schedule?j:void 0,body:`if (index < ${d}u) { departures[departuresOffset + index * 64u] = ${O}; }
if (index == 0u) { endpoints[endpointsOffset] = initialState[initialStateOffset]; endpoints[endpointsOffset + 1u] = 0u; }`})];for(let t=0;t<d;t++){let r=`${n}-routing-${t}`,i=E(x,t*64,1),o=E(S,t*y,_),s=E(w,t*64,I);A.push(h(e,r,{...a,endpoints:T,departure:i},C,o,s,!1))}let F=a.percentiles.length,L=a.percentiles.map(e=>k(e,d)),R=a.schedule?`best = max(0.0, best - departures[departuresOffset + departure * 64u]); `:``;return A.push(s(e,{id:`${n}-percentiles`,operation:M,variant:`nearest-rank`,invocationCount:a.vertexCount,bindings:[{name:`stateVertices`,view:a.stateVertices,type:`u32`,access:`read`},{name:`arrivals`,view:S,type:`f32`,access:`read`},{name:`departures`,view:x,type:`f32`,access:`read`},{name:`summaries`,view:w,type:`u32`,access:`read`},{name:`travelTimes`,view:l.travelTimes,type:`f32`,access:`read_write`},...l.reachedCounts?[{name:`reachedCounts`,view:l.reachedCounts,type:`u32`,access:`read_write`}]:[],...l.status?[{name:`status`,view:l.status,type:`u32`,access:`read_write`}]:[]],declarations:`${c}
const RANKS = array<u32, ${F}>(${L.map(e=>`${e}u`).join(`,`)});`,body:`var infinityBits = 0x7f800000u; let infinity = bitcast<f32>(infinityBits);
var values: array<f32, ${d}>;
var reached = 0u;
${l.status?``:`var complete = true;`}
for (var departure = 0u; departure < ${d}u; departure++) {
  var best = infinity;
  ${l.status?``:`complete = complete && summaries[summariesOffset + departure * 64u] != 0u && summaries[summariesOffset + departure * 64u + 1u] != 0u;`}
  if ((summaries[summariesOffset + departure * 64u] & 1u) != 0u) {
    for (var state = 0u; state < ${_}u; state++) {
      if (stateVertices[stateVerticesOffset + state] == index) {
        let arrival = arrivals[arrivalsOffset + departure * ${y}u + state];
        best = min(best, arrival);
      }
    }
  }
  if (isFiniteValue(best)) { ${R}reached++; }
  var slot = departure;
  while (slot > 0u && values[slot - 1u] > best) { values[slot] = values[slot - 1u]; slot--; }
  values[slot] = best;
}
${l.status?``:`if (!complete) {
  for (var column = 0u; column < ${F}u; column++) { travelTimes[travelTimesOffset + index * ${F}u + column] = bitcast<f32>(0x7fc00000u | (index & 0u)); }
  ${l.reachedCounts?`reachedCounts[reachedCountsOffset + index] = 0u;`:``}
  return;
}`}
for (var column = 0u; column < ${F}u; column++) { travelTimes[travelTimesOffset + index * ${F}u + column] = values[RANKS[column] - 1u]; }
${l.reachedCounts?`reachedCounts[reachedCountsOffset + index] = reached;`:``}
${l.status?`if (index == 0u) { for (var departure = 0u; departure < ${d}u; departure++) { status[statusOffset + 2u * departure] = summaries[summariesOffset + departure * 64u]; status[statusOffset + 2u * departure + 1u] = summaries[summariesOffset + departure * 64u + 1u]; } }`:``}`})),A}};function R(e){let t=a(e,[`id`,`stateVertices`,`transitions`,`costs`,`initialState`,`window`,`vertexCount`,`departureCount`,`percentiles`,`costModel`,`schedule`,`maximumRelaxations`,`samplesPerTransition`,`waitingPolicy`,`output`]);return Object.freeze({...t,schedule:t.schedule===void 0?void 0:_(t.id??`network-travel-time-percentiles`,t.schedule),percentiles:Object.freeze(Array.from(t.percentiles)),output:a(t.output,[`travelTimes`,`reachedCounts`,`status`])})}var z=[5,50,80,95],B=[`p5`,`p50`,`p80`,`p95`,`p95 - p50`],V=6,H=[.04,.06,.3,.3],U=e=>`${(e*V).toFixed(1)} min`;function W({random:e,world:t}){let n=E(S(e,t,8),0),r=new Uint32Array(n.slotCount*2);for(let e=0;e<n.slotCount;e++)r[e*2]=n.slotSources[e],r[e*2+1]=n.neighbors[e];let i=n.findNearestNode(t.width*.22,.5);return{network:n,world:t,transitions:r,nodeIndex:w(n),defaultOrigin:i,destination:n.findNearestNode(t.width*.8,.2),origin:i,costs:new Float32Array(n.slotCount*2)}}var G=y({parameters:O,caption:`Travel time from one intersection over a window of departures, as a percentile. Street lengths and a congestion model that builds with the clock stand in for travel times on a 128-intersection San Francisco TIGER/Line extract.`,createInputs:W,build(e,t,n){let{network:r}=t,i=r.nodeCount,a=e.allocate(`initial-state`,`uint32`,1),o=e.allocate(`window`,`float32`,2),s=e.allocate(`costs`,`float32x2`,r.slotCount),c=e.allocate(`travel-times`,`float32`,i*z.length),l=e.allocate(`reached-counts`,`uint32`,i);e.graph.add(new L({stateVertices:e.upload(`state-vertices`,`uint32`,Uint32Array.from({length:i},(e,t)=>t)).view,transitions:e.upload(`transitions`,`uint32x2`,t.transitions).view,costModel:`affine-duration`,costs:s.view,vertexCount:i,initialState:a.view,departureCount:n.departureCount,percentiles:z,window:o.view,output:{travelTimes:c.view,reachedCounts:l.view}}));let u=e.allocate(`selection`,`uint32`,1),d=e.allocate(`origin-marker`,`float32x2`,1);for(let e=0;e<r.slotCount;e++){let n=r.slotSources[e],i=r.neighbors[e],a=(r.nodes[n*2]+r.nodes[i*2])/2,o=(r.nodes[n*2+1]+r.nodes[i*2+1])/2,s=.1+3*Math.exp(-((Math.hypot(a-t.world.width/2,o-.5)/.3)**2));t.costs[e*2]=r.lengths[e],t.costs[e*2+1]=r.lengths[e]*s}return s.write(t.costs),{outputs:{...D(e,r),travelTimes:c,reachedCounts:l,column:b(e,{id:`percentile`,table:c,stride:z.length,vertexCount:i,selection:u}),originMarker:d,destinationMarker:e.upload(`destination-marker`,`float32x2`,r.nodes.slice(t.destination*2,t.destination*2+2))},update:e=>{a.write(Uint32Array.of(t.origin)),o.write(Float32Array.of(e.firstDeparture,e.step)),u.write(Uint32Array.of(e.percentile)),d.write(r.nodes.slice(t.origin*2,t.origin*2+2))}}},rebuildOn:[`departureCount`],async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.travelTimes.buffer.readAsync(),i=new Float32Array(r.buffer.slice(r.byteOffset,r.byteOffset+r.byteLength)),a=e.destination*z.length,o=Float32Array.from(z,(e,t)=>Number.isFinite(i[a+t])?i[a+t]:0);return{bars:n(`bars`,`float32`,o),limit:Math.max(...o,.05)*1.15}},interaction:{kind:`place`,hint:`move the origin`,rest:({inputs:e,toUnit:t})=>t([e.network.nodes[e.defaultOrigin*2],e.network.nodes[e.defaultOrigin*2+1]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=t.nodeIndex.nearest(e.x,e.y),o=a!==t.origin;t.origin=a;let s=i(n.travelTimes),c=z.length,l=t.world,u=`${B[r.percentile]} drawn`;if(s){let[e,n,i,a]=[0,1,2,3].map(e=>s[t.destination*c+e]);u=`to marked destination: p5 ${U(e)} · p50 ${U(n)} · p95 ${U(a)} (p80 ${U(i)}) · ${B[r.percentile]} drawn`}let d=r.firstDeparture+(r.departureCount-1)*r.step,f=(H[2]-H[0])*l.width/z.length,p=Math.min(r.percentile,z.length-1),m=H[0]*l.width+(p+.5)*f;return{rerun:o,spotlight:null,glyphs:[{shape:`crosshair`,at:[t.network.nodes[a*2],t.network.nodes[a*2+1]],size:9},{shape:`box`,minimum:[H[0]*l.width,H[1]],maximum:[H[2]*l.width,H[3]]},{shape:`line`,from:[m,H[1]],to:[m,H[3]],dashed:!0}],readout:`${u} · departures ${U(r.firstDeparture)} to ${U(d)}`}}},draw:({outputs:e,theme:t,values:n,extra:r})=>[T(e),C(e,e.column,{radius:2.4,range:n.percentile===4?`auto`:[0,4]}),...x(e.originMarker,t,{colorIndex:4}),...x(e.destinationMarker,t,{colorIndex:2}),{layer:`chart`,kind:`bars`,values:r.bars,range:[0,r.limit],rectangle:H,color:[...t.categories[0],.95]}]});export{G as default};