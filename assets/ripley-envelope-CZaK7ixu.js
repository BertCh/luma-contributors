import{n as e,t}from"./gpu-ripley-PnxvKgww.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{n as a,t as o}from"./philox-random-CF1QEW4n.js";import{s,t as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as l,_ as u,j as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,c as m,l as h,t as g,u as _}from"./pair-statistics-grid-CQCoViRy.js";import{n as v}from"./study-window-BV5H7ru0.js";import{n as y}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as b}from"./exact-geometry-wgsl-CRlROAfp.js";import{a as x,n as S,o as C,t as w}from"./study-window-wgsl-b-lhXA3-.js";import{n as T}from"./define-run-CmSjKmXo.js";import{a as E,c as D,d as O,f as k,i as A,l as j,o as M,s as N,t as P,u as F}from"./distance-probe-BWvFM22x.js";import{c as I,v as L}from"./helpers-Drz5mMx0.js";import{Xm as R}from"./entry-preview-BpX85BBF.js";var z=`GPURipleyEnvelope`,B=256,V={k:0,l:1,"l-minus-r":2},H=class{id;props;spatialContext;studyWindow;rank;statistic;constructor(e){let t=r(e,[`id`,`spatialContext`,`studyWindow`,`positions`,`parameters`,`gridSize`,`radiusCount`,`simulationCount`,`maximumAttempts`,`rank`,`statistic`,`mask`,`observedK`,`output`]),n=Object.freeze({...t,gridSize:Object.freeze([t.gridSize[0],t.gridSize[1]]),output:r(t.output,[`lower`,`upper`,`globalLower`,`globalUpper`,`theoretical`,`statistics`,`unplacedCount`])});this.id=n.id??`ripley-envelope`,this.props=n;let a=this.id;this.spatialContext=i(a,n.spatialContext),this.studyWindow=v(a,n.studyWindow,this.spatialContext),h(a,{...n,parameterLength:8});let{radiusCount:o,simulationCount:s,output:c}=n;u(a,`radiusCount`,o,1,B);let l=n.maximumAttempts??32;if(!Number.isInteger(l)||l<1||l>256)throw Error(`${a} maximumAttempts must be an integer in [1, 256]`);if(c.unplacedCount&&(d(c.unplacedCount,[`uint32`],`${a} output.unplacedCount`),c.unplacedCount.length<1))throw Error(`${a} output.unplacedCount must hold 1 row`);if(this.rank=n.rank??1,u(a,`rank`,this.rank),u(a,`simulationCount`,s,2*this.rank,199),this.statistic=n.statistic??`l-minus-r`,!Object.prototype.hasOwnProperty.call(V,this.statistic))throw Error(`${a} statistic must be 'k', 'l' or 'l-minus-r'`);let p=[[`observedK`,n.observedK],[`output.lower`,c.lower],[`output.upper`,c.upper],[`output.globalLower`,c.globalLower],[`output.globalUpper`,c.globalUpper],[`output.theoretical`,c.theoretical]];for(let[e,t]of p)if(t&&(d(t,[`float32`],`${a} ${e}`),t.length<o))throw Error(`${a} ${e} must hold radiusCount rows`);if(c.statistics&&(d(c.statistics,[`float32`],`${a} output.statistics`),c.statistics.length<6))throw Error(`${a} output.statistics must hold 6 rows`);if(!c.lower&&!c.upper&&!c.globalLower&&!c.globalUpper&&!c.theoretical&&!c.statistics&&!c.unplacedCount)throw Error(`${a} output needs at least one view`);f(a,[c.lower,c.upper,c.globalLower,c.globalUpper,c.theoretical,c.statistics,c.unplacedCount],[n.positions,n.parameters,n.mask,n.observedK])}getCommandNodes(e){let{id:r,props:i,rank:u,statistic:d}=this,{positions:f,parameters:h,gridSize:v,radiusCount:T,simulationCount:E,output:D}=i;_(r,e.device,f.length),l(r,e,[f,h,i.mask,i.observedK,D.lower,D.upper,D.globalLower,D.globalUpper,D.theoretical,D.statistics,D.unplacedCount]);let O=this.studyWindow===`rectangle`?void 0:this.studyWindow.getViews(e);O&&l(r,e,[O.edges,O.summary,O.slabs.params,O.slabs.slabOffsets,O.slabs.slabEntries,O.sampleCells,O.sampleCellCount,O.packed]);let k=O?m(e,{id:r,operation:z,parameters:h,parameterLength:h.length,window:O}):void 0,A=k?.parameters??h,j=O?C(O):void 0,M=j?`${y}
${b}
${x(j)}`:``,N=f.length,P=[...k?.nodes??[]],F=D.unplacedCount??(O?n(e,`${r}-unplaced-count`,`uint32`,1):void 0);F&&P.push(c(e,{id:`${r}-unplaced-clear`,operation:z,view:F,componentCount:1,type:`u32`,value:`0u`}));let I=n(e,`${r}-count`,`uint32`,1);P.push(c(e,{id:`${r}-count-clear`,operation:z,view:I,type:`u32`,value:`0u`}),s(e,{id:`${r}-count`,operation:z,variant:`count`,bindings:[...O?[S(O)]:[],{name:`positions`,view:f,type:`f32`,access:`read`},{name:`parameters`,view:A,type:`f32`,access:`read`},...i.mask?[{name:`mask`,view:i.mask,type:`u32`,access:`read`}]:[],{name:`count`,view:I,type:`atomic<u32>`,access:`read_write`}],invocationCount:N,declarations:p(v)+M,body:`let lattice = readLattice();
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let included = ${i.mask?`mask[maskOffset + index] != 0u`:`true`};
  if (included && isPointValid(lattice, x, y)${O?` && isInsideStudyWindow(vec2f(x, y))`:``}) {
    atomicAdd(&count[countOffset], 1u);
  }`}));let L=n(e,`${r}-all-k`,`float32`,E*T),R=n(e,`${r}-simulation-index`,`uint32`,1);P.push(c(e,{id:`${r}-simulation-index-clear`,operation:z,view:R,type:`u32`,value:`0u`}));for(let c=0;c<E;c++){let l=n(e,`${r}-sim-${c}-positions`,`float32x2`,N),u=n(e,`${r}-sim-${c}-mask`,`uint32`,N),d=n(e,`${r}-sim-${c}-k`,`float32`,T);P.push(s(e,{id:`${r}-sim-${c}-points`,operation:z,variant:`simulate`,bindings:[...O?[S(O),{name:`unplacedCount`,view:F,type:`atomic<u32>`,access:`read_write`}]:[],{name:`parameters`,view:A,type:`u32`,access:`read`},{name:`count`,view:I,type:`u32`,access:`read`},{name:`simulationIndex`,view:R,type:`u32`,access:`read`},{name:`positions`,view:l,type:`f32`,access:`read_write`},{name:`mask`,view:u,type:`u32`,access:`read_write`}],invocationCount:N,declarations:`${a}${M}
const SEED_SLOT: u32 = 6u;
const PURPOSE: u32 = ${o.ripleyEnvelopeSimulation.id}u;`,body:O?`let cellCount = studyWindow[studyWindowOffset + ${j.layout.sampleCellCount}u];
  let usable = isStudyWindowUsable() && cellCount > 0u;
  let inside = index < count[countOffset] || !usable;
  var point = vec2f(0.0);
  var placed = false;
  if (inside && usable) {
    for (var attempt = 0u; attempt < ${i.maximumAttempts??32}u; attempt++) {
      let words = philox4x32(vec4<u32>(index, simulationIndex[simulationIndexOffset], attempt, 0u),
        vec2<u32>(parameters[parametersOffset + SEED_SLOT], PURPOSE));
      // Integer modulo: bias below cellCount / 2^32 (<= 2^-12), where a 24-bit float draw would
      // give cells unequal shares of up to 1 / 256 at 2^16 cells.
      let selected = words.x % cellCount;
      let cell = studyWindow[studyWindowOffset + ${j.layout.sampleCells}u + selected];
      let placement = getStudyWindowSampleCell(cell);
      point = placement.xy + vec2f(philoxUnitFloat(words.y), philoxUnitFloat(words.z)) * placement.zw;
      placed = (cell & ${w}u) == 0u;
      if (!placed) { placed = isInsideStudyWindow(point); }
      if (placed) { break; }
    }
  }
  if (inside && !placed) { atomicAdd(&unplacedCount[unplacedCountOffset], 1u); }
  positions[positionsOffset + index * 2u] = point.x;
  positions[positionsOffset + index * 2u + 1u] = point.y;
  mask[maskOffset + index] = select(0u, 1u, placed);`:`let inside = index < count[countOffset];
  var x = 0.0;
  var y = 0.0;
  if (inside) {
    let words = philox4x32(
      vec4<u32>(index, simulationIndex[simulationIndexOffset], 0u, 0u),
      vec2<u32>(parameters[parametersOffset + SEED_SLOT], PURPOSE)
    );
    let minimumX = bitcast<f32>(parameters[parametersOffset]);
    let minimumY = bitcast<f32>(parameters[parametersOffset + 1u]);
    let maximumX = bitcast<f32>(parameters[parametersOffset + 2u]);
    let maximumY = bitcast<f32>(parameters[parametersOffset + 3u]);
    x = minimumX + philoxUnitFloat(words.x) * (maximumX - minimumX);
    y = minimumY + philoxUnitFloat(words.y) * (maximumY - minimumY);
  }
  positions[positionsOffset + index * 2u] = x;
  positions[positionsOffset + index * 2u + 1u] = y;
  mask[maskOffset + index] = select(0u, 1u, inside);`}),...new t({id:`${r}-sim-${c}`,positions:l,spatialContext:this.spatialContext,studyWindow:this.studyWindow,parameters:A,gridSize:v,radiusCount:T,mask:u,output:{k:d}}).getCommandNodes(e),s(e,{id:`${r}-sim-${c}-gather`,operation:z,variant:`gather`,bindings:[{name:`simulatedK`,view:d,type:`f32`,access:`read`},{name:`simulationIndex`,view:R,type:`u32`,access:`read_write`},{name:`allK`,view:L,type:`f32`,access:`read_write`}],invocationCount:B,workgroupSize:B,guardIndex:!1,declarations:`const RADIUS_COUNT: u32 = ${T}u;
var<workgroup> sharedSimulationIndex: u32;`,body:`if (localInvocationIndex == 0u) {
    sharedSimulationIndex = simulationIndex[simulationIndexOffset];
  }
  let currentSimulation = workgroupUniformLoad(&sharedSimulationIndex);
  if (index < RADIUS_COUNT) {
    allK[allKOffset + currentSimulation * RADIUS_COUNT + index] = simulatedK[simulatedKOffset + index];
  }
  if (localInvocationIndex == 0u) {
    simulationIndex[simulationIndexOffset] = currentSimulation + 1u;
  }`}))}let H=`${g}
const RADIUS_COUNT: u32 = ${T}u;
const SIMULATION_COUNT: u32 = ${E}u;
const RANK: u32 = ${u}u;
const STATISTIC: u32 = ${V[d]}u;
const PI: f32 = 3.14159265358979;

fn getRadius(radiusIndex: u32) -> f32 {
  return parameters[parametersOffset + 4u] * f32(radiusIndex + 1u) / f32(RADIUS_COUNT);
}

fn getLDeviation(kValue: f32, radius: f32) -> f32 {
  return abs(sqrt(max(kValue, 0.0) / PI) - radius);
}

// Converts K to the reported statistic.
fn fromK(kValue: f32, radius: f32) -> f32 {
  if (STATISTIC == 0u) { return kValue; }
  let lValue = sqrt(max(kValue, 0.0) / PI);
  return select(lValue, lValue - radius, STATISTIC == 2u);
}

// Converts L to the reported statistic.
fn fromL(lValue: f32, radius: f32) -> f32 {
  if (STATISTIC == 0u) { return PI * max(lValue, 0.0) * max(lValue, 0.0); }
  return select(lValue, lValue - radius, STATISTIC == 2u);
}`,U=n(e,`${r}-deviations`,`float32`,E);P.push(s(e,{id:`${r}-deviations`,operation:z,variant:`deviations`,bindings:[{name:`parameters`,view:A,type:`f32`,access:`read`},{name:`allK`,view:L,type:`f32`,access:`read`},{name:`deviations`,view:U,type:`f32`,access:`read_write`}],invocationCount:E,declarations:H,body:`var deviation = 0.0;
  var anyFinite = false;
  for (var radiusIndex = 0u; radiusIndex < RADIUS_COUNT; radiusIndex++) {
    let kValue = allK[allKOffset + index * RADIUS_COUNT + radiusIndex];
    if (isFiniteValue(kValue)) {
      deviation = max(deviation, getLDeviation(kValue, getRadius(radiusIndex)));
      anyFinite = true;
    }
  }
  deviations[deviationsOffset + index] = select(getQuietNaN(index), deviation, anyFinite);`}));let W=D.statistics??n(e,`${r}-summary`,`float32`,6);P.push(s(e,{id:`${r}-summary`,operation:z,variant:`summary`,bindings:[{name:`parameters`,view:A,type:`f32`,access:`read`},{name:`deviations`,view:U,type:`f32`,access:`read`},{name:`count`,view:I,type:`u32`,access:`read`},...i.observedK?[{name:`observedK`,view:i.observedK,type:`f32`,access:`read`}]:[],{name:`summary`,view:W,type:`f32`,access:`read_write`}],invocationCount:1,declarations:H,body:`let nan = getQuietNaN(index);
  let n = count[countOffset];
  var validCount = 0u;
  for (var simulation = 0u; simulation < SIMULATION_COUNT; simulation++) {
    if (isFiniteValue(deviations[deviationsOffset + simulation])) { validCount++; }
  }
  // rank-th largest by (value, index): the total order breaks ties without double counting.
  var critical = nan;
  for (var candidate = 0u; candidate < SIMULATION_COUNT; candidate++) {
    let value = deviations[deviationsOffset + candidate];
    if (!isFiniteValue(value)) { continue; }
    var greater = 0u;
    for (var other = 0u; other < SIMULATION_COUNT; other++) {
      let otherValue = deviations[deviationsOffset + other];
      if (isFiniteValue(otherValue) && (otherValue > value || (otherValue == value && other < candidate))) {
        greater++;
      }
    }
    if (greater == RANK - 1u) { critical = value; }
  }
  var observed = nan;
  var pValue = nan;
  ${i.observedK?`var observedDeviation = 0.0;
  var observedFinite = false;
  for (var radiusIndex = 0u; radiusIndex < RADIUS_COUNT; radiusIndex++) {
    let kValue = observedK[observedKOffset + radiusIndex];
    if (isFiniteValue(kValue)) {
      observedDeviation = max(observedDeviation, getLDeviation(kValue, getRadius(radiusIndex)));
      observedFinite = true;
    }
  }
  if (observedFinite) {
    observed = observedDeviation;
    var atLeast = 0u;
    for (var simulation = 0u; simulation < SIMULATION_COUNT; simulation++) {
      let value = deviations[deviationsOffset + simulation];
      if (isFiniteValue(value) && value >= observedDeviation) { atLeast++; }
    }
    pValue = f32(1u + atLeast) / f32(validCount + 1u);
  }`:``}
  summary[summaryOffset] = f32(n);
  summary[summaryOffset + 1u] = f32(validCount);
  summary[summaryOffset + 2u] = observed;
  summary[summaryOffset + 3u] = select(nan, critical, validCount >= RANK);
  summary[summaryOffset + 4u] = pValue;
  summary[summaryOffset + 5u] = f32(RANK);`})),P.push(s(e,{id:`${r}-probability-validity`,operation:z,variant:`probability-validity`,invocationCount:1,bindings:[{name:`summary`,view:W,type:`f32`,access:`read_write`}],declarations:g,body:`if (summary[summaryOffset + 1u] == 0.0) {
    summary[summaryOffset + 4u] = getQuietNaN(index);
  }`}));let G=[[`lower`,D.lower],[`upper`,D.upper],[`globalLower`,D.globalLower],[`globalUpper`,D.globalUpper],[`theoretical`,D.theoretical]];return G.some(([,e])=>e)&&P.push(s(e,{id:`${r}-envelope`,operation:z,variant:`envelope`,bindings:[{name:`parameters`,view:A,type:`f32`,access:`read`},{name:`allK`,view:L,type:`f32`,access:`read`},{name:`summary`,view:W,type:`f32`,access:`read`},...G.flatMap(([e,t])=>t?[{name:e,view:t,type:`f32`,access:`read_write`}]:[])],invocationCount:T,declarations:H,body:`let nan = getQuietNaN(index);
  let radius = getRadius(index);
  let critical = summary[summaryOffset + 3u];
  ${D.theoretical?`theoretical[theoreticalOffset + index] = fromL(radius, radius);`:``}
  ${D.globalLower?`globalLower[globalLowerOffset + index] = select(nan, fromL(radius - critical, radius), isFiniteValue(critical));`:``}
  ${D.globalUpper?`globalUpper[globalUpperOffset + index] = select(nan, fromL(radius + critical, radius), isFiniteValue(critical));`:``}
  ${D.lower||D.upper?`var validCount = 0u;
  for (var simulation = 0u; simulation < SIMULATION_COUNT; simulation++) {
    if (isFiniteValue(allK[allKOffset + simulation * RADIUS_COUNT + index])) { validCount++; }
  }
  var lowerValue = nan;
  var upperValue = nan;
  if (validCount >= 2u * RANK) {
    for (var candidate = 0u; candidate < SIMULATION_COUNT; candidate++) {
      let value = allK[allKOffset + candidate * RADIUS_COUNT + index];
      if (!isFiniteValue(value)) { continue; }
      // Position of this value in the ascending order of finite values, ties by simulation index.
      var below = 0u;
      for (var other = 0u; other < SIMULATION_COUNT; other++) {
        let otherValue = allK[allKOffset + other * RADIUS_COUNT + index];
        if (isFiniteValue(otherValue) && (otherValue < value || (otherValue == value && other < candidate))) {
          below++;
        }
      }
      if (below == RANK - 1u) { lowerValue = value; }
      if (below == validCount - RANK) { upperValue = value; }
    }
  }
  ${D.lower?`lower[lowerOffset + index] = select(nan, fromK(lowerValue, radius), isFiniteValue(lowerValue));`:``}
  ${D.upper?`upper[upperOffset + index] = select(nan, fromK(upperValue, radius), isFiniteValue(upperValue));`:``}`:``}`})),P}},U=400,W=24,G=P,K=[-.03,.1],q=.2,J=k(U,6),Y=T({parameters:R,caption:`Observed L(r) - r against the band (grey) that random patterns reach; the white rule is zero.`,createInputs:({random:e,world:t})=>({source:I(e,U),windowWidth:t.width*.5,world:t}),build(n,r,i){let a=n.allocate(`positions`,`float32x2`,U),o=n.allocate(`parameters`,`float32`,8),s=n.allocate(`k`,`float32`,W),c=n.allocate(`observed`,`float32`,W);n.graph.add(new t({positions:a.view,parameters:o.view,gridSize:[32,32],radiusCount:W,output:{k:s.view,lMinusR:c.view}}));let l=n.allocate(`lower`,`float32`,W),u=n.allocate(`upper`,`float32`,W);return n.graph.add(new H({positions:a.view,parameters:o.view,gridSize:[32,32],radiusCount:W,simulationCount:i.simulationCount,rank:i.rank,statistic:`l-minus-r`,observedK:s.view,output:{lower:l.view,upper:u.view}})),{outputs:{positions:a,observed:c,lower:l,upper:u,highlight:n.allocate(`highlight`,`float32x2`,300),zero:n.upload(`zero`,`float32x4`,A(G,r.world,K,[0]))},update:t=>{a.write(L(r.source,r.windowWidth,1,t.clustering)),o.write(e({bounds:[0,0,r.windowWidth,1],maximumDistance:q,edgeCorrection:`isotropic`}))}}},rebuildOn:[`simulationCount`,`rank`],interaction:{kind:`reach`,hint:`hover a radius`,rest:[N(.3),.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=j(M(e.unitX),W),o=q*(a+1)/W,s=L(t.source,t.windowWidth,1,r.clustering),{glyphs:c,found:l}=E(s,J,o,n.highlight),u=i(n.observed)?.[a],d=i(n.lower)?.[a],f=i(n.upper)?.[a],p=u!==void 0&&d!==void 0&&f!==void 0,m=p?u>f?` · clustered`:u<d?` · regular`:` · random`:``;return{spotlight:null,focus:l,glyphs:[D(G,t.world,a,W),...c,...u===void 0?[]:[{shape:`dot`,at:[(G[0]+(G[2]-G[0])*(a+.5)/W)*t.world.width,F(G,t.world,K,u)]}]],readout:p?`r ${o.toFixed(2)} · L-r ${u.toFixed(3)} in [${d.toFixed(3)}, ${f.toFixed(3)}]${m}`:`r ${o.toFixed(2)}`}}},draw:({outputs:e,interaction:t,theme:n})=>[{layer:`dots`,context:!0,positions:e.positions,color:[.75,.8,.9,.8],radius:2.2},{layer:`dots`,positions:e.highlight,count:O(t.focus),radius:3.4,color:[1,.75,.2,1]},{layer:`chart`,kind:`bars`,values:e.upper,range:K,rectangle:G,color:[.55,.6,.7,.45]},{layer:`chart`,kind:`bars`,values:e.lower,range:K,rectangle:G,color:[n.background[0],n.background[1],n.background[2],1]},{layer:`lines`,context:!0,segments:e.zero,count:1,color:[1,1,1,.7]},{layer:`chart`,kind:`line`,values:e.observed,range:K,rectangle:G,radius:2.6,color:[.3,.75,1,1]}]});export{Y as default};