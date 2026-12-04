import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-scan-DYqXBYCv.js";import{b as n}from"./spatial-context-DmS4L1rK.js";import{n as r}from"./temporal-context-xddVhAJD.js";import{n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{b as o,d as s,s as c,u as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as d,N as f,_ as p,j as m,v as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./gpu-map-matched-edge-volumes-B2-XT-ys.js";import{n as v}from"./network-view-utils-Byx8CXxa.js";import{t as y}from"./counter-random-stream-kernels-8i3rYjhA.js";import{p as b,r as x}from"./wgsl-common-BKrfDSni.js";import{t as S}from"./network-spatial-context-vdXEE2YH.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{_u as T}from"./entry-preview-BpX85BBF.js";var E=`synthetic-road-scene`,D=256,O=128,k=2**20,A=2**-10,j=2**16,M=.25,N=Object.freeze({minimumAxisCount:2,maximumAxisCount:D,maximumStepsPerTrack:O,maximumTraversedEdgeCount:k,minimumSpacing:A,maximumSpacing:j,maximumObservationNoiseFraction:M}),P=Object.freeze({seed:0,scenario:1,roadSpacing:2,timeStepSeconds:3,observationNoiseFraction:4});function F(e){let{seed:t,scenario:n=0,roadSpacing:r=100,timeStepSeconds:i=1,observationNoiseFraction:a=0}=e,o=E;p(o,`seed`,t,0,4294967295),p(o,`scenario`,n,0,4294967295),g(o,`roadSpacing`,r,A,j),g(o,`timeStepSeconds`,i,A,j),g(o,`observationNoiseFraction`,a,0,M);let s=new Uint32Array(5),c=new Float32Array(s.buffer),l=P;return s[l.seed]=t,s[l.scenario]=n,c[l.roadSpacing]=r,c[l.timeStepSeconds]=i,c[l.observationNoiseFraction]=a,s}function I(e,t,n,r,i=E){let{minimumAxisCount:a,maximumAxisCount:o,maximumStepsPerTrack:s,maximumTraversedEdgeCount:c}=N;p(i,`columns`,e,a,o),p(i,`rows`,t,a,o),p(i,`trackIds.length`,n,1,c),p(i,`stepsPerTrack`,r,1,s);let l=n*r;p(i,`trackIds.length * stepsPerTrack`,l,1,c);let u=e-1,d=t-1;return Object.freeze({nodeCount:e*t,edgeCount:2*(u*t+e*d+u*d),trackCount:n,traversedEdgeCount:l,pointCount:2*l})}var L=8,R=new Uint32Array(new Float32Array([M]).buffer)[0],z=`
${y}
const DIAGONAL_DRAW: u32 = 0x524f4100u;
const ORIGIN_DRAW: u32 = 0x524f4101u;
const TURN_DRAW: u32 = 0x524f4102u;
const FIRST_AXIS_NOISE_DRAW: u32 = 0x524f4103u;
const SECOND_AXIS_NOISE_DRAW: u32 = 0x524f4104u;

fn getRoadRandomKey(identity: u32, step: u32, draw: u32) -> CounterRandomKey {
  return CounterRandomKey(
    parameters[parametersOffset + ${P.seed}u],
    parameters[parametersOffset + ${P.scenario}u],
    identity, step, draw
  );
}
`,B=`
${b}
${x}
const MINIMUM_SPACING: f32 = ${l(A)};
const MAXIMUM_SPACING: f32 = ${l(j)};
const MAXIMUM_NOISE_FRACTION_WORD: u32 = ${R}u;

fn getRoadSpacing() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + ${P.roadSpacing}u]);
}

fn getTimeStepSeconds() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + ${P.timeStepSeconds}u]);
}

fn getObservationNoiseWord() -> u32 {
  return parameters[parametersOffset + ${P.observationNoiseFraction}u];
}

fn isRoadSpacingValid(value: f32) -> bool {
  return isFiniteValue(value) && value >= MINIMUM_SPACING && value <= MAXIMUM_SPACING;
}

fn hasValidRoadParameters() -> bool {
  // Inspect the raw encoding so a negative subnormal cannot be flushed to zero during validation.
  let noiseWord = getObservationNoiseWord();
  return isRoadSpacingValid(getRoadSpacing()) && isRoadSpacingValid(getTimeStepSeconds()) &&
    (noiseWord <= MAXIMUM_NOISE_FRACTION_WORD || noiseWord == 0x80000000u);
}
`,V=`
${z}
override COLUMN_COUNT: u32;
override ROW_COUNT: u32;
const MAXIMUM_ROAD_DEGREE: u32 = ${L}u;

struct RoadNeighbors {
  rows: array<u32, MAXIMUM_ROAD_DEGREE>,
  degree: u32
}

fn hasRisingDiagonal(column: u32, row: u32) -> bool {
  let blockRow = row * (COLUMN_COUNT - 1u) + column;
  return (counterRandomUint32(getRoadRandomKey(blockRow, 0u, DIAGONAL_DRAW)) & 1u) != 0u;
}

fn getRoadNeighbors(nodeRow: u32) -> RoadNeighbors {
  let column = nodeRow % COLUMN_COUNT;
  let row = nodeRow / COLUMN_COUNT;
  let hasWest = column > 0u;
  let hasEast = column + 1u < COLUMN_COUNT;
  let hasSouth = row > 0u;
  let hasNorth = row + 1u < ROW_COUNT;
  var result: RoadNeighbors;

  // Emit node rows in ascending order, including the matching end of each diagonal.
  if (hasSouth) {
    if (hasWest && hasRisingDiagonal(column - 1u, row - 1u)) {
      result.rows[result.degree] = nodeRow - COLUMN_COUNT - 1u;
      result.degree += 1u;
    }
    result.rows[result.degree] = nodeRow - COLUMN_COUNT;
    result.degree += 1u;
    if (hasEast && !hasRisingDiagonal(column, row - 1u)) {
      result.rows[result.degree] = nodeRow - COLUMN_COUNT + 1u;
      result.degree += 1u;
    }
  }
  if (hasWest) {
    result.rows[result.degree] = nodeRow - 1u;
    result.degree += 1u;
  }
  if (hasEast) {
    result.rows[result.degree] = nodeRow + 1u;
    result.degree += 1u;
  }
  if (hasNorth) {
    if (hasWest && !hasRisingDiagonal(column - 1u, row)) {
      result.rows[result.degree] = nodeRow + COLUMN_COUNT - 1u;
      result.degree += 1u;
    }
    result.rows[result.degree] = nodeRow + COLUMN_COUNT;
    result.degree += 1u;
    if (hasEast && hasRisingDiagonal(column, row)) {
      result.rows[result.degree] = nodeRow + COLUMN_COUNT + 1u;
      result.degree += 1u;
    }
  }
  return result;
}
`,H=`
  var degree = 0u;
  if (index < NODE_COUNT) {
    degree = getRoadNeighbors(index).degree;
  }
  degrees[degreesOffset + index] = degree;
`,U=`
fn getRoadNodePosition(nodeRow: u32, spacing: f32) -> vec2<f32> {
  return vec2<f32>(f32(nodeRow % COLUMN_COUNT), f32(nodeRow / COLUMN_COUNT)) * spacing;
}
`,W=`
${V}
${B}
${S(void 0)}
${U}
`,G=`
  var adjacent = getRoadNeighbors(index);
  let firstEdge = offsets[offsetsOffset + index];
  let spacing = getRoadSpacing();
  let valid = hasValidRoadParameters();
  var position = vec2<f32>(getNaN());
  if (valid) {
    position = getRoadNodePosition(index, spacing);
  }
  nodePositions[nodePositionsOffset + 2u * index] = position.x;
  nodePositions[nodePositionsOffset + 2u * index + 1u] = position.y;
  for (var slot = 0u; slot < MAXIMUM_ROAD_DEGREE; slot += 1u) {
    if (slot >= adjacent.degree) { break; }
    let neighbor = adjacent.rows[slot];
    let edgeRow = firstEdge + slot;
    neighbors[neighborsOffset + edgeRow] = neighbor;
    var weight = getNaN();
    if (valid) {
      weight = networkDistance(position, getRoadNodePosition(neighbor, spacing));
    }
    weights[weightsOffset + edgeRow] = weight;
  }
`,K=`
${z}
override TRACK_COUNT: u32;
override NODE_COUNT: u32;
override STEPS_PER_TRACK: u32;
const MAXIMUM_ROAD_DEGREE: u32 = ${L}u;
const MISSING_NODE: u32 = 0xffffffffu;
`,q=`
  let trackId = trackIds[trackIdsOffset + index];
  let origin = counterRandomUint32(getRoadRandomKey(trackId, 0u, ORIGIN_DRAW)) % NODE_COUNT;
  let firstTraversal = index * STEPS_PER_TRACK;
  var currentNode = origin;
  var previousNode = MISSING_NODE;
  for (var step = 0u; step < STEPS_PER_TRACK; step += 1u) {
    let firstEdge = offsets[offsetsOffset + currentNode];
    let lastEdge = offsets[offsetsOffset + currentNode + 1u];
    let choiceCount = lastEdge - firstEdge - select(0u, 1u, previousNode != MISSING_NODE);
    let word = counterRandomUint32(getRoadRandomKey(trackId, step, TURN_DRAW));
    var edgeRow = firstEdge + word % choiceCount;
    if (previousNode != MISSING_NODE) {
      // The reverse arc exists. Skip its slot if it is at or before the chosen rank.
      for (var slot = 0u; slot < MAXIMUM_ROAD_DEGREE; slot += 1u) {
        let candidateEdge = firstEdge + slot;
        if (candidateEdge > edgeRow) { break; }
        if (neighbors[neighborsOffset + candidateEdge] == previousNode) {
          edgeRow += 1u;
          break;
        }
      }
    }
    edgeRows[edgeRowsOffset + firstTraversal + step] = edgeRow;
    previousNode = currentNode;
    currentNode = neighbors[neighborsOffset + edgeRow];
  }
  odPairs[odPairsOffset + 2u * index] = origin;
  odPairs[odPairsOffset + 2u * index + 1u] = currentNode;
  counts[countsOffset + index] = STEPS_PER_TRACK;
  trackOffsets[trackOffsetsOffset + index] = 2u * firstTraversal;
  if (index == 0u) {
    trackOffsets[trackOffsetsOffset + TRACK_COUNT] = 2u * TRACK_COUNT * STEPS_PER_TRACK;
  }
`,ee=`
${z}
${B}
${S(void 0)}
override COLUMN_COUNT: u32;
override STEPS_PER_TRACK: u32;
${U}
`,te=`
  var cleanPosition = vec2<f32>(getNaN());
  var observedPosition = cleanPosition;
  var time = getNaN();
  if (hasValidRoadParameters()) {
    let traversalRow = index / 2u;
    let track = traversalRow / STEPS_PER_TRACK;
    let step = traversalRow % STEPS_PER_TRACK;
    let fix = index % 2u;
    let fixWithinTrack = step * 2u + fix;
    var start = odPairs[odPairsOffset + 2u * track];
    if (step != 0u) {
      let previousEdge = edgeRows[edgeRowsOffset + traversalRow - 1u];
      start = neighbors[neighborsOffset + previousEdge];
    }
    let edgeRow = edgeRows[edgeRowsOffset + traversalRow];
    let end = neighbors[neighborsOffset + edgeRow];
    let fraction = select(0.25, 0.75, fix == 1u);
    let spacing = getRoadSpacing();
    cleanPosition = networkInterpolate(
      getRoadNodePosition(start, spacing), getRoadNodePosition(end, spacing), fraction
    );
    observedPosition = cleanPosition;
    let noiseAmplitude = spacing * bitcast<f32>(getObservationNoiseWord());
    if (noiseAmplitude > 0.0) {
      let trackId = trackIds[trackIdsOffset + track];
      let noiseFractions = vec2<f32>(
        counterRandomUniform(getRoadRandomKey(trackId, fixWithinTrack, FIRST_AXIS_NOISE_DRAW)),
        counterRandomUniform(getRoadRandomKey(trackId, fixWithinTrack, SECOND_AXIS_NOISE_DRAW))
      );
      observedPosition += noiseAmplitude * (2.0 * noiseFractions - vec2<f32>(1.0));
    }
    time = f32(fixWithinTrack) * getTimeStepSeconds();
  }
  cleanPositions[cleanPositionsOffset + 2u * index] = cleanPosition.x;
  cleanPositions[cleanPositionsOffset + 2u * index + 1u] = cleanPosition.y;
  positions[positionsOffset + 2u * index] = observedPosition.x;
  positions[positionsOffset + 2u * index + 1u] = observedPosition.y;
  timestamps[timestampsOffset + index] = time;
`,J=`GPUSyntheticRoadScene`,ne=[`complete`],re=15,Y=8,ie=class{static limits=N;id;shape;spatialContext;temporalContext;output;estimatedCommandNodeCount=re;columns;rows;stepsPerTrack;trackIds;parameters;boundViews;constructor(t){let o=i(t,[`id`,`columns`,`rows`,`stepsPerTrack`,`trackIds`,`parameters`,`spatialContext`,`output`]),s=o.id??`synthetic-road-scene`;this.id=s,this.columns=o.columns,this.rows=o.rows,this.stepsPerTrack=o.stepsPerTrack,this.trackIds=o.trackIds,this.parameters=o.parameters,this.spatialContext=n(s,o.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),this.temporalContext=Object.freeze(r(s,{unit:`second`,epoch:0n,encoding:`float32-relative`,axis:Object.freeze({kind:`irregular`})}));let c={id:s,contributor:J};m(this.trackIds,[`uint32`],c,`trackIds`);let l=I(this.columns,this.rows,this.trackIds.length,this.stepsPerTrack,s);this.shape=l,h(s,this.estimatedCommandNodeCount),e(s,typeof o.output==`object`&&o.output!==null,`output must provide all scene destinations`);let u=i(o.output,[`topology`,`positions`,`cleanPositions`,`timestamps`,`trackOffsets`,`odPairs`,`demand`,`traversedEdges`,`edgeVolumes`,`status`]);e(s,typeof u.topology==`object`&&u.topology!==null,`output.topology must provide CSR views`),e(s,typeof u.traversedEdges==`object`&&u.traversedEdges!==null,`output.traversedEdges must provide edges and counts`),e(s,typeof u.status==`object`&&u.status!==null,`output.status must provide the one-row complete view`);let d=Object.freeze({...u,topology:i(u.topology,[`offsets`,`neighbors`,`weights`,`nodePositions`]),demand:u.demand&&i(u.demand,[`originNodes`,`origins`,`destinations`,`flows`]),traversedEdges:i(u.traversedEdges,[`edges`,`counts`]),status:a(c,u.status,ne)});this.output=d;let{nodeCount:p,edgeCount:g,trackCount:_,traversedEdgeCount:y,pointCount:b}=l,x=[[`parameters`,this.parameters,`uint32`,5],[`output.topology.offsets`,d.topology.offsets,`uint32`,p+1],[`output.topology.neighbors`,d.topology.neighbors,`uint32`,g],[`output.topology.weights`,d.topology.weights,`float32`,g],[`output.topology.nodePositions`,d.topology.nodePositions,`float32x2`,p],[`output.positions`,d.positions,`float32x2`,b],[`output.cleanPositions`,d.cleanPositions,`float32x2`,b],[`output.timestamps`,d.timestamps,`float32`,b],[`output.trackOffsets`,d.trackOffsets,`uint32`,_+1],[`output.odPairs`,d.odPairs,`uint32x2`,_],...d.demand?[[`output.demand.originNodes`,d.demand.originNodes,`uint32`,p],[`output.demand.origins`,d.demand.origins,`uint32`,_],[`output.demand.destinations`,d.demand.destinations,`uint32`,_],[`output.demand.flows`,d.demand.flows,`float32`,_]]:[],[`output.traversedEdges.edges`,d.traversedEdges.edges,`uint32`,y],[`output.traversedEdges.counts`,d.traversedEdges.counts,`uint32`,_],[`output.edgeVolumes`,d.edgeVolumes,`uint32`,g],[`output.status.complete`,d.status.complete,`uint32`,1]],S={trackIds:this.trackIds},C=new Map([[v(this.trackIds),`trackIds`]]);for(let[t,n,r,i]of x){m(n,[r],c,t),f(c,t,n,i);let a=v(n),o=C.get(a);e(s,o===void 0,`${t} must use storage distinct from ${o}`),C.set(a,t),S[t]=n}this.boundViews=Object.freeze(S)}getCommandNodes(n){let{id:r,output:i,parameters:a,trackIds:l,stepsPerTrack:f,shape:p}=this,{nodeCount:m,edgeCount:h,trackCount:g,pointCount:v}=p,{topology:y,traversedEdges:b,demand:x}=i,{offsets:S,neighbors:C,weights:w,nodePositions:T}=y,E=n.device.limits.maxStorageBuffersPerShaderStage;e(r,E>=Y,`device.limits.maxStorageBuffersPerShaderStage must be at least ${Y}; received ${E}`),u(n,r,this.boundViews),d(n.device,r,`node degree scratch`,(m+1)*Uint32Array.BYTES_PER_ELEMENT,`reduce columns or rows`);let D=o(n,`${r}-internal-degrees`,`uint32`,m+1),O=o(n,`${r}-internal-volume-loss`,`uint32`,1),k=new t({id:`${r}-internal-scan`,input:D,output:S,mode:`exclusive`}),A=new _({id:`${r}-internal-volumes`,trackCount:g,traversedEdgeCapacity:f,edgeCount:h,traversedEdges:{...b,completeness:`known-complete`},output:{edgeVolumes:i.edgeVolumes,status:{candidateOverflow:O}}}),j=(e,t,i,a,o,s)=>c(n,{id:`${r}-${e}`,operation:J,variant:e,invocationCount:t,declarations:i,body:a,bindings:o,constants:s}),M=(e,t)=>s(e,t),N=(e,t)=>s(e,t,`read_write`),P={COLUMN_COUNT:this.columns,ROW_COUNT:this.rows};return[j(`degrees`,m+1,V+`
override NODE_COUNT: u32;
`,H,[M(`parameters`,a),N(`degrees`,D)],{...P,NODE_COUNT:m}),...k.getCommandNodes(n),j(`edges`,m,W,G,[M(`parameters`,a),M(`offsets`,S),N(`neighbors`,C),N(`weights`,w),N(`nodePositions`,T)],P),j(`walks`,g,K,q,[M(`parameters`,a),M(`trackIds`,l),M(`offsets`,S),M(`neighbors`,C),N(`edgeRows`,b.edges),N(`counts`,b.counts),N(`odPairs`,i.odPairs),N(`trackOffsets`,i.trackOffsets)],{TRACK_COUNT:g,NODE_COUNT:m,STEPS_PER_TRACK:f}),j(`observations`,v,ee,te,[M(`parameters`,a),M(`trackIds`,l),M(`neighbors`,C),M(`edgeRows`,b.edges),M(`odPairs`,i.odPairs),N(`positions`,i.positions),N(`cleanPositions`,i.cleanPositions),N(`timestamps`,i.timestamps)],{COLUMN_COUNT:this.columns,STEPS_PER_TRACK:f}),...x?[j(`assignment-origin-nodes`,m,``,`originNodes[originNodesOffset + index] = index;`,[N(`originNodes`,x.originNodes)]),j(`assignment-demand`,g,``,`origins[originsOffset + index] = odPairs[odPairsOffset + 2u * index];
destinations[destinationsOffset + index] = odPairs[odPairsOffset + 2u * index + 1u];
flows[flowsOffset + index] = 1.0;`,[M(`odPairs`,i.odPairs),N(`origins`,x.origins),N(`destinations`,x.destinations),N(`flows`,x.flows)])]:[],...A.getCommandNodes(n),j(`complete`,1,B,`complete[completeOffset] = u32(
          hasValidRoadParameters() && isFiniteValue(timestamps[timestampsOffset]) &&
          volumeLoss[volumeLossOffset] == 0u
        );`,[M(`parameters`,a),M(`timestamps`,i.timestamps),M(`volumeLoss`,O),N(`complete`,i.status.complete)])]}},X=9,Z=7,Q=23,$=8.3,ae=C({parameters:T,caption:`Seeded streets, clean and noisy fixes, and the first demand row’s endpoints.`,createInputs({world:e,seed:t}){let n=8*$,r=6*$,i=.82*Math.min(e.width/n,e.height/r);return{seed:t,trackIds:Uint32Array.of(4294967295,7,7,12345),scale:i,left:(e.width-i*n)/2,bottom:(e.height-i*r)/2}},build(e,{seed:t,trackIds:n}){let{nodeCount:r,edgeCount:i,pointCount:a,traversedEdgeCount:o}=I(X,Z,n.length,Q),s=e.allocate(`settings`,`uint32`,5),c=e.allocate(`offsets`,`uint32`,r+1),l=e.allocate(`neighbors`,`uint32`,i),u=e.allocate(`nodes`,`float32x2`,r),d=e.allocate(`positions`,`float32x2`,a),f=e.allocate(`clean-positions`,`float32x2`,a),p=e.allocate(`demand-origins`,`uint32`,n.length),m=e.allocate(`demand-destinations`,`uint32`,n.length);return e.graph.add(new ie({columns:X,rows:Z,stepsPerTrack:Q,trackIds:e.upload(`track-ids`,`uint32`,n).view,parameters:s.view,output:{topology:{offsets:c.view,neighbors:l.view,weights:e.allocate(`weights`,`float32`,i).view,nodePositions:u.view},positions:d.view,cleanPositions:f.view,timestamps:e.allocate(`timestamps`,`float32`,a).view,trackOffsets:e.allocate(`track-offsets`,`uint32`,n.length+1).view,odPairs:e.allocate(`od-pairs`,`uint32x2`,n.length).view,demand:{originNodes:e.allocate(`origin-nodes`,`uint32`,r).view,origins:p.view,destinations:m.view,flows:e.allocate(`demand-flows`,`float32`,n.length).view},traversedEdges:{edges:e.allocate(`traversed-edges`,`uint32`,o).view,counts:e.allocate(`traversed-counts`,`uint32`,n.length).view},edgeVolumes:e.allocate(`edge-volumes`,`uint32`,i).view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{offsets:c,neighbors:l,nodes:u,positions:d,cleanPositions:f,origins:p,destinations:m},update:({scenario:e,observationNoiseFraction:n})=>s.write(F({seed:t,scenario:e,roadSpacing:$,timeStepSeconds:.7,observationNoiseFraction:n}))}},async afterRun({inputs:{scale:e,left:t,bottom:n},outputs:r,read:i,upload:a}){let[o,s,c,l,u,d,f]=await Promise.all([i(r.offsets),i(r.neighbors),i(r.nodes),i(r.positions),i(r.cleanPositions),i(r.origins),i(r.destinations)]),p=new Uint32Array(o.buffer,o.byteOffset,o.byteLength/Uint32Array.BYTES_PER_ELEMENT),m=new Uint32Array(s.buffer,s.byteOffset,s.byteLength/Uint32Array.BYTES_PER_ELEMENT),h=[];for(let e=0;e+1<p.length;e++)for(let t=p[e];t<p[e+1];t++){let n=m[t];e<n&&h.push(e,n)}let g=r=>new Float32Array(r.buffer,r.byteOffset,r.byteLength/Float32Array.BYTES_PER_ELEMENT).map((r,i)=>r*e+(i%2?n:t)),_=g(c),v=new Uint32Array(d.buffer,d.byteOffset,1)[0],y=new Uint32Array(f.buffer,f.byteOffset,1)[0];return{terminals:a(`display-terminals`,`float32x2`,Float32Array.of(_[2*v],_[2*v+1],_[2*y],_[2*y+1])),edges:a(`display-edges`,`uint32x2`,Uint32Array.from(h)),nodes:a(`display-nodes`,`float32x2`,_),clean:a(`display-clean`,`float32x2`,g(u)),observed:a(`display-observed`,`float32x2`,g(l))}},interaction:w(T,{kind:`pad`,hint:`change scene and noise`,x:`scenario`,y:`observationNoiseFraction`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`Scenario ${e.scenario} · noise ${Math.round(100*e.observationNoiseFraction)}%`})}),draw:({extra:e,theme:t})=>e?[{layer:`segments`,nodes:e.nodes,edges:e.edges,color:[...t.muted,.65]},{layer:`dots`,positions:e.clean,radius:2.8,color:[...t.categories[0],1]},{layer:`dots`,positions:e.observed,radius:1.9,color:[...t.categories[1],1]},{layer:`dots`,positions:e.terminals,radius:4.2,color:[...t.categories[2],1]}]:[]});export{ae as default};