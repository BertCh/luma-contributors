import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{M as n,N as r,O as i,_ as a,j as o,v as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as l,s as u}from"./network-view-utils-Byx8CXxa.js";import{a as d,c as f,h as p,i as m,r as h,u as g}from"./stop-tour-kernels-WjIvO00k.js";import{b as _,s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as y}from"./define-run-CmSjKmXo.js";import{B as b,V as x}from"./pointer-overlay-BrluZLp7.js";import{i as S}from"./text-fVlFSh6m.js";import{pu as C}from"./entry-preview-BpX85BBF.js";var w=Object.freeze({Success:0,MatrixIncomplete:1,InvalidMatrixAxes:2,InvalidTours:3,CapacityExceeded:4,UnreachableTour:5}),T=`GPUVehicleRelocation`,E=[`complete`,`code`],D=10;function O(e,t){let n=e-1,r=n+t,i=[n*r];for(;i[i.length-1]>1;)i.push(Math.ceil(i[i.length-1]/16));let a=D+t,o=a+n,s=o+n;return{customerCount:n,gapCount:r,levels:i,recordCount:i.reduce((e,t)=>e+t,0),sourceVehicleWord:a,sourceDemandWord:o,gapVehicleWord:s,seedWordCount:s+r,estimatedCommandNodeCount:i.length+5}}var k=`
const CODE_WORD: u32 = 0u;
const SEED_COST_WORD: u32 = 1u;
const SEED_LOAD_WORD: u32 = ${D}u;
const DELTA_SIGN: u32 = 0x80000000u;
const SUCCESS: u32 = ${w.Success}u;
const MATRIX_INCOMPLETE: u32 = ${w.MatrixIncomplete}u;
const INVALID_MATRIX_AXES: u32 = ${w.InvalidMatrixAxes}u;
const INVALID_TOURS: u32 = ${w.InvalidTours}u;
const CAPACITY_EXCEEDED: u32 = ${w.CapacityExceeded}u;
const UNREACHABLE_TOUR: u32 = ${w.UnreachableTour}u;
`,A=`
  if (seedData[seedDataOffset + CODE_WORD] != SUCCESS) { return; }
  if (routeOffsets[routeOffsetsOffset] != 0u ||
      routeOffsets[routeOffsetsOffset + VEHICLE_COUNT] != CUSTOMER_COUNT) {
    seedData[seedDataOffset + CODE_WORD] = INVALID_TOURS;
    return;
  }
  var seen: array<u32, 2>;
  var total: TourSum;
  // contract-allow: validates at most 16 vehicle intervals.
  for (var vehicle = 0u; vehicle < VEHICLE_COUNT; vehicle++) {
    let first = routeOffsets[routeOffsetsOffset + vehicle];
    let end = routeOffsets[routeOffsetsOffset + vehicle + 1u];
    if (first > end || end > CUSTOMER_COUNT) {
      seedData[seedDataOffset + CODE_WORD] = INVALID_TOURS;
      return;
    }
    let capacity = vehicleCapacities[vehicleCapacitiesOffset + vehicle];
    var load = 0u;
    var previous = 0u;
    // contract-allow: at most 63 customers in any tour.
    for (var position = first; position < end; position++) {
      let customer = customerRows[customerRowsOffset + position];
      if (customer == 0u || customer >= STOP_COUNT) {
        seedData[seedDataOffset + CODE_WORD] = INVALID_TOURS;
        return;
      }
      let word = customer / 32u;
      let mask = 1u << (customer % 32u);
      if ((seen[word] & mask) != 0u) {
        seedData[seedDataOffset + CODE_WORD] = INVALID_TOURS;
        return;
      }
      seen[word] |= mask;
      let demand = customerDemands[customerDemandsOffset + customer - 1u];
      if (demand > capacity - load) {
        seedData[seedDataOffset + CODE_WORD] = CAPACITY_EXCEEDED;
        return;
      }
      load += demand;
      let leg = getArcBits(previous, customer);
      if (leg == INFINITY_BITS) {
        seedData[seedDataOffset + CODE_WORD] = UNREACHABLE_TOUR;
        return;
      }
      addArcCost(&total, leg);
      previous = customer;
      seedData[seedDataOffset + SOURCE_VEHICLE_WORD + position] = vehicle;
      seedData[seedDataOffset + SOURCE_DEMAND_WORD + position] = demand;
      seedData[seedDataOffset + GAP_VEHICLE_WORD + position + vehicle] = vehicle;
    }
    if (first < end) {
      let leg = getArcBits(previous, 0u);
      if (leg == INFINITY_BITS) {
        seedData[seedDataOffset + CODE_WORD] = UNREACHABLE_TOUR;
        return;
      }
      addArcCost(&total, leg);
    }
    seedData[seedDataOffset + GAP_VEHICLE_WORD + end + vehicle] = vehicle;
    seedData[seedDataOffset + SEED_LOAD_WORD + vehicle] = load;
  }
  // contract-allow: writes the nine fixed words of the seed cost.
  for (var word = 0u; word < SUM_WORDS; word++) {
    seedData[seedDataOffset + SEED_COST_WORD + word] = total[word];
  }
`,j=`
${p}
// A finite arc occupies at most 277 bits. Even 79 arcs fit below the sign bit in nine words.
fn getRelocationFloatBits(value: TourSum) -> u32 {
  var magnitude = value;
  let sign = magnitude[SUM_WORDS - 1u] & DELTA_SIGN;
  if (sign != 0u) {
    var carry = 1u;
    // contract-allow: negates a signed fixed nine-word delta.
    for (var word = 0u; word < SUM_WORDS; word++) {
      let total = ~magnitude[word] + carry;
      magnitude[word] = total;
      carry = u32(carry != 0u && total == 0u);
    }
  }
  return sign | roundExactRouteCostMagnitude(&magnitude);
}
`,M=`
struct RelocationMove {
  sourcePosition: u32,
  sourceVehicle: u32,
  destinationVehicle: u32,
  gapPosition: u32,
}

fn decodeRelocation(key: u32) -> RelocationMove {
  let sourcePosition = key / GAP_COUNT;
  let gapSlot = key % GAP_COUNT;
  let sourceVehicle = seedData[seedDataOffset + SOURCE_VEHICLE_WORD + sourcePosition];
  let destinationVehicle = seedData[seedDataOffset + GAP_VEHICLE_WORD + gapSlot];
  return RelocationMove(sourcePosition, sourceVehicle, destinationVehicle, gapSlot - destinationVehicle);
}
`,N=`
fn getRelocationDelta(key: u32) -> TourScore {
  if (seedData[seedDataOffset + CODE_WORD] != SUCCESS) { return missingTourScore(); }
  let decodedRelocation = decodeRelocation(key);
  if (decodedRelocation.sourceVehicle == decodedRelocation.destinationVehicle) { return missingTourScore(); }
  let demand = seedData[seedDataOffset + SOURCE_DEMAND_WORD + decodedRelocation.sourcePosition];
  let load = seedData[seedDataOffset + SEED_LOAD_WORD + decodedRelocation.destinationVehicle];
  if (demand > vehicleCapacities[vehicleCapacitiesOffset + decodedRelocation.destinationVehicle] - load) {
    return missingTourScore();
  }
  let sourceFirst = routeOffsets[routeOffsetsOffset + decodedRelocation.sourceVehicle];
  let sourceEnd = routeOffsets[routeOffsetsOffset + decodedRelocation.sourceVehicle + 1u];
  let destinationFirst = routeOffsets[routeOffsetsOffset + decodedRelocation.destinationVehicle];
  let destinationEnd = routeOffsets[routeOffsetsOffset + decodedRelocation.destinationVehicle + 1u];

  let customer = customerRows[customerRowsOffset + decodedRelocation.sourcePosition];
  var sourcePrevious = 0u;
  var sourceNext = 0u;
  var destinationPrevious = 0u;
  var destinationNext = 0u;
  if (decodedRelocation.sourcePosition > sourceFirst) {
    sourcePrevious = customerRows[customerRowsOffset + decodedRelocation.sourcePosition - 1u];
  }
  if (decodedRelocation.sourcePosition + 1u < sourceEnd) {
    sourceNext = customerRows[customerRowsOffset + decodedRelocation.sourcePosition + 1u];
  }
  if (decodedRelocation.gapPosition > destinationFirst) {
    destinationPrevious = customerRows[customerRowsOffset + decodedRelocation.gapPosition - 1u];
  }
  if (decodedRelocation.gapPosition < destinationEnd) {
    destinationNext = customerRows[customerRowsOffset + decodedRelocation.gapPosition];
  }

  var sourceJoin = 0u;
  if (sourceEnd - sourceFirst > 1u) { sourceJoin = getArcBits(sourcePrevious, sourceNext); }
  let destinationArrival = getArcBits(destinationPrevious, customer);
  let destinationDeparture = getArcBits(customer, destinationNext);
  if (sourceJoin == INFINITY_BITS || destinationArrival == INFINITY_BITS ||
      destinationDeparture == INFINITY_BITS) {
    return missingTourScore();
  }
  var destinationBroken = 0u;
  if (destinationFirst < destinationEnd) {
    destinationBroken = getArcBits(destinationPrevious, destinationNext);
  }

  var delta: TourSum;
  addArcCost(&delta, sourceJoin);
  addArcCost(&delta, destinationArrival);
  addArcCost(&delta, destinationDeparture);
  subtractRelocationArc(&delta, getArcBits(sourcePrevious, customer));
  subtractRelocationArc(&delta, getArcBits(customer, sourceNext));
  subtractRelocationArc(&delta, destinationBroken);
  return TourScore(delta, key);
}

fn subtractRelocationArc(delta: ptr<function, TourSum>, bits: u32) {
  if (bits == 0u) { return; }
  addExactShiftedMagnitude(delta, vec3u(getExactFloat32Significand(bits), 0u, 0u),
    getExactFloat32Shift(bits), true);
}
`,P=`
fn getRelocationCost(key: u32) -> u32 {
  var total: TourSum;
  var carry = 0u;
  // contract-allow: combines the fixed nine-word seed cost and the exact selected delta.
  for (var word = 0u; word < SUM_WORDS; word++) {
    let seedCost = seedData[seedDataOffset + SEED_COST_WORD + word];
    var change = 0u;
    if (key != NONE) {
      change = records[recordsOffset + WINNING_RECORD * SCORE_WORDS + word];
      if (word == SUM_WORDS - 1u) { change ^= DELTA_SIGN; }
    }
    let partial = seedCost + change;
    total[word] = partial + carry;
    carry = u32(partial < seedCost || total[word] < partial);
  }
  return getRelocationFloatBits(total);
}
`;function F(e,t){return{name:e,view:t,type:`u32`,access:`read`}}function I(e,t){return{name:e,view:t,type:`u32`,access:`read_write`}}function L(e,t,n){let{id:r,props:i,vehicleCount:a}=t,{matrix:o,customerRows:s,routeOffsets:c,vehicleCapacities:l,customerDemands:u,output:p}=i,{customerCount:y,gapCount:b,levels:x}=n,S=(t,n)=>_(e,`${r}-internal-${t}`,`uint32`,n),C=S(`seed`,n.seedWordCount),w=S(`records`,n.recordCount*10),E=F(`seedData`,C),D=I(`seedData`,C),O=F(`records`,w),L=I(`records`,w),R=F(`arcCosts`,o.values),z=F(`customerRows`,s),B=F(`routeOffsets`,c),V=F(`vehicleCapacities`,l),H=g(o.rowCount,o.direction===`target-to-start`),U=`
${k}
const CUSTOMER_COUNT: u32 = ${y}u;
const VEHICLE_COUNT: u32 = ${a}u;
const GAP_COUNT: u32 = ${b}u;
const SOURCE_VEHICLE_WORD: u32 = ${n.sourceVehicleWord}u;
const SOURCE_DEMAND_WORD: u32 = ${n.sourceDemandWord}u;
const GAP_VEHICLE_WORD: u32 = ${n.gapVehicleWord}u;
`,W=[],G=(t,n)=>W.push(v(e,{id:`${r}-${t}`,operation:T,variant:t,...n}));G(`validate-matrix`,{bindings:[D,F(`startNodes`,o.startNodes),F(`targetNodes`,o.targetNodes),...o.converged?[F(`matrixConverged`,o.converged)]:[],...o.sourceComplete?[F(`sourceComplete`,o.sourceComplete)]:[]],invocationCount:1,declarations:h+k+`const STOP_COUNT = ${o.rowCount}u;`,body:`
  seedData[seedDataOffset + CODE_WORD] = MATRIX_INCOMPLETE;
  ${o.converged?`if (matrixConverged[matrixConvergedOffset] != 1u) { return; }`:``}
  ${o.sourceComplete?`if (sourceComplete[sourceCompleteOffset] != 1u) { return; }`:``}
  // contract-allow: checks the fixed compact axes of at most 64 stops.
  for (var stop = 0u; stop < STOP_COUNT; stop++) {
    let node = startNodes[startNodesOffset + stop];
    if (node == NONE || node != targetNodes[targetNodesOffset + stop]) {
      seedData[seedDataOffset + CODE_WORD] = INVALID_MATRIX_AXES;
      return;
    }
  }
  seedData[seedDataOffset + CODE_WORD] = SUCCESS;
`}),G(`prepare-tours`,{bindings:[D,R,z,B,V,F(`customerDemands`,u)],invocationCount:1,declarations:f+U+H,body:A}),G(`score-relocations`,{bindings:[E,R,z,B,V,L,I(`candidateDelta`,p.candidateDelta),I(`candidateValidity`,p.candidateValidity)],invocationCount:x[0],declarations:f+m+U+H+M+j+N,body:`
  var score = getRelocationDelta(index);
  let valid = score.key != NONE;
  var rounded = INFINITY_BITS;
  if (valid) { rounded = getRelocationFloatBits(score.sum); }
  candidateDelta[candidateDeltaOffset + index] = rounded;
  candidateValidity[candidateValidityOffset + index] = u32(valid);
  if ((score.sum[SUM_WORDS - 1u] & DELTA_SIGN) == 0u) {
    // Only negative deltas enter selection. Diagnostics above include every feasible candidate.
    score.key = NONE;
  }
  // Flip the sign bit to order two's-complement costs by the shared unsigned comparator.
  score.sum[SUM_WORDS - 1u] ^= DELTA_SIGN;
  storeTourScore(index, score);
`});let K=0;for(let e=1;e<x.length;e++){let t=x[e-1],n=K+t;G(`reduce-relocations-${e}`,{bindings:[L],invocationCount:x[e],declarations:`
${f}
${m}
override INPUT_BASE: u32;
override INPUT_COUNT: u32;
override OUTPUT_BASE: u32;
`,constants:{INPUT_BASE:K,INPUT_COUNT:t,OUTPUT_BASE:n},body:d}),K=n}let q=`
const WINNING_RECORD: u32 = ${K}u;
fn getWinningKey() -> u32 {
  return records[recordsOffset + WINNING_RECORD * SCORE_WORDS + SUM_WORDS];
}
`;return G(`publish-customers`,{bindings:[E,O,z,I(`outCustomers`,p.customerRows)],invocationCount:y,declarations:h+U+M+q,body:`
  outCustomers[outCustomersOffset + index] = NONE;
  if (seedData[seedDataOffset + CODE_WORD] != SUCCESS) { return; }
  let key = getWinningKey();
  var inputPosition = index;
  if (key != NONE) {
    let decodedRelocation = decodeRelocation(key);
    let insertion = decodedRelocation.gapPosition -
      u32(decodedRelocation.sourcePosition < decodedRelocation.gapPosition);
    if (index == insertion) {
      inputPosition = decodedRelocation.sourcePosition;
    } else {
      let remainingPosition = index - u32(index > insertion);
      inputPosition = remainingPosition + u32(remainingPosition >= decodedRelocation.sourcePosition);
    }
  }
  outCustomers[outCustomersOffset + index] = customerRows[customerRowsOffset + inputPosition];
`}),G(`publish-routes`,{bindings:[E,O,B,I(`outOffsets`,p.routeOffsets),I(`outLoads`,p.routeLoads)],invocationCount:a+1,declarations:h+U+M+q,body:`
  var offset = NONE;
  var load = NONE;
  if (seedData[seedDataOffset + CODE_WORD] == SUCCESS) {
    offset = routeOffsets[routeOffsetsOffset + index];
    if (index < VEHICLE_COUNT) { load = seedData[seedDataOffset + SEED_LOAD_WORD + index]; }
    let key = getWinningKey();
    if (key != NONE) {
      let decodedRelocation = decodeRelocation(key);
      offset = offset + u32(decodedRelocation.destinationVehicle < index) -
        u32(decodedRelocation.sourceVehicle < index);
      let demand = seedData[seedDataOffset + SOURCE_DEMAND_WORD + decodedRelocation.sourcePosition];
      if (index == decodedRelocation.destinationVehicle) { load += demand; }
      if (index == decodedRelocation.sourceVehicle) { load -= demand; }
    }
  }
  outOffsets[outOffsetsOffset + index] = offset;
  if (index < VEHICLE_COUNT) { outLoads[outLoadsOffset + index] = load; }
`}),G(`publish-summary`,{bindings:[E,O,I(`outCost`,p.cost),I(`outMove`,p.selectedMove),I(`outValidity`,p.validity),I(`outComplete`,p.status.complete),I(`outCode`,p.status.code)],invocationCount:1,declarations:f+k+q+j+P,body:`
  let code = seedData[seedDataOffset + CODE_WORD];
  let valid = code == SUCCESS;
  var cost = INFINITY_BITS;
  var key = NONE;
  if (valid) {
    key = getWinningKey();
    cost = getRelocationCost(key);
  }
  outCost[outCostOffset] = cost;
  outMove[outMoveOffset] = key;
  outValidity[outValidityOffset] = u32(valid);
  outComplete[outCompleteOffset] = u32(valid);
  outCode[outCodeOffset] = code;
`}),W}function R(r){let i=t(r,[`id`,`matrix`,`customerRows`,`routeOffsets`,`vehicleCapacities`,`customerDemands`,`output`]),a=i.id??`vehicle-relocation`;e(a,i.matrix!=null,`matrix must supply a compact square cost matrix`),e(a,i.output!=null,`output must supply caller-owned destinations`);let o=t(i.matrix,[`values`,`rowCount`,`columnCount`,`startNodes`,`startRows`,`startsPerRow`,`targetNodes`,`direction`,`converged`,`sourceComplete`,`costLimit`]),s=t(i.output,[`customerRows`,`routeOffsets`,`routeLoads`,`cost`,`selectedMove`,`validity`,`candidateDelta`,`candidateValidity`,`status`]);return e(a,s.status!=null,`output.status must supply complete and code`),n(a,s.status,E,e=>`output.status.${String(e)} must be one of complete, code`),Object.freeze({...i,matrix:o,output:Object.freeze({...s,status:t(s.status,E)})})}var z=class{id;props;vehicleCount;estimatedCommandNodeCount;shape;constructor(t){let n=R(t),i=n.id??`vehicle-relocation`,l={id:i,contributor:T},{matrix:d,output:f}=n,p=d.rowCount;a(i,`matrix.rowCount`,p,2,64),e(i,d.columnCount===p,`matrix.columnCount must equal matrix.rowCount`),e(i,d.startsPerRow===1&&d.startRows===void 0,`matrix.startsPerRow must be 1 and matrix.startRows must be omitted`),e(i,d.direction===`start-to-target`||d.direction===`target-to-start`,`matrix.direction must be 'start-to-target' or 'target-to-start'`),e(i,n.vehicleCapacities!=null,`vehicleCapacities must supply a packed uint32 view`);let m=n.vehicleCapacities.length;a(i,`vehicleCapacities.length`,m,1,16);let h=O(p,m),{customerCount:g,levels:_}=h;for(let[t,n,a]of[[`matrix.values`,d.values,p*p],[`matrix.costLimit`,d.costLimit,1],[`output.cost`,f.cost,1],[`output.candidateDelta`,f.candidateDelta,_[0]]])(t!==`matrix.costLimit`||n!==void 0)&&(e(i,n!=null,`${t} must be a packed float32 view of ${a} rows`),o(n,[`float32`],l,t),r(i,t,n,a));for(let[t,a,s,c]of[[`matrix.startNodes`,d.startNodes,p,!1],[`matrix.targetNodes`,d.targetNodes,p,!1],[`matrix.converged`,d.converged,1,!0],[`matrix.sourceComplete`,d.sourceComplete,1,!0],[`customerRows`,n.customerRows,g,!1],[`routeOffsets`,n.routeOffsets,m+1,!1],[`vehicleCapacities`,n.vehicleCapacities,m,!1],[`customerDemands`,n.customerDemands,g,!1],[`output.customerRows`,f.customerRows,g,!1],[`output.routeOffsets`,f.routeOffsets,m+1,!1],[`output.routeLoads`,f.routeLoads,m,!1],[`output.selectedMove`,f.selectedMove,1,!1],[`output.validity`,f.validity,1,!1],[`output.candidateValidity`,f.candidateValidity,_[0],!1],[`output.status.complete`,f.status.complete,1,!1],[`output.status.code`,f.status.code,1,!1]])c&&a===void 0||(e(i,a!=null,`${t} must be a packed uint32 view of ${s} rows`),o(a,[`uint32`],l,t),r(i,t,a,s));let{candidateDelta:v,candidateValidity:y,customerRows:b,routeOffsets:x,routeLoads:S,...C}=f;u(i,f,[{outputs:{candidateDelta:v,candidateValidity:y}},{outputs:{customerRows:b}},{outputs:{routeOffsets:x,routeLoads:S}},{outputs:C}]),c(i,{"output.candidateDelta":v,"output.candidateValidity":y,"output.customerRows":b,"output.routeOffsets":x,"output.routeLoads":S,"output.cost":f.cost,"output.selectedMove":f.selectedMove,"output.validity":f.validity,"output.status.complete":f.status.complete,"output.status.code":f.status.code},{"matrix.values":d.values,"matrix.startNodes":d.startNodes,"matrix.targetNodes":d.targetNodes,"matrix.converged":d.converged,"matrix.sourceComplete":d.sourceComplete,"matrix.costLimit":d.costLimit,customerRows:n.customerRows,routeOffsets:n.routeOffsets,vehicleCapacities:n.vehicleCapacities,customerDemands:n.customerDemands}),s(i,h.estimatedCommandNodeCount),this.id=i,this.props=n,this.vehicleCount=m,this.shape=h,this.estimatedCommandNodeCount=h.estimatedCommandNodeCount}getCommandNodes(e){i(this.id,`candidate scoring storage bindings`,8,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let{matrix:t,output:n,customerRows:r,routeOffsets:a,vehicleCapacities:o,customerDemands:s}=this.props;return l(this.id,e,[t.values,t.startNodes,t.targetNodes,t.converged,t.sourceComplete,t.costLimit,r,a,o,s,n.candidateDelta,n.candidateValidity,n.customerRows,n.routeOffsets,n.routeLoads,n.cost,n.selectedMove,n.validity,...Object.values(n.status)],{"relocation seed":this.shape.seedWordCount*4,"relocation candidates":this.shape.recordCount*10*4}),L(e,this,this.shape)}},B=[`1`,`2`,`3`,`4`],V=[`A0`,`A1`,`A2`,`A3`,`B0`,`B1`],H=B.length*V.length,U=[.16,.18,.94,.74];function W(e){return[U[0]*e,U[1],U[2]*e,U[3]]}var G=y({parameters:C,caption:`Change capacity for vehicle B or demand at stop 3. Probe a gap to see its cost change.`,createInputs:()=>({costs:Float32Array.of(1/0,4,3,6,5,3,0,1,9,9,4,3,0,8,7,5,8,9,0,1,7,8,8,2,0)}),build(e,{costs:t}){let n=B.length,r=n+1,i=e.upload(`stops`,`uint32`,Uint32Array.of(0,1,2,3,4)),a=e.allocate(`capacities`,`uint32`,2),o=e.allocate(`demands`,`uint32`,n),s=e.allocate(`candidate-delta`,`float32`,H),c=e.allocate(`candidate-validity`,`uint32`,H),l=e.allocate(`selected-move`,`uint32`,1);return e.graph.add(new z({matrix:{values:e.upload(`matrix-costs`,`float32`,t).view,startNodes:i.view,targetNodes:i.view,rowCount:r,columnCount:r,startsPerRow:1,direction:`start-to-target`},customerRows:e.upload(`seed-customers`,`uint32`,Uint32Array.of(1,2,3,4)).view,routeOffsets:e.upload(`seed-offsets`,`uint32`,Uint32Array.of(0,3,4)).view,vehicleCapacities:a.view,customerDemands:o.view,output:{customerRows:e.allocate(`result-customers`,`uint32`,n).view,routeOffsets:e.allocate(`result-offsets`,`uint32`,3).view,routeLoads:e.allocate(`result-loads`,`uint32`,2).view,cost:e.allocate(`result-cost`,`float32`,1).view,validity:e.allocate(`result-validity`,`uint32`,1).view,selectedMove:l.view,candidateDelta:s.view,candidateValidity:c.view,status:{complete:e.allocate(`complete`,`uint32`,1).view,code:e.allocate(`code`,`uint32`,1).view}}})),{outputs:{candidateDelta:s,candidateValidity:c,selectedMove:l,grid:e.allocate(`candidate-grid`,`uint32`,H)},update:e=>{a.write(Uint32Array.of(4,e.vehicleCapacities)),o.write(Uint32Array.of(1,1,e.customerDemands,2))}}},async afterRun({outputs:e,read:t}){let[n,r,i]=await Promise.all([t(e.selectedMove),t(e.candidateValidity),t(e.candidateDelta)]);return{winner:new Uint32Array(n.buffer,n.byteOffset,1)[0],validity:new Uint32Array(r.buffer,r.byteOffset,H),deltas:new Float32Array(i.buffer,i.byteOffset,H)}},draw:({outputs:e,extra:t,extraIsCurrent:n,theme:r,world:i})=>{let a={columns:V.length,rows:B.length,panel:U};return[{layer:`raster`,...a,context:!0,values:e.grid,categories:[r.muted]},{layer:`raster`,...a,values:e.candidateDelta,ramp:`diverging`,range:[-10,10]},{layer:`raster`,...a,values:e.grid,highlight:{id:n?t?.winner:void 0,color:[...r.ink,.45]}},{layer:`text`,...S({rectangle:W(i.width),rows:B,columns:V,rowTitle:`Stop`,columnTitle:`Insertion gap`})}]},interaction:{kind:`probe`,hint:`probe a move`,rest:[.875,.61],resolveAfterRun:!0,resolve(e,{extra:t,world:n}){let r=W(n.width),i=V.length,a=B.length,{column:o,row:s,index:c}=b(i,a,r,e.x,e.y),[l,u]=x(i,a,r,o,s),d=(r[2]-r[0])/i/2,f=(r[3]-r[1])/a/2,p=`Stop ${B[s]} → ${V[o]}`,m=t?.validity[c]===1?`Δ ${t.deltas[c]}${t.winner===c?` · selected`:``}`:`infeasible`;return{spotlight:null,glyphs:[{shape:`box`,minimum:[l-d,u-f],maximum:[l+d,u+f]}],readout:t?`${p} · ${m}`:p}}}});export{G as default};