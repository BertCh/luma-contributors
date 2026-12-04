import{D as e,N as t,_ as n,j as r,v as i,x as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as o,t as s}from"./pointcloud-grid-index-Q_wrDRH7.js";import{b as c}from"./spatial-context-DmS4L1rK.js";import{n as l}from"./adaptive-time-step-nodes-BeaOD2d_.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as m,i as h,t as g}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{a as _,r as v}from"./gpu-pointcloud-surfaces-B_Gu4s15.js";import{t as y}from"./gpu-reduction-3lRYdrui.js";import{r as b}from"./analysis-validation-error-CvcPbFHS.js";import{d as x,o as S,s as C,t as w,u as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as E,p as D,t as O}from"./wgsl-common-BKrfDSni.js";import{n as k}from"./define-run-CmSjKmXo.js";import{a as A}from"./pointer-overlay-BrluZLp7.js";import{Sh as j}from"./entry-preview-BpX85BBF.js";var M=`gpu-pointcloud-cloth-ground`,ee=`GPUPointCloudClothGround`,N=1431655743,P=2**120,F=2**-100,I=.25,L={gravityStep:0,stiffness:1,convergenceTolerance:2,threshold:3};function R(e={}){let t=M,n=P,{gravityStep:r=.25,stiffness:i=.1875,threshold:o=.5}=e;a(t,`gravityStep`,r,F,n),a(t,`stiffness`,i,0,I);let s=Math.fround(r)/2,{convergenceTolerance:c=Math.min(.001,s)}=e;return a(t,`convergenceTolerance`,c,0,s),a(t,`threshold`,o,0,n),Float32Array.of(r,i,c,o)}var z=`0xffffffffu`,B=T(P),te=T(2**127-2**103),V=`
const PHASE_WORD: u32 = 0u;
const ITERATION_WORD: u32 = 1u;
const ELEVATION_ORIGIN_WORD: u32 = 2u;
const OPAQUE_ZERO_WORD: u32 = 3u;
const INVALID_SETTINGS: u32 = 0u;
const EMPTY_CLOTH: u32 = 1u;
const RUNNING_CLOTH: u32 = 2u;
const CONVERGED_CLOTH: u32 = 3u;

fn getClothElevationOrigin() -> f32 {
  return bitcast<f32>(control[controlOffset + ELEVATION_ORIGIN_WORD]);
}

// XOR with the always-zero control word: the compiler cannot fold it, so fast math cannot
// reassociate a rounded difference into a different grouping of its three operands.
fn pinCloth(value: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ control[controlOffset + OPAQUE_ZERO_WORD]);
}
`,H=D+`
fn gridIsUsable() -> bool {
  let cellSize = gridParameters[gridParametersOffset + 3u];
  return isFiniteValue(gridParameters[gridParametersOffset]) &&
    isFiniteValue(gridParameters[gridParametersOffset + 1u]) &&
    isFiniteValue(cellSize) && cellSize > 0.0;
}
`,U=H+`
fn settingsAreUsable() -> bool {
  let gravityStep = settings[settingsOffset + ${L.gravityStep}u];
  let stiffness = settings[settingsOffset + ${L.stiffness}u];
  let tolerance = settings[settingsOffset + ${L.convergenceTolerance}u];
  let threshold = settings[settingsOffset + ${L.threshold}u];
  return isFiniteValue(gravityStep) &&
    gravityStep >= ${T(F)} &&
    gravityStep <= ${B} &&
    isFiniteValue(stiffness) && stiffness >= 0.0 && stiffness <= ${I} &&
    isFiniteValue(tolerance) && tolerance >= 0.0 && tolerance <= gravityStep * 0.5 &&
    isFiniteValue(threshold) && threshold >= 0.0 && threshold <= ${B};
}
`,W=E+H+`
fn offsetFitsFloat32(value: f32, origin: f32) -> bool {
  if ((value < 0.0) == (origin < 0.0)) { return true; }
  return abs(value) * 0.5 + abs(origin) * 0.5 <= ${te};
}
`;function G(e,t){return`
  pointCells[pointCellsOffset + index] = ${z};
  ${t?`if (readMask(index) == 0u) { return; }`:``}
  let position = readPositions(index);
  if (!gridIsUsable() || !(${s}) ||
      abs(position.z) > ${B}) {
    return;
  }
  // A quotient below the lower face can underflow to negative zero.
  let gridOrigin = vec2f(readGridParameters(0u), readGridParameters(1u));
  if (any(position.xy < gridOrigin)) { return; }
  if (!offsetFitsFloat32(position.x, gridOrigin.x) ||
      !offsetFitsFloat32(position.y, gridOrigin.y)) {
    return;
  }
  ${v({...e,origin:[0,0],cellSize:1},`position`,!0)}
  if (!inside) { return; }
  pointCells[pointCellsOffset + index] = cellIndex;
  atomicMin(&minima[minimaOffset + cellIndex], getOrderedKey(position.z));`}var K=V+U+O;function q(e,t){return`
  let hasSupport = extent[extentOffset] != 0u;
  var phase = select(EMPTY_CLOTH, RUNNING_CLOTH, hasSupport);
  if (!settingsAreUsable() || !gridIsUsable()) { phase = INVALID_SETTINGS; }
  control[controlOffset + PHASE_WORD] = phase;
  control[controlOffset + ITERATION_WORD] = 0u;
  control[controlOffset + ELEVATION_ORIGIN_WORD] = 0u;
  control[controlOffset + OPAQUE_ZERO_WORD] = 0u;
  if (phase == RUNNING_CLOTH) {
    control[controlOffset + ELEVATION_ORIGIN_WORD] = bitcast<u32>(decodeOrderedKey(extent[extentOffset]));
    ${e}
  } else {
    ${t}
  }`}var J=O+`
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
override DECISION_SLOT: u32;
`,ne=`
  let elevation = previousCloth[previousClothOffset + index];
  let column = index % GRID_WIDTH;
  let row = index / GRID_WIDTH;
  var spring = 0.0;
  if (column > 0u) {
    spring += previousCloth[previousClothOffset + index - 1u] - elevation;
  }
  if (column + 1u < GRID_WIDTH) {
    spring += previousCloth[previousClothOffset + index + 1u] - elevation;
  }
  if (row > 0u) {
    spring += previousCloth[previousClothOffset + index - GRID_WIDTH] - elevation;
  }
  if (row + 1u < GRID_HEIGHT) {
    spring += previousCloth[previousClothOffset + index + GRID_WIDTH] - elevation;
  }
  let key = minima[minimaOffset + index];
  let originElevation = decodeOrderedKey(extent[extentOffset]);
  let cellMinimum = decodeOrderedKey(select(key, extent[extentOffset + 1u], key == ${z}));
  let collision = originElevation - cellMinimum;
  let stiffness = settings[settingsOffset + ${L.stiffness}u];
  let gravityStep = settings[settingsOffset + ${L.gravityStep}u];
  let tolerance = settings[settingsOffset + ${L.convergenceTolerance}u];
  let proposed = elevation + (stiffness * spring - gravityStep);
  // From the highest collision plane the exact-arithmetic sweeps are monotone. The upper
  // bound also prevents a rounding error from lifting an already lowered particle.
  let nextElevation = clamp(proposed, collision, elevation);
  nextCloth[nextClothOffset + index] = nextElevation;
  changed[changedOffset + index] = u32(elevation - nextElevation > tolerance);
  if (index == 0u) {
    let dispatchWord = decisionDispatchOffset + DECISION_SLOT * 3u;
    decisionDispatch[dispatchWord] = 1u;
    decisionDispatch[dispatchWord + 1u] = 1u;
    decisionDispatch[dispatchWord + 2u] = 1u;
  }`;function re(e){return`
  control[controlOffset + ITERATION_WORD] += 1u;
  if (anyChanged[anyChangedOffset] == 0u) {
    control[controlOffset + PHASE_WORD] = CONVERGED_CLOTH;
    ${e}
  }`}function ie(e,t){return`
    var elevation = firstCloth[firstClothOffset + index];
    ${e?`
      if ((control[controlOffset + ITERATION_WORD] & 1u) != 0u) {
        elevation = secondCloth[secondClothOffset + index];
      }`:``}
    ${t?`localSurface[localSurfaceOffset + index] = elevation;`:``}
    groundSurface[groundSurfaceOffset + index] = getClothElevationOrigin() - elevation + 0.0;`}var ae=`
  let cellIndex = pointCells[pointCellsOffset + index];
  let phase = control[controlOffset + PHASE_WORD];
  groundMask[groundMaskOffset + index] = 0u;
  validity[validityOffset + index] = 0u;
  if (cellIndex == ${z} || phase < RUNNING_CLOTH) { return; }
  // Pin the rounded local elevation so (origin - z) - surface keeps its grouping: with a large
  // datum, regrouping as (origin - surface) - z rounds the surface and loses sub-ulp distances.
  let elevation = pinCloth(getClothElevationOrigin() - positions[positionsOffset + 3u * index + 2u]);
  let distance = abs(elevation - localSurface[localSurfaceOffset + cellIndex]);
  let threshold = settings[settingsOffset + ${L.threshold}u];
  groundMask[groundMaskOffset + index] = u32(distance <= threshold);
  validity[validityOffset + index] = 1u;`,oe=`
  let phase = control[controlOffset + PHASE_WORD];
  let finished = u32(phase == EMPTY_CLOTH || phase == CONVERGED_CLOTH);
  iterationCount[iterationCountOffset] = control[controlOffset + ITERATION_WORD];
  converged[convergedOffset] = finished;
  iterationLimitReached[iterationLimitReachedOffset] = u32(phase == RUNNING_CLOTH);
  complete[completeOffset] = finished;
  approximation[approximationOffset] = u32(phase >= RUNNING_CLOTH);`,Y=2;function se(e,t,n,r){let{grid:i,gridParameters:a,positions:o,parameters:s,mask:c,output:l,maximumIterations:d}=n,f=o.length,p=i.width*i.height,m=(n,r,i)=>u(e,`${t}-${n}`,r,i),h=x,_=(e,t)=>x(e,t,`read_write`),v=ee,T=[],E=(n,r)=>{T.push(C(e,{id:`${t}-${n}`,operation:v,...r}))},D=f>0?m(`point-cells`,`uint32`,f):void 0,O=D?m(`local-surface`,`float32`,p):void 0,k=m(`minima`,`uint32`,p),A=m(`occupied`,`uint32`,p),j=m(`extent`,`uint32`,2),M=m(`control`,`uint32`,4),N=m(`first-cloth`,`float32`,p),P=d>0?m(`second-cloth`,`float32`,p):void 0,F=S(e,{id:`${t}-dispatch`,operation:v,shapes:[[p],...r]});if(T.push(w(e,{id:`${t}-clear-minima`,operation:v,view:k,type:`u32`,value:z})),D&&E(`scatter`,{invocationCount:f,bindings:[h(`positions`,o),h(`gridParameters`,a),...c?[h(`mask`,c)]:[],_(`pointCells`,D),x(`minima`,k,`atomic`)],declarations:W+g({inputs:{positions:o,gridParameters:a,...c?{mask:c}:{}},outputs:{}}),body:G(i,!!c)}),E(`occupied`,{invocationCount:p,bindings:[h(`minima`,k),_(`occupied`,A)],body:`occupied[occupiedOffset + index] = u32(minima[minimaOffset + index] != ${z});`}),T.push(...new y({id:`${t}-reduce-extent`,input:k,mask:A,output:j,operation:`extent`}).getCommandNodes(e)),E(`initialize-control`,{invocationCount:1,bindings:[h(`extent`,j),h(`settings`,s),h(`gridParameters`,a),_(`control`,M),F.binding],declarations:K,body:q(F.armWGSL,F.disarmWGSL)}),T.push(w(e,{id:`${t}-initialize-cloth`,operation:v,view:N,type:`f32`,value:`0.0`})),P){let n=m(`changed`,`uint32`,p),a=m(`any-changed`,`uint32`,1),o=F.getGate(0),c=S(e,{id:`${t}-decisions`,operation:v,shapes:Array.from({length:d},()=>[1,Y])});T.push(w(e,{id:`${t}-clear-decisions`,operation:v,view:c.view,type:`u32`,value:`0u`}));for(let l=0;l<d;l++){let u=`round-${l}`,d=l%2==0?N:P,f=l%2==0?P:N;E(`${u}-relax`,{invocationCount:p,bindings:[h(`previousCloth`,d),h(`minima`,k),h(`extent`,j),h(`settings`,s),_(`nextCloth`,f),_(`changed`,n),_(`decisionDispatch`,c.view)],declarations:J,constants:{GRID_WIDTH:i.width,GRID_HEIGHT:i.height,DECISION_SLOT:l},body:ne,...o});let m=new y({id:`${t}-${u}-reduce-change`,input:n,output:a,operation:`max`}).getCommandNodes(e);b(t,m.length===r.length,`GPUReduction dispatches must match the documented 256-row hierarchy and finalizer`);for(let[e,n]of m.entries()){b(t,n.type===`compute`,`GPUReduction nodes must be compute`);let r=F.getGate(e+1);T.push({...n,condition:r.condition,resources:[...n.resources??[],...r.extraResources]})}E(`${u}-accept`,{invocationCount:1,workgroupSize:Y,bindings:[h(`anyChanged`,a),_(`control`,M),F.binding],declarations:V,body:re(F.disarmWGSL),...c.getGate(l)})}}return E(`publish-surface`,{invocationCount:p,bindings:[h(`control`,M),h(`firstCloth`,N),...P?[h(`secondCloth`,P)]:[],...O?[_(`localSurface`,O)]:[],_(`groundSurface`,l.groundSurface)],declarations:V,body:ie(!!P,!!O)}),D&&O&&E(`classify`,{invocationCount:f,bindings:[h(`control`,M),h(`pointCells`,D),h(`positions`,o),h(`settings`,s),h(`localSurface`,O),_(`groundMask`,l.groundMask),_(`validity`,l.validity)],declarations:V,body:ae}),E(`publish-status`,{invocationCount:1,bindings:[h(`control`,M),...Object.entries(l.status).map(([e,t])=>_(e,t))],declarations:V,body:oe}),T}var X=[`iterationCount`,`converged`,`iterationLimitReached`,`complete`,`approximation`],Z=256,Q=3*Z*Uint32Array.BYTES_PER_ELEMENT,ce=class{id;spatialContext;estimatedCommandNodeCount;props;reductionShapes;constructor(e){let a=d(e,[`id`,`spatialContext`,`positions`,`mask`,`grid`,`gridParameters`,`parameters`,`maximumIterations`,`output`]),o=a.id??`gpu-pointcloud-cloth-ground`;this.id=o,b(o,a.grid!=null,`grid must be provided`),b(o,a.output!=null,`output must be provided`);let s=d(a.grid,[`width`,`height`,`rowDirection`]),u=d(a.output,[`groundSurface`,`groundMask`,`validity`,`status`]);b(o,u.status!==null&&typeof u.status==`object`,`output.status must provide five scalar views`);let p=Object.freeze({...u,status:f(o,u.status,X)}),m=a.maximumIterations??128,g=Object.freeze({...a,grid:s,output:p,maximumIterations:m});this.props=g,this.spatialContext=c(o,g.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),_({...s,origin:[0,0],cellSize:1},o),n(o,`maximumIterations`,m,0,256),r(g.positions,[`float32x3`],`${o} positions`);let v=g.positions.length,y=s.width*s.height;n(o,`positions row count`,v,0,N),r(g.parameters,[`float32`],`${o} parameters`),t(o,`parameters`,g.parameters,4),r(g.gridParameters,[`float32`],`${o} gridParameters`),t(o,`gridParameters`,g.gridParameters,4),g.mask!==void 0&&(r(g.mask,[`uint32`],`${o} mask`),t(o,`mask`,g.mask,v)),r(p.groundSurface,[`float32`],`${o} output.groundSurface`),t(o,`output.groundSurface`,p.groundSurface,y);for(let[e,n,i]of[[`output.groundMask`,p.groundMask,v],[`output.validity`,p.validity,v],...X.map(e=>[`output.status.${e}`,p.status[e],1])])r(n,[`uint32`],`${o} ${e}`),t(o,e,n,i);let{groundSurface:x,groundMask:S,validity:C,status:w}=p;h(o,{positions:g.positions,mask:g.mask,parameters:g.parameters,gridParameters:g.gridParameters},{groundSurface:x,groundMask:S,validity:C,...w},[{outputs:{groundSurface:x}},{inputs:{positions:g.positions,parameters:g.parameters},outputs:{groundMask:S,validity:C}},{outputs:w}]),this.reductionShapes=l(y),this.estimatedCommandNodeCount=9+this.reductionShapes.length+m*(2+this.reductionShapes.length),i(o,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:r,reductionShapes:i}=this,{positions:a,mask:o,parameters:s,grid:c,gridParameters:l,output:u}=r,{status:d,groundSurface:f,groundMask:h,validity:g}=u,_=a.length>0;_||e(n,t,[a,o,h,g]),p(t,n,{..._&&{positions:a,mask:o,groundMask:h,validity:g},parameters:s,gridParameters:l,groundSurface:f,...d}),m(t,n,{"cloth cells, obstacle keys and reduction scratch":c.width*c.height*4,"point-to-cell rows":a.length*4,"control and sweep dispatch rows":(1+i.length)*12,"decision dispatch rows":r.maximumIterations*12}),b(n,t.device.limits.maxComputeWorkgroupSizeX>=Z&&t.device.limits.maxComputeInvocationsPerWorkgroup>=Z&&t.device.limits.maxComputeWorkgroupStorageSize>=Q,`device must support ${Z} invocations per workgroup and ${Q} workgroup storage bytes for GPUReduction`);let v=_||r.maximumIterations>0?7:6;return b(n,t.device.limits.maxStorageBuffersPerShaderStage>=v,`device maxStorageBuffersPerShaderStage must be at least ${v} for sweeps and output publication`),se(t,n,r,i)}},$={width:24,height:14,rowDirection:`south`},le=k({parameters:j,caption:`A synthetic slope with a roof and missing cells. The raster shows the cloth surface. Points show GPU ground labels, which are provisional if the sweep budget is reached.`,createInputs({world:e}){let t=[],n=[],r=(r,i,a)=>{t.push(r,i,a),n.push(r/$.width*e.width,i/$.height)};for(let e=0;e<$.height;e++)for(let t=0;t<$.width;t++){if(t>=8&&t<=9&&e>=4&&e<=10)continue;let n=.12+.029*t+.006*(e-6)**2;t>=14&&t<=18&&e>=6&&e<=9?r(t+.5,e+.5,1.42):(r(t+.25,e+.35,n),(t+2*e)%3==0&&r(t+.76,e+.65,n+.08+.05*((e+t)%9)))}return{positions:Float32Array.from(t),footprints:Float32Array.from(n)}},build(e,t){let n=e.upload(`positions`,`float32x3`,t.positions),r=e.upload(`footprints`,`float32x2`,t.footprints),i=e.upload(`grid-parameters`,`float32`,o({origin:[0,0],cellSize:1})),a=e.allocate(`cloth-parameters`,`float32`,4),s=e.allocate(`ground-surface`,`float32`,$.width*$.height),c=e.allocate(`ground-mask`,`uint32`,n.length),l=e.allocate(`iteration-count`,`uint32`,1),u=e.allocate(`iteration-limit-reached`,`uint32`,1);return e.graph.add(new ce({grid:$,gridParameters:i.view,parameters:a.view,positions:n.view,maximumIterations:24,output:{groundSurface:s.view,groundMask:c.view,validity:e.allocate(`validity`,`uint32`,n.length).view,status:{iterationCount:l.view,iterationLimitReached:u.view,converged:e.allocate(`converged`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{footprints:r,groundSurface:s,groundMask:c,iterationCount:l,iterationLimitReached:u},update:({threshold:e,gravityStep:t})=>a.write(R({threshold:e,gravityStep:t}))}},interaction:A(j,{kind:`pad`,hint:`threshold and gravity`,x:`threshold`,y:`gravityStep`,decorate({threshold:e,gravityStep:t},n,{outputs:r,peek:i}){let a=i(r.iterationCount)?.[0],o=i(r.iterationLimitReached)?.[0]?` · budget reached`:``;return{glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`threshold ${e.toFixed(2)} m · gravityStep ${t.toFixed(3)} m · ${a??`…`} sweeps${o}`}}}),draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.footprints,radius:2},{layer:`raster`,values:e.groundSurface,columns:$.width,rows:$.height,range:[.1,1.15],smoothing:!0,hillshade:.55},{layer:`dots`,positions:e.footprints,values:e.groundMask,radius:2.5,ramp:`categorical`,categories:[[84/255,153/255,214/255],[239/255,159/255,67/255]]}]});export{le as default};