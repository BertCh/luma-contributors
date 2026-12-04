import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,M as n,N as r,O as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./gpu-raster-DyQ7IG51.js";import{n as d}from"./temporal-context-xddVhAJD.js";import{a as f,n as p}from"./raster-grid-metadata-DO6MhI3g.js";import{d as m,n as h}from"./construction-snapshot-DoJVhTks.js";import{i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{d as v,m as y,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as x}from"./terrain-binding-preflight-BtK0W7sy.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{en as E}from"./entry-preview-BpX85BBF.js";var D=`forcing-schedule`,O=65536,k=33554432,A=2**-126;function j({elapsedTime:t}){return l(D,`elapsedTime`,t,0),e(D,t===0||t>0&&Math.fround(t)>=A,`elapsedTime must be zero or at least ${A} seconds in float32`),Float32Array.of(t)}var M=`
const INVALID_KNOT: u32 = 0xffffffffu;
const MINIMUM_NORMAL_FLOAT32: f32 = ${A};

fn isForcingElapsedTime(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  // Accept signed zeros and positive, normal, finite times. Inspect the bits before arithmetic.
  return (bits & 0x7fffffffu) == 0u || (bits >= 0x00800000u && bits < 0x7f800000u);
}
`,N=M+C+`
override KNOT_COUNT: u32;`;function P(e){return`
  let knotTime = timestamps[timestampsOffset + index];
  var choice = INVALID_KNOT;
  if (isForcingElapsedTime(knotTime)) {
    var ordered = true;
    if (index > 0u) {
      let previousTime = timestamps[timestampsOffset + index - 1u];
      ordered = ${e?`knotTime - previousTime >= MINIMUM_NORMAL_FLOAT32`:`knotTime > previousTime`};
    }
    if (ordered) {
      // Code zero is before coverage, and INVALID_KNOT wins over every one-based index.
      choice = select(0u, index + 1u, knotTime <= settings[settingsOffset]);
    }
  }
  knotChoices[knotChoicesOffset + index] = choice;
`}function F(e){return`
  let query = settings[settingsOffset];
  let usableTime = isForcingElapsedTime(query);
  elapsedTime[elapsedTimeOffset] = select(getNaN(), query, usableTime);

  var lowerKnot = INVALID_KNOT;
  var upperKnot = INVALID_KNOT;
  var lowerWeight = 1.0;
  var upperWeight = 0.0;
  let choice = axisChoice[axisChoiceOffset];
  let lastTime = timestamps[timestampsOffset + KNOT_COUNT - 1u];
  if (usableTime && choice != 0u && choice != INVALID_KNOT && query <= lastTime) {
    lowerKnot = choice - 1u;
    upperKnot = lowerKnot;
    ${e?`
    let lowerTime = timestamps[timestampsOffset + lowerKnot];
    if (query > lowerTime) {
      // Strictly after the selected knot and no later than the final knot, so there is a successor.
      upperKnot = lowerKnot + 1u;
      let upperTime = timestamps[timestampsOffset + upperKnot];
      let interval = upperTime - lowerTime;
      let lowerDistance = upperTime - query;
      let upperDistance = query - lowerTime;
      lowerWeight = lowerDistance / interval;
      upperWeight = upperDistance / interval;
      // A subnormal distance or weight can flush before a large forcing value is multiplied in.
      if (min(lowerDistance, upperDistance) < MINIMUM_NORMAL_FLOAT32 ||
          min(lowerWeight, upperWeight) < MINIMUM_NORMAL_FLOAT32) {
        lowerKnot = INVALID_KNOT;
        upperKnot = INVALID_KNOT;
      }
    }`:``}
  }
  bracket[bracketOffset] = lowerKnot;
  bracket[bracketOffset + 1u] = upperKnot;
  bracket[bracketOffset + 2u] = bitcast<u32>(lowerWeight);
  bracket[bracketOffset + 3u] = bitcast<u32>(upperWeight);
`}function I(e){return`
${S}
${C}
const INVALID_KNOT: u32 = 0xffffffffu;
override KNOT_STRIDE: u32;

fn getForcingValue(knot: u32, cell: u32) -> f32 {
  let row = knot * KNOT_STRIDE + cell;
  ${e?`
  if (sourceValidity[sourceValidityOffset + row] == 0u) {
    return getNaN();
  }`:``}
  return sourceValues[sourceValuesOffset + row];
}
`}function L(e,t){return`
  let lowerKnot = bracket[bracketOffset];
  var result = getNaN();
  if (lowerKnot != INVALID_KNOT) {
    let cell = ${e?`index`:`0u`};
    let lowerValue = getForcingValue(lowerKnot, cell);
    result = lowerValue;
    ${t?`
    let upperKnot = bracket[bracketOffset + 1u];
    if (upperKnot != lowerKnot) {
      let upperValue = getForcingValue(upperKnot, cell);
      result = getNaN();
      if (isFiniteValue(lowerValue) && isFiniteValue(upperValue)) {
        let lowerWeight = bitcast<f32>(bracket[bracketOffset + 2u]);
        let upperWeight = bitcast<f32>(bracket[bracketOffset + 3u]);
        // Independently weighted endpoints avoid overflow in the difference of opposite signs.
        // Clamp roundoff to the original finite endpoint range.
        result = clamp(lowerValue * lowerWeight + upperValue * upperWeight,
          min(lowerValue, upperValue), max(lowerValue, upperValue));
      }
    }`:``}
  }
  let usable = isFiniteValue(result);
  sampledValues[sampledValuesOffset + index] = select(getNaN(), result, usable);
  validity[validityOffset + index] = select(0u, 1u, usable);
  invalidCells[invalidCellsOffset + index] = select(1u, 0u, usable);
`}var R=`
  let missing = invalidTotal[invalidTotalOffset];
  invalidCount[invalidCountOffset] = missing;
  complete[completeOffset] = select(0u, 1u, missing == 0u);
`,z=`GPUForcingSchedule`,B=256,V=4;function H(e){let t=1;do e=Math.ceil(e/B),t++;while(e>1);return t}function U(e,t){return 4+H(e)+H(t)}function W(e,t,n,r,a){let{layout:o,interpolation:s,timestamps:c,values:l,validity:u,parameters:d,output:f}=n,p=c.length,h=s===`linear`,g=o===`gridded`;i(t,`forcing storage bindings per shader stage`,u?6:5,e.device.limits.maxStorageBuffersPerShaderStage),x(e,t,a,{"knot choices":Uint32Array.BYTES_PER_ELEMENT*p,bracket:Uint32Array.BYTES_PER_ELEMENT*V,"invalid cells":Uint32Array.BYTES_PER_ELEMENT*r});for(let n of[p,r])y(e,{id:t,operation:z,bindings:[],invocationCount:n}),y(e,{id:t,operation:z,bindings:[],invocationCount:n,workgroupSize:B});let S=(n,r)=>m(e,`${t}-internal-${n}`,`uint32`,r),C=S(`knot-choices`,p),w=S(`axis-choice`,1),T=S(`bracket`,V),E=S(`invalid-cells`,r),D=S(`invalid-total`,1),O=v,k=(e,t)=>v(e,t,`read_write`),A=O(`timestamps`,c),j=O(`settings`,d),H=b(e,{id:`${t}-select-knot`,operation:z,invocationCount:p,bindings:[A,j,k(`knotChoices`,C)],declarations:M,body:P(h)}),U=new _({id:`${t}-internal-reduce-choices`,input:C,output:w,operation:`max`}).getCommandNodes(e),W=b(e,{id:`${t}-resolve-bracket`,operation:z,invocationCount:1,bindings:[A,j,O(`axisChoice`,w),k(`bracket`,T),k(`elapsedTime`,f.elapsedTime)],declarations:N,constants:{KNOT_COUNT:p},body:F(h)}),G=b(e,{id:`${t}-sample-cells`,operation:z,invocationCount:r,bindings:[O(`bracket`,T),O(`sourceValues`,l),...u?[O(`sourceValidity`,u)]:[],k(`sampledValues`,f.values),k(`validity`,f.validity),k(`invalidCells`,E)],declarations:I(!!u),constants:{KNOT_STRIDE:g?r:1},body:L(g,h)}),K=new _({id:`${t}-internal-reduce-invalid`,input:E,output:D,operation:`sum`}).getCommandNodes(e),q=b(e,{id:`${t}-publish-status`,operation:z,invocationCount:1,bindings:[O(`invalidTotal`,D),k(`invalidCount`,f.status.invalidCount),k(`complete`,f.status.complete)],body:R});return[H,...U,W,G,...K,q]}var G=[`complete`,`invalidCount`],K=class{id;estimatedCommandNodeCount;temporalContext;unit;band;raster;props;cellCount;views;constructor(t){let i=h(t,[`id`,`grid`,`temporalContext`,`unit`,`layout`,`interpolation`,`timestamps`,`values`,`validity`,`parameters`,`output`]),l=i.id??`forcing-schedule`;e(l,i.grid!=null,`grid must supply raster metadata`);let m=h(i.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(l,Array.isArray(m.affine)&&m.affine.length===6,`grid.affine must contain six finite values`);let _=p(m),v=f(l,_);a(l,`grid cell count`,v,1,k),e(l,i.temporalContext!=null,`temporalContext must supply a time axis`);let y=h(i.temporalContext,[`encoding`,`unit`,`epoch`,`axis`,`timeZone`]);e(l,y.axis?.kind===`irregular`,`temporalContext.axis must be irregular`);let b=Object.freeze(d(`${l} temporalContext`,{...y,axis:Object.freeze({kind:`irregular`})},{encodings:[`float32-relative`],units:[`second`],axisKinds:[`irregular`]}));e(l,typeof i.unit==`string`&&i.unit.trim().length>0,`unit must be a non-empty string`),e(l,i.layout===`scalar`||i.layout===`gridded`,`layout must be scalar or gridded`),e(l,i.interpolation===`hold`||i.interpolation===`linear`,`interpolation must be hold or linear`),o(i.timestamps,[`float32`],`${l} timestamps`,l);let x=i.timestamps.length;a(l,`timestamps rows`,x,1,O);let S=x*(i.layout===`scalar`?1:v);a(l,`values rows`,S,1,k),e(l,i.output!=null,`output must supply caller-owned views`);let C=h(i.output,[`values`,`validity`,`elapsedTime`,`status`]);e(l,C.status!=null,`output.status must supply complete and invalidCount`),n(l,C.status,G,e=>`output.status.${String(e)} is unsupported; expected complete and invalidCount`);let w=h(C.status,G),T={...C,status:w},E={timestamps:i.timestamps,values:i.values,validity:i.validity,parameters:i.parameters},D={"output.values":T.values,"output.validity":T.validity,"output.elapsedTime":T.elapsedTime,"output.status.complete":w.complete,"output.status.invalidCount":w.invalidCount};for(let[e,t,n,i]of[[`values`,E.values,`float32`,S],...E.validity===void 0?[]:[[`validity`,E.validity,`uint32`,S]],[`parameters`,E.parameters,`float32`,1],[`output.values`,T.values,`float32`,v],[`output.validity`,T.validity,`uint32`,v],[`output.elapsedTime`,T.elapsedTime,`float32`,1],[`output.status.complete`,w.complete,`uint32`,1],[`output.status.invalidCount`,w.invalidCount,`uint32`,1]])o(t,[n],`${l} ${e}`,l),r(l,e,t,i);c(l,D,E),g(l,D,{separateDispatches:!0}),g(l,{"output.values":T.values,"output.validity":T.validity}),g(l,{"output.status.complete":w.complete,"output.status.invalidCount":w.invalidCount}),this.estimatedCommandNodeCount=U(x,v),s(l,this.estimatedCommandNodeCount),this.id=l,this.temporalContext=b,this.unit=i.unit,this.props={...i,grid:_,temporalContext:b,output:T},this.cellCount=v,this.views={...E,...D},this.band=Object.freeze({id:`forcing`,format:`float32`,storage:Object.freeze({kind:`buffer`,values:T.values}),validity:T.validity}),this.raster=new u({id:l,metadata:_,bands:[this.band]})}getCommandNodes(e){return t(this.id,e,Object.values(this.views)),W(e,this.id,this.props,this.cellCount,this.views)}},q=54,J=30,Y=1620,X=Float32Array.of(1,3,7),Z=[[.22,.68],[.49,.34],[.78,.56]],Q=[[.03,.69,.32,.98],[.355,.69,.645,.98],[.68,.69,.97,.98]],$=[0,35e-6],ee=w({parameters:E,caption:`Synthetic rainfall at 1, 3 and 7 s above the GPU sample at the selected time, in m/s.`,createInputs:()=>Float32Array.from({length:Y*X.length},(e,t)=>{let n=t%Y,[r,i]=Z[Math.floor(t/Y)],a=(n%q+.5)/q,o=(Math.floor(n/q)+.5)/J,s=((a-r)/.18)**2+((o-i)/.24)**2;return 1e-6+32e-6*Math.exp(-s)}),build(e,t,n){let r=e.allocate(`sample`,`float32`,Y),i=e.allocate(`clock`,`float32`,1);return e.graph.add(new K({grid:{width:q,height:J,affine:[1,0,0,0,-1,J],pixelInterpretation:`area`},temporalContext:{encoding:`float32-relative`,epoch:0n,unit:`second`,axis:{kind:`irregular`}},unit:`m/s`,layout:`gridded`,interpolation:n.interpolation===0?`hold`:`linear`,timestamps:e.upload(`timestamps`,`float32`,X).view,values:e.upload(`rainfall-stack`,`float32`,t).view,parameters:i.view,output:{values:r.view,validity:e.allocate(`sample-validity`,`uint32`,Y).view,elapsedTime:e.allocate(`sample-time`,`float32`,1).view,status:{complete:e.allocate(`sample-complete`,`uint32`,1).view,invalidCount:e.allocate(`sample-invalid-count`,`uint32`,1).view}}})),{outputs:{sample:r,knots:Q.map((n,r)=>e.upload(`rainfall-knot-${r}`,`float32`,t.subarray(r*Y,(r+1)*Y)))},update:e=>i.write(j({elapsedTime:e.elapsedTime}))}},rebuildOn:[`interpolation`],draw:({outputs:e})=>[...e.knots.map((e,t)=>({layer:`raster`,context:!0,values:e,panel:Q[t],columns:q,rows:J,range:$})),{layer:`raster`,values:e.sample,panel:[.03,.03,.97,.61],columns:q,rows:J,range:$}],interaction:T(E,{kind:`time`,hint:`scrub sample time`,x:`elapsedTime`,decorate:(e,t,{world:n})=>({glyphs:[{shape:`dot`,at:[t.x,.65*n.height]}]})})});export{ee as default};