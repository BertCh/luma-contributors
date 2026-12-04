import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as a,O as o,j as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{c,d as l,f as u,i as d,l as f,m as p,n as m,p as h,r as g,v as _}from"./raster-band-utils-CSuUYOxG.js";import{o as v,t as y}from"./terrain-geomorphometry-utils-BhOWldiC.js";import{t as b}from"./gpu-terrain-topographic-position-Chi-GE9R.js";import{a as x}from"./raster-grid-metadata-DO6MhI3g.js";import{a as S}from"./terrain-summed-area-table-H0dnmMU8.js";import{a as C,u as w}from"./raster-grid-004g_EJ0.js";import{n as T}from"./define-run-CmSjKmXo.js";import{r as E}from"./text-fVlFSh6m.js";import{n as D,r as O,t as k}from"./class-highlight-WAHL_zPO.js";import{f as A,h as j,i as M,o as N,s as P,u as F}from"./terrain-CcCFv0Z5.js";import{_ as I}from"./entry-preview-BpX85BBF.js";function L(e,t,n=new Float32Array(8)){return p(`getGPUTerrainWeissLandformsParameterValues`,t),f(`getGPUTerrainWeissLandformsParameterValues`,n,8),v(e,t,n),n[5]=e.standardThreshold??1,n[6]=e.slopeThresholdDegrees??5,n[7]=0,n}var R=[`landforms`,`standardizedPosition`,`validity`],z=[`id`,`grid`,`elevation`,`parameters`,`smallScale`,`largeScale`,`standardization`,`quantum`,`output`,`cellSizeMode`],B=[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`],V=[`radius`,`innerRadius`],H=class{id;props;localRadius;constructor(e){let t=n(e,z),r=n(t.grid,B),i=n(t.smallScale??{radius:3},V),a=n(t.largeScale??{radius:15},V),o=Object.freeze({...t,grid:Object.freeze({...r,affine:Object.freeze([...r.affine])}),smallScale:Object.freeze({radius:i.radius,innerRadius:i.innerRadius??0}),largeScale:Object.freeze({radius:a.radius,innerRadius:a.innerRadius??0}),elevation:c(t.elevation),output:n(t.output,R)});this.id=o.id??`terrain-weiss-landforms`,this.props=o;let{id:l}=this,{output:d}=o,f=x(l,o.grid),m=this.getScales();for(let e of m){let t=e.innerRadius??0;if(!Number.isSafeInteger(e.radius)||e.radius<1||!Number.isSafeInteger(t)||t<0||t>=e.radius)throw Error(`${l} scales need integer radius >= 1 and 0 <= innerRadius < radius`)}if(this.localRadius=Math.max(1,...m.map(e=>e.radius)),![`global`,`local`].includes(o.standardization??`global`))throw Error(`${l} standardization must be global or local`);if(w(l,o.cellSizeMode),h(l,o.grid,o.cellSizeMode),p(l,o.grid),_(l,o.parameters,8),!d.landforms&&!d.standardizedPosition&&!d.validity)throw Error(`${l} requires at least one output`);if(d.standardizedPosition&&(s(d.standardizedPosition,[`float32`],`${l} output.standardizedPosition`),d.standardizedPosition.length!==2*f))throw Error(`${l} output.standardizedPosition must contain two values per pixel`);for(let[e,t]of[[`landforms`,d.landforms],[`validity`,d.validity]])if(t&&(s(t,[`uint32`],`${l} output.${e}`),t.length!==f))throw Error(`${l} output.${e} must contain one value per pixel`);u(l,[d.landforms,d.standardizedPosition,d.validity],[...g(o.elevation),o.parameters])}getHaloStage(){return e(this.id,this.props.standardization===`local`,`standardization global has no local halo bound; use local for halo assembly`),{requiredHalo:this.localRadius}}getCommandNodes(e){let{id:n,props:r}=this,{output:s}=r,{width:c,height:u}=r.grid;l(n,e,r.elevation,[]),a(n,e,[r.parameters,s.landforms,s.standardizedPosition,s.validity]);let f=c*u;o(n,`grid cells`,f,S(e.device));let p=(r.standardization??`global`)===`global`,h=d(e,n,r.elevation,r.grid,!0),g=h.band.validity;if(!g)throw Error(`${n} canonical elevation is missing validity`);let _=[...h.nodes],v=t(e,`${n}-position`,`float32`,2*f),x=t(e,`${n}-position-validity`,`uint32`,f);_.push(...new b({id:`${n}-position`,grid:r.grid,elevation:h.band,scales:this.getScales(),quantum:r.quantum,output:{...p?{topographicPositionIndex:v}:{deviationFromMean:v},validity:x}}).getCommandNodes(e));let w=t(e,`${n}-slope`,`float32`,f),T=t(e,`${n}-mask`,`uint32`,f);_.push(i(e,{id:`${n}-slope`,operation:`GPUTerrainWeissLandforms`,variant:`slope-${r.cellSizeMode??`uniform`}`,bindings:[{name:`elevationValues`,view:h.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:g,type:`u32`,access:`read`},{name:`settings`,view:r.parameters,type:`f32`,access:`read`},{name:`positionValues`,view:v,type:`f32`,access:`read`},{name:`positionValidity`,view:x,type:`u32`,access:`read`},{name:`slopeValues`,view:w,type:`f32`,access:`read_write`},{name:`maskValues`,view:T,type:`u32`,access:`read_write`}],invocationCount:f,declarations:`const WIDTH: u32 = ${c}u;
const HEIGHT: u32 = ${u}u;
const PIXEL_COUNT: u32 = ${f}u;
${m}
${C(r.cellSizeMode??`uniform`,y)}
fn readElevation(column: i32, row: i32) -> vec2<f32> {
  let sampleColumn = u32(clamp(column, 0i, i32(WIDTH) - 1i));
  let sampleRow = u32(clamp(row, 0i, i32(HEIGHT) - 1i));
  let sampleIndex = sampleRow * WIDTH + sampleColumn;
  let value = elevationValues[elevationValuesOffset + sampleIndex];
  let isValid = elevationValidity[elevationValidityOffset + sampleIndex] != 0u && isFiniteValue(value);
  return vec2<f32>(value, select(0.0, 1.0, isValid));
}`,body:`let column = i32(index % WIDTH);
  let row = i32(index / WIDTH);
  let centre = readElevation(column, row);
  var isValid = centre.y != 0.0;
  // Horn weights over centre-relative differences, which are exact in float32.
  var eastSum = 0.0;
  var southSum = 0.0;
  for (var dy = -1i; dy <= 1i; dy++) {
    for (var dx = -1i; dx <= 1i; dx++) {
      if (dx == 0i && dy == 0i) {
        continue;
      }
      let sample = readElevation(column + dx, row + dy);
      isValid = isValid && sample.y != 0.0;
      let weight = select(1.0, 2.0, dx == 0i || dy == 0i);
      let difference = sample.x - centre.x;
      eastSum += f32(dx) * weight * difference;
      southSum += f32(dy) * weight * difference;
    }
  }
  let groundCell = getGroundCellSize(u32(row));
  let zFactor = settings[settingsOffset + 2u];
  // Only the gradient magnitude matters, so the row direction does not.
  let eastGradient = zFactor * eastSum / (8.0 * groundCell.x);
  let rowGradient = zFactor * southSum / (8.0 * groundCell.y);
  let slope = atan(length(vec2<f32>(eastGradient, rowGradient))) * 57.29577951308232;
  let small = positionValues[positionValuesOffset + index];
  let large = positionValues[positionValuesOffset + PIXEL_COUNT + index];
  isValid = isValid && isFiniteValue(slope) && isFiniteValue(small) && isFiniteValue(large) &&
    positionValidity[positionValidityOffset + index] != 0u;
  slopeValues[slopeValuesOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), slope, isValid);
  maskValues[maskValuesOffset + index] = select(0u, 1u, isValid);`}));let E=[{name:`positionValues`,view:v,type:`f32`,access:`read`},{name:`slopeValues`,view:w,type:`f32`,access:`read`},{name:`settings`,view:r.parameters,type:`f32`,access:`read`}];if(p){let t=this.addGlobalStatisticsNodes(e,_,v,T,f);E.push({name:`statisticsValues`,view:t.values,type:`f32`,access:`read`},{name:`statisticsCount`,view:t.count,type:`u32`,access:`read`})}for(let[e,t,n]of[[`landformValues`,s.landforms,`u32`],[`standardizedValues`,s.standardizedPosition,`f32`],[`validityValues`,s.validity,`u32`]])t&&E.push({name:e,view:t,type:n,access:`read_write`});return _.push(i(e,{id:`${n}-classify`,operation:`GPUTerrainWeissLandforms`,variant:p?`classify-global`:`classify-local`,bindings:E,invocationCount:f,declarations:`const PIXEL_COUNT: u32 = ${f}u;
${m}
fn standardize(value: f32, scale: u32) -> f32 {
  ${p?`let count = f32(statisticsCount[statisticsCountOffset]);
  let mean = statisticsValues[statisticsValuesOffset + scale] / count;
  let deviation = sqrt(statisticsValues[statisticsValuesOffset + 2u + scale] / count);
  return select(0.0, (value - mean) / deviation, deviation > 0.0);`:`return value;`}
}
// 0 = low (at or below -threshold), 1 = mid, 2 = high (at or above threshold).
fn getPositionClass(value: f32, threshold: f32) -> u32 {
  if (value <= -threshold) {
    return 0u;
  }
  return select(1u, 2u, value >= threshold);
}`,body:`let slope = slopeValues[slopeValuesOffset + index];
  let threshold = settings[settingsOffset + 5u];
  let slopeThreshold = settings[settingsOffset + 6u];
  let small = standardize(positionValues[positionValuesOffset + index], 0u);
  let large = standardize(positionValues[positionValuesOffset + PIXEL_COUNT + index], 1u);
  let isValid = isFiniteValue(slope) && isFiniteValue(small) && isFiniteValue(large) &&
    isFiniteValue(threshold) && threshold > 0.0 && isFiniteValue(slopeThreshold);
  let smallClass = getPositionClass(small, threshold);
  let largeClass = getPositionClass(large, threshold);
  // Low small position: canyon 1, midslope drainage 2, upland drainage 3.
  var landform = 1u + largeClass;
  if (smallClass == 1u) {
    // Mid small position: valley 4, plain 5, open slope 6, upper slope 7.
    landform = select(select(4u, 7u, largeClass == 2u), select(6u, 5u, slope <= slopeThreshold), largeClass == 1u);
  } else if (smallClass == 2u) {
    // High small position: local ridge 8, midslope ridge 9, mountain top 10.
    landform = 8u + largeClass;
  }
  let invalidValue = bitcast<f32>(0x7fc00000u | (index & 0u));
  ${s.landforms?`landformValues[landformValuesOffset + index] = select(0u, landform, isValid);`:``}
  ${s.standardizedPosition?`standardizedValues[standardizedValuesOffset + index] = select(invalidValue, small, isValid);
  standardizedValues[standardizedValuesOffset + PIXEL_COUNT + index] = select(invalidValue, large, isValid);`:``}
  ${s.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``}`})),_}getScales(){return[this.props.smallScale??{radius:3},this.props.largeScale??{radius:15}]}addGlobalStatisticsNodes(e,n,a,o,s){let{id:c}=this,l=t(e,`${c}-statistics`,`float32`,4),u=t(e,`${c}-statistics-count`,`uint32`,1),d=t=>e.createDataView(a.buffer,{format:`float32`,length:s,byteOffset:a.byteOffset+t*s*4}),f=t=>e.createDataView(l.buffer,{format:`float32`,length:1,byteOffset:l.byteOffset+t*4});n.push(...new r({id:`${c}-count`,input:o,output:u,operation:`sum`}).getCommandNodes(e));for(let t of[0,1])n.push(...new r({id:`${c}-sum-${t}`,input:d(t),mask:o,output:f(t),operation:`sum`}).getCommandNodes(e));let p=t(e,`${c}-squares`,`float32`,2*s);n.push(i(e,{id:`${c}-squares`,operation:`GPUTerrainWeissLandforms`,variant:`centred-squares`,bindings:[{name:`positionValues`,view:a,type:`f32`,access:`read`},{name:`maskValues`,view:o,type:`u32`,access:`read`},{name:`statisticsValues`,view:l,type:`f32`,access:`read`},{name:`statisticsCount`,view:u,type:`u32`,access:`read`},{name:`squareValues`,view:p,type:`f32`,access:`read_write`}],invocationCount:2*s,declarations:`const PIXEL_COUNT: u32 = ${s}u;`,body:`let scale = index / PIXEL_COUNT;
  let pixel = index - scale * PIXEL_COUNT;
  let mean = statisticsValues[statisticsValuesOffset + scale] / f32(statisticsCount[statisticsCountOffset]);
  let difference = positionValues[positionValuesOffset + index] - mean;
  squareValues[squareValuesOffset + index] = select(0.0, difference * difference, maskValues[maskValuesOffset + pixel] != 0u);`}));for(let t of[0,1])n.push(...new r({id:`${c}-square-sum-${t}`,input:e.createDataView(p.buffer,{format:`float32`,length:s,byteOffset:p.byteOffset+t*s*4}),mask:o,output:f(2+t),operation:`sum`}).getCommandNodes(e));return{values:l,count:u}}},U=[`invalid`,`canyon`,`midslope drainage`,`upland drainage`,`u-shaped valley`,`plain`,`open slope`,`upper slope`,`local ridge`,`midslope ridge`,`mountain top`],W=[`canyon`,`midslope drain.`,`upland drain.`,`u-shaped valley`,`plain`,`open slope`,`upper slope`,`local ridge`,`midslope ridge`,`mountain top`],G=[[0,0,0,0],[.1,.1,.35,1],[.15,.35,.8,1],[.55,.8,.9,1],[.2,.65,.6,1],[.8,.8,.78,1],[.95,.93,.7,1],[.98,.7,.2,1],[.95,.4,.15,1],[.8,.2,.15,1],[.55,.05,.1,1]],K=T({parameters:I,rebuildOn:[`smallScale`,`largeScale`,`standardization`],caption:`Elevation in; ten Weiss landform classes out.`,createInputs:async({world:e})=>({...await M(e),maskState:k()}),build(e,t,n){let{grid:r,band:i,elevation:a,cellCount:o}=j(e,t),s=e.allocate(`parameters`,`float32`,8),c=e.allocate(`landforms`,`uint32`,o);return e.graph.add(new H({grid:r,elevation:i,parameters:s.view,smallScale:{radius:n.smallScale},largeScale:{radius:n.largeScale},standardization:n.standardization===1?`local`:`global`,output:{landforms:c.view}})),{outputs:{elevation:a,landforms:c,highlight:e.allocate(`highlight`,`float32`,o)},update:e=>s.write(L({slopeThresholdDegrees:e.slopeThresholdDegrees},r))}},interaction:{kind:`probe`,hint:`hover a landform`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let[o,s]=F(t,i,e.x,e.y),c=a(n.landforms),l=A(t,i),u=[e.x,e.y],d=[{shape:`ring`,at:u,radius:r.smallScale*l,dashed:!0},{shape:`ring`,at:u,radius:r.largeScale*l},{shape:`dot`,at:u}];if(!c)return{spotlight:null,glyphs:d,readout:`scales ${r.smallScale} and ${r.largeScale} cells`};let f=c[s*t.columns+o];O(n.highlight,c,f===0?-1:f,t.maskState);let p=0;for(let e of c)e===f&&p++;return{spotlight:null,glyphs:d,readout:`${U[f]??`class `+f} · ${Math.round(100*p/c.length)}% of cells`}}},draw:({inputs:e,outputs:t})=>[N(e,t.elevation),P(e,t.landforms,{ramp:`categorical`,categories:G,alpha:.9}),D(e,t.highlight),{layer:`text`,...E({corner:`bottom-left`,entries:G.slice(1).map((e,t)=>({label:W[t],swatch:[e[0],e[1],e[2]]}))})}]});export{K as default};