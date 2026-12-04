import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./crs-identifier-Dtoa_xyB.js";import{f as n,r}from"./normalize-DwNgFnKZ.js";import{n as i,t as a}from"./projjson-CdhBA3jT.js";import{a as o}from"./spatial-frame-DJCrTFVk.js";import{A as s,D as c,M as l,N as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as h,m as g}from"./raster-band-utils-CSuUYOxG.js";import{i as _}from"./spectral-poisson-parameters-BJ8Vky-9.js";import{a as v,i as y,r as b}from"./gpu-fft2d-CUYMhBAd.js";import{n as x}from"./construction-snapshot-DoJVhTks.js";import{a as S,n as C}from"./raster-grid-metadata-DO6MhI3g.js";import{r as w}from"./raster-storage-preflight-7PdhsIKy.js";import{n as T,r as E,t as D}from"./gpu-raster-spectral-poisson-CWJmtqxs.js";import{b as O,d as k,s as A,t as j}from"./wgsl-kernel-nodes-fscJqtt3.js";import{s as ee}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as M,r as N}from"./wgsl-common-BKrfDSni.js";import{r as P}from"./raster-kernel-utils-DFXVd3el.js";import{t as F}from"./raster-band-CkYV6eRc.js";import{t as I}from"./gpu-raster-grid-Czdi1kaA.js";import{n as L}from"./define-run-CmSjKmXo.js";import{a as R}from"./pointer-overlay-BrluZLp7.js";import{kc as z}from"./entry-preview-BpX85BBF.js";function B(e,t=new Float32Array(1)){let n=`getGPURasterTerrainWindParameterValues`;h(n,t,1);let r=e.upperSurfaceElevation;return m(n,`upperSurfaceElevation`,r,-V,V),t[0]=r,t}var V=2**30,H=2**-30,U=2**70,W=1e-6,G=2**-16,K=2**-20,q=2**20,J={columnSpacing:0,rowSpacing:1,columnDirection:2,rowDirection:4,elevationScale:6,elevationOffset:7,elevationNoData:8,poissonAlpha:9};function Y(e,t,n){let[r,i,,a,o]=t.affine,s=Math.hypot(r,a),c=Math.hypot(i,o);for(let[t,n]of[[`column`,s],[`row`,c]])m(e,`grid.affine ${t} spacing in metres`,n,K,q);let l=n.scale??1,u=n.offset??0,d=n.noDataValue??NaN;return m(e,`elevation.scale`,l,-V,V),m(e,`elevation.offset`,u,-V,V),Number.isNaN(d)||m(e,`elevation.noDataValue`,d),Float32Array.of(s,c,r/s,a/s,i/c,o/c,l,u,d,0)}function X(s,c){if(_(s,c),c)for(let[l,u]of[[`authority`,c.authority],[`wellKnownText`,c.wellKnownText],[`projectionJson`,c.projectionJson]]){if(u===void 0)continue;let d=`grid.coordinateReferenceSystem.${l}`;if(l===`authority`&&typeof u==`string`){let n=o(t(u));if(n){e(s,n.metersPerUnit===1,`${d} must describe planar coordinates in metres`);continue}}let f;try{f=r(u,{parsers:[i,a]})}catch(t){if(l===`authority`&&typeof u==`string`&&!u.startsWith(`+`)&&t instanceof n){e(s,c.wellKnownText!==void 0||c.projectionJson!==void 0,`${d} must resolve to metres or supply a metric wellKnownText or projectionJson definition`);continue}e(s,!1,`${d} must describe a supported metric CRS`)}e(s,(f.kind===`projected`||f.kind===`identity`)&&f.toMeter===1,`${d} must describe planar coordinates in metres`)}}var Z=`GPURasterTerrainWind`,Q=`
fn nextColumn(cell: u32) -> u32 {
  let column = cell % WIDTH;
  return cell - column + (column + 1u) % WIDTH;
}
fn previousColumn(cell: u32) -> u32 {
  let column = cell % WIDTH;
  return cell - column + (column + WIDTH - 1u) % WIDTH;
}
fn nextRow(cell: u32) -> u32 {
  return (cell + WIDTH) % CELL_COUNT;
}
fn previousRow(cell: u32) -> u32 {
  return (cell + CELL_COUNT - WIDTH) % CELL_COUNT;
}
fn getColumnFaceFlux(owner: u32) -> f32 {
  return 0.5 * prepared[preparedOffset + owner * 3u + 1u] +
    0.5 * prepared[preparedOffset + nextColumn(owner) * 3u + 1u];
}
fn getRowFaceFlux(owner: u32) -> f32 {
  return 0.5 * prepared[preparedOffset + owner * 3u + 2u] +
    0.5 * prepared[preparedOffset + nextRow(owner) * 3u + 2u];
}
`;function te(e,t,n,r){let{grid:i,elevation:a,velocity:o,parameters:s,output:c}=n,{width:l,height:u}=i,d=l*u,f=(n,r,i)=>O(e,`${t}-internal-${n}`,r,i),p=f(`prepared`,`float32`,3*d),m=f(`projected`,`float32`,4*d),h=f(`input-validity`,`uint32`,d),g=f(`forcing`,`float32`,d),_=f(`potential`,`float32`,d),v=f(`potential-validity`,`uint32`,d),y=f(`solver-complete`,`uint32`,1),b=f(`projection-failure`,`uint32`,1),x=ee(e,`${t}-internal-geometry`,r),S=e.createDataView(x.parameters.buffer,{format:`float32`,byteOffset:x.parameters.byteOffset+J.poissonAlpha*Float32Array.BYTES_PER_ELEMENT,length:1}),C=new D({id:`${t}-internal-poisson`,grid:i,boundary:`periodic`,input:{id:`negative-flux-divergence`,format:`float32`,storage:{kind:`buffer`,values:g},validity:h},parameters:S,output:{values:_,validity:v,status:{complete:y}}}).getCommandNodes(e),w=`
const WIDTH: u32 = ${l}u;
const HEIGHT: u32 = ${u}u;
const CELL_COUNT: u32 = ${d}u;
`,T=(n,r)=>A(e,{id:`${t}-${n}`,operation:Z,...r});return[...x.nodes,j(e,{id:`${t}-reset-projection-failure`,operation:Z,view:b,type:`u32`,value:`0u`}),T(`prepare`,{invocationCount:d,bindings:[k(`sourceElevation`,a.storage.values),k(`ambientVelocity`,o),k(`settings`,s),k(`geometry`,x.parameters),k(`prepared`,p,`read_write`),k(`inputValidity`,h,`read_write`),...a.validity?[k(`elevationValidity`,a.validity)]:[]],declarations:M,body:`
let rawElevation = sourceElevation[sourceElevationOffset + index];
let noData = geometry[geometryOffset + ${J.elevationNoData}u];
let upperSurface = settings[settingsOffset];
let worldVelocity = vec2f(
  ambientVelocity[ambientVelocityOffset + index * 2u],
  ambientVelocity[ambientVelocityOffset + index * 2u + 1u]
);
let columnDirection = vec2f(
  geometry[geometryOffset + ${J.columnDirection}u],
  geometry[geometryOffset + ${J.columnDirection+1}u]
);
let rowDirection = vec2f(
  geometry[geometryOffset + ${J.rowDirection}u],
  geometry[geometryOffset + ${J.rowDirection+1}u]
);
let magnitudeLimit = ${V}f;
var valid = isFiniteValue(rawElevation) && !(isFiniteValue(noData) && rawElevation == noData) &&
  isFiniteValue(upperSurface) && isFiniteValue(worldVelocity.x) && isFiniteValue(worldVelocity.y) &&
  abs(rawElevation) <= magnitudeLimit && abs(upperSurface) <= magnitudeLimit &&
  all(abs(worldVelocity) <= vec2f(magnitudeLimit))
  ${a.validity?`&& elevationValidity[elevationValidityOffset + index] != 0u`:``};
var depth = 0.0;
var columnFlux = 0.0;
var rowFlux = 0.0;
if (valid) {
  // Calibration words are bounded on the host. These guards keep every product in range before
  // it executes, including the flux products after the calibrated depth check.
  let terrainElevation = rawElevation * geometry[geometryOffset + ${J.elevationScale}u] +
    geometry[geometryOffset + ${J.elevationOffset}u];
  let thickness = upperSurface - terrainElevation;
  valid = thickness >= ${H}f && thickness <= magnitudeLimit;
  if (valid) {
    depth = thickness;
    columnFlux = depth * dot(worldVelocity, columnDirection);
    rowFlux = depth * dot(worldVelocity, rowDirection);
  }
}
let address = preparedOffset + index * 3u;
prepared[address] = depth;
prepared[address + 1u] = columnFlux;
prepared[address + 2u] = rowFlux;
inputValidity[inputValidityOffset + index] = u32(valid);
`}),...P(e,{id:`${t}-invalid-input`,operation:Z,values:h,count:d,condition:`value == 0u`,output:c.status.invalidCount}),T(`forcing`,{invocationCount:d,bindings:[k(`prepared`,p),k(`geometry`,x.parameters),k(`forcing`,g,`read_write`)],declarations:w+Q,body:`
let columnSpacing = geometry[geometryOffset + ${J.columnSpacing}u];
let rowSpacing = geometry[geometryOffset + ${J.rowSpacing}u];
let columnDifference = getColumnFaceFlux(index) - getColumnFaceFlux(previousColumn(index));
let rowDifference = getRowFaceFlux(index) - getRowFaceFlux(previousRow(index));
// D(G(potential)) is laplacian(potential), so the positive-definite solve takes -D(flux).
forcing[forcingOffset + index] = -(columnDifference / columnSpacing + rowDifference / rowSpacing);
`}),...C,T(`project`,{invocationCount:d,bindings:[k(`prepared`,p),k(`potential`,_),k(`geometry`,x.parameters),k(`solverComplete`,y),k(`projected`,m,`read_write`),k(`projectionFailure`,b,`atomic`)],declarations:w+Q+M+`
fn writeProjected(address: u32, values: vec4f) {
  projected[address] = values.x;
  projected[address + 1u] = values.y;
  projected[address + 2u] = values.z;
  projected[address + 3u] = values.w;
}
`,body:`
let address = projectedOffset + index * 4u;
if (solverComplete[solverCompleteOffset] == 0u) {
  writeProjected(address, vec4f(0.0));
  return;
}
let centerPotential = potential[potentialOffset + index];
let neighborPotential = vec4f(
  potential[potentialOffset + nextColumn(index)],
  potential[potentialOffset + previousColumn(index)],
  potential[potentialOffset + nextRow(index)],
  potential[potentialOffset + previousRow(index)]
);
let potentialLimit = ${U}f;
if (!(abs(centerPotential) <= potentialLimit && all(abs(neighborPotential) <= vec4f(potentialLimit)))) {
  atomicOr(&projectionFailure[projectionFailureOffset], 1u);
  writeProjected(address, vec4f(0.0));
  return;
}
let columnSpacing = geometry[geometryOffset + ${J.columnSpacing}u];
let rowSpacing = geometry[geometryOffset + ${J.rowSpacing}u];
// Potential differences are at most 2^71. Spacing >= 2^-20 leaves gradient magnitude at most
// 2^91. Corrected flux stays below 2^92, with headroom for the final spacing and depth factors.
let eastFlux = getColumnFaceFlux(index) - (neighborPotential.x - centerPotential) / columnSpacing;
let westFlux = getColumnFaceFlux(previousColumn(index)) -
  (centerPotential - neighborPotential.y) / columnSpacing;
let southFlux = getRowFaceFlux(index) - (neighborPotential.z - centerPotential) / rowSpacing;
let northFlux = getRowFaceFlux(previousRow(index)) -
  (centerPotential - neighborPotential.w) / rowSpacing;
let depth = prepared[preparedOffset + index * 3u];
let columnVelocity = (0.5 * westFlux + 0.5 * eastFlux) / depth;
let rowVelocity = (0.5 * northFlux + 0.5 * southFlux) / depth;
let columnDirection = vec2f(
  geometry[geometryOffset + ${J.columnDirection}u],
  geometry[geometryOffset + ${J.columnDirection+1}u]
);
let rowDirection = vec2f(
  geometry[geometryOffset + ${J.rowDirection}u],
  geometry[geometryOffset + ${J.rowDirection+1}u]
);
let worldVelocity = columnVelocity * columnDirection + rowVelocity * rowDirection;
let columnDischarge = eastFlux * rowSpacing;
let rowDischarge = southFlux * columnSpacing;
if (!(isFiniteValue(columnDischarge) && isFiniteValue(rowDischarge) &&
      isFiniteValue(worldVelocity.x) && isFiniteValue(worldVelocity.y))) {
  atomicOr(&projectionFailure[projectionFailureOffset], 1u);
}
writeProjected(address, vec4f(columnDischarge, rowDischarge, worldVelocity));
`}),T(`check-divergence`,{invocationCount:d,bindings:[k(`prepared`,p),k(`projected`,m),k(`geometry`,x.parameters),k(`projectionFailure`,b,`atomic`)],declarations:w+Q,body:`
let westCell = previousColumn(index);
let northCell = previousRow(index);
let east = projected[projectedOffset + index * 4u];
let west = projected[projectedOffset + westCell * 4u];
let south = projected[projectedOffset + index * 4u + 1u];
let north = projected[projectedOffset + northCell * 4u + 1u];
let columnSpacing = geometry[geometryOffset + ${J.columnSpacing}u];
let rowSpacing = geometry[geometryOffset + ${J.rowSpacing}u];
let area = columnSpacing * rowSpacing;
// Use the same rounded discharge words that publication copies to the caller.
let residual = abs((east - west) + (south - north)) / area;
let projectedScale = (abs(east) + abs(west) + abs(south) + abs(north)) / area;
let provisionalScale =
  (abs(getColumnFaceFlux(index)) + abs(getColumnFaceFlux(westCell))) / columnSpacing +
  (abs(getRowFaceFlux(index)) + abs(getRowFaceFlux(northCell))) / rowSpacing;
let tolerance = ${W}f +
  ${G}f * max(provisionalScale, projectedScale);
if (!(residual <= tolerance)) {
  atomicOr(&projectionFailure[projectionFailureOffset], 1u);
}
`}),T(`status`,{invocationCount:1,bindings:[k(`solverComplete`,y),k(`projectionFailure`,b),k(`completed`,c.status.complete,`read_write`)],body:`
completed[completedOffset] = u32(solverComplete[solverCompleteOffset] != 0u &&
  projectionFailure[projectionFailureOffset] == 0u);
`}),T(`publish`,{invocationCount:d,bindings:[k(`completed`,c.status.complete),k(`prepared`,p),k(`projected`,m),k(`depthOut`,c.depth,`read_write`),k(`velocityOut`,c.velocity,`read_write`),k(`columnDischargeOut`,c.faceDischargeX,`read_write`),k(`rowDischargeOut`,c.faceDischargeY,`read_write`),k(`validityOut`,c.validity,`read_write`)],declarations:w+N,body:`
let valid = completed[completedOffset] != 0u;
let missing = getNaN();
let address = projectedOffset + index * 4u;
let columnDischarge = select(missing, projected[address], valid);
let rowDischarge = select(missing, projected[address + 1u], valid);
let column = index % WIDTH;
let row = index / WIDTH;
let columnFaceBase = columnDischargeOutOffset + row * (WIDTH + 1u);
columnDischargeOut[columnFaceBase + column + 1u] = columnDischarge;
rowDischargeOut[rowDischargeOutOffset + index + WIDTH] = rowDischarge;
// The last cell owns both copies of the seam face. No two invocations write the same word.
if (column == WIDTH - 1u) {
  columnDischargeOut[columnFaceBase] = columnDischarge;
}
if (row == HEIGHT - 1u) {
  rowDischargeOut[rowDischargeOutOffset + column] = rowDischarge;
}
depthOut[depthOutOffset + index] = select(missing, prepared[preparedOffset + index * 3u], valid);
velocityOut[velocityOutOffset + index * 2u] = select(missing, projected[address + 2u], valid);
velocityOut[velocityOutOffset + index * 2u + 1u] = select(missing, projected[address + 3u], valid);
validityOut[validityOutOffset + index] = u32(valid);
`})]}var $=[`complete`,`invalidCount`],ne=10,re=class{id;estimatedCommandNodeCount;props;bindingViews;geometry;constructor(t){let n=x(t,[`id`,`grid`,`cellSizeMode`,`elevation`,`velocity`,`parameters`,`output`]),r=n.id??`raster-terrain-wind`;this.id=r,e(r,(n.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be 'uniform' on a metric grid`),e(r,n.grid!=null,`grid must supply raster metadata`);let i=x(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(r,Array.isArray(i.affine),`grid.affine must be six finite values`);let a=C(i),{width:o,height:c}=a;for(let[e,t]of[[`grid.width`,o],[`grid.height`,c]])s(r,e,t,b,T);let m=S(r,a);g(r,a),e(r,a.pixelInterpretation===`area`||a.pixelInterpretation===`point`,`grid.pixelInterpretation must be 'area' or 'point'`),X(r,a.coordinateReferenceSystem),e(r,n.elevation!=null,`elevation must supply a float32 band`);let h=x(n.elevation,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);e(r,h.storage!=null,`elevation.storage must supply a buffer`);let _=x(h.storage,[`kind`,`values`]);e(r,h.format===`float32`,`elevation.format must be 'float32'`),e(r,_.kind===`buffer`,`elevation.storage.kind must be 'buffer'`),e(r,typeof h.id==`string`&&h.id.length>0,`elevation.id must be a nonempty band identifier`);let y={...h,storage:_};this.geometry=Y(r,a,y),e(r,n.output!=null,`output must supply projected raster views`);let w=x(n.output,[`depth`,`velocity`,`faceDischargeX`,`faceDischargeY`,`validity`,`status`]);e(r,w.status!=null,`output.status must supply complete and invalidCount views`),l(r,w.status,$,()=>`output.status accepts only complete and invalidCount`);let E=x(w.status,$),D={...w,status:E},O={"elevation.storage.values":_.values,"elevation.validity":y.validity,velocity:n.velocity,parameters:n.parameters},k={"output.depth":D.depth,"output.velocity":D.velocity,"output.faceDischargeX":D.faceDischargeX,"output.faceDischargeY":D.faceDischargeY,"output.validity":D.validity,"output.status.complete":E.complete,"output.status.invalidCount":E.invalidCount},A=[[`elevation.storage.values`,_.values,`float32`,m],[`velocity`,n.velocity,`float32x2`,m],[`parameters`,n.parameters,`float32`,1],[`output.depth`,D.depth,`float32`,m],[`output.velocity`,D.velocity,`float32x2`,m],[`output.faceDischargeX`,D.faceDischargeX,`float32`,(o+1)*c],[`output.faceDischargeY`,D.faceDischargeY,`float32`,o*(c+1)],[`output.validity`,D.validity,`uint32`,m],[`output.status.complete`,E.complete,`uint32`,1],[`output.status.invalidCount`,E.invalidCount,`uint32`,1],...y.validity===void 0?[]:[[`elevation.validity`,y.validity,`uint32`,m]]];for(let[e,t,n,i]of A)d(t,[n],`${r} ${e}`,r),u(r,e,t,i);p(r,k,O);let j=Object.entries(k);j.forEach(([e,t],n)=>p(r,{[e]:t},Object.fromEntries(j.slice(n+1)))),this.bindingViews=[...Object.values(O),...Object.values(k)],this.props={...n,grid:a,elevation:y,output:D},this.estimatedCommandNodeCount=10+ne+2*v(o,c).dispatchCountPerEncode,f(r,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:r,bindingViews:i,geometry:a}=this,{width:o,height:s}=r.grid,l=o*s,{device:u}=t,{limits:d}=u;c(n,t,i),e(n,d.maxStorageBuffersPerShaderStage>=8,`output publication requires maxStorageBuffersPerShaderStage >= 8`);let f=y(u,{width:o,height:s});e(n,f.supported,`grid.width and grid.height must fit device FFT limits: ${f.reason}`),e(n,d.maxComputeInvocationsPerWorkgroup>=256&&d.maxComputeWorkgroupSizeX>=256,`grid reduction requires 256 invocations in a 1D workgroup`),e(n,d.maxComputeWorkgroupStorageSize>=E,`grid reduction requires ${E} workgroup bytes`);let p=Math.ceil(2*l/256);return e(n,p<=d.maxComputeWorkgroupsPerDimension**3,`grid complex response needs ${p} workgroups (maxComputeWorkgroupsPerDimension ${d.maxComputeWorkgroupsPerDimension})`),w(t,n,i,{geometry:a.byteLength,"prepared cells":3*l*Float32Array.BYTES_PER_ELEMENT,"projected cells":4*l*Float32Array.BYTES_PER_ELEMENT,"Poisson exact mean bins":38*Int32Array.BYTES_PER_ELEMENT}),te(t,n,r,a)}},ie=L({parameters:z,caption:`Synthetic terrain on the left and projected eastward discharge (m³/s) on the right.`,createInputs(){let e=1024,t=I({width:32,height:32,cellSize:[2,3]}),n=new Float32Array(e),r=new Float32Array(2*e),i=new Float32Array(e);for(let t=0;t<e;t++){let e=2*Math.PI*(t%32+.5)/32,a=2*Math.PI*(Math.floor(t/32)+.5)/32,o=Math.cos(e),s=Math.sin(a);n[t]=6+2*o+2*s+1.5*o*s,i[t]=.75*o+1.25*s,r[2*t+1]=.75*s}return{grid:t,columns:32,rows:32,cellCount:e,elevation:n,ambientVelocity:r,eastPerturbation:i}},build(e,{grid:t,columns:n,rows:r,cellCount:i,elevation:a,ambientVelocity:o,eastPerturbation:s}){let c=e.upload(`terrain`,`float32`,a),l=e.allocate(`ambient-velocity`,`float32x2`,i),u=e.allocate(`upper-surface`,`float32`,1),d=e.allocate(`eastward-discharge`,`float32`,(n+1)*r);return e.graph.add(new re({grid:t,elevation:F(c.view,t,{id:`terrain`}),velocity:l.view,parameters:u.view,output:{depth:e.allocate(`depth`,`float32`,i).view,velocity:e.allocate(`projected-velocity`,`float32x2`,i).view,faceDischargeX:d.view,faceDischargeY:e.allocate(`row-discharge`,`float32`,n*(r+1)).view,validity:e.allocate(`validity`,`uint32`,i).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view}}})),{outputs:{terrain:c,faceDischargeX:d},update({upperSurfaceElevation:e,eastWind:t}){for(let e=0;e<i;e++)o[2*e]=t+s[e];l.write(o),u.write(B({upperSurfaceElevation:e}))}}},interaction:R(z,{kind:`level`,hint:`raise upper surface`,x:`upperSurfaceElevation`,decorate:({upperSurfaceElevation:e},t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`Upper surface ${e} m`})}),draw:({inputs:{columns:e,rows:t},outputs:n})=>[{layer:`raster`,context:!0,values:n.terrain,columns:e,rows:t,range:[2,12],panel:[0,0,.49,1]},{layer:`raster`,values:n.faceDischargeX,columns:e+1,rows:t,ramp:`diverging`,range:[-250,250],panel:[.51,0,1,1]}]});export{ie as default};