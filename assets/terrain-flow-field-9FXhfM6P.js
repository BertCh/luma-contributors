import{r as e}from"./terrain-binding-preflight-BtK0W7sy.js";import{n as t,r as n}from"./raster-grid-utils-CJiC51Z9.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,j as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as s}from"./raster-grid-004g_EJ0.js";import{a as c}from"./raster-grid-metadata-DO6MhI3g.js";import{d as l,i as u,l as d,m as f,p,r as m,v as h}from"./raster-band-utils-CSuUYOxG.js";import{n as g,r as _,t as v}from"./gpu-line-integral-convolution-BRlYGmb-.js";import{t as y}from"./raster-band-CkYV6eRc.js";import{t as b}from"./gpu-raster-grid-Czdi1kaA.js";import{g as x}from"./terrain-CcCFv0Z5.js";import{n as S}from"./define-run-CmSjKmXo.js";import{i as C}from"./pointer-overlay-BrluZLp7.js";import{jt as w}from"./entry-preview-BpX85BBF.js";import{s as T}from"./terrain-Dz9o1NHX.js";var E=`GPUTerrainFlowField`;function D(e,t,r=new Float32Array(8)){return f(`getGPUTerrainFlowFieldParameterValues`,t),d(`getGPUTerrainFlowFieldParameterValues`,r,8),n(r,t),r[4]=e.wind[0],r[5]=e.wind[1],r[6]=e.verticalExaggeration??1,r[7]=0,r}var O=class{id;props;requiredHalo=1;constructor(e){this.id=e.id??`terrain-flow-field`,this.props=e;let{id:t}=this,{output:n}=e,r=c(t,e.grid);if(h(t,e.parameters,8),s(t,e.cellSizeMode),p(t,e.grid,e.cellSizeMode),f(t,e.grid),a(n.velocities,[`float32x2`],`${t} output.velocities`),n.velocities.length!==r)throw Error(`${t} output.velocities must contain one row per cell`);o(t,[n.velocities],[...m(e.elevation),e.parameters])}getCommandNodes(n){e(n,this.id,this.props,{"canonical elevation":4*this.props.grid.width*this.props.grid.height});let{id:a,props:o}=this,{output:s}=o,{width:c,height:d}=o.grid;l(a,n,o.elevation,[]),i(a,n,[o.parameters,s.velocities]);let f=u(n,a,o.elevation,o.grid,!0),p=f.band.storage.values,m={width:c,height:d,cellSizeMode:o.cellSizeMode??`uniform`},h=r(n,{id:`${a}-deflect`,operation:E,variant:`deflect`,bindings:[{name:`elevation`,view:p,type:`f32`,access:`read`},{name:`settings`,view:o.parameters,type:`f32`,access:`read`},{name:`velocities`,view:s.velocities,type:`f32`,access:`read_write`}],invocationCount:c*d,declarations:`${t(m)}
// Direction indices of the grid helpers: 2 = next row, 6 = previous row.
const DIRECTION_NEXT_ROW: u32 = 2u;
const DIRECTION_PREVIOUS_ROW: u32 = 6u;`,body:`let column = index % GRID_WIDTH;
  let row = index / GRID_WIDTH;
  let column0 = select(column - 1u, 0u, column == 0u);
  let column1 = min(column + 1u, GRID_WIDTH - 1u);
  let row0 = select(row - 1u, 0u, row == 0u);
  let row1 = min(row + 1u, GRID_HEIGHT - 1u);
  let center = elevation[elevationOffset + index];
  let previousColumn = elevation[elevationOffset + row * GRID_WIDTH + column0];
  let nextColumn = elevation[elevationOffset + row * GRID_WIDTH + column1];
  let previousRow = elevation[elevationOffset + row0 * GRID_WIDTH + column];
  let nextRow = elevation[elevationOffset + row1 * GRID_WIDTH + column];
  let output = 2u * index + velocitiesOffset;
  if (!isFiniteValue(center) || !isFiniteValue(previousColumn) || !isFiniteValue(nextColumn) ||
      !isFiniteValue(previousRow) || !isFiniteValue(nextRow)) {
    velocities[output] = getQuietNaN();
    velocities[output + 1u] = getQuietNaN();
    return;
  }
  let exaggeration = settings[settingsOffset + 6u];
  var gradientX = 0.0;
  if (column1 > column0) {
    let spanX = f32(column1 - column0) * getGroundCellSizeAtRowCoordinate(f32(row) + 0.5).x;
    gradientX = exaggeration * ((nextColumn - previousColumn) / spanX);
  }
  var gradientY = 0.0;
  if (row1 > row0) {
    var spanY = 0.0;
    if (row1 > row) { spanY = spanY + getD8Distance(DIRECTION_NEXT_ROW, row); }
    if (row0 < row) { spanY = spanY + getD8Distance(DIRECTION_PREVIOUS_ROW, row); }
    gradientY = exaggeration * ((nextRow - previousRow) / spanY);
  }
  let wind = vec2<f32>(settings[settingsOffset + 4u], settings[settingsOffset + 5u]);
  let gradient = vec2<f32>(gradientX, gradientY);
  let deflection = dot(wind, gradient) / (1.0 + dot(gradient, gradient));
  let velocity = wind - deflection * gradient;
  velocities[output] = velocity.x;
  velocities[output + 1u] = velocity.y;`});return[...f.nodes,h]}},k=2,A=S({parameters:w,caption:`Wind bends around ridges and speeds over summits; noise is streaked along the vectors.`,createInputs:async e=>{let t=await T(e),n=b({width:t.columns,height:t.rows,cellSize:t.cellSize,rowDirection:`north`});return{...t,grid:n}},build(e,t){let{columns:n,rows:r,cellCount:i,cellSize:a,grid:o}=t,s=e.upload(`dem`,`float32`,t.elevation),c=e.allocate(`flow-field-parameters`,`float32`,8),l=e.allocate(`velocities`,`float32x2`,i);e.graph.add(new O({grid:o,elevation:y(s.view,o,{id:`dem`}),parameters:c.view,output:{velocities:l.view}}));let u=i*k*k,d=e.allocate(`lic-parameters`,`float32`,16),f=e.allocate(`lic-words`,`uint32`,4),p=b({width:n*k,height:r*k,cellSize:a/k,rowDirection:`north`}),m=e.allocate(`values`,`float32`,u),h=e.allocate(`speeds`,`float32`,u);return e.graph.add(new v({velocities:l.view,fieldWidth:n,fieldHeight:r,grid:p,stepCount:20,parameters:d.view,uint32Parameters:f.view,output:{values:m.view,speeds:h.view}})),{outputs:{terrainContext:x(e,t.detail),values:m,speeds:h},update:e=>{let t=e.windDirection*Math.PI/180;c.write(D({wind:[Math.cos(t),-Math.sin(t)],verticalExaggeration:e.verticalExaggeration},o));let n={fieldPlacement:{origin:[0,0],cellSize:[a,a]},stepLength:.5};d.write(g(n,p)),f.write(_({seed:0}))}}},interaction:C(w,{hint:`aim the wind`,angle:`windDirection`,convention:`math`,distance:{parameter:`verticalExaggeration`},readout:e=>`wind ${e.windDirection} deg · verticalExaggeration ${e.verticalExaggeration}`}),draw:({inputs:e,outputs:t})=>[t.terrainContext,{layer:`raster`,values:t.speeds,columns:e.columns*k,rows:e.rows*k,ramp:`diverging`,range:[0,2],alpha:.55,smoothing:!0},{layer:`raster`,values:t.values,columns:e.columns*k,rows:e.rows*k,ramp:`sequential`,range:[.2,.8],alpha:.4}]});export{A as default};