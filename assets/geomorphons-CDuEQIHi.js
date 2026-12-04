import{r as e}from"./terrain-binding-preflight-BtK0W7sy.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as n,j as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as i,f as a,i as o,l as s,m as c,n as l,p as u,r as d,v as f}from"./raster-band-utils-CSuUYOxG.js";import{a as p,o as m,t as h}from"./terrain-geomorphometry-utils-BhOWldiC.js";import{a as g}from"./raster-grid-metadata-DO6MhI3g.js";import{a as _,c as v,t as y,u as b}from"./raster-grid-004g_EJ0.js";import{p as x}from"./inputs-whB07slW.js";import{n as S}from"./define-run-CmSjKmXo.js";import{n as C,r as w,t as T}from"./class-highlight-WAHL_zPO.js";import{d as E,h as D,i as O,o as k,s as A,u as j}from"./terrain-CcCFv0Z5.js";import{at as M}from"./entry-preview-BpX85BBF.js";function N(e,t,n=new Float32Array(8)){return c(`getGPUGeomorphonsParameterValues`,t),s(`getGPUGeomorphonsParameterValues`,n,8),m(e,t,n),n[5]=e.flatThresholdDegrees??1,n[6]=e.flatDistance??0,n[7]=0,n}var P=class{id;props;searchRadius;rowDirection;constructor(e){this.id=e.id??`geomorphons`,this.props=e;let{id:t}=this,{output:n}=e,i=g(t,e.grid),o=e.skipRadius??0;if(!Number.isSafeInteger(e.searchRadius)||e.searchRadius<1)throw Error(`${t} searchRadius must be a positive integer`);if(!Number.isSafeInteger(o)||o<0)throw Error(`${t} skipRadius must be a non-negative integer`);if(e.searchRadius<o+2)throw Error(`${t} searchRadius must be at least skipRadius + 2`);if(![`anglev1`,`anglev2`,`anglev2-distance`].includes(e.comparison??`anglev1`))throw Error(`${t} comparison must be anglev1, anglev2, or anglev2-distance`);if(!n.forms&&!n.ternary&&!n.pattern&&!n.validity)throw Error(`${t} requires at least one output`);for(let[e,a]of[[`forms`,n.forms],[`ternary`,n.ternary],[`pattern`,n.pattern],[`validity`,n.validity]])if(a&&(r(a,[`uint32`],`${t} output.${e}`),a.length!==i))throw Error(`${t} output.${e} must contain one value per pixel`);f(t,e.parameters,8),b(t,e.cellSizeMode),u(t,e.grid,e.cellSizeMode),c(t,e.grid),this.rowDirection=p(t,e.grid,e.rowDirection),a(t,[n.forms,n.ternary,n.pattern,n.validity],[...d(e.elevation),e.parameters]),this.searchRadius=e.searchRadius}getCommandNodes(r){e(r,this.id,this.props,{"canonical elevation":4*this.props.grid.width*this.props.grid.height});let{id:a,props:s}=this,{output:c}=s,{width:l,height:u}=s.grid;i(a,r,s.elevation,[]),n(a,r,[s.parameters,c.forms,c.ternary,c.pattern,c.validity]);let d=o(r,a,s.elevation,s.grid,!0),f=d.band.validity;if(!f||d.band.storage.kind!==`buffer`)throw Error(`${a} could not canonicalize elevation`);let p=[{name:`elevation`,view:d.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:f,type:`u32`,access:`read`},{name:`settings`,view:s.parameters,type:`f32`,access:`read`}];for(let[e,t]of[[`formValues`,c.forms],[`ternaryValues`,c.ternary],[`patternValues`,c.pattern],[`validityValues`,c.validity]])t&&p.push({name:e,view:t,type:`u32`,access:`read_write`});let m=s.comparison??`anglev1`,h=s.skipRadius??0,g=s.cellSizeMode??`uniform`,_=this.rowDirection;return[...d.nodes,t(r,{id:`${a}-classify`,operation:`GPUGeomorphons`,variant:`${m}-${g}-skip${h}-radius${s.searchRadius}`,bindings:p,invocationCount:l*u,declarations:F(s,m,h,g,_),body:I(s)})]}};function F(e,t,n,r,i){return`
const WIDTH: u32 = ${e.grid.width}u;
const HEIGHT: u32 = ${e.grid.height}u;
const SEARCH_RADIUS: i32 = ${e.searchRadius};
const SKIP_RADIUS: i32 = ${n};
const COMPARISON: u32 = ${t===`anglev1`?0:t===`anglev2`?1:2}u;
${v(i,`i32`)}
${y}
${l}
${_(r,h)}

// Directions in GRASS order: NE, N, NW, W, SW, S, SE, E.
const DIRECTION_COLUMN = array<i32, 8>(1, 0, -1, -1, -1, 0, 1, 1);
const DIRECTION_NORTH = array<i32, 8>(1, 1, 1, 0, -1, -1, -1, 0);
// Landform codes by minus count (row) and plus count (column); 0 marks impossible pairs.
const FORM_TABLE = array<u32, 81>(
  1u, 1u, 1u, 8u, 8u, 9u, 9u, 9u, 10u,
  1u, 1u, 8u, 8u, 8u, 9u, 9u, 9u, 0u,
  1u, 4u, 6u, 6u, 7u, 7u, 9u, 0u, 0u,
  4u, 4u, 6u, 6u, 6u, 7u, 0u, 0u, 0u,
  4u, 4u, 5u, 6u, 6u, 0u, 0u, 0u, 0u,
  3u, 3u, 5u, 5u, 0u, 0u, 0u, 0u, 0u,
  3u, 3u, 3u, 0u, 0u, 0u, 0u, 0u, 0u,
  3u, 3u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
  2u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
);

fn isElevationValid(column: i32, row: i32) -> bool {
  // Canonical elevation is NaN exactly where a pixel is invalid, so no validity load is needed.
  return isFiniteValue(elevation[elevationOffset + u32(row) * WIDTH + u32(column)]);
}

fn getElevation(column: i32, row: i32) -> f32 {
  return elevation[elevationOffset + u32(row) * WIDTH + u32(column)];
}

// Re-encodes the digits cyclically shifted by shift, optionally mirrored, in base 3.
fn encodeRotation(digits: array<u32, 8>, shift: u32, mirrored: bool) -> u32 {
  var code = 0u;
  var power = 1u;
  for (var position = 0u; position < 8u; position++) {
    let source = (position + 8u - shift) % 8u;
    let digit = select(digits[source], digits[7u - source], mirrored);
    code += digit * power;
    power *= 3u;
  }
  return code;
}

// Reduces one line of sight, given zenith/nadir heights and step counts, to a digit in {-1, 0, 1}.
fn getPatternDigit(
  zenithHeight: f32, zenithCount: i32, nadirHeight: f32, nadirCount: i32,
  tangent: f32, flatDistance: f32, step: f32
) -> i32 {
  let zenithDistance = f32(zenithCount) * step;
  let nadirDistance = f32(nadirCount) * step;
  let zenithReference = select(zenithDistance, flatDistance, flatDistance > 0.0 && flatDistance < zenithDistance);
  let nadirReference = select(nadirDistance, flatDistance, flatDistance > 0.0 && flatDistance < nadirDistance);
  let zenithAbsolute = abs(zenithHeight);
  let nadirAbsolute = abs(nadirHeight);
  let zenithOver = zenithAbsolute > tangent * zenithReference;
  let nadirOver = nadirAbsolute > tangent * nadirReference;
  // Absolute angles compare as |height| / count, cross-multiplied to stay division free.
  let zenithScaled = zenithAbsolute * f32(nadirCount);
  let nadirScaled = nadirAbsolute * f32(zenithCount);
  if (COMPARISON == 0u) {
    if (!(zenithOver || nadirOver)) { return 0; }
    if (nadirScaled < zenithScaled) { return 1; }
    if (nadirScaled > zenithScaled) { return -1; }
    return 0;
  }
  if (!zenithOver && !nadirOver) { return 0; }
  if (zenithOver && !nadirOver) { return 1; }
  if (nadirOver && !zenithOver) { return -1; }
  if (nadirScaled < zenithScaled) { return 1; }
  if (nadirScaled > zenithScaled) { return -1; }
  if (COMPARISON == 2u) {
    if (nadirCount < zenithCount) { return 1; }
    if (nadirCount > zenithCount) { return -1; }
  }
  return 1;
}`}function I(e){return`
  let row = i32(index / WIDTH);
  let column = i32(index % WIDTH);
  let groundCell = getGroundCellSize(u32(row));
  let zFactor = settings[settingsOffset + 2u];
  let flatThreshold = settings[settingsOffset + 5u];
  let flatDistance = settings[settingsOffset + 6u];
  let settingsValid = isFiniteValue(groundCell.x) && isFiniteValue(groundCell.y) &&
    groundCell.x > 0.0 && groundCell.y > 0.0 && isFiniteValue(zFactor) &&
    isFiniteValue(flatThreshold) && flatThreshold > 0.0 && flatThreshold < 90.0 &&
    isFiniteValue(flatDistance) && flatDistance >= 0.0;
  let margin = SKIP_RADIUS + 1;
  let insideBand = row >= margin && row < i32(HEIGHT) - margin &&
    column >= margin && column < i32(WIDTH) - margin;
  let isValid = settingsValid && insideBand && isElevationValid(column, row);
  var outputForm = 0u;
  var outputTernary = 0u;
  var outputPattern = 0u;
  if (isValid) {
    let centerElevation = getElevation(column, row);
    let tangent = tan(flatThreshold * DEGREES_TO_RADIANS);
    // The strict search limit is shrunk by 1e-5 so a sample exactly at the limit is excluded even
    // when f32 cell sizes round (for example cos(0) or equal east-west and north-south sizes).
    let searchDistance = f32(SEARCH_RADIUS) * groundCell.y * 0.99999;
    // GRASS r.geomorphon ignores flat_distance at or inside the skip distance and at or beyond
    // the search distance (review C-13).
    let skipDistance = f32(SKIP_RADIUS) * groundCell.y;
    let flatReference = select(
      0.0,
      flatDistance,
      flatDistance > skipDistance && flatDistance < f32(SEARCH_RADIUS) * groundCell.y
    );
    var digits: array<u32, 8>;
    var minusCount = 0u;
    var plusCount = 0u;
    for (var direction = 0u; direction < 8u; direction++) {
      digits[direction] = 1u;
      let columnStep = DIRECTION_COLUMN[direction];
      let northStep = DIRECTION_NORTH[direction];
      let rowStep = northStep * ROW_NORTH_SIGN;
      if (!isElevationValid(column + columnStep, row + rowStep)) { continue; }
      let eastMetres = f32(columnStep) * groundCell.x;
      let northMetres = f32(northStep) * groundCell.y;
      // Axis directions use the exact cell size so the search limit has no square-root rounding.
      var step = sqrt(eastMetres * eastMetres + northMetres * northMetres);
      if (columnStep == 0) { step = groundCell.y; }
      if (northStep == 0) { step = groundCell.x; }
      var zenithHeight = 0.0;
      var zenithCount = 0;
      var nadirHeight = 0.0;
      var nadirCount = 0;
      for (var count = SKIP_RADIUS + 1; count <= i32(max(WIDTH, HEIGHT)); count++) {
        if (!(f32(count) * step < searchDistance)) { break; }
        let sampleColumn = column + count * columnStep;
        let sampleRow = row + count * rowStep;
        if (sampleColumn < 0 || sampleColumn >= i32(WIDTH) || sampleRow < 0 || sampleRow >= i32(HEIGHT)) { break; }
        let sampleElevation = getElevation(sampleColumn, sampleRow);
        if (!isFiniteValue(sampleElevation)) { continue; }
        let height = zFactor * (sampleElevation - centerElevation);
        if (zenithCount == 0 || height * f32(zenithCount) > zenithHeight * f32(count)) {
          zenithHeight = height;
          zenithCount = count;
        }
        if (nadirCount == 0 || height * f32(nadirCount) < nadirHeight * f32(count)) {
          nadirHeight = height;
          nadirCount = count;
        }
      }
      if (zenithCount == 0) { continue; }
      let digit = getPatternDigit(
        zenithHeight, zenithCount, nadirHeight, nadirCount, tangent, flatReference, step
      );
      digits[direction] = u32(digit + 1);
      if (digit > 0) { plusCount++; }
      if (digit < 0) { minusCount++; }
    }
    var code = 0u;
    var power = 1u;
    var rotated = 0xffffffffu;
    for (var position = 0u; position < 8u; position++) {
      code += digits[position] * power;
      power *= 3u;
      rotated = min(rotated, encodeRotation(digits, position, false));
      rotated = min(rotated, encodeRotation(digits, position, true));
    }
    outputPattern = code;
    outputTernary = rotated;
    outputForm = FORM_TABLE[minusCount * 9u + plusCount];
  }
  ${[e.output.forms?`formValues[formValuesOffset + index] = outputForm;`:``,e.output.ternary?`ternaryValues[ternaryValuesOffset + index] = outputTernary;`:``,e.output.pattern?`patternValues[patternValuesOffset + index] = outputPattern;`:``,e.output.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``].join(`
  `)}`}var L=[[.45,.47,.52,.35],[.8,.8,.78,1],[.75,.1,.1,1],[.95,.4,.15,1],[.98,.7,.2,1],[.7,.8,.25,1],[.95,.93,.7,1],[.55,.8,.9,1],[.2,.65,.6,1],[.15,.35,.8,1],[.1,.1,.35,1]];function R(e,t){let{columns:n,rows:r,elevation:i}=e;for(let e=0;e<t;e++){let e=i.slice();for(let t=1;t<r-1;t++)for(let r=1;r<n-1;r++){let a=0;for(let i=0;i<9;i++)a+=e[(t+Math.floor(i/3)-1)*n+r+i%3-1];i[t*n+r]=a/9}}}var z=[`edge`,`flat`,`peak`,`ridge`,`shoulder`,`spur`,`slope`,`hollow`,`footslope`,`valley`,`pit`],B=[[0,-1],[1,-1],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1]],V=[`anglev1`,`anglev2`,`anglev2-distance`],H=S({parameters:M,rebuildOn:[`searchRadius`,`comparison`],caption:`Elevation in; one of ten landform classes per cell out.`,createInputs:async e=>{let t=await O(e.world,x(e,65536,180));return R(t,5),{...t,maskState:T()}},build(e,t,n){let{grid:r,band:i,elevation:a,cellCount:o}=D(e,t),s=e.allocate(`parameters`,`float32`,8),c=e.allocate(`forms`,`uint32`,o);return e.graph.add(new P({grid:r,elevation:i,parameters:s.view,searchRadius:n.searchRadius,skipRadius:1,comparison:V[n.comparison],output:{forms:c.view}})),{outputs:{elevation:a,forms:c,highlight:e.allocate(`highlight`,`float32`,o)},update:e=>s.write(N({flatThresholdDegrees:e.flatThresholdDegrees},r))}},interaction:{kind:`probe`,hint:`hover a landform`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let[o,s]=j(t,i,e.x,e.y),c=[],l=0,u=0,d=t.elevation[s*t.columns+o],f=Math.tan(r.flatThresholdDegrees*Math.PI/180);for(let[e,n]of B){let a=-1/0,p=1/0,m=0;for(let i=2;i<=r.searchRadius;i++){let r=o+e*i,c=s+n*i;if(r<0||c<0||r>=t.columns||c>=t.rows)break;let l=(t.elevation[c*t.columns+r]-d)/(i*t.cellSize*Math.hypot(e,n));a=Math.max(a,l),p=Math.min(p,l),m=i}m>0&&(a>f&&a>=-p?l++:-p>f&&u++,c.push({shape:`line`,from:E(t,i,o,s),to:E(t,i,o+e*m,s+n*m)}))}c.push({shape:`dot`,at:E(t,i,o,s)});let p=a(n.forms);if(!p)return{spotlight:null,glyphs:c,readout:`${l} higher, ${u} lower`};let m=p[s*t.columns+o];return w(n.highlight,p,m===0?-1:m,t.maskState),{spotlight:null,glyphs:c,readout:`${z[m]??`form`} · ${l} up ${u} down · ${r.searchRadius} cells`}}},draw:({inputs:e,outputs:t})=>[k(e,t.elevation),A(e,t.forms,{ramp:`categorical`,categories:L,alpha:.9}),C(e,t.highlight)]});export{H as default};