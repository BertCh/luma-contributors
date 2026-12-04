import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,t as r}from"./empty-space-skip-traversal-wgsl-BWUe55-q.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{t as a}from"./validate-writable-import-handles-G4nkyxoD.js";import{n as o}from"./construction-snapshot-DoJVhTks.js";import{a as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as c,N as l,O as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as h,s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as _}from"./define-run-CmSjKmXo.js";import{M as v,N as y,V as b}from"./pointer-overlay-BrluZLp7.js";import{Fl as x,Pl as S}from"./entry-preview-BpX85BBF.js";var C=1+8*(2**20-1),w=t,T=2**20,E=Object.freeze({unknown:0,empty:1,branch:2,cells:3}),D=Object.freeze({unknown:0,empty:1,occupied:2});function O(e){let{unknown:t,empty:n,branch:i,cells:a}=E,o=D;return`
${r()}

override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
override GRID_DEPTH: u32;
override ROOT_BRICK_SIDE: u32;
override BRICK_LEVEL_COUNT: u32;
override BRICK_COUNT: u32;
override MAXIMUM_ITERATIONS: u32;
${e?`override BRICK_CELL_WORD_COUNT: u32;`:``}

const NESTED_SKIP_UNKNOWN_BRICK: u32 = ${t}u;
const NESTED_SKIP_EMPTY_BRICK: u32 = ${n}u;
const NESTED_SKIP_BRANCH: u32 = ${i}u;
const NESTED_SKIP_DENSE_BRICK: u32 = ${a}u;
const NESTED_SKIP_UNKNOWN_CELL: u32 = ${o.unknown}u;
const NESTED_SKIP_EMPTY_CELL: u32 = ${o.empty}u;
const NESTED_SKIP_OCCUPIED_CELL: u32 = ${o.occupied}u;

struct NestedEmptySpaceSkipBrick {
  lower: vec3u,
  side: u32,
  kind: u32,
  brickAddress: u32,
}

struct NestedEmptySpaceSkipHit {
  cellIndex: u32,
  iterationCount: u32,
  complete: u32,
  iterationLimitReached: u32,
}

fn findNestedEmptySpaceSkipBrick(cell: vec3u) -> NestedEmptySpaceSkipBrick {
  var lower = vec3u(0u);
  var side = ROOT_BRICK_SIDE;
  var brickIndex = 0u;
  // The shared axis cap of 8192 bounds BRICK_LEVEL_COUNT to 14.
  // contract-allow: single-invocation at most 14 levels.
  for (var level = 0u; level < BRICK_LEVEL_COUNT; level++) {
    let word = bricksOffset + 2u * brickIndex;
    let kind = bricks[word];
    let brickAddress = bricks[word + 1u];
    if (kind != NESTED_SKIP_BRANCH) {
      return NestedEmptySpaceSkipBrick(lower, side, kind, brickAddress);
    }
    // One-based octets after the root. The range test precedes the subtraction and rules
    // out a truncated child block; forward links and halving rule out cycles.
    if (side == 1u || brickAddress <= brickIndex || brickAddress >= BRICK_COUNT ||
        (brickAddress - 1u) % 8u != 0u || BRICK_COUNT - brickAddress < 8u) {
      return NestedEmptySpaceSkipBrick(lower, side, NESTED_SKIP_UNKNOWN_BRICK, 0u);
    }
    side /= 2u;
    let upperHalf = (cell - lower) / vec3u(side);
    brickIndex = brickAddress + upperHalf.x + 2u * upperHalf.y + 4u * upperHalf.z;
    lower += upperHalf * side;
  }
  return NestedEmptySpaceSkipBrick(lower, side, NESTED_SKIP_UNKNOWN_BRICK, 0u);
}

fn readNestedEmptySpaceSkipCell(
  brick: NestedEmptySpaceSkipBrick, cell: vec3u, dimensions: vec3u
) -> u32 {
  ${e?`
  let size = min(brick.lower + vec3u(brick.side), dimensions) - brick.lower;
  let wordCount = (size.x * size.y * size.z + 15u) / 16u;
  if (brick.brickAddress >= BRICK_CELL_WORD_COUNT ||
      wordCount > BRICK_CELL_WORD_COUNT - brick.brickAddress) {
    return NESTED_SKIP_UNKNOWN_CELL;
  }
  let localCell = cell - brick.lower;
  let localIndex = localCell.x + size.x * (localCell.y + size.y * localCell.z);
  let word = brickCells[brickCellsOffset + brick.brickAddress + localIndex / 16u];
  return (word >> (2u * (localIndex % 16u))) & 3u;`:`return NESTED_SKIP_UNKNOWN_CELL;`}
}

fn traceNestedEmptySpaceSkip(start: vec3i, end: vec3i, dimensions: vec3u) -> NestedEmptySpaceSkipHit {
  if (!areEmptySpaceSkipEndpointsInRange(start, end)) {
    return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, 0u, 0u, 0u);
  }
  let ray = makeEmptySpaceSkipRay(start, end);
  let interval = clipEmptySpaceSkipRay(ray, dimensions);
  if (compareEmptySpaceSkipTime(interval.entry, interval.exit) >= 0i) {
    return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, 0u, 1u, 0u);
  }

  var cell = getEmptySpaceSkipCellAt(ray, dimensions, interval.entry);
  // Every continuing visit consumes at least one DDA cell. The largest budget is the
  // sum of grid extents; brick lookups within a visit only descend one root-to-leaf path.
  // contract-allow: single-invocation at most 24,576 visits for three axes of 8192 cells.
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    let brick = findNestedEmptySpaceSkipBrick(vec3u(cell));
    var lower = cell;
    var upper = cell + vec3i(1i);
    if (brick.kind == NESTED_SKIP_EMPTY_BRICK) {
      lower = vec3i(brick.lower);
      upper = vec3i(min(brick.lower + vec3u(brick.side), dimensions));
    } else if (brick.kind == NESTED_SKIP_DENSE_BRICK) {
      let state = readNestedEmptySpaceSkipCell(brick, vec3u(cell), dimensions);
      if (state == NESTED_SKIP_OCCUPIED_CELL) {
        let coordinate = vec3u(cell);
        let cellIndex = coordinate.x + dimensions.x * (coordinate.y + dimensions.y * coordinate.z);
        return NestedEmptySpaceSkipHit(cellIndex, iteration + 1u, 1u, 0u);
      }
      if (state != NESTED_SKIP_EMPTY_CELL) {
        return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, iteration + 1u, 0u, 0u);
      }
    } else {
      return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, iteration + 1u, 0u, 0u);
    }

    let nextTime = getEmptySpaceSkipBoxExit(ray, lower, upper).time;
    if (compareEmptySpaceSkipTime(nextTime, interval.exit) >= 0i) {
      return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, iteration + 1u, 1u, 0u);
    }
    // A brick jump can cross intervening voxel planes. Recover the post-event cell on
    // all three axes, including any tied voxel planes that are not faces of the brick.
    if (brick.kind == NESTED_SKIP_EMPTY_BRICK && brick.side > 1u) {
      cell = getEmptySpaceSkipCellAt(ray, dimensions, nextTime);
    } else {
      cell = stepEmptySpaceSkipCell(ray, cell, nextTime);
    }
  }
  return NestedEmptySpaceSkipHit(EMPTY_SPACE_SKIP_NO_HIT, MAXIMUM_ITERATIONS, 0u, 1u);
}
`}function k(e,t,n,r,i,a,o){let{dimensions:s,bricks:c,brickCells:l}=n,[u,d,f]=s,p=Math.ceil(Math.log2(Math.max(u,d,f)));return g(e,{id:`${t}-trace`,operation:`nested-empty-space-skip-traversal`,variant:l?`dense-bricks`:`brick-tags`,bindings:[h(`bricks`,c),...l?[h(`brickCells`,l)]:[],h(`rayStarts`,r),h(`rayEnds`,i),h(`hits`,a,`read_write`)],invocationCount:r.length,declarations:O(l!==void 0),constants:{GRID_WIDTH:u,GRID_HEIGHT:d,GRID_DEPTH:f,ROOT_BRICK_SIDE:2**p,BRICK_LEVEL_COUNT:p+1,BRICK_COUNT:c.length,MAXIMUM_ITERATIONS:o,...l?{BRICK_CELL_WORD_COUNT:l.length}:{}},body:`let startWord = rayStartsOffset + 3u * index;
  let endWord = rayEndsOffset + 3u * index;
  let start = vec3i(rayStarts[startWord], rayStarts[startWord + 1u], rayStarts[startWord + 2u]);
  let end = vec3i(rayEnds[endWord], rayEnds[endWord + 1u], rayEnds[endWord + 2u]);
  let hit = traceNestedEmptySpaceSkip(start, end, vec3u(GRID_WIDTH, GRID_HEIGHT, GRID_DEPTH));
  let word = hitsOffset + 4u * index;
  hits[word] = hit.cellIndex;
  hits[word + 1u] = hit.iterationCount;
  hits[word + 2u] = hit.complete;
  hits[word + 3u] = hit.iterationLimitReached;`})}var A={coordinateSpace:`discrete-grid`,metric:`none`,gridFamily:`cartesian`},j=class{id;estimatedCommandNodeCount;input;rayStarts;rayEnds;hits;maximumIterations;views;constructor(r){let s=o(r,[`id`,`input`,`spatialContext`,`rayStarts`,`rayEnds`,`maximumIterations`,`output`]),c=s.id??`nested-empty-space-skip-traversal`;this.id=c,e(c,s.input!=null,`input must supply dimensions and bricks`),e(c,s.output!=null,`output must supply hits`);let h=s.input,{status:g,..._}=o(h,[`dimensions`,`bricks`,`brickCells`,`status`]);e(c,g===void 0,`input.status must be omitted. Encode unavailable occupancy with unknown brick or cell states.`);let v=i(`${c} spatialContext`,s.spatialContext??A,{coordinateSpaces:[`discrete-grid`],metrics:[`none`],units:[`native`]});e(c,v.gridFamily===A.gridFamily,`spatialContext.gridFamily must be '${A.gridFamily}'`);let{hits:y}=o(s.output,[`hits`]),{rayStarts:b,rayEnds:x}=s;e(c,_.dimensions?.length===3,`input.dimensions must have exactly 3 axes`);let S=[_.dimensions[0],_.dimensions[1],_.dimensions[2]];for(let[e,t]of S.entries())d(c,`input.dimensions[${e}]`,t,1,n,`GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS`);let[E,D,O]=S;u(c,`input.dimensions cellCount`,E*D*O,t,`GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT`);let k=E+D+O,j=s.maximumIterations===void 0?k:s.maximumIterations;d(c,`maximumIterations`,j,0,k),f(_.bricks,[`uint32x2`],`${c} input.bricks`,c),d(c,`input.bricks length`,_.bricks.length,1,C,`GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT`),e(c,(_.bricks.length-1)%8==0,`input.bricks length must be one root plus a multiple of 8 child rows`),_.brickCells!==void 0&&(f(_.brickCells,[`uint32`],`${c} input.brickCells`,c),d(c,`input.brickCells length`,_.brickCells.length,1,w,`GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT`)),f(b,[`sint32x3`],`${c} rayStarts`,c),u(c,`rayStarts length`,b.length,T,`GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT`),f(x,[`sint32x3`],`${c} rayEnds`,c),l(c,`rayEnds`,x,b.length),f(y,[`uint32x4`],`${c} output.hits`,c),l(c,`output.hits`,y,b.length);let M={"input.bricks":_.bricks,"input.brickCells":_.brickCells,rayStarts:b,rayEnds:x},N={"output.hits":y};m(c,N,M),a(c,N,M),this.input={..._,dimensions:S},this.rayStarts=b,this.rayEnds=x,this.hits=y,this.maximumIterations=j,this.views={...M,...N},this.estimatedCommandNodeCount=Number(b.length>0),p(c,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,input:n,rayStarts:r,rayEnds:i,hits:a,maximumIterations:o,views:l}=this;return r.length===0?(c(t,e,Object.values(l)),[]):(s(e,t,l),[k(e,t,n,r,i,a,o)])}},M=16,N=[M,M,1],P=[32,0,80],F=[46,238,231],I=[14.5/M,2.5/M];function L(e){return Int32Array.from(e.flatMap(e=>[(e%M+.5)*256,(Math.floor(e/M)+.5)*256,0]))}function R(){let e=new Uint32Array(34),t=new Uint32Array(6);for(let t=0;t<17;t++)e[2*t]=E.empty;e.set([E.branch,1],0),e.set([E.branch,9],4),e.set([E.unknown,0],6);let n=new Uint32Array(256).fill(D.empty),r=new Set;for(let e=8;e<M;e++)n.fill(D.unknown,e*M,e*M+8);let i=new Set([[11,1],[11,2],[10,3],[13,4],[13,5],[13,6],[13,7],[10,10],[11,11],[12,12]].map(([e,t])=>e+t*M));for(let[a,o,s,c,l]of[[9,8,0,4,0],[12,12,4,4,1],[4,8,8,8,2]]){e.set([E.cells,l],2*a);for(let e=0;e<c*c;e++){let a=o+e%c+(s+Math.floor(e/c))*M,u=a===9?D.unknown:i.has(a)?D.occupied:D.empty;n[a]=u,r.add(a),t[l+Math.floor(e/16)]|=u<<e%16*2}}return{bricks:e,brickCells:t,occupancy:n,dense:r}}var z=_({parameters:S,rebuildOn:[`maximumIterations`,`input.brickCells`],caption:`Aim the ray across synthetic bricks. Unresolved rays are marked at their target.`,createInputs({world:e}){let t=[0,0,e.width,e.height],n=e=>b(M,M,t,e%M,Math.floor(e/M)),r=Float32Array.from(Array.from({length:256},(e,t)=>n(t)).flat());return{...R(),center:n,pointIndex:y(r),ends:[...F]}},build(e,t,n){let r=e.upload(`bricks`,`uint32x2`,t.bricks),i=n[`input.brickCells`]?e.upload(`brick-cells`,`uint32`,t.brickCells):void 0,a=[...t.ends],o=e.upload(`starts`,`sint32`,L(P)),s=e.upload(`ends`,`sint32`,L(a)),c=t=>e.graph.createDataView(t.view.buffer,{format:`sint32x3`,length:P.length}),l=e.allocate(`hits`,`uint32x4`,P.length);return e.graph.add(new j({input:{dimensions:N,bricks:r.view,brickCells:i?.view},rayStarts:c(o),rayEnds:c(s),maximumIterations:n.maximumIterations,output:{hits:l.view}})),{outputs:{occupancy:e.upload(`occupancy`,`uint32`,t.occupancy.map((e,n)=>!i&&t.dense.has(n)?D.unknown:e)),guide:e.upload(`guide`,`float32x4`,Float32Array.from(P.slice(1).flatMap((e,n)=>[...t.center(e),...t.center(F[n+1])]))),hits:l,submittedEnds:a},update(){a[0]=t.ends[0],s.write(L(a))}}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let i=[...t.submittedEnds],a=await n(t.hits),o=new Uint32Array(a.buffer,a.byteOffset,i.length*4),s=new Uint32Array(i.length),c=new Float32Array(2*i.length);for(let[t,n]of i.entries()){let r=o[4*t],i=o[4*t+2];s[t]=o[4*t+3]?3:i?+(r===4294967295):2,c.set(e.center(s[t]===0?r:n),2*t)}return{positions:r(`result-positions`,`float32x2`,c),categories:r(`result-categories`,`uint32`,s)}},interaction:{kind:`aim`,hint:`aim the ray`,rest:I,resolve(e,{inputs:t}){let n=v(t.pointIndex,e.x,e.y,t.ends[0]),r=n!==t.ends[0];t.ends[0]=n;let i=t.center(n);return{rerun:r,glyphs:[{shape:`line`,from:t.center(P[0]),to:i},{shape:`crosshair`,at:i}],readout:`Target (${n%M}, ${Math.floor(n/M)})`}}},draw:({outputs:e,extra:t,theme:n})=>[{layer:`raster`,context:!0,values:e.occupancy,columns:M,rows:M,categories:[[...n.muted,.9],[0,0,0,0],[...n.ink,.7]]},{layer:`lines`,context:!0,segments:e.guide,color:[...n.ink,.45]},...t?[{layer:`dots`,positions:t.positions,values:t.categories,categories:x,radius:8}]:[]]});export{z as default};